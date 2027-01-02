"""The resume store: answers.jsonl under --out, the run's identity first and then every answered classification as it arrived, so a run that fails later, or a rerun into the same folder, pays only for what is missing.

An answer is carried only into a run under the reply and the baseline, the question set, the
modality, the render settings, the profile and the code the header names; a store written under
any other is refused whole, by its header, before any answer is kept. Each answer is keyed by the
judge as NAME:model, its endpoint group's name and its id, the modality, the question's identity
on the vote, the query's and the facts' hashes among it, and the request's JSON with its images by
file name, so two orders of one pair, two facts, two queries, two judges, one judge on two groups
or one request seen and read never share a key and the renders may move; a header naming another
key scheme, the one from before the modality included, or none, is refused by its line and field.
No URL enters the header or a line: each kept answer names its group and the backend that
answered.

A second header among the lines is refused when the store is opened, before any render or part
file, and an answer kept under another modality than the header's is refused by its line, the cut
last line included; every refusal names the file, the line and the first problem's place and kind,
never its text or its folder.

A last line without its newline is what a write that stopped part-way leaves, and one write call
can stop anywhere, the newline alone included. Under a matching header a whole answer gets its
newline back and is kept; anything less is truncated away and bought again; either is said once.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from thirdviewbench.arguments import why
from thirdviewbench.contracts.classify import Classification, ClassifyRequest
from thirdviewbench.contracts.refusal import first_problem, refuse
from thirdviewbench.contracts.votes import (
    Asked,
    Modality,
    StoredAnswer,
    StoreHeader,
    StoreLine,
)
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.unread import is_there
from thirdviewbench.workers import GroupedModel

# The store's file under --out, beside votes.jsonl.
ANSWERS_FILE = "answers.jsonl"


class StoreError(Exception):
    """answers.jsonl under --out is outside its shape: a line outside its contract, no header first, or a line that is no JSON, said by the file and the line and never by its text."""


class OtherRunError(StoreError):
    """answers.jsonl under --out was written under another run: its header names another reply, baseline, question set, modality, render settings, profile or code, so nothing in it can be carried here."""


def keyed_request(request: ClassifyRequest) -> str:
    """The request as the key reads it: its images by file name alone, which the render worker spells from the reply's hash, so the key is the same wherever the renders sit, under --scratch or --out."""

    images = [Path(image).name for image in request.images]

    return request.model_copy(update={"images": images}).model_dump_json()


def names_a_header(raw: bytes) -> bool:
    """Whether the line says it is a header, by its kind alone: a line that is no JSON or no mapping is none, and is read for what it is once the header matches."""

    try:
        document = loaded_json(raw)
    except JsonLineError:
        return False

    return isinstance(document, dict) and document.get("kind") == "header"


def answer_key(
    judge: GroupedModel, modality: Modality, asked: Asked, request: ClassifyRequest
) -> str:
    """The identity of one paid answer: sha256 hex over the judge as NAME:model, the modality, the question's identity on the vote, the sample's side and the fact's or line's index among it, and the request's JSON with its images by name.

    So one text under two orders, two facts alike, two judges, one judge on two groups, or one
    request seen and read never share it, and a store whose renders moved still carries its
    answers.
    """

    identity = asked.model_dump_json()
    request_hash = text_hash(keyed_request(request))

    return text_hash(f"{judge}\n{modality}\n{identity}\n{request_hash}")


class Store:
    """answers.jsonl under one --out: opened for append before any paid call, its header compared with the run's once the renders are in, its answers read under a matching header alone, appended to as each answer arrives.

    Attributes:
        path: the file.
        header: the run the file's answers were bought under, None while the file holds no whole line.
        unread: the whole lines after the header, by number, as the file held them, none a header, read once the header matches.
        cut: the bytes after the file's last newline, a line a stopped write left, empty when the file ends on one.
        kept: by judge on its group and answer key, the classification an earlier run or this one answered.
        healed: what to say of the cut line, kept or dropped, after the store's place as the run spells it; None when there was none.
    """

    def __init__(self, path: Path) -> None:
        """Open the store at `path`: its first whole line read as the header, the rest held unread with no second header among them, a cut line held for the heal, and the file opened for append once, so a folder that refuses the append is found early.

        Raises:
            OSError: the file cannot be read or appended to.
            StoreError: the first whole line is no JSON, is outside its shape, or is no header, or a header stands among the lines after it.
        """

        self.path = path
        self.header: StoreHeader | None = None
        self.unread: list[tuple[int, bytes]] = []
        self.cut = b""
        self.kept: dict[tuple[GroupedModel, str], Classification] = {}
        self.healed: str | None = None
        if is_there(path):
            self.read()

        with path.open("ab"):
            pass

    def read(self) -> None:
        """Read the file: its whole lines split on LF alone as the writer wrote them, the first the header, the rest held unread with no second header among them, and what follows the last LF held as the cut line.

        The header's place is held here, before any render or part file, so a store with two
        headers costs nothing; the answers are read once the header matches the run.

        Raises:
            OSError: the file cannot be read.
            StoreError: the first whole line is no JSON, is outside its shape, or is no header, or a header stands among the lines after it.
        """

        data = self.path.read_bytes()
        end = data.rfind(b"\n") + 1
        self.cut = data[end:]

        lines = list(every_line_of(data[:end]))
        if not lines:
            return

        first = self.line(*lines[0])
        if not isinstance(first, StoreHeader):
            raise StoreError(f"{self.path.name}: line 1 is no header")

        self.header = first
        self.unread = lines[1:]
        for number, raw in self.unread:
            if names_a_header(raw):
                raise StoreError(f"{self.path.name}: line {number} is a second header")

    def line(self, number: int, raw: bytes) -> StoreHeader | StoredAnswer:
        """The record line `number` of the file holds, from its bytes.

        Raises:
            StoreError: the line is no JSON or is outside its shape, said by the file, the line and the field, never by its text.
        """

        try:
            document = loaded_json(raw)
        except JsonLineError:
            refuse(StoreError(f"{self.path.name}: line {number} is no JSON"))

        # StoreLine is a TypeAdapter over the union, so pydantic's own report is the one it raises.
        try:
            return StoreLine.validate(document)
        except ValidationError as error:
            refuse(
                StoreError(
                    f"{self.path.name}: line {number}: "
                    f"{first_problem(error, document, StoreLine.model)}"
                )
            )

    @contextmanager
    def writing(self) -> Generator[None]:
        """The store as the place of any OSError a write under this raises: its path as the file, its errno, its class and why()'s words for it, never the error's own.

        A write past the open, a full disk, names no file of its own.
        """

        try:
            yield
        except OSError as error:
            refuse(type(error)(error.errno, why(error), str(self.path)))

    def opened(self, header: StoreHeader) -> None:
        """Take the run's identity: written first into an empty store, else compared with the header there and nothing written before it matches, the answers read only then, the cut line healed last, every kept answer in hand.

        Raises:
            OtherRunError: the store's header names another run in any part, the file untouched.
            StoreError: a line after the header is no JSON or is outside its shape.
            OSError: the header or the heal cannot be written, as writing() raises it.
        """

        if self.header is None:
            self.drop_cut()
            self.append(header)
            self.header = header
            return

        differing = [
            name
            for name in StoreHeader.model_fields
            if getattr(self.header, name) != getattr(header, name)
        ]
        if differing:
            raise OtherRunError(
                f"{self.path.name}: line 1 names another {', '.join(differing)}: an answer "
                "is carried only into the run it was bought under; another run is a new --out"
            )

        for number, raw in self.unread:
            line = self.line(number, raw)
            if isinstance(line, StoredAnswer):
                self.under_the_header(number, line)
                judge = GroupedModel(line.endpoint, line.judge)
                self.kept[judge, line.key] = line.classification

        self.heal_cut()

    def under_the_header(self, number: int, answer: StoredAnswer) -> None:
        """Refuse an answer kept under another modality than the header's, by its line and the field, never its value: a text answer carried into an image run would be published as seen.

        Raises:
            StoreError: the answer's modality is not the header's.
        """

        if self.header is not None and answer.modality != self.header.modality:
            raise StoreError(
                f"{self.path.name}: line {number}: modality: not the header's"
            )

    def heal_cut(self) -> None:
        """Mend the cut line under a matching header: a whole answer that lacks its newline alone gets it back and is kept, anything else is dropped, and either is recorded to be said once.

        Raises:
            OSError: the newline cannot be written, as writing() raises it.
        """

        if not self.cut:
            return

        answer = self.whole_answer(self.cut)
        if answer is None:
            self.drop_cut()
            return

        self.under_the_header(len(self.unread) + 2, answer)
        with self.writing(), self.path.open("ab") as file:
            file.write(b"\n")
        judge = GroupedModel(answer.endpoint, answer.judge)
        self.kept[judge, answer.key] = answer.classification
        self.healed = "the last line lacked its newline and is kept"

    def whole_answer(self, raw: bytes) -> StoredAnswer | None:
        """The answer `raw` is when it is one whole, None for anything else: a record cut inside its JSON, or no answer."""

        try:
            line = StoreLine.validate(loaded_json(raw))
        except JsonLineError, ValidationError:
            return None

        if isinstance(line, StoredAnswer):
            return line

        return None

    def drop_cut(self) -> None:
        """Truncate the cut line away, when there is one, and record the drop to be said once: it is no record, and the next append would run into it.

        Raises:
            OSError: the file cannot be truncated, as writing() raises it.
        """

        if not self.cut:
            return

        with self.writing():
            os.truncate(self.path, self.path.stat().st_size - len(self.cut))
        self.healed = (
            "the last line is cut short, as a failed write leaves it, and is dropped; what it "
            "held is bought again"
        )

    def carried(
        self,
        judge: GroupedModel,
        modality: Modality,
        asked: Asked,
        request: ClassifyRequest,
    ) -> Classification | None:
        """The answer an earlier run kept for this judge on its group, under this modality, to this question, None when there is none."""

        return self.kept.get((judge, answer_key(judge, modality, asked, request)))

    def keep(
        self,
        judge: GroupedModel,
        modality: Modality,
        asked: Asked,
        request: ClassifyRequest,
        classification: Classification,
    ) -> None:
        """Append one answered classification and keep it in hand.

        Raises:
            OSError: the file cannot be written, as writing() raises it.
        """

        stored = StoredAnswer(
            kind="answer",
            judge=judge.id,
            endpoint=judge.endpoint,
            modality=modality,
            key=answer_key(judge, modality, asked, request),
            classification=classification,
        )
        self.append(stored)
        self.kept[judge, stored.key] = classification

    def append(self, line: StoreHeader | StoredAnswer) -> None:
        """Write one record as a line.

        Raises:
            OSError: the file cannot be written, as writing() raises it.
        """

        with self.writing(), self.path.open("a", encoding="utf-8") as file:
            file.write(line.model_dump_json() + "\n")
