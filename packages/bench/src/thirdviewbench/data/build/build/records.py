"""The session records as the build reads them: --from's lines under the record contract, the records kept with the session row each becomes, and the lines refused by place and kind, a row under the floor of MIN_SESSION_TOKENS among them."""

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import ValidationError

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.build import (
    MIN_SESSION_TOKENS,
    BuildRecord,
    Problem,
    ProblemName,
)
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import (
    SOURCE_ID_RULE,
    SOURCE_NAME,
    SessionId,
    Truncation,
)
from thirdviewbench.contracts.store import SessionRow, id_bytes, lean_message
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.build.build.tier import Held, counter_for, derived_of
from thirdviewbench.data.build.text.truncation import truncated_messages
from thirdviewbench.readers.json_line import JsonLineError, lines_of, loaded_json
from thirdviewbench.readers.strict_yaml import validated

# The flags whose file a line names by its role, never by its path, when a read of it fails: the build's input, and a dry run's files.
FROM = "--from"


DRY_RUN = "--dry-run"


@dataclass(frozen=True)
class Kept:
    """One record that parsed, with the session row the build writes for it: its messages in the lean form after the cut, the id their bytes hash to, and the fields they determine under the tier's tokenizer, the cut's two figures among them."""

    line: int
    record: BuildRecord
    row: SessionRow

    @property
    def source(self) -> str:
        """The source's folder name."""

        return self.record.source.name

    @property
    def session_sha256(self) -> SessionId:
        """The session's id, its content's hash."""

        return self.row.session_sha256

    @property
    def key(self) -> tuple[str, str]:
        """The session's key: its source and source id."""

        return (self.source, self.record.source_id)

    @property
    def held(self) -> Held:
        """The session as the tier holds it, under this record's source."""

        return Held(self.source, self.session_sha256)

    def problem(self, name: ProblemName, detail: str) -> Problem:
        """A problem of this record."""

        return Problem(
            line=self.line,
            source=self.source,
            source_id=self.record.source_id,
            name=name,
            detail=detail,
        )


# How a record becomes a Kept, or the problem that it cannot: the build's own cut and count.
type Keep = Callable[[int, BuildRecord], Kept | Problem]


def detail_of(error: JsonLineError | RefusalError) -> str:
    """An input record's refusal: a line that is no JSON by that kind, else the first problem as the shared renderer writes it, the place and the words with none of the input; the one extra key a record used to carry is named."""

    if isinstance(error, JsonLineError):
        return str(error)

    first = error.error.errors()[0]
    if first["type"] == "extra_forbidden" and first["loc"] == ("tokens",):
        return "tokens is no longer a record's field: the writer counts"

    return str(error)


def plain_id(text: str) -> bool:
    """Whether the text is an id as the contract admits it, under its whole rule, the text rule among it, so a problem names it on one line and a report can write it."""

    try:
        SOURCE_ID_RULE.validate_python(text)
    except ValidationError:
        return False

    return True


def named_in(line: bytes) -> tuple[str | None, str | None]:
    """The source name and source id a line names, read without the contract, so a refused line still says which session it was.

    A name outside SOURCE_NAME is not repeated, nor an id that is blank, holds a control character,
    is a machine's path under the relative-id rule, or is no UTF-8.
    """

    try:
        document = loaded_json(line)
    except JsonLineError:
        return None, None

    if not isinstance(document, dict):
        return None, None

    source = document.get("source")
    name = source.get("name") if isinstance(source, dict) else None
    source_id = document.get("source_id")
    if not isinstance(name, str) or re.fullmatch(SOURCE_NAME, name) is None:
        name = None

    if not isinstance(source_id, str) or not plain_id(source_id):
        source_id = None

    return name, source_id


def row_of(record: BuildRecord, counter: Counter, truncation: Truncation) -> SessionRow:
    """The session row the record becomes: each tool result held under the truncation on the tier's tokenizer and every other message as it is, the messages in the lean form, the id their bytes hash to, and the fields they determine under the counter.

    A whole tool result over the threshold is cut, and a supplied cut keeping more than a budget is
    cut again. The row is held to its contract here, before any other record is read against it.

    Raises:
        RefusalError: the fields make no row, a second cut's dropped count past the contract's bound among them, by place and kind.
    """

    messages = truncated_messages(record.messages, truncation, record.tier.tokenizer)
    lean = [lean_message(message) for message in messages]
    session = hashlib.sha256(id_bytes(lean)).hexdigest()

    return validated(
        {
            "source": record.source.name,
            "session_sha256": session,
            "source_id": record.source_id,
            "raw_session_sha256": None
            if record.picked is None
            else record.picked.raw_session_sha256,
            "repo_sha256": None if record.picked is None else record.picked.repo_sha256,
            "session_model": record.session_model,
            "domain": record.domain,
            "task_kind": record.task_kind,
            "language": record.language,
            **asdict(derived_of(messages, counter)),
            "messages": lean,
        },
        SessionRow,
    )


def cut_kept(line: int, record: BuildRecord, truncation: Truncation) -> Kept | Problem:
    """The build's own keep of a record, cut under the truncation and counted under its tier's tokenizer; or the problem the writer cannot take: fields that make no row, or a row counting under MIN_SESSION_TOKENS, said by its count and the floor.

    The floor is read here and nowhere else: every session of every tier passes through this
    keep, whatever door brought its record, so a session under it reaches no tier, no embedding
    and no draft over a built tier.
    """

    try:
        row = row_of(record, counter_for(record.tier.tokenizer), truncation)
    except RefusalError as error:
        return record_problem(line, record, "not_a_record", detail_of(error))

    if row.tokens < MIN_SESSION_TOKENS:
        return record_problem(
            line,
            record,
            "session_short",
            f"{row.tokens} token(s), under the floor of {MIN_SESSION_TOKENS}",
        )

    return Kept(line, record, row)


def record_problem(
    number: int, record: BuildRecord, name: ProblemName, detail: str
) -> Problem:
    """A problem of the record at `number`: the kind and the detail, and for the report alone the source and the source id the record names."""

    return Problem(
        line=number,
        source=record.source.name,
        source_id=record.source_id,
        name=name,
        detail=detail,
    )


def parse_records(
    numbered: list[tuple[int, BuildRecord]], keep: Keep
) -> tuple[list[Kept], list[Problem]]:
    """The records kept by `keep`, the build's own cut and count, and one problem per record `keep` refuses, whichever way the record came in."""

    kept = []
    problems = []
    for number, record in numbered:
        item = keep(number, record)
        if isinstance(item, Problem):
            problems.append(item)
            continue

        kept.append(item)

    return kept, problems


def record_of(document: object) -> BuildRecord:
    """The line's document under the record contract, a record without messages left for the contract to refuse as missing.

    Raises:
        RefusalError: the contract refuses the document.
    """

    return validated(document, BuildRecord)


def parse_file(
    path: Path, keep: Keep, flag: str = FROM
) -> tuple[list[Kept], list[Problem]]:
    """Every line of the file under the record contract: the records that parsed and were kept by `keep`, and one problem per line refused; a read the system refuses is placed at `flag`, the one that named the file."""

    numbered = []
    problems = []
    with placed_at(flag):
        data = path.read_bytes()
    for number, line in lines_of(data):
        try:
            numbered.append((number, record_of(loaded_json(line))))
        except (JsonLineError, RefusalError, ValueError) as error:
            source, source_id = named_in(line)
            detail = str(error)
            if isinstance(error, (JsonLineError, RefusalError)):
                detail = detail_of(error)
            problems.append(
                Problem(
                    line=number,
                    source=source,
                    source_id=source_id,
                    name="not_a_record",
                    detail=detail,
                )
            )

    kept, more = parse_records(numbered, keep)

    return kept, sorted([*problems, *more], key=lambda problem: problem.line)


def parse(
    records: Path | Iterable[BuildRecord], keep: Keep, flag: str = FROM
) -> tuple[list[Kept], list[Problem]]:
    """The records, from a file line by line or from the records in hand numbered from 1, each kept by `keep`, the build's own cut and count.

    With them the problems of the lines that are no record and of the records `keep` refuses,
    in hand or from the file; a file the system will not read is placed at `flag`.
    """

    if isinstance(records, Path):
        return parse_file(records, keep, flag)

    return parse_records(list(enumerate(records, 1)), keep)


def first_per_source(kept: list[Kept]) -> dict[str, Kept]:
    """The first record of each source, in order of first appearance."""

    first: dict[str, Kept] = {}
    for item in kept:
        first.setdefault(item.source, item)

    return first
