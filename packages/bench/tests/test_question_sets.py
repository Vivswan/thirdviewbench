"""The shared question-set loader and the audit as its caller: the audit reads its set through it, the runs recorded under tests/data name the sets as the loader reads them, and the sha256 is over the file's bytes.

What would drift silently: a second reader in the audit parting from the shared one by a byte or
a rule; a loader hashing the text it read instead of the bytes; a recorded run naming a set
file the loader now reads to another hash.
"""

import hashlib
import re
from pathlib import Path
from typing import ClassVar

import pytest
from helpers.audit import QUESTIONS_FILE

from thirdviewbench.contracts.classify import ClassifyPrompts
from thirdviewbench.contracts.continuations import ContinuePrompts
from thirdviewbench.contracts.draft import DraftPrompts
from thirdviewbench.contracts.questions import QuestionSet
from thirdviewbench.contracts.refusal import SetContract
from thirdviewbench.contracts.run import ReplayPrompts
from thirdviewbench.contracts.tune.loop import TunePrompts
from thirdviewbench.data.audit.call.classify import shipped as classify_prompts
from thirdviewbench.data.audit.call.questions import question_source
from thirdviewbench.data.audit.report import run_beside
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.workers import PACKAGE

# The runs recorded under tests/data, each carrying in its run record the sha256 of the questions file and of the classify file it was written under.
RECORDED = [
    PACKAGE / "tests" / "data" / "audit" / "counts.json",
    PACKAGE / "tests" / "data" / "calibration" / "counts.json",
]


class Noted(SetContract):
    """A set of another shape than the audit's: one note."""

    what: ClassVar[str] = "a noted set"

    note: str


# Every set the loader reads, with the kind its suffix refusal names.
SET_KINDS = [
    (QuestionSet, "a question set"),
    (GraderSet, "a graders' question set"),
    (ClassifyPrompts, "a classify prompts file"),
    (ContinuePrompts, "a continue prompts file"),
    (DraftPrompts, "a draft prompts file"),
    (ReplayPrompts, "a replay prompts file"),
    (TunePrompts, "a templates file"),
]


def sha256_of(path: Path) -> str:
    """sha256 hex of the file's bytes, as every set source carries it."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_loader_reads_a_set_into_the_model_it_is_given(tmp_path: Path) -> None:
    """The graders' set has other sections than the audit's, so the model is the caller's and never the audit's: a file is validated into the model given, with the sha256 of its bytes, and a file that is no .yaml is refused by name."""

    noted = tmp_path / "noted.yaml"
    noted.write_text("note: third\n", encoding="utf-8")

    read = question_sets.read_set(noted, Noted)

    assert read == SetSource(Noted(note="third"), noted, sha256_of(noted))
    with pytest.raises(
        ValueError, match=r"a noted set is a \.yaml file, which this is not"
    ):
        question_sets.read_set(tmp_path / "set.json", Noted)


@pytest.mark.parametrize(
    ("model", "what"), SET_KINDS, ids=[model.__name__ for model, _ in SET_KINDS]
)
def test_a_file_that_is_no_yaml_file_is_refused_as_the_kind_of_set_its_contract_is(
    model: type[SetContract], what: str, tmp_path: Path
) -> None:
    """A set refused under another set's name would drift silently: the loader names the kind the contract declares, before any file is opened."""

    with pytest.raises(
        ValueError,
        match=rf"^set\.json: {re.escape(what)} is a \.yaml file, which this is not$",
    ):
        question_sets.read_set(tmp_path / "set.json", model)


def test_a_set_contract_without_its_kind_is_refused_as_the_class_is_made() -> None:
    """A set contract declaring no kind would fail at its first suffix refusal, in production: the class itself is refused, and a kind inherited from a set counts."""

    with pytest.raises(TypeError, match=r"^Bare declares no `what`"):

        class Bare(SetContract):
            note: str

    class Extended(Noted):
        extra: str

    assert Extended.what == "a noted set"


def test_the_audit_reads_its_set_through_the_shared_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second reader in the audit would part from the shared one by a byte or a rule with every test of the audit's own still green: the audit's set is the shared loader's reading of the file, into QuestionSet."""

    seen: list[tuple[Path, type[SetContract]]] = []
    original = question_sets.read_set

    def recording[Texts: SetContract](
        path: Path, model: type[Texts], shown: str | None = None
    ) -> SetSource[Texts]:
        seen.append((path, model))
        return original(path, model, shown)

    monkeypatch.setattr(question_sets, "read_set", recording)

    source = question_source(QUESTIONS_FILE)

    shared = original(QUESTIONS_FILE, QuestionSet)
    assert (seen, source.path, source.sha256) == (
        [(QUESTIONS_FILE, QuestionSet)],
        QUESTIONS_FILE,
        shared.sha256,
    )


@pytest.mark.parametrize("counts", RECORDED, ids=["audit", "calibration"])
def test_the_runs_recorded_under_tests_data_name_the_sets_sha256_as_the_loader_reads_it(
    counts: Path,
) -> None:
    """The recorded runs were written under the tests' question set and the repository's classify file, each named by its run record's sha256.

    A loader hashing the text instead of the bytes, or a re-serialized set file, would part
    from them while every test of the loader alone stayed green.
    """

    run = run_beside(counts.with_name("records.jsonl")).run

    assert (run.questions_sha256, run.prompts_sha256) == (
        question_source(QUESTIONS_FILE).sha256,
        classify_prompts().sha256,
    )


def test_the_sha256_is_over_the_files_bytes_not_its_text(tmp_path: Path) -> None:
    """A loader hashing the text it read, or the text with its line endings normalized, would give one sha to two files whose bytes differ while the parity pin stays green.

    The same set under LF and under CRLF parses to one text and hashes to two values, each the
    sha256 of the file's bytes.
    """

    text = "note: one line\n"
    unix = tmp_path / "unix.yaml"
    unix.write_bytes(text.encode("utf-8"))
    windows = tmp_path / "windows.yaml"
    windows.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))

    read = [question_sets.read_set(path, Noted) for path in (unix, windows)]

    assert (read[0].texts == read[1].texts, read[0].sha256 != read[1].sha256) == (
        True,
        True,
    )
    assert [source.sha256 for source in read] == [sha256_of(unix), sha256_of(windows)]
