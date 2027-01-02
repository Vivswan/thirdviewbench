"""The shared question-set loader and the audit as its caller: the audit reads its set through it, the runs recorded under tests/data name the sets as the loader reads them, and the sha256 is over the file's bytes.

What would drift silently: a second reader in the audit parting from the shared one by a byte or
a rule; a loader hashing the text it read instead of the bytes; a recorded run naming a set
file the loader now reads to another hash.
"""

import hashlib
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE

from thirdviewbench.contracts.questions import QuestionSet
from thirdviewbench.contracts.refusal import Contract
from thirdviewbench.data.audit.classify import shipped as classify_prompts
from thirdviewbench.data.audit.questions import question_source
from thirdviewbench.data.audit.report import run_beside
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.workers import PACKAGE

# The runs recorded under tests/data, each carrying in its run record the sha256 of the questions file and of the classify file it was written under.
RECORDED = [
    PACKAGE / "tests" / "data" / "audit" / "counts.json",
    PACKAGE / "tests" / "data" / "calibration" / "counts.json",
]


class Noted(Contract):
    """A set of another shape than the audit's: one note."""

    note: str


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
        ValueError, match=r"a question set is a \.yaml file, which this is not"
    ):
        question_sets.read_set(tmp_path / "set.json", Noted)


def test_the_audit_reads_its_set_through_the_shared_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second reader in the audit would part from the shared one by a byte or a rule with every test of the audit's own still green: the audit's set is the shared loader's reading of the file, into QuestionSet."""

    seen: list[tuple[Path, type[Contract]]] = []
    original = question_sets.read_set

    def recording[Texts: Contract](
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
