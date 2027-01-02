"""The --scratch flag and THIRDVIEWBENCH_SCRATCH on the grade: the renders under the scratch store, the votes and the resume store under --out whatever it says.

The pytest run's own scratch root, the temp dir the tests share, is another thing, and
tests/test_scratch.py's.
"""

import argparse
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.audit import OVERLAPS, exit_and_stderr, files_under, never_reached
from helpers.graders import (
    BASE,
    BASELINE,
    GUIDE,
    LINES,
    READER,
    answers_in,
    grade_argv,
    profile_file,
    ran,
    sent,
    votes_in,
)

import thirdviewbench.profile.graders.cli as grade_cli
from thirdviewbench.arguments import SCRATCH_VARIABLE, GivenFolder, scratch_store
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.workers import PACKAGE

# A folder inside the checkout where git would track it, which --out refuses and --scratch must too.
TRACKED = str(PACKAGE / "src" / "scratch-out")


# A reader folder whose first classify request the route fails once, with a 500 after every attempt: the stand-in's marker rides in the reader line, which every request carries.
ONE_FAILURE = f"reader: {READER}[500 x1]\nconditions: [dyslexia]\ncheck:\n  - {LINES[0]}\n  - {LINES[1]}\n"


@pytest.mark.parametrize(
    ("flag", "variable", "taken"),
    [
        (None, None, None),
        ("", "store", None),
        (None, "", None),
        ("store", "", "store"),
    ],
    ids=[
        "neither",
        "empty flag over a set variable",
        "empty variable",
        "flag over an empty variable",
    ],
)
def test_an_empty_scratch_in_either_spelling_keeps_the_files_under_out(
    flag: str | None,
    variable: str | None,
    taken: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty value in either spelling means no scratch store, so a shell's exported variable is overridden back to --out from the command line; the one taken is kept as given beside its resolved path."""

    store = tmp_path / "store"
    spelled = {"store": str(store), "": "", None: None}
    monkeypatch.delenv(SCRATCH_VARIABLE, raising=False)
    if variable is not None:
        value = spelled[variable]
        assert value is not None
        monkeypatch.setenv(SCRATCH_VARIABLE, value)
    expected = None
    if taken is not None:
        expected = GivenFolder(Given(str(store)), store)

    found = scratch_store(spelled[flag], tmp_path / "out", argparse.ArgumentParser())

    assert found == expected


@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
def test_a_scratch_where_git_would_track_it_is_refused_as_out_is(
    by_flag: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scratch store inside the checkout where git would track it exits 2 naming the rule and the flag or the variable that carried it, before any worker.

    Renders under a tracked folder would be staged with the next add, as --out's guard says of the
    votes.
    """

    monkeypatch.delenv(SCRATCH_VARIABLE, raising=False)
    monkeypatch.setattr(grade_cli, "grade", never_reached)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    if by_flag:
        argv.extend(["--scratch", TRACKED])
    else:
        monkeypatch.setenv(SCRATCH_VARIABLE, TRACKED)

    code, err = exit_and_stderr(argv)

    named = "--scratch" if by_flag else SCRATCH_VARIABLE
    assert code == 2
    assert f"{named}:" in err and "would track" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("flag", "variable", "taken"),
    [
        ("flag", None, "flag"),
        (None, "variable", "variable"),
        ("", "variable", None),
    ],
    ids=["flag", "variable", "empty flag over variable"],
)
def test_grade_takes_scratch_from_the_flag_else_from_the_variable_and_keeps_the_store_under_out(
    flag: str | None,
    variable: str | None,
    taken: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grade's renders/ goes where --scratch says, else where THIRDVIEWBENCH_SCRATCH says, an empty flag over a set variable keeping it under --out with the variable's folder never made.

    --out holds answers.jsonl and votes.jsonl whatever the store, the receipt and the result.
    """

    stores = {"flag": tmp_path / "flag", "variable": tmp_path / "variable"}
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    out = tmp_path / "out"
    flags = ["--baseline", str(BASELINE)]
    monkeypatch.delenv(SCRATCH_VARIABLE, raising=False)
    if flag is not None:
        flags.extend(["--scratch", str(stores.get(flag, flag))])
    if variable is not None:
        monkeypatch.setenv(SCRATCH_VARIABLE, str(stores[variable]))

    code, _, _ = ran(grade_argv(tmp_path, profile, *flags), tmp_path, monkeypatch)

    under_out = ["answers.jsonl", "votes.jsonl"]
    if taken is None:
        under_out = ["answers.jsonl", "renders", "votes.jsonl"]
    assert (code, answers_in(out)) == (0, 8)
    assert sorted(path.name for path in out.iterdir()) == under_out
    assert [name for name, path in stores.items() if path.exists()] == [taken] * (
        taken is not None
    )
    if taken is not None:
        assert sorted(path.name for path in stores[taken].iterdir()) == ["renders"]


@pytest.mark.parametrize(
    "moved", [False, True], ids=["the same scratch", "another scratch"]
)
def test_a_grade_rerun_after_a_wiped_or_moved_scratch_carries_every_answer_and_buys_nothing(
    moved: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the published votes set aside and the scratch emptied, or pointed elsewhere, a rerun into the same --out renders again, unpaid, and carries every answer from answers.jsonl: zero new calls on the ledger, the same votes byte for byte.

    Under another scratch the key would miss every answer while it hashed the images' paths.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    out = tmp_path / "out"
    first = tmp_path / "first"
    again = tmp_path / "second" if moved else first
    flags = ["--baseline", str(BASELINE), "--scratch"]

    code, _, _ = ran(
        grade_argv(tmp_path, profile, *flags, str(first)), tmp_path, monkeypatch
    )
    published = (out / "votes.jsonl").read_bytes()
    bought = len(sent(tmp_path))
    (out / "votes.jsonl").unlink()
    shutil.rmtree(first)
    rerun, _, _ = ran(
        grade_argv(tmp_path, profile, *flags, str(again)), tmp_path, monkeypatch
    )

    assert (code, rerun, bought, len(sent(tmp_path)), answers_in(out)) == (
        0,
        0,
        8,
        8,
        8,
    )
    assert (out / "votes.jsonl").read_bytes() == published
    assert len(files_under(again / "renders")) == 6


def test_a_grade_retry_after_a_wiped_and_relocated_scratch_buys_the_failed_request_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store's key hashed the request with its image paths, under the scratch, so a retry after the store moved or went bought every answer again; keyed by the images' content-addressed names, it buys the failed request alone.

    The route fails the first checklist call once: run one keeps one answer and publishes
    nothing; the store is wiped and the variable points elsewhere; run two sends one request.
    """

    profile = profile_file(tmp_path, {"base.yaml": ONE_FAILURE, "guide.yaml": GUIDE})
    out = tmp_path / "out"
    first = tmp_path / "first"
    argv = grade_argv(tmp_path, profile, "--scratch", str(first), query=False)

    failed, _, _ = ran(argv, tmp_path, monkeypatch)
    kept = (answers_in(out), len(sent(tmp_path)), (out / "votes.jsonl").exists())
    shutil.rmtree(first)
    monkeypatch.setenv(SCRATCH_VARIABLE, str(tmp_path / "second"))
    code, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)

    assert (failed, kept) == (1, (1, 2, False))
    assert (code, answers_in(out), len(votes_in(out)), len(sent(tmp_path))) == (
        0,
        2,
        2,
        3,
    )
    assert sorted(path.name for path in (tmp_path / "second").iterdir()) == ["renders"]


@pytest.mark.parametrize(
    ("rewritten", "field", "problem"),
    [
        (lambda header: header.pop("key_scheme"), "key_scheme", "Field required"),
        (
            lambda header: (
                header.update(key_scheme="endpoint-model-request-images-by-name"),
                header.pop("modality"),
            ),
            "key_scheme",
            "Input should be 'endpoint-model-modality-request-images-by-name'",
        ),
        (lambda header: header.pop("code"), "code", "Field required"),
    ],
    ids=[
        "without the field",
        "the scheme from before the modality",
        "without the code",
    ],
)
def test_a_store_keyed_by_an_earlier_code_is_refused_by_place_before_any_paid_call(
    rewritten: Callable[[dict[str, object]], object],
    field: str,
    problem: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store keyed before the scheme was named, or under the scheme from before the modality, would miss every answer under the new key and buy them all again, silently: its header lacks the field or names another scheme, so it is refused first.

    A header from before the code field is refused the same way, no forward filling it.

    Refused by file, line and field, as every shape change of these records has been, and never
    by the scheme the store names; a store this code wrote is carried, as the rerun pins show.
    The incident: a parent-era store re-bought eight answers and grew to sixteen.
    """

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    out = tmp_path / "out"
    argv = grade_argv(tmp_path, profile, "--baseline", str(BASELINE))
    code, _, _ = ran(argv, tmp_path, monkeypatch)
    bought = len(sent(tmp_path))
    store = out / "answers.jsonl"
    header, *answers = store.read_text(encoding="utf-8").splitlines()
    document = json.loads(header)
    rewritten(document)
    store.write_text(
        "\n".join([json.dumps(document), *answers]) + "\n", encoding="utf-8"
    )
    (out / "votes.jsonl").unlink()

    rerun, _, err = ran(argv, tmp_path, monkeypatch)

    assert (code, bought, rerun, len(sent(tmp_path)), answers_in(out)) == (
        0,
        8,
        1,
        8,
        8,
    )
    assert (
        err.splitlines()[-1]
        == f"grade: answers.jsonl: line 1: header.{field}: {problem}"
    )


@pytest.mark.parametrize("relation", ["is", "contains", "inside"])
@pytest.mark.parametrize("by_flag", [True, False], ids=["flag", "variable"])
def test_a_scratch_that_is_out_or_contains_it_or_lies_inside_it_is_refused_before_anything_is_written(
    by_flag: bool, relation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scratch store that is --out, contains it, or lies inside it is refused by place, by the flag or by the variable, before anything is written.

    A wipe of such a store would take the votes and the resume store with the renders. The
    incident: `--scratch cache --out cache/out` wiped bought every request again.
    """

    scratch_part, out_part = OVERLAPS[relation]
    scratch = tmp_path / scratch_part
    out = tmp_path / out_part
    monkeypatch.delenv(SCRATCH_VARIABLE, raising=False)
    monkeypatch.setattr(grade_cli, "grade", never_reached)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(tmp_path, profile, query=False)
    argv[argv.index("--out") + 1] = str(out)
    if by_flag:
        argv.extend(["--scratch", str(scratch)])
    else:
        monkeypatch.setenv(SCRATCH_VARIABLE, str(scratch))

    code, err = exit_and_stderr(argv)

    named = "--scratch" if by_flag else SCRATCH_VARIABLE
    assert code == 2
    assert f"{named}: {relation} --out" in err
    assert not out.exists()
    assert not scratch.exists()
