"""thirdviewbench pack data over hand-written stores: the upload's plan over every tier tree, the refusals by place and kind, and the needle scan, a hit said by position, kind and id and never by the value.

The store is a scratch one under tmp_path, its tables written through the store's writer from the
root helpers' rows; the needle file holds example values of four kinds, none in any committed file,
so a clean run over the same file is the positive control of every planted hit.
"""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.pack_store import (
    NEEDLES,
    PHRASE,
    PUBLIC,
    SOURCE,
    TIER,
    Plant,
    a_store,
    a_store_named,
    entries_of,
    needle_file,
    plan_lines,
    planned,
    run,
    with_continuation_text,
    with_session_text,
)
from helpers.root import TRAJECTORY, write_table
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.arguments import NEEDLE_FILE
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.pack import StorePlace
from thirdviewbench.contracts.root import TIER_NAMES
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    SESSIONS_FILE,
    TASKS_FILE,
)
from thirdviewbench.data.store import (
    TASKS_TABLE,
)
from thirdviewbench.readers.needles import needle_id

# How a refusal of the data action opens, the place and the kind after it.
REFUSED = "pack data: "

# The source files the scan reads in the scratch store: the public tier's two tables and source file, the other two tiers' one table and source file each.
SCANNED = 7

# The public tier's one source and its files, as the lines name them: the source by its position among the tier's sources, never by its name, and the file by its name within the folder.
PUBLIC_SOURCE = f"data/{PUBLIC}/sources: source 1 of 1"
SESSIONS = f"{PUBLIC_SOURCE}: {SESSIONS_FILE}"
CONTINUATIONS = f"{PUBLIC_SOURCE}: {CONTINUATIONS_FILE}"
TASKS = f"{PUBLIC_SOURCE}: {TASKS_FILE}"
SOURCE_YAML = f"{PUBLIC_SOURCE}: source.yaml"

# The public tier's source files by their paths under the store, as the plan's own listing has them.
PUBLIC_SOURCE_PATH = f"data/{PUBLIC}/{SOURCE.as_posix()}"

# The committed source file's lines, so a planted line's number is known.
SOURCE_LINES = len(
    (TIER / SOURCE / "source.yaml").read_text(encoding="utf-8").splitlines()
)


def argv(store: Path, needles: Path, *more: str) -> list[str]:
    """The data action's command line over the store and the needle file, `more` after them."""

    return ["pack", "data", "--store", str(store), "--needles", str(needles), *more]


def closing_line(store: Path) -> str:
    """The action's last line over the store as it is: the files, the bytes, the store as given and the source files scanned."""

    files = planned(store)
    total = sum(len(data) for _, data in files)

    return f"pack data: {len(files)} file(s), {total} byte(s) under {store}, no needle in {SCANNED} source file(s)"


def everything(stdout: list[str], stderr: list[str]) -> str:
    """Every line the command printed, as one text a value is looked for in."""

    return "\n".join([*stdout, *stderr])


def with_source_line(text: str) -> Plant:
    """A comment line carrying the text appended to the public tier's source file."""

    def plant(store: Path) -> None:
        path = store / "data" / PUBLIC / SOURCE / "source.yaml"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"# note: {text}\n")

    return plant


def with_fact_text(text: str) -> Plant:
    """A tasks table written into the public tier, its one row's first fact carrying the text."""

    def plant(store: Path) -> None:
        query = TRAJECTORY.queries[0]
        fact = query.facts[0].model_copy(update={"text": text})
        reworded = query.model_copy(update={"facts": [fact, *query.facts[1:]]})
        row = TRAJECTORY.model_copy(
            update={"queries": [reworded, *TRAJECTORY.queries[1:]]}
        )
        write_table(
            store / "data" / PUBLIC / SOURCE / TASKS_FILE,
            TASKS_TABLE,
            [row],
        )

    return plant


def test_the_plan_lists_every_file_of_every_tier_tree_by_place_size_and_sha256_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan is the store's own listing and nothing else: per tier in the contract's order, every file root check's layout names under data/<tier>, by place, byte count and sha256, in path order.

    An absent table is absent, not a problem; a LICENSE.md a source holds is planned.

    The three tiers differ (public with a continuations table and no calibration, the other two
    with one), every line names the file by the store's structure alone, the closing line counts
    the files, the bytes and the source files scanned, the needle file of four kinds meets
    nothing, and the checkout holds afterwards what it held before: no report, no work folder.
    """

    store = a_store(tmp_path)
    (store / "data" / "personal" / SOURCE / "LICENSE.md").write_text(
        "# License\n", encoding="utf-8"
    )
    needles = needle_file(tmp_path)
    before = entries_of(tmp_path / "checkout")

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stderr) == (0, [])
    assert stdout == [*plan_lines("pack data", store), closing_line(store)]
    paths = [path for path, _ in planned(store)]
    assert f"data/personal/{SOURCE.as_posix()}/LICENSE.md" in paths
    assert f"data/{PUBLIC}/{SOURCE.as_posix()}/LICENSE.md" not in paths
    assert f"{PUBLIC_SOURCE_PATH}/{CONTINUATIONS_FILE}" in paths
    assert not any(
        path.endswith(CONTINUATIONS_FILE) for path in paths if "/public/" not in path
    )
    assert [path for path in paths if path.startswith("runs/")] == []
    assert entries_of(tmp_path / "checkout") == before


def test_a_tier_missing_under_data_is_refused_by_place_and_kind_before_anything_is_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The mirror takes every tier, so a store lacking one would be mirrored incomplete in silence: a tier with no folder under data/ refuses the whole plan by the flag, the tier and the kind, nothing of the plan printed."""

    store = a_store(tmp_path, tiers=("public", "private"))
    needles = needle_file(tmp_path)

    assert run(argv(store, needles), capsys) == (
        1,
        [],
        [f"{REFUSED}--store: data/personal: missing", f"1 problem(s) under {store}"],
    )


def a_file_at(relative: str) -> Plant:
    """A planter of a text file at the path under data/public."""

    def plant(store: Path) -> None:
        path = store / "data" / PUBLIC / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("left here\n", encoding="utf-8")

    return plant


def a_tier_folder_that_is_a_file(store: Path) -> None:
    """A regular file where the private tier's folder belongs."""

    shutil.rmtree(store / "data" / "private")
    (store / "data" / "private").write_text("left here\n", encoding="utf-8")


def a_mistyped_tier_folder(store: Path) -> None:
    """A copy of the public tier under a folder named as no tier, data/public-old, beside the three tiers: the fourth entry in name order."""

    shutil.copytree(store / "data" / PUBLIC, store / "data" / "public-old")


def a_stray_at_the_store_root(store: Path) -> None:
    """A file directly under the store beside data/, the second entry in name order."""

    (store / "notes.txt").write_text("left here\n", encoding="utf-8")


def a_stray_under_data(store: Path) -> None:
    """A file directly under data/ beside the tier folders, the first entry in name order."""

    (store / "data" / "notes.txt").write_text("left here\n", encoding="utf-8")


def a_file_at_a_runs_tier(store: Path) -> None:
    """A regular file where the public tier's runs folder belongs, under a runs folder the data action never walks."""

    (store / "runs").mkdir()
    (store / "runs" / PUBLIC).write_text("left here\n", encoding="utf-8")


def a_stray_at_the_root_and_one_inside(store: Path) -> None:
    """A file directly under the store and another inside the public tier: the boundary refuses alone, before the tier is walked."""

    (store / "notes.txt").write_text("left here\n", encoding="utf-8")
    (store / "data" / PUBLIC / "notes.txt").write_text("left here\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("plant", "lines"),
    [
        (a_file_at("notes.txt"), [f"data/{PUBLIC}/notes.txt: not in the layout"]),
        (
            a_file_at(f"{SOURCE.as_posix()}/renders/0340.png"),
            [f"{PUBLIC_SOURCE}: renders/0340.png: not in the layout"],
        ),
        (a_file_at(".env"), [f"data/{PUBLIC}/.env: not in the layout"]),
        (
            a_file_at(f"{SOURCE.as_posix()}/{SESSIONS_FILE}.part"),
            [f"{PUBLIC_SOURCE}: {SESSIONS_FILE}.part: not in the layout"],
        ),
        (
            a_file_at("bad name.txt"),
            [f"data/{PUBLIC}: entry 1: a name outside the store path's form"],
        ),
        (a_tier_folder_that_is_a_file, ["--store: data/private: not a folder"]),
        (a_mistyped_tier_folder, ["--store: data: entry 4: not a tier folder"]),
        (
            a_stray_at_the_store_root,
            ["--store: entry 2: not a store folder, data or runs"],
        ),
        (a_stray_under_data, ["--store: data: entry 1: not a tier folder"]),
        (a_file_at_a_runs_tier, [f"--store: runs/{PUBLIC}: not a folder"]),
        (
            a_stray_at_the_root_and_one_inside,
            ["--store: entry 2: not a store folder, data or runs"],
        ),
    ],
    ids=[
        "a-stray-file",
        "a-render-under-a-source",
        "a-credential-file",
        "a-writers-part-file",
        "a-name-outside-the-form",
        "a-tier-folder-that-is-a-file",
        "a-mistyped-tier-folder",
        "a-stray-at-the-store-root",
        "a-stray-under-data",
        "a-file-at-a-runs-tier",
        "a-stray-at-the-root-and-one-inside",
    ],
)
def test_an_entry_the_layout_does_not_account_for_is_refused_by_place_and_kind(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plant: Plant,
    lines: list[str],
) -> None:
    """A stray file, a render, a credential file or a writer's part file beside a tier's files would be mirrored in silence; a file at a tier folder's place, a mistyped tier folder or a stray at the store's boundary would drop a tier or an archive.

    Each is refused by its place and the kind, a name outside the store path's form by its
    position among the tier's files, a boundary entry by its place and position, a file at a store
    or tier folder's place by the flag, the runs side's boundary judged by the data action too; the
    boundary refuses alone, before any tier is walked, so a stray inside a tier beside one at the
    boundary prints no line; nothing of the plan is printed and the tree is left as it was.
    """

    store = a_store(tmp_path)
    plant(store)
    needles = needle_file(tmp_path)
    before = entries_of(tmp_path / "checkout")

    assert run(argv(store, needles), capsys) == (
        1,
        [],
        [
            *(f"{REFUSED}{line}" for line in lines),
            f"{len(lines)} problem(s) under {store}",
        ],
    )
    assert entries_of(tmp_path / "checkout") == before


@pytest.mark.parametrize("tier", TIER_NAMES)
def test_a_stray_in_any_tier_is_refused_by_the_tier_and_nothing_of_the_plan_is_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tier: str
) -> None:
    """Every tier goes through the one listing rule, the personal tier like the other two: a file beside a tier's files refuses the whole plan by its path under the store, the tier among its steps, and no tier's files are listed."""

    store = a_store(tmp_path)
    (store / "data" / tier / "notes.txt").write_text("hi\n", encoding="utf-8")
    needles = needle_file(tmp_path)

    assert run(argv(store, needles), capsys) == (
        1,
        [],
        [
            f"{REFUSED}data/{tier}/notes.txt: not in the layout",
            f"1 problem(s) under {store}",
        ],
    )


@pytest.mark.parametrize(
    ("plant", "line"),
    [
        (
            with_session_text(f"Contact {NEEDLES['email']} for the key."),
            f"{SESSIONS}: row 3: messages.0.text: carries the needle email {needle_id('email', NEEDLES['email'])}",
        ),
        (
            with_source_line(NEEDLES["handle"]),
            f"{SOURCE_YAML}: line {SOURCE_LINES + 1}: carries the needle handle {needle_id('handle', NEEDLES['handle'])}",
        ),
        (
            with_continuation_text(f"{NEEDLES['name']} asked for a listing."),
            f"{CONTINUATIONS}: row 1: checkpoints.0.text: carries the needle name {needle_id('name', NEEDLES['name'])}",
        ),
        (
            with_fact_text(f"One file per line, per {NEEDLES['figure']}."),
            f"{TASKS}: row 1: queries.0.facts.0.text: carries the needle figure {needle_id('figure', NEEDLES['figure'])}",
        ),
    ],
    ids=[
        "a-session-message",
        "a-source-file-line",
        "a-continuation",
        "a-trajectory-fact",
    ],
)
def test_a_needle_in_a_tables_text_or_a_source_file_line_is_refused_by_position_kind_and_id_never_by_the_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], plant: Plant, line: str
) -> None:
    """The scan reads every string of every row of every table of the store's registry and every line of source.yaml.

    A needle planted in any of them refuses the plan by the file's place, the row or line, the
    column in the contract's words, and the needle's kind and id.

    The value, the needle file's name and the other needles are in no line, and nothing of the
    plan is printed.
    """

    store = a_store(tmp_path)
    plant(store)
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [f"{REFUSED}{line}", f"1 problem(s) under {store}"]
    printed = everything(stdout, stderr)
    assert not any(value in printed for value in NEEDLES.values())
    assert needles.name not in printed


@pytest.mark.parametrize(
    ("text", "placed"),
    [
        (f"data/{PUBLIC}/sources: source 1 of 1: {SESSIONS_FILE}", True),
        (f"data/{PUBLIC}/sources: source 12 of 30: renders/0340.png", True),
        (f"data/{PUBLIC}/tier.yaml", True),
        (f"data/{PUBLIC}/calibration/labels.jsonl", True),
        (f"data/{PUBLIC}/sources/stray.txt", True),
        (f"data/{PUBLIC}/sources", True),
        (f"runs/{PUBLIC}/example/plan.json", True),
        (f"data/{PUBLIC}/{SOURCE.as_posix()}/{SESSIONS_FILE}", False),
        (f"data/{PUBLIC}/{SOURCE.as_posix()}/renders/0340.png", False),
        (f"data/{PUBLIC}/sources: source 0 of 1: {SESSIONS_FILE}", False),
    ],
    ids=[
        "a source's table by position",
        "a stray under a source by position",
        "the tier's record",
        "a calibration file",
        "a stray directly under the sources folder",
        "a file named as the sources folder directly under a tier",
        "a run archive's file",
        "a source's table by its path",
        "a stray under a source by its path",
        "a position from zero",
    ],
)
def test_the_place_grammar_carries_no_path_under_a_source_folder(
    text: str, placed: bool
) -> None:
    """The one form a line may carry: a source's file by the source's position among the tier's sources and its path within the folder, never by a path under the source folder, whose name is every row's source field.

    A tier-level file, a file named as the sources folder itself, a stray directly under the
    sources folder and a run archive's file are placed by their paths under the store, so every
    refusal of a listed file carries a place.

    The negative control: a source's repository path is outside the grammar, so a line built
    from one is no place.
    """

    adapter = TypeAdapter(StorePlace)
    if placed:
        assert adapter.validate_python(text) == text
        return

    with pytest.raises(ValidationError):
        adapter.validate_python(text)


def test_a_source_named_as_a_needle_is_refused_by_its_position_and_the_name_reaches_no_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: a line naming a source's file by its path under the store carries the source's folder name, which root check makes every row's source field equal; a source named as a needle then reached stderr through the hit's own line.

    Every line names a source by its position among the tier's sources and a file by its name
    within the folder: the two tables' first string, the row's source, is the hit, said by
    position, kind and id, and the name is in no line.
    """

    store = a_store_named(tmp_path, NEEDLES["handle"])
    needles = needle_file(tmp_path)
    hit = f"row 1: source: carries the needle handle {needle_id('handle', NEEDLES['handle'])}"

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [
        f"{REFUSED}{CONTINUATIONS}: {hit}",
        f"{REFUSED}{SESSIONS}: {hit}",
        f"2 problem(s) under {store}",
    ]
    assert NEEDLES["handle"] not in everything(stdout, stderr)


def test_a_source_file_that_is_no_utf8_text_is_refused_by_its_place_and_kind_with_no_byte_of_it_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the decoder's own error reaching the action's refusal line, which rendered a byte of the file and lost the file's place; the scan refuses the file by its place and the staging reader's kind."""

    store = a_store(tmp_path)
    (store / "data" / PUBLIC / SOURCE / "source.yaml").write_bytes(
        b"pillar: \xff\xfe\n"
    )
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [
        f"{REFUSED}{SOURCE_YAML}: not UTF-8",
        f"1 problem(s) under {store}",
    ]
    assert "xff" not in everything(stdout, stderr).lower()
    assert "codec" not in everything(stdout, stderr)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (f"x{NEEDLES['handle']}x", None),
        (f"{NEEDLES['handle']}-two", "handle"),
        (f"see {NEEDLES['handle']}, then", "handle"),
        (f"x{NEEDLES['figure']}x", "figure"),
        (NEEDLES["email"].upper(), "email"),
        ("Planted E\u0301xample wrote it.", "name"),
        (f"\u00e9{NEEDLES['handle']}", None),
        (f"\u4f8b{NEEDLES['handle']}", "handle"),
    ],
    ids=[
        "a-handle-inside-a-word",
        "a-handle-before-a-hyphen",
        "a-handle-between-punctuation",
        "a-figure-inside-a-word",
        "an-email-in-capitals",
        "a-name-decomposed",
        "a-handle-after-an-accented-letter",
        "a-handle-after-a-cjk-letter",
    ],
)
def test_an_identifier_is_met_as_a_whole_token_without_regard_to_case_and_a_figure_wherever_it_stands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, kind: str | None
) -> None:
    """The scan reads as the fleet's grep reads: an identifier kind met as a whole token, no Latin letter or digit glued to its Latin edges, a hyphen or a CJK letter no glue and a combining mark read through; another kind anywhere.

    So a login is never met inside a word. Every needle is read in NFC without regard to case, so
    a name decomposed in the text meets its composed needle and an email in capitals its lowercase
    one.
    """

    store = a_store(tmp_path)
    with_session_text(text)(store)
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(argv(store, needles), capsys)

    if kind is None:
        assert (code, stderr) == (0, [])
        return

    assert (code, stdout) == (1, [])
    assert stderr[0] == (
        f"{REFUSED}{SESSIONS}: row 3: messages.0.text: carries the needle {kind} {needle_id(kind, NEEDLES[kind])}"
    )


def test_kinds_narrows_the_scan_to_the_kinds_named_and_a_kind_the_file_holds_no_line_of_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The store's kinds are scanned unless --kinds names others: the planted email is met with no --kinds and under --kinds email, and passed under --kinds handle,name.

    A kind the file has no entry of leaves nothing to read and is refused, so a misspelt kind never
    scans nothing in silence; a word that is none of the kinds is the parser's refusal, exit 2,
    its text in no line.
    """

    store = a_store(tmp_path)
    with_session_text(f"Contact {NEEDLES['email']} for the key.")(store)
    needles = needle_file(tmp_path)
    hit = f"{REFUSED}{SESSIONS}: row 3: messages.0.text: carries the needle email {needle_id('email', NEEDLES['email'])}"

    assert run(argv(store, needles), capsys)[2][0] == hit
    assert run(argv(store, needles, "--kinds", "email"), capsys)[2][0] == hit
    assert run(argv(store, needles, "--kinds", "handle,name"), capsys)[0] == 0
    assert run(argv(store, needles, "--kinds", "host"), capsys) == (
        1,
        [],
        [
            f"{REFUSED}--needles: no entry of the kinds read",
            f"1 problem(s) under {store}",
        ],
    )

    code, stdout, stderr = run(argv(store, needles, "--kinds", "planted-kind"), capsys)
    assert (code, stdout) == (2, [])
    assert "argument --kinds: kind 1 is none of" in stderr[-1]
    assert "planted-kind" not in everything(stdout, stderr)


def test_the_default_kinds_are_the_identifiers_and_figure_and_provenance_is_read_by_name_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the gate refusing a store on the attribution phrases every agent transcript carries by nature, none of them an identifier.

    Over a file of one name and one provenance entry: a store whose continuation carries the
    phrase alone passes under the default; with the name planted in a session, the default
    refuses on the name's line alone, --kinds provenance on the phrase's line alone, and --kinds
    name,provenance on both, in the plan's order.
    """

    store = a_store(tmp_path)
    needles = needle_file(tmp_path, {"name": NEEDLES["name"], "provenance": PHRASE})
    name_hit = f"{REFUSED}{SESSIONS}: row 3: messages.0.text: carries the needle name {needle_id('name', NEEDLES['name'])}"
    phrase_hit = f"{REFUSED}{CONTINUATIONS}: row 1: checkpoints.0.text: carries the needle provenance {needle_id('provenance', PHRASE)}"

    with_continuation_text(f"Step one, {PHRASE}.")(store)
    passing = run(argv(store, needles), capsys)
    listed = [*plan_lines("pack data", store), closing_line(store)]
    with_session_text(f"{NEEDLES['name']} asked for the key.")(store)
    default = run(argv(store, needles), capsys)
    phrases = run(argv(store, needles, "--kinds", "provenance"), capsys)
    both = run(argv(store, needles, "--kinds", "name,provenance"), capsys)

    assert passing == (0, listed, [])
    assert default == (1, [], [name_hit, f"1 problem(s) under {store}"])
    assert phrases == (1, [], [phrase_hit, f"1 problem(s) under {store}"])
    assert both == (1, [], [phrase_hit, name_hit, f"2 problem(s) under {store}"])


@pytest.mark.parametrize("action", ["data", "upload"])
def test_the_kinds_help_names_the_default_in_the_rules_words(
    capsys: pytest.CaptureFixture[str], action: str
) -> None:
    """What would drift silently: a --help promising every kind over a scan that reads the identifiers and figure unless --kinds names others; both actions' help says the default in the rule's words."""

    with pytest.raises(SystemExit) as shown:
        build_parser().parse_args(["pack", action, "--help"])
    help_text = " ".join(capsys.readouterr().out.split())

    assert shown.value.code == 0
    assert (
        "(default: the identifier kinds and figure; provenance only by name)"
        in help_text
    )


def a_plain_identifiers_file(tmp_path: Path) -> Path:
    """The old form of the needle file: one value per line and nothing else."""

    path = tmp_path / "identifiers.txt"
    path.write_text(
        "".join(f"{value}\n" for value in NEEDLES.values()), encoding="utf-8"
    )

    return path


def an_empty_file(tmp_path: Path) -> Path:
    """A needle file with no line."""

    path = tmp_path / "needles.jsonl"
    path.write_bytes(b"")

    return path


def a_file_with_a_wrong_id(tmp_path: Path) -> Path:
    """A needle file whose second line carries an id that is not its kind and value's."""

    path = needle_file(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace(needle_id("handle", NEEDLES["handle"]), "0" * 12)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return path


@pytest.mark.parametrize(
    ("make", "line"),
    [
        (
            a_plain_identifiers_file,
            "--needles: line 1: not a needle entry: not a JSON object",
        ),
        (an_empty_file, "--needles: no entry of the kinds read"),
        (
            a_file_with_a_wrong_id,
            "--needles: line 2: not a needle entry: carries an id that is not its kind and value's",
        ),
    ],
    ids=["a-plain-identifiers-file", "an-empty-file", "a-wrong-id"],
)
def test_a_needle_file_outside_the_typed_form_is_refused_by_the_flag_the_line_and_the_kind(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    make: Callable[[Path], Path],
    line: str,
) -> None:
    """The scan reads the typed file alone, through the house's one reader of it: a plain identifiers file is refused at its first line by kind, an empty file for holding no entry, a wrong id by the line and the fault.

    The file's lines and its path are in no line, and nothing is listed.
    """

    store = a_store(tmp_path)
    needles = make(tmp_path)

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stdout) == (1, [])
    assert stderr == [f"{REFUSED}{line}", f"1 problem(s) under {store}"]
    printed = everything(stdout, stderr)
    assert not any(value in printed for value in NEEDLES.values())
    assert needles.name not in printed


def test_the_needle_file_comes_from_the_flag_else_the_pointer_and_from_nowhere_else(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pointer every holder of the needle file reads stands in for the flag: with NEEDLE_FILE naming the file and no --needles, the plan runs; with neither, the command stops at the parser, exit 2, naming the flag and the variable, before any read."""

    store = a_store(tmp_path)
    needles = needle_file(tmp_path)
    monkeypatch.setenv(NEEDLE_FILE, str(needles))

    code, stdout, stderr = run(["pack", "data", "--store", str(store)], capsys)

    assert (code, stderr) == (0, [])
    assert stdout == [*plan_lines("pack data", store), closing_line(store)]

    monkeypatch.delenv(NEEDLE_FILE)
    code, stdout, stderr = run(["pack", "data", "--store", str(store)], capsys)

    assert (code, stdout) == (2, [])
    assert stderr[-1].endswith(
        f"--needles: not given, and {NEEDLE_FILE} is unset or empty"
    )


def test_a_store_that_is_not_there_is_refused_without_its_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A --store that is no folder is argparse's refusal, exit 2, naming the flag and never the value typed."""

    needles = needle_file(tmp_path)

    code, _, stderr = run(argv(tmp_path / "nowhere", needles), capsys)
    assert code == 2
    printed = "\n".join(stderr)
    assert "argument --store: not a folder" in printed
    assert "nowhere" not in printed


def test_a_line_feed_typed_in_the_store_flag_is_folded_so_the_closing_line_is_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line feed typed in --store split the closing line in two, so a reader counting lines read one more: every run of whitespace in the typed spelling is one space, as the refusal lines fold it."""

    store = a_store(tmp_path / "st\nore")
    needles = needle_file(tmp_path)

    code, stdout, stderr = run(argv(store, needles), capsys)

    assert (code, stderr) == (0, [])
    assert stdout[:-1] == plan_lines("pack data", store)
    assert stdout[-1] == " ".join(closing_line(store).split())
