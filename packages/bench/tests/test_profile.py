"""thirdviewbench profile check over hand-written profile files under tmp_path, and the resolver and hash it shares with root check: a file over the base beside it, the one byte form a run's plan hashes, and the order a set's members take."""

import traceback
from pathlib import Path

import pytest
import yaml
from helpers.profile import run

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Profile, ReaderBase, ordered, set_name
from thirdviewbench.profile.check import check_profile
from thirdviewbench.profile.resolve import (
    MISPLACED_BASE,
    canonical_bytes,
    profile_hash,
    resolved,
)
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed
from thirdviewbench.workers import PACKAGE

# A key and a value a profile document plants: no line of a refusal or its traceback carries either.
PLANTED_KEY = "/example/planted-name"
PLANTED_VALUE = "a value the document planted"

# The committed example tier's profiles, beside its store.
PUBLIC = PACKAGE / "tests" / "data" / "root" / "store" / "data" / "public"
PROFILES = PACKAGE / "tests" / "data" / "root" / "profiles" / "public"

# A reader's base and two files over it: one takes every shared field, one replaces the check list with its own.
BASE = (
    b"reader: a reader who skims\n"
    b"conditions: [alpha]\n"
    b"check:\n"
    b"  - is it short\n"
    b"  - is it plain\n"
)
NAMED = b"rule: The reader has alpha.\n"
OWN_CHECK = b"rule: Lead with a table.\ncheck:\n  - is there a table\n"

# A hand-written profile and the one byte form it hashes to, pinned: a run's plan records the digest, so a changed
# serialization would unpin every run. The reader holds one non-ASCII letter, so ensure_ascii=False is pinned too.
PINNED = Profile(
    reader="a reader at a ch\u00e2teau",
    conditions=["alpha"],
    rule="Short lines.\nOne idea each.",
    check=["is each line short"],
)
PINNED_BYTES = (
    b'{"check":["is each line short"],"conditions":["alpha"],'
    b'"reader":"a reader at a ch\xc3\xa2teau","rule":"Short lines.\\nOne idea each."}'
)
PINNED_HASH = "77228200894b68435c931ffb0bf0edc340a300510521e72fdf91f9b8b1bde5a0"

# How a base file's report opens, as the command prints it.
FRAGMENT = "base.yaml: a fragment, the fields the files beside it share, no hash"

# The five origin lines of a file holding its rule alone over nothing, as the command prints them.
RULE_ALONE = [
    "reader: absent",
    "conditions: absent",
    "rule: in the file",
    "check: absent",
    "sources: absent",
]

# A criterion planted where a message once carried it whole: as a stray key, and as the text of a tagged scalar.
PLANTED = "could this reader take the answer from the first screen"


def profile(reader: str, conditions: list[str], rule: str = "x") -> Profile:
    """A profile of the given conditions, for the order cases."""

    return Profile(reader=reader, conditions=conditions, rule=rule)


# Five members whose folders sort unlike their first words, for the order cases: two on alpha, one each on beta and gamma, one general.
MEMBERS = {
    "general/guide": profile("g", []),
    "zeta/rules": profile("z", ["alpha"]),
    "alpha/guide": profile("a", ["beta", "gamma"]),
    "mid/named": profile("m", ["gamma"]),
    "beta/rules": profile("b", ["alpha", "beta"]),
}


def document(path: Path) -> object:
    """The file's one YAML document, as the resolver takes it."""

    return loaded_yaml(path.read_bytes())


def folder(tmp_path: Path, files: dict[str, bytes], name: str = "reader") -> Path:
    """A folder under tmp_path holding the files, by name."""

    reader = tmp_path / name
    reader.mkdir()
    for file_name, content in files.items():
        (reader / file_name).write_bytes(content)

    return reader


def check(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The check action over argv: its exit code, its stdout lines, its stderr lines."""

    return run("check", argv, capsys)


def test_a_file_over_its_base_takes_each_unset_field_and_replaces_a_set_one_whole(
    tmp_path: Path,
) -> None:
    """A sibling that sets no reader, conditions or check gets the base's, and one that sets check gets its own list alone, never the two merged: the merged list would be a profile no file says."""

    reader = folder(
        tmp_path, {"base.yaml": BASE, "named.yaml": NAMED, "own.yaml": OWN_CHECK}
    )
    base = parsed(reader / "base.yaml", ReaderBase)

    named = resolved(document(reader / "named.yaml"), base)
    own = resolved(document(reader / "own.yaml"), base)

    assert named == Profile(
        reader="a reader who skims",
        conditions=["alpha"],
        rule="The reader has alpha.",
        check=["is it short", "is it plain"],
    )
    assert own == Profile(
        reader="a reader who skims",
        conditions=["alpha"],
        rule="Lead with a table.",
        check=["is there a table"],
    )


def test_a_file_over_nothing_is_complete_or_refused_by_the_field_it_lacks(
    tmp_path: Path,
) -> None:
    """With no base, a file holding the three required fields resolves as itself, and one holding a rule alone is refused naming reader and conditions, so a baselines file or a local file cannot lean on a base that is not there."""

    reader = folder(
        tmp_path,
        {
            "whole.yaml": b"reader: a reader\nconditions: []\nrule: Reply.\n",
            "named.yaml": NAMED,
        },
    )

    whole = resolved(document(reader / "whole.yaml"), None)
    assert whole == Profile(reader="a reader", conditions=[], rule="Reply.")

    with pytest.raises(RefusalError) as refusal:
        resolved(document(reader / "named.yaml"), None)

    assert refusal.value.problems() == [
        "reader: Field required",
        "conditions: Field required",
    ]


def test_the_hash_is_the_sha256_of_one_pinned_json_form() -> None:
    """A run's plan records the digest, so the byte form is a contract: keys sorted, no space, non-ASCII as itself, absent fields left out, UTF-8. A second dump of the same profile is the same bytes."""

    assert canonical_bytes(PINNED) == PINNED_BYTES
    assert profile_hash(PINNED) == PINNED_HASH
    assert profile_hash(Profile.model_validate(PINNED.model_dump())) == PINNED_HASH


def test_a_base_change_changes_the_hash_of_every_sibling_that_takes_the_field(
    tmp_path: Path,
) -> None:
    """The hash is over the resolved profile, not the file: a changed base reader changes the named file's hash, and a changed base check changes it too but leaves the sibling with its own check list where it was."""

    reader = folder(tmp_path, {"named.yaml": NAMED, "own.yaml": OWN_CHECK})
    named = document(reader / "named.yaml")
    own = document(reader / "own.yaml")
    before = ReaderBase.model_validate(yaml.safe_load(BASE))
    reader_changed = before.model_copy(update={"reader": "a reader who reads slowly"})
    check_changed = before.model_copy(update={"check": ["is it short"]})

    assert profile_hash(resolved(named, reader_changed)) != profile_hash(
        resolved(named, before)
    )
    assert profile_hash(resolved(named, check_changed)) != profile_hash(
        resolved(named, before)
    )
    assert profile_hash(resolved(own, check_changed)) == profile_hash(
        resolved(own, before)
    )


def test_the_set_order_ranks_by_the_first_conditions_word_then_by_name() -> None:
    """One rule orders a set's members and names it: by each member's first condition's word, a member with none last, ties by the whole name; the folder plays no part. A file lists its conditions sorted, so the first is the lowest.

    A sort by name would put alpha/guide first and zeta/rules last, so the case tells the words from the names.
    """

    order = ordered(MEMBERS)

    assert order == [
        "beta/rules",
        "zeta/rules",
        "alpha/guide",
        "mid/named",
        "general/guide",
    ]
    assert (
        set_name(MEMBERS) == "beta/rules+zeta/rules+alpha/guide+mid/named+general/guide"
    )


def test_a_sets_name_follows_the_first_words_whatever_order_its_members_came_in() -> (
    None
):
    """One set has one name: members given in any order name the set by each member's first condition's word, a member with none after every member with one, ties by the whole name, a standalone stem ranked like any other name."""

    reversed_members = dict(reversed(list(MEMBERS.items())))

    assert set_name(reversed_members) == set_name(MEMBERS)
    assert (
        set_name(
            {"reader/b": profile("b", ["alpha"]), "reader/a": profile("a", ["alpha"])}
        )
        == "reader/a+reader/b"
    )
    assert (
        set_name({"beta": profile("s", ["alpha"]), "gamma/named": profile("n", [])})
        == "beta+gamma/named"
    )


def test_a_clean_file_over_its_base_prints_each_field_and_the_hash_last(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command says where each field came from and what held of it, then the hash a run's plan records, and nothing on stderr: the hash line is the last."""

    reader = folder(tmp_path, {"base.yaml": BASE, "named.yaml": NAMED})
    expected = profile_hash(
        resolved(
            document(reader / "named.yaml"), parsed(reader / "base.yaml", ReaderBase)
        )
    )

    assert check([str(reader / "named.yaml")], capsys) == (
        0,
        [
            "reader: from base.yaml, one line",
            "conditions: from base.yaml, 1 word(s), none twice, in alphabetical order",
            "rule: in the file, 1 line(s), line one the short form",
            "check: from base.yaml, 2 line(s), none twice",
            "sources: absent",
            expected,
        ],
        [],
    )


def test_a_clean_file_with_no_base_beside_it_reads_every_field_from_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A standalone file, the baselines case and a local file, resolves over nothing and prints each field as the file's own, a general reader's conditions as none."""

    reader = folder(
        tmp_path,
        {
            "neutral.yaml": b"reader: a reader\nconditions: []\nrule: |\n  Reply.\n  Always.\nsources:\n  - a note\n"
        },
    )

    code, out, err = check([str(reader / "neutral.yaml")], capsys)

    assert (code, out[:5], err) == (
        0,
        [
            "reader: in the file, one line",
            "conditions: in the file, none",
            "rule: in the file, 2 line(s), line one the short form",
            "check: absent",
            "sources: in the file, 1 line(s), none twice",
        ],
        [],
    )
    assert out[5] == profile_hash(
        Profile(
            reader="a reader",
            conditions=[],
            rule="Reply.\nAlways.\n",
            sources=["a note"],
        )
    )


@pytest.mark.parametrize(
    ("files", "name", "out", "err"),
    [
        (
            {"bad.yaml": b'reader: ""\nconditions: [Nope]\nrule: x\n'},
            "bad.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            [
                "reader: String should have at least 1 character",
                "conditions.0: String should match pattern '^[a-z]+(?:-[a-z]+)*$'",
            ],
        ),
        (
            {"blank.yaml": b'reader: ""\n'},
            "blank.yaml",
            [
                "reader: in the file",
                "conditions: absent",
                "rule: absent",
                "check: absent",
                "sources: absent",
            ],
            [
                "reader: String should have at least 1 character",
                "conditions: Field required",
                "rule: Field required",
            ],
        ),
        (
            {"nulls.yaml": b"reader: null\nconditions: null\nrule: null\n"},
            "nulls.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            [
                "reader: is null: give it a value, or leave the key out to take the base's",
                "conditions: is null: give it a value, or leave the key out to take the base's",
                "rule: is null: give it a value",
            ],
        ),
        (
            {"check.yaml": b"check:\n  - is it short\n"},
            "check.yaml",
            [
                "reader: absent",
                "conditions: absent",
                "rule: absent",
                "check: in the file",
                "sources: absent",
            ],
            [
                "reader: Field required",
                "conditions: Field required",
                "rule: Field required",
            ],
        ),
        (
            {"base.yaml": b"reader: a reader\nrule: x\n", "named.yaml": NAMED},
            "named.yaml",
            RULE_ALONE,
            ["base.yaml beside it: key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {"base.yaml": b"check: []\n", "sources.yaml": b"sources: [a note]\n"},
            "sources.yaml",
            [
                "reader: absent",
                "conditions: absent",
                "rule: absent",
                "check: absent",
                "sources: in the file",
            ],
            [
                "base.yaml beside it: check: List should have at least 1 item after validation, not 0",
                "rule: Field required",
            ],
        ),
        (
            {
                "base.yaml": b"reader: a reader\nrule: x\n",
                "bad.yaml": b'reader: ""\nrule: y\n',
            },
            "bad.yaml",
            [
                "reader: in the file",
                "conditions: absent",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            [
                "base.yaml beside it: key 2 of 2: Extra inputs are not permitted",
                "reader: String should have at least 1 character",
            ],
        ),
        (
            {"base.yaml": b"reader: a reader\nrule: x\n"},
            "base.yaml",
            [FRAGMENT],
            ["key 2 of 2: Extra inputs are not permitted"],
        ),
        (
            {
                "stray.yaml": b"reader: a reader\nconditions: []\nrule: x\n"
                + PLANTED.encode()
                + b": y\n"
            },
            "stray.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            ["key 4 of 4: Extra inputs are not permitted"],
        ),
        (
            {
                "tagged.yaml": b'reader: a reader\nconditions: []\nrule: x\ncheck: [!!int "'
                + PLANTED.encode()
                + b'"]\n'
            },
            "tagged.yaml",
            [],
            [
                "YAML: a !!int value could not be built from its text at line 4, column 9"
            ],
        ),
        (
            {
                "dup.yaml": b'reader: a reader\nconditions: []\nrule: x\ncheck: [short, "", short]\n'
            },
            "dup.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: in the file",
                "sources: absent",
            ],
            [
                "check.1: String should have at least 1 character",
                "check: gives entry 1 again as entry 3",
            ],
        ),
        (
            {"list.yaml": b"- a\n"},
            "list.yaml",
            [],
            ["Input should be a valid dictionary or instance of Profile"],
        ),
        (
            {"broken.yaml": b"a: b: c\n"},
            "broken.yaml",
            [],
            ["YAML: ScannerError at line 1, column 5"],
        ),
        (
            {"escape.yaml": b'reader: a reader\nconditions: []\nrule: "\\U00110000"\n'},
            "escape.yaml",
            [],
            ["YAML: the reader raised ValueError at line 3, column 10"],
        ),
        (
            {"tag.yaml": b"reader: a reader\nconditions: []\nrule: !foo bar\n"},
            "tag.yaml",
            [],
            ["YAML: a tag the loader does not know at line 3, column 7"],
        ),
        (
            {
                "checkfalse.yaml": b"reader: a reader\nconditions: []\nrule: x\ncheck: false\n"
            },
            "checkfalse.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: in the file",
                "sources: absent",
            ],
            ["check: Input should be a valid list"],
        ),
        (
            {"cond1.yaml": b"reader: a reader\nconditions: 1\nrule: x\n"},
            "cond1.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            ["conditions: Input should be a valid list"],
        ),
        (
            {
                "pos.yaml": b"reader: a reader\nconditions: []\nrule: x\n"
                b"check: [a, 4, a]\nsources: [s, null, s]\n"
            },
            "pos.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: in the file",
                "sources: in the file",
            ],
            [
                "check.1: Input should be a valid string",
                "check: gives entry 1 again as entry 3",
                "sources.1: Input should be a valid string",
                "sources: gives entry 1 again as entry 3",
            ],
        ),
        (
            {
                "dup.yaml": b"reader: a reader\nconditions: []\nrule: x\n"
                + PLANTED.encode()
                + b": 1\n"
                + PLANTED.encode()
                + b": 2\n"
            },
            "dup.yaml",
            [],
            ["YAML: a key given twice at line 5, column 1"],
        ),
        (
            {
                "base.yaml": b"reader: r\n"
                + PLANTED.encode()
                + b": 1\n"
                + PLANTED.encode()
                + b": 2\n",
                "named.yaml": NAMED,
            },
            "named.yaml",
            RULE_ALONE,
            ["base.yaml beside it: YAML: a key given twice at line 3, column 1"],
        ),
        (
            {
                "binary.yaml": b"reader: a reader\nconditions: []\nrule: x\n"
                b"check: [x, !!binary eA==]\nsources: [s, !!binary cw==]\n"
            },
            "binary.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: in the file",
                "sources: in the file",
            ],
            [
                "check.1: Input should be a valid string",
                "sources.1: Input should be a valid string",
            ],
        ),
        (
            {
                "surrogate.yaml": b'reader: "a reader \\uD83D\\uDE03"\nconditions: []\nrule: x\n'
            },
            "surrogate.yaml",
            [],
            ["YAML: a surrogate code point at line 1, column 9"],
        ),
        (
            {"marker.yaml": b'reader: a reader\nconditions: []\nrule: x\n"[key]": y\n'},
            "marker.yaml",
            [
                "reader: in the file",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            ["key 4 of 4: Extra inputs are not permitted"],
        ),
        (
            {
                "base.yaml": b"reader: a reader\nrule: x\n",
                "beside.yaml": b'conditions: []\nrule: y\n"[key]": z\n',
            },
            "beside.yaml",
            [
                "reader: absent",
                "conditions: in the file",
                "rule: in the file",
                "check: absent",
                "sources: absent",
            ],
            [
                "base.yaml beside it: key 2 of 2: Extra inputs are not permitted",
                "key 3 of 3: Extra inputs are not permitted",
            ],
        ),
    ],
    ids=[
        "a file refused on two fields",
        "a standalone file with a blank reader alone",
        "a file with three null keys",
        "a file that resolves to no profile",
        "a file beside a refused base",
        "a file missing its rule beside a refused base",
        "a malformed file beside a malformed base",
        "a refused base",
        "a planted criterion as a stray key",
        "a planted criterion as a tagged scalar",
        "a blank check line between two copies",
        "a file that is no mapping",
        "a file that is not YAML",
        "a quoted escape past the code space",
        "a tag the loader does not know",
        "a check that is a boolean, once a TypeError",
        "conditions that are a number, once a TypeError",
        "a repeat past a number and past a null, at its given place",
        "a planted sentence as a repeated key",
        "a planted sentence as a repeated key in the base",
        "a binary-tagged item in check and in sources",
        "a surrogate escape in the reader line",
        "a stray key spelled like pydantic's marker for a refused key",
        "the same beside a refused base, through the file's own problems",
    ],
)
def test_every_problem_is_one_stderr_line_and_the_count_closes_with_exit_1(
    files: dict[str, bytes],
    name: str,
    out: list[str],
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file outside the shape, before or after the base is laid under it, earns every independent problem it has on stderr in field order, the count last, exit 1, and no hash.

    The base's problems come beside the file's own, a missing rule beside a refused base among them. A first
    problem alone would send the author back once per field, a set-ordered one would vary by process, and no
    line carries the file's text, a planted criterion as a stray key or a tagged scalar included.
    """

    reader = folder(tmp_path, files)
    path = reader / name

    code, found_out, found_err = check([str(path)], capsys)

    assert (code, found_out, found_err) == (
        1,
        out,
        [*err, f"{len(err)} problem(s) in {path}"],
    )
    assert all(PLANTED not in line for line in found_err)


def test_a_base_file_is_checked_as_the_fragment_it_is_with_no_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """base.yaml is never a profile, so the command says so first, lists the three fields it may hold, and prints no hash a run's plan could record."""

    reader = folder(
        tmp_path, {"base.yaml": b"reader: a reader\ncheck:\n  - is it short\n"}
    )

    assert check([str(reader / "base.yaml")], capsys) == (
        0,
        [FRAGMENT, "reader: in the file", "conditions: absent", "check: in the file"],
        [],
    )


def test_a_path_that_is_no_file_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing file, or a folder, is refused at the command line with exit 2, before any check reads as empty and passes."""

    code, _, err = check([str(tmp_path / "nothing.yaml")], capsys)
    assert code == 2
    assert err[-1].endswith("argument file: not a file")

    code, _, err = check([str(tmp_path)], capsys)
    assert code == 2
    assert err[-1].endswith("argument file: not a file")


def test_a_folder_where_the_base_file_would_be_is_refused_by_name_beside_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder named base.yaml beside a profile file is no base to lay it over and no absence either: it is refused by name, and the file's own fields are still reported, as under a refused base."""

    reader = folder(tmp_path, {"named.yaml": NAMED})
    (reader / "base.yaml").mkdir()
    path = reader / "named.yaml"

    assert check([str(path)], capsys) == (
        1,
        RULE_ALONE,
        ["base.yaml beside it is not a file", f"1 problem(s) in {path}"],
    )


def test_under_baselines_a_base_is_refused_and_a_sibling_stands_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """baselines/ holds standalone files by design, so profile check agrees with root check: its base.yaml is refused as misplaced, and a sibling beside it reads no field from it, which a missing reader shows."""

    baselines = folder(
        tmp_path, {"base.yaml": BASE, "neutral.yaml": NAMED}, "baselines"
    )

    assert check([str(baselines / "base.yaml")], capsys) == (
        1,
        [FRAGMENT],
        [MISPLACED_BASE, f"1 problem(s) in {baselines / 'base.yaml'}"],
    )
    assert check([str(baselines / "neutral.yaml")], capsys) == (
        1,
        RULE_ALONE,
        [
            "reader: Field required",
            "conditions: Field required",
            f"2 problem(s) in {baselines / 'neutral.yaml'}",
        ],
    )


def test_a_carriage_return_is_a_line_break_in_the_check_and_in_the_rule_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one-line fields and the line count read line breaks as str.splitlines does, CR included, so a reader holding one is refused and a rule of two CRLF lines counts two, in validation and in the derived form alike."""

    reader = folder(
        tmp_path,
        {
            "cr.yaml": b'reader: "a\\rb"\nconditions: []\nrule: x\n',
            "crlf.yaml": b'reader: a reader\nconditions: []\nrule: "One.\\r\\nTwo."\n',
        },
    )

    code, _, err = check([str(reader / "cr.yaml")], capsys)
    assert (code, err) == (
        1,
        [
            "reader: holds a line break, one line is wanted",
            f"1 problem(s) in {reader / 'cr.yaml'}",
        ],
    )

    code, out, err = check([str(reader / "crlf.yaml")], capsys)
    assert (code, out[2], err) == (
        0,
        "rule: in the file, 2 line(s), line one the short form",
        [],
    )


def test_a_bare_name_from_inside_baselines_is_judged_by_that_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run from inside baselines/, `profile check neutral.yaml` once took the base beside it and `base.yaml` passed, since a bare name has no folder to read.

    The path is made absolute, never resolved through a symlink, before any folder rule, so the bare spelling
    is refused as the absolute one is.
    """

    baselines = folder(
        tmp_path, {"base.yaml": BASE, "neutral.yaml": NAMED}, "baselines"
    )
    monkeypatch.chdir(baselines)

    assert check(["base.yaml"], capsys) == (
        1,
        [FRAGMENT],
        [MISPLACED_BASE, "1 problem(s) in base.yaml"],
    )
    assert check(["neutral.yaml"], capsys) == (
        1,
        RULE_ALONE,
        [
            "reader: Field required",
            "conditions: Field required",
            "2 problem(s) in neutral.yaml",
        ],
    )


def test_a_name_through_dot_dot_is_judged_by_the_folder_it_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """From inside baselines/sub/, `../base.yaml` once passed and `../neutral.yaml` inherited from it, since an absolute path keeps `..` and its parent read as `..`: the path is normalised lexically before any folder rule, no symlink followed."""

    baselines = folder(
        tmp_path, {"base.yaml": BASE, "neutral.yaml": NAMED}, "baselines"
    )
    (baselines / "sub").mkdir()
    monkeypatch.chdir(baselines / "sub")

    assert check(["../base.yaml"], capsys) == (
        1,
        [FRAGMENT],
        [MISPLACED_BASE, "1 problem(s) in ../base.yaml"],
    )
    assert check(["../neutral.yaml"], capsys) == (
        1,
        RULE_ALONE,
        [
            "reader: Field required",
            "conditions: Field required",
            "2 problem(s) in ../neutral.yaml",
        ],
    )


def test_the_checked_of_a_clean_file_carries_its_profile_and_of_a_refused_file_none(
    tmp_path: Path,
) -> None:
    """A caller that needs the profile, the derive command, would resolve the file a second time: the check hands the resolved profile over with its lines, and none for a refused file or a base, whose lines and problems stand alone."""

    reader = folder(
        tmp_path,
        {"base.yaml": BASE, "named.yaml": NAMED, "bad.yaml": b'reader: ""\n'},
    )

    clean = check_profile(reader / "named.yaml")
    refused = check_profile(reader / "bad.yaml")
    base = check_profile(reader / "base.yaml")

    assert (clean.problems, clean.profile) == (
        [],
        Profile(
            reader="a reader who skims",
            conditions=["alpha"],
            rule="The reader has alpha.",
            check=["is it short", "is it plain"],
        ),
    )
    assert clean.lines[-1] == profile_hash(clean.profile)
    assert (refused.problems != [], refused.profile) == (True, None)
    assert (base.problems, base.profile) == ([], None)


def test_a_stray_key_spelled_like_the_marker_resolves_to_its_place(
    tmp_path: Path,
) -> None:
    """The resolver's refusal names a stray key by its place among the file's keys even when the key is spelled like pydantic's marker for a refused key, which the renderer reads by position and never from the text."""

    reader = folder(
        tmp_path,
        {"marked.yaml": b'reader: a reader\nconditions: []\nrule: x\n"[key]": y\n'},
    )

    with pytest.raises(RefusalError) as refusal:
        resolved(document(reader / "marked.yaml"), None)

    assert refusal.value.problems() == ["key 4 of 4: Extra inputs are not permitted"]


def test_a_profile_the_contract_refuses_chains_no_input_into_the_traceback() -> None:
    """Resolved re-says the refusal over the file's own document: a planted key and value in the document stand in no line of the formatted traceback, which once carried pydantic's report as the cause, its input_value among it."""

    document = {PLANTED_KEY: PLANTED_VALUE}

    with pytest.raises(RefusalError) as refused:
        resolved(document, None)

    said = "".join(traceback.format_exception(refused.value))
    assert refused.value.document is document
    assert PLANTED_KEY not in said
    assert PLANTED_VALUE not in said
    assert "input_value" not in said
