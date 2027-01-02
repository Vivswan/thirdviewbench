"""thirdviewbench profile derive: the three forms' bytes, the frontmatter read back by the strict loader, the path read as check reads it, what base.yaml, a refused file, a link and a directory leave untouched, and a rerun's bytes."""

from pathlib import Path

import pytest
from helpers.profile import run

from thirdviewbench.contracts.root import Profile
from thirdviewbench.profile.derive import FORMS, NOTHING_TO_DERIVE
from thirdviewbench.profile.resolve import profile_hash
from thirdviewbench.readers.strict_yaml import loaded_yaml
from thirdviewbench.workers import PACKAGE

# The committed example tier's rules profile: a two-line rule block and sources, over the base beside it.
RULES = (
    PACKAGE
    / "tests"
    / "data"
    / "root"
    / "profiles"
    / "public"
    / "example"
    / "rules.yaml"
)

# A reader's base and a file over it that sets its rule alone, as in test_profile.
BASE = (
    b"reader: a reader who skims\n"
    b"conditions: [dyslexia]\n"
    b"check:\n"
    b"  - is it short\n"
    b"  - is it plain\n"
)
NAMED = b"rule: The reader has dyslexia.\n"

# A standalone file, complete in itself, its rule a plain scalar with no final newline, and the profile it is.
STANDALONE = b"reader: a reader who skims\nconditions: []\nrule: Reply.\n"
STANDALONE_PROFILE = Profile(reader="a reader who skims", conditions=[], rule="Reply.")

# A standalone file whose reader line holds a quote, a backslash, a colon and a space, and an escape character.
TRICKY = b'reader: "say \\"hi\\": a back\\\\slash, then \\u001b"\nconditions: []\nrule: Reply.\n'
TRICKY_READER = 'say "hi": a back\\slash, then \x1b'

# The three forms of the example tier's rules profile, byte for byte: the block from the file with its final
# newline, and the skill named by folder and stem with the trigger sentence over the base's reader line.
RULES_RULE = (
    b"one line per file, no prose\n"
    b"A folder listing is the file names alone, each on its own line, with no heading, no count and no closing sentence.\n"
)
RULES_FORMS = {
    "short.txt": b"one line per file, no prose\n",
    "full.md": RULES_RULE,
    "SKILL.md": (
        b"---\n"
        b'name: "example-rules"\n'
        b'description: "Use for every reply to this reader: a reader who takes a folder listing in at a glance."\n'
        b"---\n"
        b"\n" + RULES_RULE
    ),
}

# The three forms of STANDALONE under the stem reader-1: the rule as held, so no final newline but short.txt's own.
STANDALONE_FORMS = {
    "short.txt": b"Reply.\n",
    "full.md": b"Reply.",
    "SKILL.md": (
        b"---\n"
        b'name: "reader-1"\n'
        b'description: "Use for every reply to this reader: a reader who skims."\n'
        b"---\n"
        b"\n"
        b"Reply."
    ),
}


def folder(tmp_path: Path, files: dict[str, bytes], name: str = "reader") -> Path:
    """A folder under tmp_path holding the files, by name."""

    reader = tmp_path / name
    reader.mkdir()
    for file_name, content in files.items():
        (reader / file_name).write_bytes(content)

    return reader


def contents(folder: Path) -> dict[str, bytes]:
    """Every entry of the folder by name with its bytes: what a run left there."""

    return {entry.name: entry.read_bytes() for entry in sorted(folder.iterdir())}


def frontmatter(skill: bytes) -> dict[str, object]:
    """The SKILL.md frontmatter as the strict loader reads it: the document between the first two marker lines."""

    document = loaded_yaml(skill.split(b"---\n", 2)[1])
    assert isinstance(document, dict)

    return document


def derive(
    path: Path, out: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The derive action over the file into out: its exit code, its stdout lines, its stderr lines."""

    return run("derive", [str(path), "--out", str(out)], capsys)


def test_a_file_over_its_base_derives_to_three_pinned_files_and_names_the_check_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The three forms of a file over its base, byte for byte, and stdout naming each file then the hash profile check prints.

    short.txt is line one with one newline, full.md the block as held, and SKILL.md the frontmatter, named folder-stem
    with the trigger sentence over the base's reader line, a blank line, then the block. The hash last lets a harness
    pin name the resolved profile behind the forms.
    """

    out = tmp_path / "forms"
    _, check_out, _ = run("check", [str(RULES)], capsys)

    code, lines, err = derive(RULES, out, capsys)

    assert (code, err) == (0, [])
    assert lines == [
        str(out / "short.txt"),
        str(out / "full.md"),
        str(out / "SKILL.md"),
        check_out[-1],
    ]
    assert contents(out) == RULES_FORMS


@pytest.mark.parametrize(
    ("files", "name"),
    [
        ({"reader-1.yaml": STANDALONE}, "reader"),
        ({"base.yaml": BASE, "reader-1.yaml": STANDALONE}, "baselines"),
    ],
    ids=["no base beside it", "a base beside it under baselines"],
)
def test_a_standalone_file_derives_under_its_stem_with_the_rule_as_held(
    files: dict[str, bytes],
    name: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file over nothing is named by its stem alone and reads every line from itself, the rule as the profile holds it.

    A local file, or one under baselines where a base beside it is no base. Its rule, a plain scalar, has no final
    newline, so full.md and the skill's block end without one while short.txt ends with its own: never a byte more.
    """

    reader = folder(tmp_path, files, name)
    out = tmp_path / "forms"

    code, _, err = derive(reader / "reader-1.yaml", out, capsys)

    assert (code, err) == (0, [])
    assert contents(out) == STANDALONE_FORMS


def test_the_description_escapes_what_the_double_quoted_style_cannot_hold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reader line holding a quote, a backslash, a colon and a control character is written as one double-quoted line, and the strict loader reads the trigger sentence back exactly.

    The quote and the backslash are escaped and the control character is its u escape: a raw control character
    once failed the loader outright, and an unescaped backslash made an invalid escape of what followed it.
    """

    reader = folder(tmp_path, {"tricky.yaml": TRICKY})
    out = tmp_path / "forms"

    code, _, err = derive(reader / "tricky.yaml", out, capsys)

    skill = (out / "SKILL.md").read_bytes()
    assert (code, err) == (0, [])
    assert (
        b'description: "Use for every reply to this reader: say \\"hi\\": a back\\\\slash, then \\u001B."\n'
        in skill
    )
    assert (
        frontmatter(skill)["description"]
        == f"Use for every reply to this reader: {TRICKY_READER}."
    )


@pytest.mark.parametrize("stem", ["1", "true", "null", "0x1f"])
def test_the_name_reads_back_as_the_exact_stem(
    stem: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The strict loader reads the skill's name back as exactly the stem, one YAML would take for a number, a boolean or null: unquoted, 1 and 0x1f came back as integers."""

    reader = folder(tmp_path, {f"{stem}.yaml": STANDALONE})
    out = tmp_path / "forms"

    code, _, err = derive(reader / f"{stem}.yaml", out, capsys)

    assert (code, err) == (0, [])
    assert frontmatter((out / "SKILL.md").read_bytes())["name"] == stem


def test_a_dot_dot_in_the_given_path_is_collapsed_before_the_name_and_folder_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """reader-v2/child/../rules-v2.yaml is reader-v2/rules-v2.yaml: the skill is named reader-v2-rules-v2 with the straight path's hash.

    The uncollapsed path once gave the name ..-rules-v2. The path is collapsed lexically, never through a symlink.
    """

    reader = folder(tmp_path, {"base.yaml": BASE, "rules-v2.yaml": NAMED}, "reader-v2")
    (reader / "child").mkdir()
    straight = tmp_path / "straight"
    dotted = tmp_path / "dotted"

    _, straight_lines, _ = derive(reader / "rules-v2.yaml", straight, capsys)
    code, dotted_lines, err = derive(
        reader / "child" / ".." / "rules-v2.yaml", dotted, capsys
    )

    assert (code, err) == (0, [])
    assert dotted_lines[-1] == straight_lines[-1]
    assert frontmatter((dotted / "SKILL.md").read_bytes()) == frontmatter(
        (straight / "SKILL.md").read_bytes()
    )
    assert (
        frontmatter((dotted / "SKILL.md").read_bytes())["name"] == "reader-v2-rules-v2"
    )


def test_a_dotted_path_reads_one_profile_under_check_and_derive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """baselines/sub/../neutral.yaml is one profile under both commands, standing alone under baselines, with one hash, and baselines/sub/../base.yaml exits 1 under both.

    Both commands make the path absolute through one helper, collapsed lexically. When check made it absolute
    alone, the uncollapsed parent was no baselines folder, so check read the sibling over the misplaced base
    while derive stood it alone: two profiles from one spelling, and the base's exit code split too.
    """

    baselines = folder(
        tmp_path, {"base.yaml": BASE, "neutral.yaml": STANDALONE}, "baselines"
    )
    (baselines / "sub").mkdir()
    dotted = baselines / "sub" / ".." / "neutral.yaml"
    dotted_base = baselines / "sub" / ".." / "base.yaml"

    check_code, check_out, _ = run("check", [str(dotted)], capsys)
    code, lines, err = derive(dotted, tmp_path / "forms", capsys)

    assert (check_code, code, err) == (0, 0, [])
    assert lines[-1] == check_out[-1] == profile_hash(STANDALONE_PROFILE)
    assert (
        frontmatter((tmp_path / "forms" / "SKILL.md").read_bytes())["name"] == "neutral"
    )
    assert run("check", [str(dotted_base)], capsys)[0] == 1
    assert derive(dotted_base, tmp_path / "none", capsys)[0] == 1
    assert not (tmp_path / "none").exists()


def test_a_bare_dotted_name_from_inside_a_baselines_subfolder_stands_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run from baselines/sub/, `profile derive ../neutral.yaml` stands the file alone under baselines: named neutral, its hash the standalone profile's.

    A derive that collapsed the path for the skill's name alone still looked for the base beside the uncollapsed
    path, found the misplaced one, and named the skill baselines-neutral. A refusal's count line names the file as
    given, ../base.yaml, as check's does.
    """

    baselines = folder(
        tmp_path, {"base.yaml": BASE, "neutral.yaml": STANDALONE}, "baselines"
    )
    (baselines / "sub").mkdir()
    monkeypatch.chdir(baselines / "sub")
    out = tmp_path / "forms"

    code, lines, err = derive(Path("../neutral.yaml"), out, capsys)

    assert (code, err) == (0, [])
    assert lines[-1] == profile_hash(STANDALONE_PROFILE)
    assert frontmatter((out / "SKILL.md").read_bytes())["name"] == "neutral"
    assert derive(Path("../base.yaml"), tmp_path / "none", capsys) == (
        1,
        [],
        [NOTHING_TO_DERIVE, "1 problem(s) in ../base.yaml"],
    )


def test_a_directory_link_in_the_path_is_not_followed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link to the reader folder in the given path names the skill by the link, linked-named, over the base beside the file as reached, the straight path's hash.

    The path is collapsed lexically and never resolved, as check reads it: a resolve() in the shared helper named
    the skill after the real folder, reader-named.
    """

    reader = folder(tmp_path, {"base.yaml": BASE, "named.yaml": NAMED})
    (tmp_path / "linked").symlink_to(reader, target_is_directory=True)

    _, straight, _ = derive(reader / "named.yaml", tmp_path / "straight", capsys)
    code, lines, err = derive(
        tmp_path / "linked" / "named.yaml", tmp_path / "via-link", capsys
    )

    assert (code, err) == (0, [])
    assert lines[-1] == straight[-1]
    assert (
        frontmatter((tmp_path / "via-link" / "SKILL.md").read_bytes())["name"]
        == "linked-named"
    )


@pytest.mark.parametrize(
    ("name", "check_code"),
    [("reader", 0), ("baselines", 1)],
    ids=["a reader folder's base", "a base under baselines"],
)
def test_base_yaml_derives_to_nothing_however_profile_check_finds_it(
    name: str,
    check_code: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """base.yaml is a fragment with no rule, so derive refuses it with one problem, exit 1, and makes no folder.

    profile check reports a reader folder's base clean, exit 0, and a misplaced one refused; derive refuses both
    alike, or a harness could place a reader's shared fields as a rule.
    """

    reader = folder(tmp_path, {"base.yaml": BASE, "named.yaml": NAMED}, name)
    base = reader / "base.yaml"
    out = tmp_path / "forms"

    assert run("check", [str(base)], capsys)[0] == check_code
    assert derive(base, out, capsys) == (
        1,
        [],
        [NOTHING_TO_DERIVE, f"1 problem(s) in {base}"],
    )
    assert not out.exists()


@pytest.mark.parametrize(
    ("files", "name"),
    [
        ({"named.yaml": NAMED}, "named.yaml"),
        (
            {"base.yaml": b"reader: a reader\nrule: x\n", "named.yaml": NAMED},
            "named.yaml",
        ),
        ({"broken.yaml": b"a: b: c\n"}, "broken.yaml"),
    ],
    ids=[
        "a file short of its reader",
        "a file beside a refused base",
        "a file that is not YAML",
    ],
)
def test_a_file_profile_check_refuses_derives_to_nothing_with_the_same_problems(
    files: dict[str, bytes],
    name: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file profile check refuses derives to nothing, with the check's own problem lines and count, exit 1.

    Short of a field, beside a refused base, or no YAML alike: a missing out folder stays missing and an existing
    one keeps exactly what it held, so no form is written from a profile no run's plan could record.
    """

    reader = folder(tmp_path, files)
    path = reader / name
    missing = tmp_path / "missing"
    kept = folder(tmp_path, {"notes.txt": b"mine\n"}, "kept")
    _, _, check_err = run("check", [str(path)], capsys)

    assert derive(path, missing, capsys) == (1, [], check_err)
    assert derive(path, kept, capsys) == (1, [], check_err)
    assert not missing.exists()
    assert contents(kept) == {"notes.txt": b"mine\n"}


def test_a_rerun_writes_byte_identical_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Derive is deterministic by design, so forms compare across runs: two runs over the same file into two folders leave the same three files, byte for byte, and print the same hash."""

    first = tmp_path / "first"
    second = tmp_path / "second"

    code_first, lines_first, _ = derive(RULES, first, capsys)
    code_second, lines_second, _ = derive(RULES, second, capsys)

    assert (code_first, code_second) == (0, 0)
    assert lines_first[-1] == lines_second[-1]
    assert contents(first) == contents(second)
    assert len(contents(first)) == 3


def test_a_base_edit_changes_the_skill_and_the_hash_a_rerun_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The forms come from the resolved profile, base included: a reader line changed in base.yaml changes SKILL.md's trigger sentence and the hash the rerun prints.

    short.txt and full.md, the rule's own, stay the same bytes. A derive that read the file alone would print the
    same hash and the same skill after the edit.
    """

    reader = folder(tmp_path, {"base.yaml": BASE, "named.yaml": NAMED})
    before = tmp_path / "before"
    after = tmp_path / "after"

    _, lines_before, _ = derive(reader / "named.yaml", before, capsys)
    (reader / "base.yaml").write_bytes(
        BASE.replace(b"a reader who skims", b"a reader who reads slowly")
    )
    code, lines_after, err = derive(reader / "named.yaml", after, capsys)

    assert (code, err) == (0, [])
    assert lines_after[-1] != lines_before[-1]
    assert contents(after)["short.txt"] == contents(before)["short.txt"]
    assert contents(after)["full.md"] == contents(before)["full.md"]
    assert frontmatter(contents(before)["SKILL.md"]) == {
        "name": "reader-named",
        "description": "Use for every reply to this reader: a reader who skims.",
    }
    assert frontmatter(contents(after)["SKILL.md"]) == {
        "name": "reader-named",
        "description": "Use for every reply to this reader: a reader who reads slowly.",
    }


def test_a_file_already_in_the_out_folder_survives_and_the_three_forms_are_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The out folder is the harness's, so a run overwrites the three forms it owns and touches nothing else: a stale short.txt is replaced, a notes file beside it keeps its bytes, and no fourth file appears."""

    out = folder(tmp_path, {"short.txt": b"stale\n", "notes.txt": b"mine\n"}, "forms")

    code, _, err = derive(RULES, out, capsys)

    assert (code, err) == (0, [])
    assert contents(out) == {**RULES_FORMS, "notes.txt": b"mine\n"}


@pytest.mark.parametrize("name", ["short.txt", "full.md", "SKILL.md"])
def test_a_symlink_at_a_form_name_refuses_the_folder_and_writes_nothing(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A link at one of the three names is refused by name, exit 1, with nothing written, the count under the --out folder.

    A write would follow the link and overwrite whatever it points at, and whether the link or its target was meant
    is not derive's to guess. The problem is the folder's, so the count line names it, not the profile file.
    """

    target = tmp_path / "target"
    target.write_bytes(b"theirs\n")
    out = folder(tmp_path, {}, "forms")
    (out / name).symlink_to(target)

    assert derive(RULES, out, capsys) == (
        1,
        [],
        [
            f"{out / name} is a symlink: no form is written through a link",
            f"1 problem(s) under {out}",
        ],
    )
    assert target.read_bytes() == b"theirs\n"
    assert [entry.name for entry in out.iterdir()] == [name]
    assert (out / name).is_symlink()


@pytest.mark.parametrize("name", ["short.txt", "full.md", "SKILL.md"])
def test_a_directory_at_a_form_name_refuses_the_folder_and_writes_nothing(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory at one of the three names is refused by name, exit 1, the count under the --out folder, and the other two names are left as they were.

    Refused up front beside the links: left to the writes, short.txt landed before full.md failed on the directory
    with an OS error, a half-written folder.
    """

    others = [other for other in FORMS if other != name]
    out = folder(tmp_path, dict.fromkeys(others, b"stale\n"), "forms")
    (out / name).mkdir()

    assert derive(RULES, out, capsys) == (
        1,
        [],
        [
            f"{out / name} is a directory: no form is written in its place",
            f"1 problem(s) under {out}",
        ],
    )
    assert (out / name).is_dir()
    assert list((out / name).iterdir()) == []
    assert [(out / other).read_bytes() for other in others] == [b"stale\n", b"stale\n"]
