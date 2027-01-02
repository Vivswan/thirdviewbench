"""The join of several profile files into one set: the order given in line one and the hash, the lists once each, the reader lines as one, the table against the public tier, and the two commands over several files on the example tier and tmp_path."""

import errno
from pathlib import Path

import pytest
from helpers.profile import run

from thirdviewbench.contracts.root import LINE_BREAKS, Profile, set_name
from thirdviewbench.profile.check import FILE_AGAIN, NOT_A_MEMBER, check_profile
from thirdviewbench.profile.contradictions import ContradictionError
from thirdviewbench.profile.derive import (
    SKILL_NAME,
    SKILL_NAME_CHARACTERS,
    SKILL_NAME_LIMIT,
    SKILL_NAME_TOO_LONG,
)
from thirdviewbench.profile.resolve import (
    MEMBER_AGAIN,
    ResolvedProfile,
    joined,
    profile_hash,
)
from thirdviewbench.workers import PACKAGE, ROOT

# The committed example tier's profiles: two of one reader, the no-rule baseline, and the reader's base.
PROFILES = PACKAGE / "tests" / "data" / "root" / "profiles" / "public"
NAMED = PROFILES / "example" / "named.yaml"
RULES = PROFILES / "example" / "rules.yaml"
NEUTRAL = PROFILES / "baselines" / "neutral.yaml"
BASE = PROFILES / "example" / "base.yaml"

# The public tier, whose opening sentences the table's line rows mirror.
PUBLIC = ROOT / "profiles" / "public"

# Two hand-written members of one set, their lines partly shared, for the order and once-each cases.
A = ResolvedProfile(
    "reader/a",
    Profile(
        reader="a reader who skims",
        conditions=["adhd"],
        rule="Lead with a table.\nOne per reply.\n",
        check=["is there a table", "is it short"],
        sources=["a note"],
    ),
)
B = ResolvedProfile(
    "reader/b",
    Profile(
        reader="a reader who reads aloud",
        conditions=["dyslexia", "adhd"],
        rule="Plain words.",
        check=["is it short", "is it plain"],
        sources=["a note", "another"],
    ),
)

# The rule of A then B, byte for byte: the line ones space-joined, a blank line, then each block under its stem, each closed by one newline.
A_THEN_B_RULE = (
    "Lead with a table. Plain words.\n"
    "\n"
    "## a\n"
    "\n"
    "Lead with a table.\n"
    "One per reply.\n"
    "\n"
    "## b\n"
    "\n"
    "Plain words.\n"
)

# A member file of one condition and a rule alone, for the sets a case builds under tmp_path.
MEMBER = b"reader: a reader\nconditions: [adhd]\nrule: Reply.\n"

# The public pair of opening sentences the table's second row names, as the rules of two files under profiles/general/.
BACKGROUND_FIRST = (
    b"reader: a reader\nconditions: []\n"
    b"rule: Restate the question and give the background before the answer.\n"
)
ANSWER_FIRST = (
    b"reader: a reader\nconditions: []\n"
    b"rule: Lead with the answer. Short sentences. Plain words. No filler.\n"
)

# The table's reasons, as a refusal prints each between two names.
ANSWERS_PLACE = "the background before the answer beside the answer first"
IMPORTANT_FIRST = (
    "the background before the answer beside the most important information first"
)
GENERAL_BESIDE = "a reader with no condition beside a reader with one"

# A stem one past the Agent Skills limit on its own, and two stems whose names join past it; no base beside them, so each skill name is the stem.
LONG_STEM = "a" * (SKILL_NAME_LIMIT + 1)
LONG_STEMS = (
    "named-with-a-long-stem-for-the-limit-a",
    "named-with-a-long-stem-for-the-limit-b",
)

# Stems outside the Agent Skills character rule: a dot, an uppercase letter, a double hyphen.
BAD_STEMS = ["rules.v2", "Named", "a--b"]

# The three forms of example/named then example/rules: the join's rule under a skill named by the two skill names joined by a hyphen, where the set's own name has its plus.
JOINED_RULE = (
    b"The reader has dyslexia. one line per file, no prose\n"
    b"\n"
    b"## named\n"
    b"\n"
    b"The reader has dyslexia.\n"
    b"\n"
    b"## rules\n"
    b"\n"
    b"one line per file, no prose\n"
    b"A folder listing is the file names alone, each on its own line, with no heading, no count and no closing sentence.\n"
)
JOINED_FORMS = {
    "short.txt": b"The reader has dyslexia. one line per file, no prose\n",
    "full.md": JOINED_RULE,
    "SKILL.md": (
        b"---\n"
        b'name: "example-named-example-rules"\n'
        b'description: "Use for every reply to this reader: a reader who takes a folder listing in at a glance."\n'
        b"---\n"
        b"\n" + JOINED_RULE
    ),
}


def member(path: Path) -> ResolvedProfile:
    """A tier's file as the member it is, named by its folder and stem."""

    profile = check_profile(path).profile
    assert profile is not None

    return ResolvedProfile(f"{path.parent.name}/{path.stem}", profile)


def general_pair(tmp_path: Path) -> tuple[Path, Path]:
    """The two files under profiles/tier/general/, named general/control and general/rules, with the public pair's opening sentences."""

    general = tmp_path / "profiles" / "tier" / "general"
    general.mkdir(parents=True)
    (general / "control.yaml").write_bytes(BACKGROUND_FIRST)
    (general / "rules.yaml").write_bytes(ANSWER_FIRST)

    return general / "control.yaml", general / "rules.yaml"


def reader_folder(tmp_path: Path, stems: tuple[str, ...]) -> list[str]:
    """profiles/tier/reader/ under tmp_path holding one MEMBER file per stem, each as the path a command is given from tmp_path."""

    reader = tmp_path / "profiles" / "tier" / "reader"
    reader.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        (reader / f"{stem}.yaml").write_bytes(MEMBER)

    return [f"profiles/tier/reader/{stem}.yaml" for stem in stems]


def denied(monkeypatch: pytest.MonkeyPatch, method: str, path: Path) -> None:
    """Path's `method` refused on `path`, given or absolute, as the system refuses one, a PermissionError naming the absolute path; every other call goes through."""

    original = getattr(Path, method)

    def refused(self: Path, *args: object, **kwargs: object) -> object:
        if self in (path, path.absolute()):
            raise PermissionError(
                errno.EACCES, "Permission denied", str(self.absolute())
            )

        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, refused)


def test_one_member_joins_to_itself() -> None:
    """One file in is the same profile out, under its own name and hash: a run of one profile and a check of one file see what they saw before the join existed."""

    assert joined([A]) is A
    assert profile_hash(joined([A]).profile) == profile_hash(A.profile)


def test_the_order_given_sets_line_one_the_blocks_and_the_hash_and_the_table_the_name() -> (
    None
):
    """A set's rule and hash are its members in the order given, its name the table's: A then B opens with A's line one, puts A's block first and hashes one way; B then A the other way; both carry the one name; the same order twice hashes the same.

    A join that sorted its members would make the two orders one profile, and a run's plan recording the hash of
    one order could not tell which the run used. The name sorts, since it is never hashed and a pair side or a
    --profile list given in another order must still name the set.
    """

    a_then_b = joined([A, B])
    b_then_a = joined([B, A])

    assert a_then_b.profile.rule == A_THEN_B_RULE
    assert b_then_a.profile.rule.splitlines()[0] == "Plain words. Lead with a table."
    assert a_then_b.name == set_name(["reader/a", "reader/b"]) == "reader/a+reader/b"
    assert b_then_a.name == "reader/a+reader/b"
    assert profile_hash(a_then_b.profile) != profile_hash(b_then_a.profile)
    assert profile_hash(a_then_b.profile) == profile_hash(joined([A, B]).profile)


def test_a_block_loses_every_trailing_line_break_and_keeps_a_trailing_space() -> None:
    """A member's block ends in one newline under the next heading whatever separators it ended in, U+2028 among them, so it hashes as the LF-ended block does; a trailing space stays, since a Markdown hard line break is two spaces on the last line.

    A strip of all whitespace once took the two spaces away, and a strip of CR and LF alone left a U+2028 block
    with one blank line more and another hash.
    """

    breaks = ResolvedProfile(
        "reader/c",
        Profile(reader="a reader", conditions=["adhd"], rule="Lead.\nHard  \n\n\n"),
    )
    separator = ResolvedProfile(
        "reader/c",
        Profile(reader="a reader", conditions=["adhd"], rule="Lead.\nHard  \u2028"),
    )

    assert joined([A, breaks]).profile.rule.endswith("## c\n\nLead.\nHard  \n")
    assert joined([A, separator]).profile == joined([A, breaks]).profile
    assert all(f"a{boundary}b".splitlines() == ["a", "b"] for boundary in LINE_BREAKS)


def test_the_lists_join_once_each_and_the_conditions_in_the_closed_lists_order() -> (
    None
):
    """The check lines and the sources hold every member's once at its first place, the conditions the union in the closed list's order whatever order the members give, and the reader lines join into one, a shared line once.

    A join that kept a repeated check line would ask a judge the same question twice, and a Lines field refuses
    a repeat anyway; two members with no check and no sources leave both absent, never an empty list.
    """

    a_then_b = joined([A, B]).profile
    shared_reader = ResolvedProfile(
        "reader/c", Profile(reader="a reader who skims", conditions=["adhd"], rule="x")
    )
    bare = ResolvedProfile(
        "reader/d", Profile(reader="a reader", conditions=["adhd"], rule="y")
    )

    assert a_then_b.reader == "a reader who skims, also a reader who reads aloud"
    assert a_then_b.conditions == ["dyslexia", "adhd"]
    assert a_then_b.check == ["is there a table", "is it short", "is it plain"]
    assert a_then_b.sources == ["a note", "another"]
    assert joined([A, shared_reader]).profile.reader == "a reader who skims"
    assert (
        joined([shared_reader, bare]).profile.check,
        joined([shared_reader, bare]).profile.sources,
    ) == (None, None)


def test_three_members_join_as_one_set_with_every_list_once() -> None:
    """Three members join as one set, not the first two: the three names in the table's order, the two distinct reader lines once, the conditions of all three in the closed list's order, and every member's check lines once, the third's new line last."""

    third = ResolvedProfile(
        "reader/c",
        Profile(
            reader="a reader who skims",
            conditions=["autism"],
            rule="Say it literally.",
            check=["is it plain", "is it literal"],
        ),
    )

    together = joined([A, B, third])

    assert together.name == "reader/a+reader/b+reader/c"
    assert (
        together.profile.reader == "a reader who skims, also a reader who reads aloud"
    )
    assert together.profile.conditions == ["dyslexia", "adhd", "autism"]
    assert together.profile.check == [
        "is there a table",
        "is it short",
        "is it plain",
        "is it literal",
    ]
    assert together.profile.sources == ["a note", "another"]


def test_a_pair_of_the_table_is_refused_by_the_two_names_and_the_rows_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two files whose opening sentences are the public pair the table names are refused as one set: exit 1, the two members' names in the order given and the row's reason, the count among the files, neither line's text on stderr, and nothing derived.

    The join raises the same problems to a caller, the runner's boundary among them, so a set no command would
    accept never runs.
    """

    control, rules = general_pair(tmp_path)
    out = tmp_path / "forms"

    code, lines, err = run("check", [str(control), str(rules)], capsys)

    assert (code, lines, err) == (
        1,
        [],
        [
            f"general/control and general/rules: {ANSWERS_PLACE}",
            "1 problem(s) among 2 files",
        ],
    )
    assert all("Restate" not in line and "Lead with" not in line for line in err)
    assert run("check", [str(rules), str(control)], capsys)[2][0] == (
        f"general/rules and general/control: {ANSWERS_PLACE}"
    )
    assert run("derive", [str(control), str(rules), "--out", str(out)], capsys)[0] == 1
    assert not out.exists()

    with pytest.raises(ContradictionError) as refused:
        joined([member(control), member(rules)])

    assert refused.value.problems == [
        f"general/control and general/rules: {ANSWERS_PLACE}"
    ]


def test_a_check_line_on_a_rows_other_side_from_a_members_opening_is_no_contradiction() -> (
    None
):
    """A row is held by what a rule opens with alone: a member whose check line is one side of a row joins a member whose rule opens with the other side, since a check line is a grading criterion and not a rule.

    The rows once read check lines too, and such a set was refused.
    """

    asks = ResolvedProfile(
        "reader/asks",
        Profile(
            reader="a reader",
            conditions=["adhd"],
            rule="x",
            check=["Lead with the answer. Short sentences. Plain words. No filler."],
        ),
    )
    opens = ResolvedProfile(
        "reader/opens",
        Profile(
            reader="a reader",
            conditions=["adhd"],
            rule="Restate the question and give the background before the answer.",
        ),
    )

    assert joined([asks, opens]).name == "reader/asks+reader/opens"


def test_a_reader_with_no_condition_joins_no_reader_with_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The example tier's own contradicting pair: baselines/neutral names no condition and example/named names one, so the two are refused as a set by the table's first row, by name and reason."""

    code, lines, err = run("check", [str(NEUTRAL), str(NAMED)], capsys)

    assert (code, lines, err) == (
        1,
        [],
        [
            f"baselines/neutral and example/named: {GENERAL_BESIDE}",
            "1 problem(s) among 2 files",
        ],
    )


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        ("general/control", "general/rules", ANSWERS_PLACE),
        ("general/control", "general/guide", IMPORTANT_FIRST),
    ],
    ids=["control against rules", "control against guide"],
)
def test_each_public_pair_the_table_names_is_refused_by_its_row(
    first: str, second: str, reason: str
) -> None:
    """Each public pair a row names, two files whose opening sentences it holds, is refused by that row's reason: an opening sentence edited under the table, or a row dropped, goes red here."""

    with pytest.raises(ContradictionError) as refused:
        joined([member(PUBLIC / f"{first}.yaml"), member(PUBLIC / f"{second}.yaml")])

    assert refused.value.problems == [f"{first} and {second}: {reason}"]


def test_a_readers_guide_and_rules_join_as_one_set() -> None:
    """The run the join is for: a public reader's guide and rules files join without a refusal, under the two names, with the reader line once, no condition, and the base's check lines once, not twice."""

    guide, rules = (
        member(PUBLIC / "general" / f"{stem}.yaml") for stem in ("guide", "rules")
    )

    together = joined([guide, rules])

    assert together.name == "general/guide+general/rules"
    assert together.profile.reader == guide.profile.reader
    assert together.profile.conditions == []
    assert together.profile.check == guide.profile.check
    assert together.profile.sources == guide.profile.sources


def test_several_files_check_to_the_sets_name_and_hash_and_derive_to_its_forms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """example/named and example/rules check to the set's name, its plus kept, then the join's hash, the same join's built by hand; and derive to the join's three forms, byte for byte, under a skill named with a hyphen for the plus."""

    out = tmp_path / "forms"
    expected = profile_hash(joined([member(NAMED), member(RULES)]).profile)

    check_code, check_out, check_err = run("check", [str(NAMED), str(RULES)], capsys)
    code, lines, err = run(
        "derive", [str(NAMED), str(RULES), "--out", str(out)], capsys
    )

    assert (check_code, check_out, check_err) == (
        0,
        ["example/named+example/rules", expected],
        [],
    )
    assert (code, err) == (0, [])
    assert lines == [
        str(out / "short.txt"),
        str(out / "full.md"),
        str(out / "SKILL.md"),
        expected,
    ]
    assert {entry.name: entry.read_bytes() for entry in sorted(out.iterdir())} == (
        JOINED_FORMS
    )


def test_a_sets_skill_name_takes_the_condition_tables_order_as_the_sets_name_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """autism/named before dyslexia/rules checks to dyslexia/rules+autism/named and derives to the skill dyslexia-rules-autism-named: one order, table_rank over each member's name, for the set's name and its skill's, whatever order the files came in.

    The skill name once joined the members in the order given while the set's name followed the table, so one
    set carried two orders. A sort by name would put autism first, so the case tells the table from the alphabet.
    """

    files = []
    for folder, stem in (("autism", "named"), ("dyslexia", "rules")):
        reader = tmp_path / "profiles" / "tier" / folder
        reader.mkdir(parents=True)
        (reader / "base.yaml").write_bytes(
            f"reader: a reader\nconditions: [{folder}]\n".encode()
        )
        (reader / f"{stem}.yaml").write_bytes(b"rule: Reply.\n")
        files.append(str(reader / f"{stem}.yaml"))
    out = tmp_path / "forms"

    code, lines, err = run("check", files, capsys)
    derived = run("derive", [*files, "--out", str(out)], capsys)

    assert (code, lines[0], err) == (0, "dyslexia/rules+autism/named", [])
    assert derived[0] == 0
    assert b'name: "dyslexia-rules-autism-named"\n' in (out / "SKILL.md").read_bytes()


def test_out_through_a_link_is_said_as_typed_on_success_and_on_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--out given through a link names every file under it by the typed spelling, the three written paths on stdout and a taken name with its count line on stderr alike, and the link's target reaches no line.

    The files land under the target all the same. For one file the parent spelled them resolved, and the join
    carried that forward.
    """

    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    (real / "refused").mkdir()
    (real / "refused" / "full.md").mkdir()
    monkeypatch.chdir(tmp_path)
    given = reader_folder(tmp_path, ("a", "b"))

    code, lines, err = run("derive", [*given, "--out", "alias/forms"], capsys)
    refused = run("derive", [*given, "--out", "alias/refused"], capsys)

    assert (code, err) == (0, [])
    assert lines[:3] == [
        "alias/forms/short.txt",
        "alias/forms/full.md",
        "alias/forms/SKILL.md",
    ]
    assert (real / "forms" / "SKILL.md").is_file()
    assert refused == (
        1,
        [],
        [
            "alias/refused/full.md is a directory: no form is written in its place",
            "1 problem(s) under alias/refused",
        ],
    )
    assert all(
        str(real) not in line and str(tmp_path) not in line
        for line in [*lines, *refused[2]]
    )


@pytest.mark.parametrize(
    ("stems", "where"),
    [
        ((LONG_STEM,), f"in profiles/tier/reader/{LONG_STEM}.yaml"),
        (LONG_STEMS, "among 2 files"),
    ],
    ids=["one member", "a set"],
)
def test_a_skill_name_past_the_agent_skills_limit_derives_to_nothing(
    stems: tuple[str, ...],
    where: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill name past 64 characters derives to nothing, one member or many, exit 1, the refusal counting the members and the characters and naming no stem; check accepts the same files, whose names have no such limit.

    The limit is the Agent Skills name rule's, and a silent cut would name a skill no file says; a single long
    stem once wrote its three files under a name no skill loader takes.
    """

    given = reader_folder(tmp_path, stems)
    monkeypatch.chdir(tmp_path)
    name = "-".join(stems)
    too_long = SKILL_NAME_TOO_LONG.format(
        limit=SKILL_NAME_LIMIT, members=len(stems), characters=len(name)
    )

    code, lines, err = run("derive", [*given, "--out", "forms"], capsys)

    assert len(name) > SKILL_NAME_LIMIT
    assert (code, lines, err) == (1, [], [too_long, f"1 problem(s) {where}"])
    assert not (tmp_path / "forms").exists()
    assert run("check", given, capsys)[0] == 0


@pytest.mark.parametrize(
    "stem", BAD_STEMS, ids=["a dot", "an uppercase letter", "a double hyphen"]
)
@pytest.mark.parametrize("members", [1, 2], ids=["one member", "a set"])
def test_a_skill_name_outside_the_character_rule_derives_to_nothing(
    stem: str,
    members: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill name with a dot, an uppercase letter or a double hyphen derives to nothing, one member or many, exit 1, the refusal naming the character rule and the member count and no stem; the length rule beside it is quiet when the name is short.

    The Agent Skills name rule takes lowercase letters, digits and single hyphens alone, which the pattern spells
    once, and a joined name that passed the length check once broke it.
    """

    stems = (stem, "named")[:members]
    given = reader_folder(tmp_path, stems)
    monkeypatch.chdir(tmp_path)

    code, lines, err = run("derive", [*given, "--out", "forms"], capsys)

    assert (code, lines, err[0]) == (
        1,
        [],
        SKILL_NAME_CHARACTERS.format(members=members),
    )
    assert len(err) == 2
    assert stem not in err[0]
    assert SKILL_NAME.pattern == r"[a-z0-9]+(?:-[a-z0-9]+)*"
    assert not (tmp_path / "forms").exists()


def test_a_base_or_a_refused_file_among_several_names_the_file_before_each_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A base.yaml among several files is no member, and a refused file's problems come behind the file as given, so each line of a set's report says which file it is about; nothing is joined or derived."""

    bad = tmp_path / "bad.yaml"
    bad.write_bytes(b'reader: ""\nconditions: []\nrule: x\n')
    out = tmp_path / "forms"

    assert run("check", [str(NAMED), str(BASE)], capsys) == (
        1,
        [],
        [f"{BASE}: {NOT_A_MEMBER}", "1 problem(s) among 2 files"],
    )
    assert run("check", [str(NAMED), str(bad)], capsys) == (
        1,
        [],
        [
            f"{bad}: reader: String should have at least 1 character",
            "1 problem(s) among 2 files",
        ],
    )
    assert run("derive", [str(NAMED), str(BASE), "--out", str(out)], capsys)[0] == 1
    assert not out.exists()


def test_an_unreadable_file_is_said_by_the_path_as_given_and_the_errnos_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A member the system refuses to read is one problem behind the path as given and the errno's words; alone it is each command's one line with the kind alone, nothing written; the absolute path the error names reaches no line.

    Both commands once printed the exception as it came, which named the path the read resolved to.
    """

    given = reader_folder(tmp_path, ("a", "b"))
    monkeypatch.chdir(tmp_path)
    denied(monkeypatch, "read_bytes", Path(given[1]))

    code, lines, err = run("check", given, capsys)
    derive_code, derive_lines, derive_err = run(
        "derive", [*given, "--out", "forms"], capsys
    )
    alone = run("check", given[1:], capsys)
    derive_alone = run("derive", [given[1], "--out", "forms-alone"], capsys)

    assert (code, lines, err) == (
        1,
        [],
        [
            "profiles/tier/reader/b.yaml: Permission denied",
            "1 problem(s) among 2 files",
        ],
    )
    assert (derive_code, derive_lines, derive_err) == (1, [], err)
    assert alone == (1, [], ["profile check: Permission denied"])
    assert derive_alone == (1, [], ["profile derive: Permission denied"])
    assert all(
        str(tmp_path) not in line
        for line in [*err, *derive_err, *alone[2], *derive_alone[2]]
    )
    assert not (tmp_path / "forms").exists()
    assert not (tmp_path / "forms-alone").exists()


def test_a_member_given_again_is_refused_by_its_file_or_by_its_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same file twice is refused as one file given again, by its two typed names; two files of one name are refused by that name; either way exit 1, nothing derived, and the join raises the name's line itself.

    A set names each member once, as a run's profile set does; the join once accepted both, naming the set
    "example/named+example/named".
    """

    out = tmp_path / "forms"
    twins = [tmp_path / folder / "profiles" / "tier" / "x" for folder in ("one", "two")]
    for twin in twins:
        twin.mkdir(parents=True)
        (twin / "f.yaml").write_bytes(MEMBER)

    code, lines, err = run("check", [str(NAMED), str(NAMED)], capsys)
    same_name = run("check", [str(twin / "f.yaml") for twin in twins], capsys)

    assert (code, lines, err) == (
        1,
        [],
        [
            f"example/named and example/named: {FILE_AGAIN}",
            "1 problem(s) among 2 files",
        ],
    )
    assert same_name == (1, [], [f"x/f: {MEMBER_AGAIN}", "1 problem(s) among 2 files"])
    assert run("derive", [str(NAMED), str(NAMED), "--out", str(out)], capsys)[0] == 1
    assert not out.exists()

    with pytest.raises(ContradictionError) as refused:
        joined([A, A])

    assert refused.value.problems == [f"reader/a: {MEMBER_AGAIN}"]


def test_bare_members_from_a_linked_working_directory_are_named_by_their_stems(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Members given as bare names from inside a linked reader folder are named by their stems alone, on a clean check, a repeat refusal, a derive refusal and in the skill's name alike, and the folder's physical name reaches no line and no form.

    The name once came from the absolute path, which the working directory supplies in its physical spelling, so
    retargeting the link changed every name; a name comes from the argument as typed, collapsed lexically.
    """

    physical = tmp_path / "profiles" / "tier" / "example-one"
    physical.mkdir(parents=True)
    (physical / "base.yaml").write_bytes(b"reader: a reader\nconditions: [adhd]\n")
    (physical / "f.yaml").write_bytes(MEMBER)
    (physical / "g.yaml").write_bytes(MEMBER)
    (tmp_path / "alias").symlink_to(physical, target_is_directory=True)
    monkeypatch.chdir(tmp_path / "alias")
    forms = tmp_path / "forms"

    code, lines, err = run("check", ["f.yaml", "g.yaml"], capsys)
    repeat = run("check", ["f.yaml", "f.yaml"], capsys)
    refused = run(
        "derive", ["f.yaml", "f.yaml", "--out", str(tmp_path / "none")], capsys
    )
    derived = run("derive", ["f.yaml", "g.yaml", "--out", str(forms)], capsys)
    skill = (forms / "SKILL.md").read_bytes()

    assert (code, lines[0], err) == (0, "f+g", [])
    assert repeat == (1, [], [f"f and f: {FILE_AGAIN}", "1 problem(s) among 2 files"])
    assert refused[2] == repeat[2]
    assert derived[0] == 0
    assert b'name: "f-g"\n' in skill
    assert b"example-one" not in skill
    assert all(
        "example-one" not in line
        for line in [*lines, *err, *repeat[2], *refused[2], *derived[1], *derived[2]]
    )


def test_out_typed_with_a_leading_dot_keeps_it_in_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--out ./alias/forms` is spelled `./alias/forms/...` in the written paths, in a taken name's line and in its count line: one spelling per run, the typed one, where the file lines once lost the leading `./`."""

    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    (real / "refused").mkdir()
    (real / "refused" / "full.md").mkdir()
    monkeypatch.chdir(tmp_path)
    given = reader_folder(tmp_path, ("a", "b"))

    code, lines, err = run("derive", [*given, "--out", "./alias/forms"], capsys)
    refused = run("derive", [*given, "--out", "./alias/refused"], capsys)

    assert (code, err, lines[:3]) == (
        0,
        [],
        ["./alias/forms/short.txt", "./alias/forms/full.md", "./alias/forms/SKILL.md"],
    )
    assert refused == (
        1,
        [],
        [
            "./alias/refused/full.md is a directory: no form is written in its place",
            "1 problem(s) under ./alias/refused",
        ],
    )


def test_one_file_under_two_spellings_is_refused_by_its_two_typed_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A member is the file: given as `f.yaml` and again as `../../../profiles/tier/example/f.yaml` from its own folder, the set is refused by the two typed names and nothing is derived, the resolved path reaching no line.

    The repeat was once read by name alone, so the two spellings passed as two members, `f+example/f`, and derive
    wrote the one block twice.
    """

    example = tmp_path / "profiles" / "tier" / "example"
    example.mkdir(parents=True)
    (example / "f.yaml").write_bytes(MEMBER)
    monkeypatch.chdir(example)
    given = ["f.yaml", "../../../profiles/tier/example/f.yaml"]
    out = tmp_path / "forms"

    code, lines, err = run("check", given, capsys)
    derived = run("derive", [*given, "--out", str(out)], capsys)

    assert (code, lines, err) == (
        1,
        [],
        [f"f and example/f: {FILE_AGAIN}", "1 problem(s) among 2 files"],
    )
    assert derived == (1, [], err)
    assert not out.exists()
    assert all(str(tmp_path) not in line for line in err)


def test_an_empty_out_is_refused_at_the_flag_as_no_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--out ""` is refused before derive runs, exit 2, the flag and the kind alone: it once resolved to the working directory and wrote the three files there, naming them from the root, `/short.txt`."""

    given = reader_folder(tmp_path, ("a", "b"))
    monkeypatch.chdir(tmp_path)

    code, lines, err = run("derive", [*given, "--out", ""], capsys)

    assert (code, lines) == (2, [])
    assert err[-1].endswith("argument --out: an empty name is no folder")
    assert not (tmp_path / "short.txt").exists()
