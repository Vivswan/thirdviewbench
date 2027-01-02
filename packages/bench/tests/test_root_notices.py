"""thirdviewbench root check's notices guard over the hand-written public tier: the clean pass, each rule red on its own pin, the attribution table over the profiles' prompt-bearing lines, and the shapes the landed notice has green."""

from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.root import BASE, PUBLIC, apply, clean_lines, placed, run, scratch_tiers

from thirdviewbench.profile.attribution import NOT_FOR_A_PROMPT

# The committed notice, as written, for the cases that change it.
NOTICE = Path("profiles/NOTICES.md")
NOTICE_BYTES = placed(PUBLIC, NOTICE).read_bytes()

# The one committed profile citing a document, as written.
RULES = Path("profiles/example/rules.yaml")
RULES_BYTES = placed(PUBLIC, RULES).read_bytes()

# The one URL the committed profiles cite, closing example/rules.yaml's sources line.
URL = b"https://example.com/style-guide"

# The committed notice's Used in line, naming the file.
USED_IN = b"- **Used in:** example/rules.yaml,"

# A fifth profile a case adds over the example base, citing another document as written.
OTHER = Path("profiles/example/other.yaml")
OTHER_URL = b"https://example.org/other-guide"
OTHER_BYTES = (
    b"rule: Lead with the action.\nsources:\n  - Other guide, 2025, "
    + OTHER_URL
    + b"\n"
)

# A second URL of the committed section's host, for a file citing a later URL than the section's first, or one the notice lacks.
TERMS_URL = b"https://example.com/terms"

# The fifth profile citing the committed URL first and the terms second.
TWO_SOURCES = (
    b"rule: Lead with the action.\nsources:\n  - Style guide, 2024, "
    + URL
    + b"\n  - Terms, 2025, "
    + TERMS_URL
    + b"\n"
)

# A URL whose path ends like a profile file, which names no file of the tier.
YAML_URL = b"https://example.org/guides/style.yaml"

# A URL urlsplit refuses, a stray bracket after its host, which has no host to say.
BRACKET_URL = b"https://example.org]/other-guide"

# A section with a Used in line and no URL, naming a committed profile without a sources field.
URLLESS_SECTION = b"\n## Other Organisation, Other guide\n\n- **Used in:** example/named.yaml, cited nowhere.\n"

# The committed rules profile with a licence statement planted as its rule's second line, under the clean line one.
PLANTED_RULES = RULES_BYTES.replace(
    b"  one line per file, no prose\n",
    b"  one line per file, no prose\n  Contains public sector information licensed under the Open Government Licence v3.0.\n",
)

# The example base with a URL planted in its reader line, which its three siblings inherit.
BASE_BYTES = placed(PUBLIC, BASE).read_bytes()
PLANTED_BASE = BASE_BYTES.replace(
    b"at a glance\n", b"at a glance, see https://planted-reader.example/reader\n"
)

# The words of the notice that must never reach stderr: a URL's full text and the heading's, and the two plants' words.
QUOTED = (
    *(url.decode() for url in (URL, OTHER_URL, TERMS_URL, YAML_URL, BRACKET_URL)),
    "Example Organisation",
    "Other guide",
    "Open Government",
    "planted-reader.example",
)


def citing(url: bytes) -> bytes:
    """The fifth profile citing the URL in place of OTHER_URL."""

    return OTHER_BYTES.replace(OTHER_URL, url)


def naming(*files: str) -> bytes:
    """The committed notice with its Used in line naming the files after example/rules.yaml."""

    named = " and ".join(("example/rules.yaml", *files))

    return NOTICE_BYTES.replace(USED_IN, f"- **Used in:** {named},".encode())


def other_section(url: bytes, *files: str) -> bytes:
    """A section for the other document under the URL: its Used in line naming the files and closing with the URL, as the landed sections do, none for a section no profile cites, and the URL on the licence line."""

    used_in = b""
    if files:
        named = " and ".join(files)
        used_in = (
            f"- **Used in:** {named}, cited in the sources field. Other Organisation, 2025, ".encode()
            + url
            + b".\n"
        )

    return (
        b"\n## Other Organisation, Other guide\n\n"
        + used_in
        + b"- **Licence:** none relied on. "
        + url
        + b".\n"
    )


def expected_lines(root: Path, mutation: dict[str, bytes | None]) -> list[str]:
    """The clean run's lines, the layout's profile count one up when the mutation adds the fifth profile."""

    lines = clean_lines(root)
    if str(OTHER) in mutation:
        lines[1] = lines[1].replace("profiles 4", "profiles 5")

    return lines


def test_the_committed_tier_names_its_one_url_and_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The committed notice names the file and the URL the committed profiles cite, the precondition every pin below leans on, and the tier passes both rules with the clean run's lines."""

    assert URL in RULES_BYTES
    assert USED_IN in NOTICE_BYTES
    assert NOTICE_BYTES.count(URL) == 1

    root = scratch_tiers(tmp_path) / "public"

    assert run([str(root)], capsys) == (0, clean_lines(root), [])


@pytest.mark.parametrize(
    ("mutation", "line"),
    [
        (
            {str(OTHER): OTHER_BYTES},
            "layout: profiles/example/other.yaml: sources.0: its URL has no section in profiles/NOTICES.md",
        ),
        (
            {str(OTHER): TWO_SOURCES},
            "layout: profiles/example/other.yaml: sources.1: its URL has no section in profiles/NOTICES.md",
        ),
        (
            {str(OTHER): citing(BRACKET_URL)},
            "layout: profiles/example/other.yaml: sources.0: its URL has no section in profiles/NOTICES.md",
        ),
        (
            {str(NOTICE): None},
            "layout: profiles/example/rules.yaml: sources.0: its URL has no notice, the tier has no profiles/NOTICES.md",
        ),
        (
            {str(NOTICE): naming("example/missing.yaml")},
            "layout: profiles/NOTICES.md: section 1: Used in file 2 of 2, no such file under profiles/",
        ),
        (
            {
                str(OTHER): OTHER_BYTES,
                str(NOTICE): naming("example/other.yaml") + other_section(OTHER_URL),
            },
            "layout: profiles/NOTICES.md: section 1: Used in file 2 of 2, whose sources carry none of its URLs",
        ),
        (
            {str(NOTICE): naming("example/named.yaml")},
            "layout: profiles/NOTICES.md: section 1: Used in file 2 of 2, whose sources carry none of its URLs",
        ),
        (
            {str(NOTICE): naming("example/base.yaml")},
            "layout: profiles/NOTICES.md: section 1: Used in file 2 of 2, whose sources carry none of its URLs",
        ),
        (
            {str(NOTICE): NOTICE_BYTES + URLLESS_SECTION},
            "layout: profiles/NOTICES.md: section 2: Used in file 1 of 1, whose sources carry none of its URLs",
        ),
        (
            {str(NOTICE): naming("example/named.yaml", "example/named.yaml")},
            "layout: profiles/NOTICES.md: section 1: Used in file 2 of 2, whose sources carry none of its URLs",
        ),
        (
            {str(OTHER): citing(b"https://planted-host.example/document")},
            "layout: profiles/example/other.yaml: sources.0: its URL has no section in profiles/NOTICES.md",
        ),
    ],
    ids=[
        "a profile URL with no section",
        "a profile's second URL with no section, under a host the notice has",
        "a profile URL urlsplit refuses, with no section",
        "a tier with a URL and no notice",
        "a section naming a file the tier lacks",
        "a section naming a file whose sources cite another document",
        "a section naming a file with no sources field",
        "a section naming a valid base file, which carries no sources",
        "a section with no URL naming a file, placed by position alone",
        "a file named twice in one Used in line, one line for it",
        "a profile URL under a planted host, the host unsaid",
    ],
)
def test_each_rule_is_red_on_its_own_pin_by_place_and_kind(
    mutation: dict[str, bytes | None],
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each rule is red on its own pin, by place and kind, counted among the layout's problems, with no URL's text and no word of the notice in any line.

    Rule one names the profile file and the field's index, every URL of the field matched whole and
    none said, not even by its host, a URL urlsplit refuses included, never a traceback. Rule two names
    the section by its position alone, never its heading or a host, and a file named twice once.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)

    code, out, err = run([str(root)], capsys)

    assert (code, out, err) == (
        1,
        expected_lines(root, mutation),
        [line, f"1 problem(s) under {root}"],
    )
    assert not any(quoted in text for quoted in QUOTED for text in err)


@pytest.mark.parametrize(
    ("mutation", "err"),
    [
        (
            {str(RULES): PLANTED_RULES},
            [
                f"layout: profiles/example/rules.yaml: rule line 2: a licence statement, {NOT_FOR_A_PROMPT}",
            ],
        ),
        (
            {str(BASE): PLANTED_BASE},
            [
                *(
                    f"layout: profiles/example/{stem}.yaml: reader line 1: a URL, {NOT_FOR_A_PROMPT}"
                    for stem in ("control", "named", "rules")
                ),
            ],
        ),
    ],
    ids=[
        "a licence statement planted in a rule line",
        "a URL planted in the base's reader line, which three siblings inherit",
    ],
)
def test_a_planted_line_in_a_prompt_bearing_field_is_red_by_place_and_kind(
    mutation: dict[str, bytes | None],
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule three: a form planted in a rule line, or in the base's reader line three siblings resolve over, is red once per resolved profile by the file, the field, the line's number and the row, never the line, with no word of the plant on stderr.

    The profiles stay resolved, and the tier line stays as it was: the profile sets are the
    runner's, no longer the tier file's.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)
    expected = clean_lines(root)

    code, out, found = run([str(root)], capsys)

    assert (code, out, found) == (
        1,
        expected,
        [*err, f"{len(err)} problem(s) under {root}"],
    )
    assert not any(quoted in text for quoted in QUOTED for text in found)


@pytest.mark.parametrize(
    ("mutation", "err"),
    [
        (
            {
                "profiles/example/named.yaml": b"- plain\n",
                str(NOTICE): naming("example/named.yaml"),
            },
            [
                "layout: profiles/example/named.yaml: Input should be a valid dictionary or instance of Profile",
            ],
        ),
        (
            {
                "profiles/example/base.yaml": b"- plain\n",
                str(NOTICE): naming("example/base.yaml"),
            },
            [
                "layout: profiles/example/base.yaml: Input should be a valid dictionary or instance of ReaderBase",
            ],
        ),
        (
            {
                "profiles/baselines/base.yaml": b"reader: a reader\n",
                str(NOTICE): naming("baselines/base.yaml"),
            },
            [
                "layout: profiles/baselines/base.yaml: a base file, which baselines/ never holds, its files standing alone",
            ],
        ),
    ],
    ids=["a refused profile", "a refused base", "a base under baselines/"],
)
def test_a_named_file_the_layout_refused_gets_no_second_line(
    mutation: dict[str, bytes | None],
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A section naming a file the layout refused adds no line of its own, a base file refused or out of place included: the refusal is enough, and the tier line stays as it was."""

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)
    expected = clean_lines(root)

    assert run([str(root)], capsys) == (
        1,
        expected,
        [*err, f"{len(err)} problem(s) under {root}"],
    )


def symlink_at_rules(root: Path) -> None:
    """The committed rules profile replaced by a symlink to its sibling, which the layout names and never follows."""

    placed(root, RULES).unlink()
    placed(root, RULES).symlink_to("named.yaml")


def folder_at_base(root: Path) -> None:
    """A folder where the example base file would be, which the layout names."""

    base = placed(root, Path("profiles/example/base.yaml"))
    base.unlink()
    base.mkdir()


@pytest.mark.parametrize(
    ("placed", "mutation", "profiles", "err"),
    [
        (
            symlink_at_rules,
            {},
            "profiles 3",
            [
                "layout: profiles/example/rules.yaml: a symlink, which a tier never holds",
            ],
        ),
        (
            folder_at_base,
            {str(NOTICE): naming("example/base.yaml")},
            "profiles 4",
            [
                "layout: profiles/example/base.yaml: a folder where the base file would be",
            ],
        ),
    ],
    ids=[
        "a symlink at a named profile's path",
        "a folder where a named base file would be",
    ],
)
def test_a_named_path_that_is_no_file_gets_no_second_line(
    placed: Callable[[Path], None],
    mutation: dict[str, bytes | None],
    profiles: str,
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A symlink at a named profile's path, or a folder where a named base file would be, is the layout's line alone: the notice says nothing of a missing file there."""

    root = scratch_tiers(tmp_path) / "public"
    placed(root)
    apply(root, mutation)
    expected = clean_lines(root)
    expected[1] = expected[1].replace("profiles 4", profiles)

    assert run([str(root)], capsys) == (
        1,
        expected,
        [*err, f"{len(err)} problem(s) under {root}"],
    )


@pytest.mark.parametrize(
    "mutation",
    [
        {str(NOTICE): NOTICE_BYTES.replace(URL + b".", URL + b", read in 2024.")},
        {
            str(OTHER): citing(TERMS_URL),
            str(NOTICE): naming("example/other.yaml").replace(
                b"none relied on;", b"none relied on, " + TERMS_URL + b";"
            ),
        },
        {str(OTHER): citing(URL), str(NOTICE): naming("example/other.yaml")},
        {str(NOTICE): NOTICE_BYTES + other_section(OTHER_URL)},
        {
            str(OTHER): citing(YAML_URL),
            str(NOTICE): NOTICE_BYTES + other_section(YAML_URL, "example/other.yaml"),
        },
    ],
    ids=[
        "a URL a comma closes mid-sentence",
        "two files citing the first and the second URL of one section",
        "one URL cited by two files, both named",
        "a section no profile cites",
        "a URL whose path ends like a profile file, beside the named file",
    ],
)
def test_the_landed_notices_shapes_pass(
    mutation: dict[str, bytes | None],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The shapes the landed notice has, and two it may grow, stay green.

    A URL closed by a sentence's punctuation, a section's later URL cited by its own file, one URL cited
    by several files, a section whose document no profile cites, and a URL whose path ends in .yaml,
    which names no file of the tier.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)

    assert run([str(root)], capsys) == (0, expected_lines(root, mutation), [])
