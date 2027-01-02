"""The continuations' prompts file: a hand-written file read through the shared loader, its hashes in the tier file's spec, and each refusal by place and kind.

What would drift silently: the tier file's per-style sha256 is the hash of the prompt as loaded,
one trailing newline included, and root continue holds a style's rows current by it, so a file
that loads under a changed chomping or a filled placeholder would pin hashes the rows were never
written under.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers.continue_prompts import (
    ASKS,
    HEADINGS,
    REVIEWER_ASK,
    prompt_of,
    prompts_text,
    reviewer_prompt,
    style_block,
)
from helpers.contracts import TIER_FILE, place_among

from thirdviewbench.contracts.continuations import (
    ContinuePrompts,
    heading_key,
    prompt_hash,
    spec_of,
)
from thirdviewbench.contracts.root import STYLE_TOKENS, STYLES, style_of
from thirdviewbench.contracts.store import TierFile
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.strict_yaml import loaded_yaml

# A text that must reach no refusal line: planted in a prompt, a heading or a stray key's value.
PLANTED = "planted_prompt_text_7f3a"


# The hand-written file as a document, for the places the refusal cases name.
DOCUMENT = loaded_yaml(prompts_text().encode("utf-8"))


def written(path: Path, text: str) -> Path:
    """The text at `path`, in utf-8."""

    path.write_text(text, encoding="utf-8")

    return path


def test_the_file_reads_through_the_shared_loader_and_the_spec_hashes_each_prompt_as_loaded(
    tmp_path: Path,
) -> None:
    """A hand-written file loads with every style's headings as listed, and the tier file's spec carries each style's product, version and prompt hash, and the reviewer prompt's.

    The hash is over the prompt text with the one trailing newline the block scalar keeps, and the
    tier file takes the spec as it is.
    """

    source = read_set(
        written(tmp_path / "prompts.yaml", prompts_text()), ContinuePrompts
    )
    spec = spec_of(source.texts)

    assert {style: entry.headings for style, entry in source.texts.styles.items()} == (
        HEADINGS
    )
    assert {style: entry.prompt for style, entry in source.texts.styles.items()} == {
        style: prompt_of(style) for style in STYLES
    }
    assert {style: entry.sha256 for style, entry in spec.prompts.items()} == {
        style: hashlib.sha256(prompt_of(style).encode("utf-8")).hexdigest()
        for style in STYLES
    }
    assert [(entry.product, entry.version) for entry in spec.prompts.values()] == [
        (f"Example {style}", f"1.2.{len(style)}") for style in STYLES
    ]
    assert spec.reviewer_prompt_sha256 == prompt_hash(reviewer_prompt())
    assert source.sha256 == hashlib.sha256(prompts_text().encode("utf-8")).hexdigest()
    assert (
        TierFile.model_validate(
            {**TIER_FILE, "continuations": spec.model_dump()}
        ).continuations
        == spec
    )


def without_style(text: str, style: str) -> str:
    """The file with the style's whole block taken out."""

    return text.replace(style_block(style), "")


def with_fifth_style(text: str) -> str:
    """The file with a fifth style block, a key outside the closed set, after the four."""

    extra = style_block("codex").replace("  codex:", "  gemini-cli:", 1)

    return text.replace("reviewer:", f"{extra}reviewer:", 1)


@pytest.mark.parametrize(
    ("changed", "line"),
    [
        (
            lambda text: without_style(text, "opencode"),
            "styles: Dictionary should have at least 4 items after validation, not 3",
        ),
        (
            with_fifth_style,
            f"styles {place_among(STYLES, 'gemini-cli')}, [key]: Input should be 'claude-code', 'codex', 'antigravity' or 'opencode'",
        ),
        (
            lambda text: text.replace(
                "    headings: []\n", f'    headings: []\n    planted: "{PLANTED}"\n'
            ),
            f"styles {place_among(STYLES, 'codex')}: {place_among(DOCUMENT['styles']['codex'], 'planted', before='prompt')}: Extra inputs are not permitted",
        ),
        (
            lambda text: text.replace(ASKS["codex"], f"{ASKS['codex']} {{{PLANTED}}}"),
            f"styles {place_among(STYLES, 'codex')}, prompt: carries a field a format fill would take",
        ),
        (
            lambda text: text.replace(ASKS["codex"], f"{ASKS['codex']} {{{PLANTED}:}}"),
            f"styles {place_among(STYLES, 'codex')}, prompt: carries a field a format fill would take",
        ),
        (
            lambda text: text.replace(ASKS["codex"], f"{ASKS['codex']} {{}}"),
            f"styles {place_among(STYLES, 'codex')}, prompt: carries a field a format fill would take",
        ),
        (
            lambda text: text.replace(ASKS["codex"], f"{ASKS['codex']} {{0}}"),
            f"styles {place_among(STYLES, 'codex')}, prompt: carries a field a format fill would take",
        ),
        (
            lambda text: text.replace(
                f"  prompt: |\n    {REVIEWER_ASK}\n",
                f'  prompt: "{REVIEWER_ASK}\\r\\n\\r\\n"\n',
            ),
            "reviewer.prompt: carries a carriage return",
        ),
        (
            lambda text: text.replace(
                f"  prompt: |\n    {REVIEWER_ASK}\n",
                f'  prompt: "{REVIEWER_ASK}\\u2028\\n"\n',
            ),
            "reviewer.prompt: does not end with one newline",
        ),
        (
            lambda text: text.replace(
                f"    prompt: |\n      {ASKS['codex']}",
                f"    prompt: |-\n      {ASKS['codex']}",
            ),
            f"styles {place_among(STYLES, 'codex')}, prompt: does not end with one newline",
        ),
        (
            lambda text: text.replace(
                f"    prompt: |\n      {ASKS['codex']}\n",
                f"    prompt: |+\n      {ASKS['codex']}\n\n",
            ),
            f"styles {place_among(STYLES, 'codex')}, prompt: does not end with one newline",
        ),
        (
            lambda text: text.replace(
                '"2. Key Technical Concepts"]', f'"2. {PLANTED}"]'
            ),
            f"styles {place_among(STYLES, 'claude-code')}, headings.1: names a heading that opens no line of the style's prompt",
        ),
        (
            lambda text: text.replace("      ## Objective\n", "      ## Objectives\n"),
            f"styles {place_among(STYLES, 'opencode')}, headings.0: names a heading that opens no line of the style's prompt",
        ),
        (
            lambda text: text.replace(
                "      ## Objective\n", "      An aside: ## Objective\n"
            ),
            f"styles {place_among(STYLES, 'opencode')}, headings.0: names a heading that opens no line of the style's prompt",
        ),
        (
            lambda text: text.replace(
                '"2. Key Technical Concepts"]', '"1. Primary Request and Intent"]'
            ),
            f"styles {place_among(STYLES, 'claude-code')}, headings.1: names a heading twice",
        ),
        (
            lambda text: text.replace(
                '"2. Key Technical Concepts"]',
                '"## **1. Primary Request and Intent**:"]',
            ),
            f"styles {place_among(STYLES, 'claude-code')}, headings.1: names a heading twice",
        ),
        (
            lambda text: (
                text.replace(
                    'headings: ["## Objective", "## Important Context"]',
                    'headings: ["Plan", "Plan details"]',
                )
                .replace("      ## Objective\n", "      Plan details: the steps\n")
                .replace("      ## Important Context\n", "")
            ),
            f"styles {place_among(STYLES, 'opencode')}, headings.0: names a heading that opens no line of the style's prompt",
        ),
        (
            lambda text: text.replace('["## Objective"', '["## Objective\\n## More"'),
            f"styles {place_among(STYLES, 'opencode')}, headings.0: holds a line break, one line is wanted",
        ),
        (
            lambda text: text.replace(
                f"reviewer:\n  prompt: |\n    {REVIEWER_ASK}\n", ""
            ),
            "reviewer: Field required",
        ),
        (
            lambda text: f'{text}planted: "{PLANTED}"\n',
            f"{place_among(DOCUMENT, 'planted')}: Extra inputs are not permitted",
        ),
        (
            lambda text: f'version: "2027-01-01.1"\n{text}',
            f"{place_among(ContinuePrompts.model_fields, 'version', before='styles')}: Extra inputs are not permitted",
        ),
        (
            lambda text: text.replace(f"    {REVIEWER_ASK}\n", "    \n"),
            "reviewer.prompt: String should have at least 1 character",
        ),
    ],
    ids=[
        "a style missing",
        "a fifth style",
        "a stray key in a style block",
        "a named field in a prompt",
        "a named field with an empty format spec",
        "an empty field",
        "a numbered field",
        "a carriage return in a prompt",
        "a line separator before the last newline",
        "a prompt with no trailing newline",
        "a prompt with two trailing newlines",
        "a heading the prompt does not carry",
        "a heading inside a longer word of the prompt",
        "a heading inside a line of the prompt",
        "a heading named twice",
        "a heading named twice under another decoration",
        "a heading whose words open a longer heading's only line",
        "a heading of two lines",
        "no reviewer",
        "a stray top-level key",
        "a version line, which no prompts file carries",
        "a blank reviewer prompt",
    ],
)
def test_a_malformed_file_is_refused_by_its_name_the_place_and_the_kind_never_by_a_text(
    changed: Callable[[str], str], line: str, tmp_path: Path
) -> None:
    """Each fault is refused by the file's name, the place and the kind, and a text planted at the fault reaches no line.

    The faults: a style short, a key outside the closed set, a stray key, a field a format fill
    would take, a carriage return, a line break before the last newline, another chomping than one
    newline, a heading that opens no line of the prompt, one named twice under any decoration or
    one of two lines, no reviewer, a blank prompt.
    """

    path = written(tmp_path / "candidate.yaml", changed(prompts_text()))

    with pytest.raises(FileRefusalError) as refused:
        read_set(path, ContinuePrompts)

    assert str(refused.value) == f"candidate.yaml: {line}"
    assert PLANTED not in str(refused.value)


def test_a_literal_brace_and_a_heading_followed_by_a_separator_pass(
    tmp_path: Path,
) -> None:
    """An escaped brace pair and a lone brace in prose are no field a fill would take, and a heading followed by a colon, a space or the line's end opens its line; each loads."""

    text = (
        prompts_text()
        .replace(
            ASKS["codex"], f"{ASKS['codex']} Keep {{{{braces}}}} and a lone {{ as text."
        )
        .replace(
            "      1. Primary Request and Intent\n",
            "      1. Primary Request and Intent: what was asked\n",
        )
        .replace(
            "      2. Key Technical Concepts\n",
            "      2. Key Technical Concepts (brief)\n",
        )
    )

    loaded = read_set(written(tmp_path / "prompts.yaml", text), ContinuePrompts)

    assert loaded.texts.styles["codex"].prompt.endswith(
        "{{braces}} and a lone { as text.\n"
    )
    assert loaded.texts.styles["claude-code"].headings == HEADINGS["claude-code"]


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ("## 1. Task Overview", "1. Task Overview"),
        ("1. **Task Overview**", "1. Task Overview"),
        ("**1. Task Overview**", "1. Task Overview"),
        ("__1. Task Overview__", "1. Task Overview"),
        ("1. Task Overview:", "1. Task Overview"),
        ("1. Task Overview.", "1. Task Overview"),
        ("  1. Task Overview  ", "1. Task Overview"),
        ("### 1. **Task Overview**:", "1. Task Overview"),
        ("1. _Task_ *Overview*", "1. Task Overview"),
        ("1. **Call `__init__`**", "1. Call `__init__`"),
        (r"**Handle \*args and \*\*kwargs**", "Handle *args and **kwargs"),
        ("_**Bold Italic**_", "Bold Italic"),
        ("1. Task Overview", "1. Task Overview"),
        ("2. Task Overview", "2. Task Overview"),
        ("1. Task Overviews", "1. Task Overviews"),
        ("1. Task", "1. Task"),
        ("1. task overview", "1. task overview"),
        ("1. Task_Overview", "1. Task_Overview"),
        ("# Call `__init__`", "Call `__init__`"),
        (r"Handle \*args and \*\*kwargs", "Handle *args and **kwargs"),
        (r"1. `a \* b`", r"1. `a \* b`"),
        (r"\*\*bold\*\*", "**bold**"),
        ("R&amp;D", "R&D"),
    ],
    ids=[
        "hash marks",
        "bold words",
        "the whole heading bold",
        "the whole heading bold by underscores",
        "a trailing colon",
        "a trailing period",
        "surrounding whitespace",
        "hash marks, bold words and a colon",
        "each word under its own mark",
        "bold around a code span",
        "bold around escaped marks",
        "a run inside a run",
        "undecorated",
        "another numbering keeps its key",
        "another word keeps its key",
        "a missing word keeps its key",
        "another case keeps its key",
        "an intraword underscore keeps its key",
        "a code span keeps its text, backticks and all",
        "an escaped mark decodes, plain and bold alike",
        "a code span holding an escape stays whole",
        "escaped marks are words, no run",
        "an entity decodes",
    ],
)
def test_a_heading_key_is_the_words_after_the_markdown_decoration(
    line: str, key: str
) -> None:
    """Every decoration the rule names comes off, a code span, an escape and an entity read as CommonMark reads them, and a heading whose numbering, words, case or code span differ keeps its own key, so the checks hold it still."""

    assert heading_key(line) == key


def test_a_prompt_whose_lines_decorate_the_listed_headings_loads(
    tmp_path: Path,
) -> None:
    """A file whose prompt carries a listed heading under hash marks, bold marks, a trailing colon or none of the list's own marks opens its line by the heading key, so the file loads with the headings as listed."""

    text = (
        prompts_text()
        .replace(
            "      1. Primary Request and Intent\n",
            "      ## 1. Primary Request and Intent\n",
        )
        .replace(
            "      2. Key Technical Concepts\n",
            "      **2. Key Technical Concepts**:\n",
        )
        .replace("      ## Objective\n", "      Objective:\n")
        .replace("      ## Important Context\n", "      __Important Context__\n")
    )

    loaded = read_set(written(tmp_path / "prompts.yaml", text), ContinuePrompts)

    assert loaded.texts.styles["claude-code"].headings == HEADINGS["claude-code"]
    assert loaded.texts.styles["opencode"].headings == HEADINGS["opencode"]


def test_two_headings_of_which_one_opens_the_other_each_need_their_own_line(
    tmp_path: Path,
) -> None:
    """A prompt carrying a line for each of two headings, the shorter's words opening the longer's, loads with both, since every heading is resolved over the whole list and compared by its own key."""

    text = (
        prompts_text()
        .replace(
            'headings: ["## Objective", "## Important Context"]',
            'headings: ["Plan", "Plan details"]',
        )
        .replace("      ## Objective\n", "      Plan: the aim\n")
        .replace("      ## Important Context\n", "      Plan details: the steps\n")
    )

    loaded = read_set(written(tmp_path / "prompts.yaml", text), ContinuePrompts)

    assert loaded.texts.styles["opencode"].headings == ["Plan", "Plan details"]


def test_a_heading_with_escaped_marks_opens_its_bold_line_of_the_prompt(
    tmp_path: Path,
) -> None:
    """A listed heading whose words carry escaped marks opens the prompt's line that sets it in bold, since the escapes decode on both sides alike and the bold alone comes off."""

    heading = r"Handle \*args and \*\*kwargs"
    text = (
        prompts_text()
        .replace(
            'headings: ["## Objective", "## Important Context"]',
            f"headings: ['{heading}', \"## Important Context\"]",
        )
        .replace("      ## Objective\n", f"      **{heading}**\n")
    )

    loaded = read_set(written(tmp_path / "prompts.yaml", text), ContinuePrompts)

    assert loaded.texts.styles["opencode"].headings == [heading, "## Important Context"]


def test_every_style_but_the_default_has_a_token_set_in_the_table() -> None:
    """Every style but opencode, the default, has a row in STYLE_TOKENS, and each row's tokens pick that style from inside a provider-prefixed id.

    A style added to the closed set tomorrow validates through the prompts file and the tier file's
    spec, yet no session would pick it until the table names its tokens.
    """

    named = {style for style, _ in STYLE_TOKENS}

    assert named == set(STYLES) - {"opencode"}
    assert all(
        style_of(f"example_provider/{token}-1") == style
        for style, tokens in STYLE_TOKENS
        for token in tokens
    )
