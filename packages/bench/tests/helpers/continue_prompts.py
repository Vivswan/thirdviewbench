"""A hand-written continuations prompts file for the tests: four styles with their headings and one reviewer prompt, built as the YAML text the shared loader reads, and the texts each block loads to.

A test plants a fault by a replacement over the text; no prompts file of a real run is copied
here.
"""

from thirdviewbench.contracts.root import STYLES

# The headings each style's prompt fixes, in the output's order: two per style, none for codex.
HEADINGS = {
    "claude-code": ["1. Primary Request and Intent", "2. Key Technical Concepts"],
    "codex": [],
    "antigravity": ["1. **Task Overview**", "2. **Current State**"],
    "opencode": ["## Objective", "## Important Context"],
}

# Each style's ask, the first line of its prompt, and the reviewer's.
ASKS = {
    "claude-code": "Summarize the conversation so far under these headings and state no final outcome.",
    "codex": "Write a handoff summary of the conversation so far, leaving the final result out.",
    "antigravity": "Produce a context summary of the conversation under these headings, with no verdict.",
    "opencode": "Summarize the conversation so far under these headings, with the final answer left out.",
}
REVIEWER_ASK = (
    "Edit the summary above so it states no final result, outcome or verdict, and "
    "return it whole."
)


def style_block(style: str) -> str:
    """One style's block of the file, its prompt a literal block scalar ending with one newline."""

    headings = ", ".join(f'"{heading}"' for heading in HEADINGS[style])
    lines = [ASKS[style], *HEADINGS[style]]
    prompt = "".join(f"      {line}\n" for line in lines)

    return (
        f"  {style}:\n"
        f'    product: "Example {style}"\n'
        f'    product_version: "1.2.{len(style)}"\n'
        f'    read_from: "the harness source tree, its compaction prompt, read whole."\n'
        f'    original_sha256: "{"a" * 64}"\n'
        f"    headings: [{headings}]\n"
        f"    prompt: |\n{prompt}"
    )


def prompts_text() -> str:
    """The whole file: the four style blocks in the closed set's order, and the reviewer."""

    styles = "".join(style_block(style) for style in STYLES)

    return f"styles:\n{styles}reviewer:\n  prompt: |\n    {REVIEWER_ASK}\n"


def prompt_of(style: str) -> str:
    """The prompt the file holds for the style, as the loader reads the block scalar."""

    return "".join(f"{line}\n" for line in (ASKS[style], *HEADINGS[style]))


def reviewer_prompt() -> str:
    """The reviewer's prompt as the loader reads it."""

    return f"{REVIEWER_ASK}\n"
