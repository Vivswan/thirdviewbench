"""run/replay/harness.py's READS held to the installed verbatim bundle's own discovery.

READS names every path each served harness reads under the workspace and the user home, and its source of truth is the
discovery inside the installed bundle, the verbatim package's dist/index.js under node_modules at the pinned build, which
exports no per-harness listing (verbatim's T529 asks for one). tests/helpers/workers/discovery-reads.mts reads that
discovery off the bundle by an AST walk with @babel/parser and @babel/traverse, each harness's constants by name within
its own sections and composed as the bundle composes them, every array whole; this module runs it and holds READS to the
rows exactly per harness, a laid skill's row compared by its root since the bundle reads the root. Its controls run the
script on a copy of the bundle with one line changed: a changed value reads red at exactly that row, an added array entry
reads red as an added row, a renamed constant fails naming the section and the constant. A path a next build composes
from a constant the script does not name does not read red; T529's export closes that.
"""

import json
import subprocess
from functools import cache
from pathlib import Path

import pytest

from thirdviewbench.contracts.harness import SERVED, Home, Served
from thirdviewbench.run.replay.harness import READS, SKILL_FILE
from thirdviewbench.workers import NO_ENV_FILE, PACKAGE, ROOT

SCRIPT = PACKAGE / "tests" / "helpers" / "workers" / "discovery-reads.mts"
# The installed bundle, which bun install lays: the verbatim package's dist/index.js under the repository's node_modules,
# under whichever scope publishes it; one expected.
BUNDLES = sorted(ROOT.glob("node_modules/@*/verbatim/dist/index.js"))

Rows = set[tuple[Home, str]]


def bundle_reads(bundle: Path) -> dict[Served, Rows]:
    """Every root and path each served harness's discovery reads, as the script reads them off the bundle at the path.

    Raises:
        RuntimeError: the script failed, with its words: a section prefix and a constant's name, never a path's value.
    """
    run = subprocess.run(
        ["bun", NO_ENV_FILE, str(SCRIPT), str(bundle)],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise RuntimeError(run.stderr.strip())
    read = json.loads(run.stdout)
    return {
        harness: {(row["home"], row["path"]) for row in read[harness]}
        for harness in SERVED
    }


def reads_of(text: str, *, under: Path) -> dict[Served, Rows]:
    """The reads of a bundle's text, written under the test's own folder for the script and removed after."""
    bundle = under / "index.js"
    bundle.write_text(text)
    try:
        return bundle_reads(bundle)
    finally:
        bundle.unlink()


def held(harness: Served) -> Rows:
    """READS's rows at the bundle's granularity: a laid skill by the root the harness lists skills in."""
    return {
        (
            read.home,
            read.path.removesuffix(f"/{SKILL_FILE}")
            if read.placement == "skill"
            else read.path,
        )
        for read in READS[harness]
    }


@cache
def bundle() -> Path:
    if len(BUNDLES) != 1:
        pytest.fail(
            f"{len(BUNDLES)} verbatim bundles under node_modules, one expected: bun install --frozen-lockfile lays it"
        )
    return BUNDLES[0]


@cache
def installed_reads() -> dict[Served, Rows]:
    return bundle_reads(bundle())


def changed(line: str, *, to: str) -> str:
    """The installed bundle's text with its one line of the text changed."""
    text = bundle().read_text()
    assert text.count(line) == 1
    return text.replace(line, to)


@pytest.mark.parametrize("harness", SERVED)
def test_reads_holds_to_the_installed_bundles_discovery(harness: Served) -> None:
    expected = installed_reads()[harness]
    table = held(harness)
    assert table == expected, (
        f"{harness}: READS lacks {sorted(expected - table)} and holds {sorted(table - expected)}, which the bundle's discovery does not read"
    )


def test_a_changed_value_in_the_bundle_reads_red(tmp_path: Path) -> None:
    text = changed('var USER_FILE = "CLAUDE.md";', to='var USER_FILE = "CLAUDE.txt";')
    read = reads_of(text, under=tmp_path)["claude-code"]
    assert held("claude-code") - read == {("user", ".claude/CLAUDE.md")}
    assert read - held("claude-code") == {("user", ".claude/CLAUDE.txt")}


def test_an_added_array_entry_in_the_bundle_reads_red(tmp_path: Path) -> None:
    roots = 'var SCOPED_SKILL_ROOTS = [".agent/skills", ".agents/skills"];'
    read = reads_of(
        changed(roots, to=roots.replace('"];', '", ".more/skills"];')), under=tmp_path
    )["antigravity"]
    assert held("antigravity") - read == set()
    assert read - held("antigravity") == {("workspace", ".more/skills")}


def test_a_renamed_constant_in_the_bundle_reads_red(tmp_path: Path) -> None:
    text = changed(
        'var INSTALLATION_FILE = "installation_id";',
        to='var INSTALL_FILE = "installation_id";',
    )
    with pytest.raises(
        RuntimeError,
        match=r"^src/harnesses/codex/: 0 definitions of INSTALLATION_FILE, one expected$",
    ):
        reads_of(text, under=tmp_path)
