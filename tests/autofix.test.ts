// The autofix hook's script (.github/actions/autofix/autofix.mts) against scratch trees: a fixer's
// exit code and report decide whether the fix goes on with findings or stops, the fixes land in the
// files, and the findings reach the runner's output file, which nothing else checks before a real
// fix runs red or commits a partial tree.

import { expect, test } from "bun:test";
import { existsSync, mkdtempDisposableSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  BIOME_CHECK,
  type Finding,
  type Fixer,
  fix,
  publish,
  RUFF_FIX,
  RUFF_FORMAT,
  RUFF_REPORT,
} from "../.github/actions/autofix/autofix.mts";

// Where the scratch trees go, one per case, under the temp directory.
const SCRATCH_PREFIX = join(tmpdir(), "thirdviewbench-autofix-");

// The file MARKER leaves, so a case can tell whether the fixers before it let the fix go on.
const RAN = "ran.txt";

// A fixer that only leaves RAN: it runs when the fixers before it let the fix go on.
const MARKER: Fixer = {
  report: "none",
  published: false,
  command: ["sh", "-c", `printf ran > ${RAN}`],
};

// A fetch that found no ruff, as uvx reports one: exit 1 and no report.
const NO_REPORT: Fixer = {
  report: "ruff",
  published: true,
  command: ["sh", "-c", "echo 'not a report'; exit 1"],
};

// An exit 1 with an empty report, in ruff's shape: no finding to go on with.
const EMPTY_REPORT: Fixer = {
  report: "ruff",
  published: true,
  command: ["sh", "-c", "echo '[]'; exit 1"],
};

// What biome leaves on `const a = 1; a = 2;`, read from its JSON report.
const BIOME_FINDING: Finding = {
  where: "a.ts:2:1",
  rule: "lint/correctness/noConstAssign",
  message: "Can't assign a because it's a constant.",
};

// What ruff leaves on a folded `x = (undefined_name)`, at the line the format step put it on.
const RUFF_FINDING: Finding = {
  where: "a.py:1:5",
  rule: "F821",
  message: "Undefined name `undefined_name`",
};

/** What a case expects: the findings left, the marker run, or the exit that stopped the fix. */
type Expected = { readonly findings: readonly Finding[] } | { readonly failedExit: number };

interface Case {
  readonly name: string;
  readonly files: Readonly<Record<string, string>>;
  readonly fixers: readonly Fixer[];
  readonly expected: Expected;
  readonly filesAfter: Readonly<Record<string, string>>;
}

const CASES: readonly Case[] = [
  {
    name: "exit 1 without a report is a failed tool, and the fix stops",
    files: {},
    fixers: [NO_REPORT, MARKER],
    expected: { failedExit: 1 },
    filesAfter: {},
  },
  {
    name: "exit 1 with an empty report is a failed tool, and the fix stops",
    files: {},
    fixers: [EMPTY_REPORT, MARKER],
    expected: { failedExit: 1 },
    filesAfter: {},
  },
  {
    name: "biome that fixed everything leaves the formatted file and no findings",
    files: { "a.ts": "const  x = 1\nconsole.log(x)\n" },
    fixers: [BIOME_CHECK, MARKER],
    expected: { findings: [] },
    filesAfter: { "a.ts": "const x = 1;\nconsole.log(x);\n" },
  },
  {
    name: "biome's leftover lint error is a finding, and the fix goes on",
    files: { "a.ts": "const a = 1;\na = 2;\nconsole.log(a);\n" },
    fixers: [BIOME_CHECK, MARKER],
    expected: { findings: [BIOME_FINDING] },
    filesAfter: {},
  },
  {
    name: "biome with a malformed configuration stops the fix before ruff",
    files: { "biome.json": '{ "linter": { "rules": }\n', "a.ts": "const  x = 1\n" },
    fixers: [BIOME_CHECK, MARKER],
    expected: { failedExit: 1 },
    filesAfter: {},
  },
  {
    name: "ruff's leftover violation is reported where formatting left it, and the fix goes on",
    files: { "a.py": "import os\nx = (\n    undefined_name\n)\n" },
    fixers: [RUFF_FIX, RUFF_FORMAT, RUFF_REPORT, MARKER],
    expected: { findings: [RUFF_FINDING] },
    filesAfter: { "a.py": "x = undefined_name\n" },
  },
  {
    name: "ruff format on a syntax error stops the fix",
    files: { "a.py": "def (:\n" },
    fixers: [RUFF_FORMAT, MARKER],
    expected: { failedExit: 2 },
    filesAfter: {},
  },
];

/** The content of each file named in `names`, read from `tree`. */
function contentsOf(tree: string, names: readonly string[]): Record<string, string> {
  return Object.fromEntries(names.map((name) => [name, readFileSync(join(tree, name), "utf8")]));
}

/** Run `step` with the runner's output file pointed at `path`, then put the variable back. */
function withOutputFile(path: string, step: () => void): void {
  const before = process.env.GITHUB_OUTPUT;
  process.env.GITHUB_OUTPUT = path;
  try {
    step();
  } finally {
    if (before === undefined) delete process.env.GITHUB_OUTPUT;
    else process.env.GITHUB_OUTPUT = before;
  }
}

test.each(CASES)(
  "$name",
  ({ files, fixers, expected, filesAfter }) => {
    using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
    for (const [name, text] of Object.entries(files)) writeFileSync(join(tree.path, name), text);

    const outcome = fix(fixers, tree.path);
    const observed =
      "failed" in outcome ? { failedExit: outcome.failed.exit } : { findings: outcome.findings };

    expect(observed).toEqual(expected);
    expect(existsSync(join(tree.path, RAN))).toBe("findings" in expected);
    expect(contentsOf(tree.path, Object.keys(filesAfter))).toEqual(filesAfter);
  },
  60_000,
);

test("the findings reach the runner's output file under the hook's key, one line each", () => {
  using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
  const output = join(tree.path, "output");
  writeFileSync(output, "");
  withOutputFile(output, () => publish([BIOME_FINDING, RUFF_FINDING]));

  const lines = readFileSync(output, "utf8").split("\n");
  const [key, delimiter = ""] = (lines[0] ?? "").split("<<");

  expect(key).toBe("findings");
  expect(lines.slice(1, lines.indexOf(delimiter, 1))).toEqual([
    "a.ts:2:1 lint/correctness/noConstAssign Can't assign a because it's a constant.",
    "a.py:1:5 F821 Undefined name `undefined_name`",
  ]);
});
