// The ignore rules are asked of git with the index left out, so a tracked profile file is judged by
// the rules and not by its presence in the index. The hook runs in a scratch repository holding
// copies of the shim, its script and the rules, so a forbidden path has to be forced in there as it
// would be here, and nothing is staged in this checkout.

import { expect, setDefaultTimeout, test } from "bun:test";
import { copyFileSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";
import { scratch } from "./helpers/scratch.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SHIM = ".githooks/pre-commit";
const SCRIPT = ".githooks/pre-commit.mts";
const ALLOWED = [
  "profiles/public/NOTICES.md",
  "profiles/public/general/base.yaml",
  "profiles/public/caf\u00e9.yaml",
  "profiles/public/two\nlines.yaml",
  "packages/bench/tests/data/audit/sessions/one.jsonl",
];
const FORBIDDEN = [
  "store/README.md",
  "store/data/private/one.jsonl",
  "store/data/private/two\nlines.jsonl",
  "store/data/public/sources/s/sessions.parquet",
  "store/runs/public/r-1/run.yaml",
  "work/audit/records.jsonl",
];
const FORCED = "store/data/private/one.jsonl";
const NEVER_TRACKED = ["store", "work"];
const IDENTITY = ["-c", "user.name=octocat", "-c", "user.email=octocat@example.com"];
const PASSED = { exit: 0, stdout: "", stderr: "" };
const PLANTED_CALL = ["mkdtemp", 'Sync(join(tmpdir(), "x-"))'].join("");
const SCRATCH_RULE =
  "refused: under tests/ a temp file or folder comes from tests/helpers/scratch.ts or pytest's tmp_path, never a raw call, found in:";
const DENIAL_RULE =
  "refused: under tests/ a denial is pinned by the system's own refusal, never by a mode taken away, the effective uid or a skip on root, found in:";
const BUDGET_RULE =
  "refused: under tests/ a bun test module that spawns a process takes its timeout from tests/helpers/budget.ts, never Bun's default or a figure of its own, found in:";
const RULES: Readonly<Record<string, Verdict>> = {
  "profiles/public/x.yaml": "seen",
  "profiles/public/general/base.yaml": "seen",
  "profiles/private/x.yaml": "ignored",
  "profiles/personal/x.yaml": "ignored",
  "store/data/public/x.jsonl": "ignored",
  "store/runs/public/r-1/run.yaml": "ignored",
  "store/future.code-workspace/x": "ignored",
  store: "ignored",
  "work/x": "ignored",
  work: "ignored",
  "packages/bench/tests/data/root/store/data/public/x.jsonl": "seen",
  "packages/gateway/tests/data/sessions/session.jsonl": "seen",
  "packages/gateway/generated/x.schema.ts": "ignored",
  "data/public/x.jsonl": "seen",
  "packages/bench/tests/data/audit/sessions/one.jsonl": "seen",
};
const CASES = [
  { name: "nothing staged", staged: [], refused: [] },
  { name: "the allowed paths, a nested one among them", staged: ALLOWED, refused: [] },
  {
    name: "five paths forced past the rules among the allowed",
    staged: [...ALLOWED, ...FORBIDDEN],
    refused: FORBIDDEN,
  },
];

type Verdict = "ignored" | "seen";

/** The exit code and the whole of what a command printed. */
interface Run {
  readonly exit: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

/** Run `command` from `cwd` to its end, `env` laid over this process's own; the hook's Python side runs from this checkout's project, uv's own variable, whatever repository it judges. */
function run(command: readonly string[], cwd: string, env: Record<string, string> = {}): Run {
  const child = Bun.spawnSync([...command], {
    cwd,
    env: { ...process.env, UV_PROJECT: ROOT, ...env },
    stdout: "pipe",
    stderr: "pipe",
  });

  return { exit: child.exitCode, stdout: child.stdout.toString(), stderr: child.stderr.toString() };
}

/** git's verdict on `path` under the ignore rules of the checkout at `cwd`. */
function verdict(path: string, cwd: string): Verdict {
  const checked = run(["git", "check-ignore", "-q", "--no-index", "--", path], cwd);
  if (checked.exit === 0) return "ignored";
  if (checked.exit === 1) return "seen";

  throw new Error(checked.stderr);
}

/** What the hook answers when it refuses `paths`. */
function refusalOf(paths: readonly string[]): Run {
  const rule =
    "refused: under store/ and work/, the hub dataset mirror and the local workbench, nothing may be tracked, not:";

  return { exit: 1, stdout: "", stderr: `${rule}\n${paths.join("\n")}\n` };
}

/** The hook's script in the scratch repository at `tree`, with `args`, as a command line. */
function script(tree: string, ...args: string[]): string[] {
  return ["bun", join(tree, SCRIPT), ...args];
}

/** A scratch repository at `path` holding copies of the shim, its script and the ignore rules, every allowed and forbidden path written, and `staged` forced into its index. */
function scratchRepository(path: string, staged: readonly string[]): void {
  expect(run(["git", "init", "-q"], path).exit).toBe(0);
  for (const file of [SHIM, SCRIPT, ".gitignore"]) {
    mkdirSync(dirname(join(path, file)), { recursive: true });
    copyFileSync(join(ROOT, file), join(path, file));
  }
  for (const file of [...ALLOWED, ...FORBIDDEN]) {
    mkdirSync(dirname(join(path, file)), { recursive: true });
    writeFileSync(join(path, file), "hand-written\n");
  }
  for (const file of staged) expect(run(["git", "add", "--force", "--", file], path).exit).toBe(0);
}

test("the ignore rules are read by git alone, so a moved, unanchored or dropped rule would drift silently: git sees profiles/public/, the members' tests/data/ and a data/ no rule names, not store, work, a private tier or the gateway's generated/", () => {
  const verdicts = Object.fromEntries(
    Object.keys(RULES).map((path) => [path, verdict(path, ROOT)]),
  );

  expect(verdicts).toEqual(RULES);
});

test.each(CASES)(
  "the hook judges the index from the top level whatever the working folder, staged and tracked alike, a newline in a name being a character of it: $name",
  ({ staged, refused }) => {
    using tree = scratch("data-tiers");
    scratchRepository(tree.path, staged);
    const below = join(tree.path, "store");
    const expected = refused.length === 0 ? PASSED : refusalOf(refused);

    expect(run(script(tree.path), below)).toEqual(expected);
    expect(run(script(tree.path, "--tracked"), below)).toEqual(expected);
  },
);

test("a commit that slipped past the hook passes the staged mode and is caught by the tracked one, script and shim alike, its change into a symlink is caught by the staged mode, and the staged deletion that undoes it passes both", () => {
  using tree = scratch("data-tiers");
  const forced = FORCED;
  scratchRepository(tree.path, [forced]);

  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "forced in"], tree.path).exit).toBe(0);
  for (const hook of [script(tree.path), [join(tree.path, SHIM)]]) {
    expect(run(hook, tree.path)).toEqual(PASSED);
    expect(run([...hook, "--tracked"], tree.path)).toEqual(refusalOf([forced]));
  }

  rmSync(join(tree.path, forced));
  symlinkSync("elsewhere", join(tree.path, forced));
  expect(run(["git", "add", "--force", "--", forced], tree.path).exit).toBe(0);
  expect(run(script(tree.path), tree.path)).toEqual(refusalOf([forced]));

  expect(run(["git", "rm", "-q", "--force", "--", forced], tree.path).exit).toBe(0);
  expect(run(script(tree.path), tree.path)).toEqual(PASSED);
  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(PASSED);
});

test("a regular file and a symlink named store or work itself are refused by the store rule, staged and tracked alike, with no layout test run for them", () => {
  for (const name of NEVER_TRACKED) {
    for (const kind of ["file", "link"] as const) {
      using tree = scratch("data-tiers");
      scratchRepository(tree.path, []);
      rmSync(join(tree.path, name), { recursive: true });
      if (kind === "file") writeFileSync(join(tree.path, name), "hand-written\n");
      else symlinkSync("elsewhere", join(tree.path, name));
      expect(run(["git", "add", "--force", "--", name], tree.path).exit).toBe(0);

      expect(run(script(tree.path), tree.path)).toEqual(refusalOf([name]));
      expect(run(["git", ...IDENTITY, "commit", "-q", "-m", kind], tree.path).exit).toBe(0);
      expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(refusalOf([name]));
    }
  }
});

test("a raw temp allocation planted under tests/, the gateway's tests/ too, is refused by file and line, in a .js, a .ts and a .tsx file, staged and tracked alike, while the scratch helper's own and a data file holding the words pass", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const planted = [
    "packages/gateway/tests/planted.test.ts",
    "tests/planted.test.js",
    "tests/planted.test.ts",
    "tests/planted.test.tsx",
  ];

  // PLANTED_CALL is joined from two halves, so this file's own text holds no raw temp call for the hook to find.
  const files: Record<string, string> = {
    ...Object.fromEntries(
      planted.map((file) => [file, `const x = 1;\nconst y = ${PLANTED_CALL};\n`]),
    ),
    "tests/helpers/scratch.ts": `const y = ${PLANTED_CALL};\n`,
    "tests/data/notes.jsonl": `{"text": "${PLANTED_CALL}"}\n`,
    "tests/clean.test.ts": "const z = tmpdir();\n",
  };
  for (const [file, text] of Object.entries(files)) {
    mkdirSync(dirname(join(tree.path, file)), { recursive: true });
    writeFileSync(join(tree.path, file), text);
    expect(run(["git", "add", "--force", "--", file], tree.path).exit).toBe(0);
  }
  const lines = planted.map((file) => `${file}:2`).join("\n");
  const expected = { exit: 1, stdout: "", stderr: `${SCRATCH_RULE}\n${lines}\n` };

  expect(run(script(tree.path), tree.path)).toEqual(expected);
  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "planted"], tree.path).exit).toBe(0);
  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(expected);
});

// The bun test modules planted for the budget rule, each reaching for a spawn API or importing the helper in one form.
const BUDGET_MODULES: Record<string, string> = {
  "packages/gateway/tests/planted.test.ts": 'Bun.spawnSync(["true"]);\n',
  "packages/gateway/tests/budgeted.test.ts":
    'import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";\nBun.spawn(["true"]);\n',
  "tests/planted.test.ts":
    'import { test } from "bun:test";\nconst child = Bun.spawnSync(["true"]);\n',
  "tests/planted.spec.ts": 'Bun.spawnSync(["true"]);\n',
  "tests/also.test.ts": 'import { spawnSync } from "node:child_process";\n',
  "tests/named.test.ts":
    'import { spawnSync as run } from "bun";\nconst child = run(\n  ["true"],\n);\n',
  "tests/split.test.ts":
    '// import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";\nBun.spawn(\n  ["true"],\n);\n',
  "tests/default.test.ts": 'import bun from "bun";\nconst child = bun.spawnSync(["true"]);\n',
  "tests/global.test.ts": 'const child = globalThis.Bun.spawnSync(["true"]);\n',
  "tests/taken.test.ts": 'const { spawnSync } = Bun;\nconst child = spawnSync(["true"]);\n',
  "tests/budgeted.test.ts":
    'import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";\nBun.spawn(["true"]);\n',
  "tests/quoted.test.ts": "const text = 'Bun.spawnSync([\"true\"])';\n",
  "tests/shadow.test.ts":
    'import { spawnSync as run } from "bun";\nfunction check(run: () => string) {\n  return run();\n}\n',
  "tests/param.test.ts":
    "function check(Bun: { spawn: () => string }) {\n  return Bun.spawn();\n}\n",
  "tests/typeonly.test.ts":
    'import type { SPAWN_BUDGET_MS } from "./helpers/budget.ts";\nBun.spawnSync(["true"]);\n',
  "tests/inline.test.ts":
    'import { type SPAWN_BUDGET_MS } from "./helpers/budget.ts";\nBun.spawn(["true"]);\n',
  "tests/erased.test.ts": 'import type { ChildProcess } from "node:child_process";\n',
  "tests/bare.test.ts":
    'import { SPAWN_BUDGET_MS } from "./helpers/budget";\nBun.spawn(["true"]);\n',
  "tests/mapped.test.ts":
    'import { SPAWN_BUDGET_MS } from "./helpers/budget.js";\nBun.spawn(["true"]);\n',
  "tests/sub/nested.test.ts":
    'import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";\nBun.spawn(["true"]);\n',
  "tests/sub/deep.test.ts":
    'import { SPAWN_BUDGET_MS } from "../helpers/budget.ts";\nBun.spawn(["true"]);\n',
  "tests/loop1.test.ts": "var a = a;\na();\n",
  "tests/loop2.test.ts": "const { a } = a;\na();\n",
  "tests/loop3.test.ts": "const a = b;\nconst b = a;\na();\n",
  "tests/shared.test.ts":
    'import type { SpawnOptions as spawn } from "node:child_process";\nconst { spawn } = Bun;\nconsole.log(await spawn(["true"]).exited);\n',
  "tests/shared-inline.test.ts":
    'import { type SpawnOptions as spawn } from "node:child_process";\nconst { spawn } = Bun;\nspawn(["true"]);\n',
  "tests/shared-alias.test.ts":
    'import type { SpawnOptions as spawn } from "node:child_process";\nconst spawn = Bun.spawn;\nspawn(["true"]);\n',
  "tests/shared-after.test.ts":
    'const { spawn } = Bun;\nimport type { SpawnOptions as spawn } from "node:child_process";\nspawn(["true"]);\n',
  "tests/ambient.test.ts":
    'declare module "vendor" {\n  import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";\n}\nBun.spawn(["true"]);\n',
  "tests/ambient-type.test.ts":
    'declare module "vendor" {\n  import { type SPAWN_BUDGET_MS } from "./helpers/budget.ts";\n}\nBun.spawn(["true"]);\n',
  "tests/ambient-erased.test.ts":
    'declare module "vendor" {\n  import type { ChildProcess } from "node:child_process";\n}\n',
  "tests/declared.test.ts":
    '{\n  declare const Bun: typeof globalThis.Bun;\n  Bun.spawn(["true"]);\n}\n',
  "tests/declared-function.test.ts":
    'function check() {\n  declare const Bun: typeof globalThis.Bun;\n  return Bun.spawn(["true"]);\n}\n',
  "tests/declared-switch.test.ts":
    'switch (1) {\n  case 1:\n    declare const Bun: typeof globalThis.Bun;\n    Bun.spawn(["true"]);\n}\n',
  "tests/block-shadow.test.ts": "{\n  const Bun = { spawn: () => 1 };\n  Bun.spawn();\n}\n",
  "tests/declared-arm.test.ts":
    'if (1) declare const Bun: typeof globalThis.Bun;\nBun.spawn(["true"]);\n',
  "tests/helpers/cli.ts": 'export const child = Bun.spawn(["true"]);\n',
};

// The budget rule's refusal lines over those modules, in the index's order, each at the line its import or call starts on.
const BUDGET_LINES = [
  "packages/gateway/tests/planted.test.ts:1",
  "tests/also.test.ts:1",
  "tests/ambient-type.test.ts:4",
  "tests/ambient.test.ts:4",
  "tests/declared-arm.test.ts:2",
  "tests/declared-function.test.ts:3",
  "tests/declared-switch.test.ts:4",
  "tests/declared.test.ts:3",
  "tests/default.test.ts:2",
  "tests/global.test.ts:1",
  "tests/inline.test.ts:2",
  "tests/named.test.ts:2",
  "tests/planted.spec.ts:1",
  "tests/planted.test.ts:2",
  "tests/shared-after.test.ts:3",
  "tests/shared-alias.test.ts:3",
  "tests/shared-inline.test.ts:3",
  "tests/shared.test.ts:3",
  "tests/split.test.ts:2",
  "tests/sub/nested.test.ts:2",
  "tests/taken.test.ts:2",
  "tests/typeonly.test.ts:2",
].join("\n");

test("a test module reaching a spawn API by a binding, a same-named type import or any declare erased, without the budget helper's value import is refused by line, staged and tracked, in a member too; the helper, shadows, cycles and erasures pass", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  for (const [file, text] of Object.entries(BUDGET_MODULES)) {
    mkdirSync(dirname(join(tree.path, file)), { recursive: true });
    writeFileSync(join(tree.path, file), text);
    expect(run(["git", "add", "--force", "--", file], tree.path).exit).toBe(0);
  }
  const expected = { exit: 1, stdout: "", stderr: `${BUDGET_RULE}\n${BUDGET_LINES}\n` };

  expect(run(script(tree.path), tree.path)).toEqual(expected);
  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "planted"], tree.path).exit).toBe(0);
  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(expected);
});

// The Python denial shapes, each with whether it is refused; a call over two lines is named by its opening's line.
const PYTHON_SHAPES: readonly (readonly [string, boolean])[] = [
  ["    p.chmod(0)", true],
  ["    os.chmod(str(p), 0)", true],
  ['    os.chmod(p.parent / "x", 0o400)', true],
  ["    Path(p).chmod(0)", true],
  ["    p.chmod(0o100)", true],
  ["    p.chmod(0o111)", true],
  ["    p.chmod( mode=0o500 )", true],
  ["    p.chmod (0)", true],
  ["    p.chmod((0))", true],
  ["    p.chmod(0o_400)", true],
  ["    p.chmod(256)", true],
  ["    p.chmod(0o00400)", true],
  ["    os.chmod(p, 0, follow_symlinks=False)", true],
  ["    os.chmod(p,  # target (temporary)\n        0)", true],
  ["    os.chmod(\n        p, 0o400\n    )", true],
  ['    pytest.mark.skipif(is_root(), reason="root")', true],
  ["    pytest.mark.skipif(is_root())", true],
  ["    os.chmod(0, 0o644)", false],
  ["    p.chmod(0o0644)", false],
  ["    p.chmod(0o644)", false],
  ["    p.chmod(0o0700)", false],
  ["    os.chmod(p, 0o644, follow_symlinks=False)", false],
  ["    os.chmod(\n        p, 0o644\n    )", false],
  ["    p.chmod(stat.S_IRWXU)", false],
  ["    p.chmod(mode)", false],
  ["    # p.chmod(0)", false],
  ['    s = """\n    os.chmod(p, 0)  # )\n    """', false],
];

// The bun denial shapes; strings here, which neither parser reads as a call, so this file passes the hook itself.
const BUN_SHAPES: readonly (readonly [string, boolean])[] = [
  ["chmodSync(locked, 0o555);", true],
  ["chmodSync(join(a, b), 0);", true],
  ["chmodSync(p, (0));", true],
  ["chmodSync(p, 0o4_00);", true],
  ["chmodSync(p, 256);", true],
  ['chmodSync(p, "444");', true],
  ["chmodSync (p, 0);", true],
  ["chmodSync(p, // target (temporary)\n  0);", true],
  ["fchmodSync(fd, 0);", true],
  ["test.skipIf(isRoot());", true],
  ["test.skip(check() && root);", true],
  ["process.geteuid();", true],
  ["fs.chmod(p, 0, () => {});", true],
  ["fs.fchmod(fd, 0, () => {});", true],
  ["fs.lchmod(p, 0, function done() {});", true],
  ["fs.chmodSync(p, 0 as const);", true],
  ["fs.chmodSync(p, 0 satisfies number);", true],
  ["fs.chmodSync(p, (0 as number)!);", true],
  ["fs.chmodSync(p, <number>0);", true],
  ["fs.chmodSync?.(p, 0);", true],
  ['fs["chmodSync"](p, 0);', true],
  ["fs?.chmodSync(p, 0);", true],
  ['chmodSync(p, "0");', true],
  ["fs.chmod(p, 0, cb);", true],
  ["fs.fchmod(fd, 0, cb);", true],
  ["fs.lchmod(p, 0, cb);", true],
  ["fs.chmodSync!(p, 0);", true],
  ["(fs.chmodSync)(p, 0);", true],
  ["fs.chmodSync(p, `0`);", true],
  ['process["geteuid"]();', true],
  ["fs[`chmodSync`](p, 0);", true],
  ["process[`geteuid`]();", true],
  ['fs["chmodSync" as const](p, 0);', true],
  ["wrapper.chmod(0);", true],
  ["fs.chmodSync(p, -0);", true],
  ["fs.chmodSync(p, +0);", true],
  ['fs.chmodSync(p, +"600");', true],
  ['fs.chmodSync(p, +"0");', true],
  ["fs.chmodSync(p, +`600`);", true],
  ["fs.chmod(p, 0o755, cb);", false],
  ['chmodSync(p, "0o644");', false],
  ['chmodSync(p, "not-a-mode");', false],
  ["fs.chmod(p, MODE, cb);", false],
  [["fs.chmodSync(p, `$", "{m}`);"].join(""), false],
  ["fs.chmodSync(p, +0o755);", false],
  ['fs.chmodSync(p, +"400");', false],
  ["fs.chmodSync(p, +`400`);", false],
  ['fs.chmodSync(p, +"not-a-mode");', false],
  ["chmodSync(join(a, b), 0o700);", false],
  ["chmodSync(locked, 0o0644);", false],
  ['chmodSync("a, b(c", 0o644);', false],
  ["chmodSync(p, mode);", false],
  ["// chmodSync(p, 0);", false],
  ["const s = `chmodSync(p, 0)`;", false],
];

/** A planted file's text from its header lines and its calls, each refused or not, with the refused lines: the header's `refusedInHeader` and each refused call's opening line. */
function planted(
  header: readonly string[],
  refusedInHeader: readonly number[],
  calls: readonly (readonly [string, boolean])[],
): { readonly text: string; readonly refused: number[] } {
  const refused = [...refusedInHeader];
  let line = header.length + 1;
  for (const [text, isRefused] of calls) {
    if (isRefused) refused.push(line);
    line += text.split("\n").length;
  }

  return { text: [...header, ...calls.map(([text]) => text), ""].join("\n"), refused };
}

test("a denial pin under tests/, a member's too, a mode that removes rights, the effective uid or a root skip, is refused by file and line through each parser, staged and tracked; the reaper's files, a comment, a string and a kept mode pass", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const python = planted(
    ["import os", "", '@pytest.mark.skipif(os.geteuid() == 0, reason="root")', "def test_x(p):"],
    [3],
    PYTHON_SHAPES,
  );
  const bun = planted(["const x = 1;"], [], BUN_SHAPES);
  const files: Record<string, string> = {
    "packages/bench/tests/test_planted.py": "import os\n\np.chmod(0)\n",
    "packages/gateway/tests/planted.test.ts": "chmodSync(locked, 0);\n",
    "tests/test_planted.py": python.text,
    "tests/planted.test.ts": bun.text,
    "packages/bench/tests/helpers/scratch_common.py": "locked.chmod(0)\n",
    "tests/helpers/scratch-common.ts": "chmodSync(locked, 0);\n",
    "tests/clean.test.ts": "chmodSync(locked, 0o644);\n",
  };
  for (const [file, text] of Object.entries(files)) {
    mkdirSync(dirname(join(tree.path, file)), { recursive: true });
    writeFileSync(join(tree.path, file), text);
    expect(run(["git", "add", "--force", "--", file], tree.path).exit).toBe(0);
  }
  // In the index's order: the members' two files, then the bun file before the Python one.
  const lines = [
    "packages/bench/tests/test_planted.py:3",
    "packages/gateway/tests/planted.test.ts:1",
    ...bun.refused.map((line) => `tests/planted.test.ts:${line}`),
    ...python.refused.map((line) => `tests/test_planted.py:${line}`),
  ].join("\n");
  const expected = { exit: 1, stdout: "", stderr: `${DENIAL_RULE}\n${lines}\n` };

  expect(run(script(tree.path), tree.path)).toEqual(expected);
  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "planted"], tree.path).exit).toBe(0);
  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(expected);
});

test("a byte-order mark opens a module like CPython reads it: a pin behind it is refused at its line and a clean module behind it passes", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const files: Record<string, string> = {
    "tests/test_marked.py": "\uFEFFimport os\n\np.chmod(0)\n",
    "tests/test_clean.py": "\uFEFFimport os\n\np.chmod(0o644)\n",
  };
  for (const [file, text] of Object.entries(files)) {
    mkdirSync(dirname(join(tree.path, file)), { recursive: true });
    writeFileSync(join(tree.path, file), text);
    expect(run(["git", "add", "--force", "--", file], tree.path).exit).toBe(0);
  }
  const expected = { exit: 1, stdout: "", stderr: `${DENIAL_RULE}\ntests/test_marked.py:3\n` };

  expect(run(script(tree.path), tree.path)).toEqual(expected);
  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "marked"], tree.path).exit).toBe(0);
  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(expected);
});

/** A scratch repository holding one staged Python test module with a pin, for the Python scan's failure cases. */
function pinnedRepository(path: string): void {
  scratchRepository(path, []);
  const file = "tests/test_pinned.py";
  mkdirSync(dirname(join(path, file)), { recursive: true });
  writeFileSync(join(path, file), "import os\n\np.chmod(0)\n");
  expect(run(["git", "add", "--force", "--", file], path).exit).toBe(0);
}

test("uv missing from the path is said by place and kind, no stack and no path, and the hook refuses", () => {
  using tree = scratch("data-tiers");
  pinnedRepository(tree.path);
  // A path holding bun and git alone, so the hook's own spawns work and uv's does not.
  const bin = join(tree.path, "bin");
  mkdirSync(bin);
  symlinkSync(process.execPath, join(bin, "bun"));
  symlinkSync(Bun.which("git") ?? "git", join(bin, "git"));

  expect(run(script(tree.path), tree.path, { PATH: bin })).toEqual({
    exit: 1,
    stdout: "",
    stderr: "python scan: uv not found\n",
  });
});

test("an environment without the package makes the Python scan fail, and the hook refuses rather than reading the failure as no findings", () => {
  using tree = scratch("data-tiers");
  pinnedRepository(tree.path);

  const answer = run(script(tree.path), tree.path, {
    UV_PROJECT_ENVIRONMENT: join(tree.path, ".absent"),
  });

  expect([answer.exit, answer.stdout, answer.stderr.split("\n")[0]]).toEqual([
    1,
    "",
    "python scan: failed",
  ]);
});

test("a tracked file missing from the tree is named by its repository-relative path and the error's kind, never by the system's own words, which carry the absolute path", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const file = "tests/test_gone.py";
  mkdirSync(dirname(join(tree.path, file)), { recursive: true });
  writeFileSync(join(tree.path, file), "x = 1\n");
  expect(run(["git", "add", "--force", "--", file], tree.path).exit).toBe(0);
  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "gone"], tree.path).exit).toBe(0);
  rmSync(join(tree.path, file));

  expect(run(script(tree.path, "--tracked"), tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${file}: no such file or directory\n`,
  });
});

test("a work tree whose folder name ends in a space is listed at its own path: the blank is no whitespace to trim from git's answer", () => {
  using own = scratch("data-tiers");
  const tree = join(own.path, "tree ");
  mkdirSync(tree);
  scratchRepository(tree, [...ALLOWED, ...FORBIDDEN]);

  expect(run(script(tree), tree)).toEqual(refusalOf(FORBIDDEN));
});

test("a wrong argument or a second one exits 2 with the usage, and a git that cannot answer exits 1 with git's first line in both modes, or with its status when it said nothing, rather than a clean 0", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const usage = { exit: 2, stdout: "", stderr: "usage: pre-commit.mts [--tracked]\n" };
  const stubs = join(tree.path, "stubs");
  mkdirSync(stubs);
  writeFileSync(join(stubs, "git"), "#!/bin/sh\nexit 3\n", { mode: 0o755 });
  const silentGit = { PATH: `${stubs}:${process.env.PATH ?? ""}` };
  // GIT_DIR fails the first git call, the top-level read. GIT_INDEX_FILE at a file that is no index passes
  // that call and fails the listing itself, so a listing failure read as an empty listing shows. git
  // translates its prefix with the locale, so the shape is pinned under one, and the script forwards the
  // first line whatever its language.
  const noRepository = { GIT_DIR: join(tree.path, "nowhere"), LC_ALL: "C" };
  const noIndex = { GIT_INDEX_FILE: join(tree.path, ".gitignore"), LC_ALL: "C" };

  expect(run(script(tree.path, "--typo"), tree.path)).toEqual(usage);
  expect(run(script(tree.path, "--tracked", "--typo"), tree.path)).toEqual(usage);
  for (const args of [[], ["--tracked"]]) {
    // The contract is git's first stderr line, not its wording, which moves with git's version.
    for (const env of [noRepository, noIndex]) {
      const failed = run(script(tree.path, ...args), tree.path, env);
      expect(failed).toMatchObject({ exit: 1, stdout: "" });
      expect(failed.stderr).toMatch(/^(error|fatal): [^\n]+\n$/);
    }
    expect(run(script(tree.path, ...args), tree.path, silentGit)).toEqual({
      exit: 1,
      stdout: "",
      stderr: "git exited 3\n",
    });
  }
});
