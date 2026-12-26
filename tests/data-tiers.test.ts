// The ignore rules are asked of git with the index left out, so a tracked data/README.md is judged
// by the rules and not by its presence in the index. The hook runs in a scratch repository holding
// copies of the shim, its script and the rules, so a forbidden path has to be forced in there as it
// would be here, and nothing is staged in this checkout.

import { expect, test } from "bun:test";
import { copyFileSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { scratch } from "./helpers/scratch.ts";

const ROOT = join(import.meta.dir, "..");
const SHIM = ".githooks/pre-commit";
const SCRIPT = ".githooks/pre-commit.mts";
const ALLOWED = [
  "data/README.md",
  "data/public/one.jsonl",
  "data/public/sources/s/sessions/0123456789ab.jsonl",
  "data/public/caf\u00e9.jsonl",
  "data/public/two\nlines.jsonl",
];
const FORBIDDEN = [
  "data/README-md",
  "data/README.md.old",
  "data/private/one.jsonl",
  "data/private/two\nlines.jsonl",
];
const FORCED = "data/private/one.jsonl";
const IDENTITY = ["-c", "user.name=octocat", "-c", "user.email=octocat@example.com"];
const PASSED = { exit: 0, stdout: "", stderr: "" };
// The raw call the planted file holds, joined so this file's own text does not hold it.
const PLANTED_CALL = ["mkdtemp", 'Sync(join(tmpdir(), "x-"))'].join("");
const SCRATCH_RULE =
  "refused: under tests/ a temp file or folder comes from tests/helpers/scratch.ts or pytest's tmp_path, never a raw call, found in:";
const RULES: Readonly<Record<string, Verdict>> = {
  "data/README.md": "seen",
  "data/public/x.jsonl": "seen",
  "data/private/x": "ignored",
  "data/personal/x": "ignored",
  "data/other/x": "ignored",
  "data/future.code-workspace/x": "ignored",
  "work/x": "ignored",
  "tests/data/audit/sessions/one.jsonl": "seen",
};
const CASES = [
  { name: "nothing staged", staged: [], refused: [] },
  { name: "the allowed paths, a nested one among them", staged: ALLOWED, refused: [] },
  {
    name: "four paths forced past the rules among the allowed",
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

/** Run `command` from `cwd` to its end, `env` laid over this process's own. */
function run(command: readonly string[], cwd: string, env: Record<string, string> = {}): Run {
  const child = Bun.spawnSync([...command], {
    cwd,
    env: { ...process.env, ...env },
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
  const rule = "refused: under data/ only data/public/ and data/README.md may be tracked, not:";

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

test("the ignore rules are read by git alone, so a rule moved, unanchored or dropped would drift silently: git sees data/public/ and data/README.md under data/, no other tier, no work/, and all of tests/data/", () => {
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
    const below = join(tree.path, "data");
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

/** A scratch repository at `path` holding copies of the shim, its script and the ignore rules, and no data folder, so a path named data itself can be made. */
function bareRepository(path: string): void {
  expect(run(["git", "init", "-q"], path).exit).toBe(0);
  for (const file of [SHIM, SCRIPT, ".gitignore"]) {
    mkdirSync(dirname(join(path, file)), { recursive: true });
    copyFileSync(join(ROOT, file), join(path, file));
  }
}

test("a regular file and a symlink named data itself are refused by the data rule, staged and tracked alike", () => {
  for (const kind of ["file", "link"] as const) {
    using tree = scratch("data-tiers");
    bareRepository(tree.path);
    if (kind === "file") writeFileSync(join(tree.path, "data"), "hand-written\n");
    else symlinkSync("elsewhere", join(tree.path, "data"));
    expect(run(["git", "add", "--force", "--", "data"], tree.path).exit).toBe(0);

    expect(run(script(tree.path), tree.path)).toEqual(refusalOf(["data"]));
    expect(run(["git", ...IDENTITY, "commit", "-q", "-m", kind], tree.path).exit).toBe(0);
    expect(run(script(tree.path, "--tracked"), tree.path)).toEqual(refusalOf(["data"]));
  }
});

test("a raw temp allocation planted under tests/ is refused by file and line, in a .js, a .ts and a .tsx file, staged and tracked alike, while the scratch helper's own and a data file holding the words pass", () => {
  using tree = scratch("data-tiers");
  scratchRepository(tree.path, []);
  const planted = ["tests/planted.test.js", "tests/planted.test.ts", "tests/planted.test.tsx"];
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
