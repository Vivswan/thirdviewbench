// The ignore rules are asked of git with the index left out, so a tracked data/README.md is judged
// by the rules and not by its presence in the index. The hook runs in a scratch repository holding
// copies of the hook and the rules both, so a forbidden path has to be forced in there as it would
// be here, and nothing is staged in this checkout.

import { expect, test } from "bun:test";
import {
  copyFileSync,
  mkdirSync,
  mkdtempDisposableSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const SCRATCH_PREFIX = join(tmpdir(), "thirdviewbench-data-tiers-");
const HOOK = ".githooks/pre-commit";
const ALLOWED = [
  "data/README.md",
  "data/public/one.jsonl",
  "data/public/sources/s/trajectories/t/session.jsonl",
  "data/public/caf\u00e9.jsonl",
];
const FORBIDDEN = ["data/README-md", "data/private/one.jsonl"];
const IDENTITY = ["-c", "user.name=octocat", "-c", "user.email=octocat@example.com"];
const PASSED = { exit: 0, stdout: "", stderr: "" };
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
    name: "two paths forced past the rules among the allowed",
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

/** A scratch repository at `path` holding copies of the hook and the ignore rules, every allowed and forbidden path written, and `staged` forced into its index. */
function scratchRepository(path: string, staged: readonly string[]): void {
  expect(run(["git", "init", "-q"], path).exit).toBe(0);
  for (const file of [HOOK, ".gitignore"]) {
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
  "the hook judges the index from the top level whatever the working folder, staged and tracked alike: $name",
  ({ staged, refused }) => {
    using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
    scratchRepository(tree.path, staged);
    const hook = join(tree.path, HOOK);
    const below = join(tree.path, "data");
    const expected = refused.length === 0 ? PASSED : refusalOf(refused);

    expect(run([hook], below)).toEqual(expected);
    expect(run([hook, "--tracked"], below)).toEqual(expected);
  },
);

test("a commit that slipped past the hook is caught by the tracked mode, its change into a symlink by the staged one, and the staged deletion that undoes it passes both", () => {
  using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
  const [forced = ""] = FORBIDDEN.slice(1);
  scratchRepository(tree.path, [forced]);
  const hook = join(tree.path, HOOK);

  expect(run(["git", ...IDENTITY, "commit", "-q", "-m", "forced in"], tree.path).exit).toBe(0);
  expect(run([hook], tree.path)).toEqual(PASSED);
  expect(run([hook, "--tracked"], tree.path)).toEqual(refusalOf([forced]));

  rmSync(join(tree.path, forced));
  symlinkSync("elsewhere", join(tree.path, forced));
  expect(run(["git", "add", "--force", "--", forced], tree.path).exit).toBe(0);
  expect(run([hook], tree.path)).toEqual(refusalOf([forced]));

  expect(run(["git", "rm", "-q", "--force", "--", forced], tree.path).exit).toBe(0);
  expect(run([hook], tree.path)).toEqual(PASSED);
  expect(run([hook, "--tracked"], tree.path)).toEqual(PASSED);
});

test("a name under data/ with a newline in it is refused outright in both modes: split into lines it would read as two allowed paths", () => {
  using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
  scratchRepository(tree.path, []);
  const hook = join(tree.path, HOOK);
  const twoLines = "data/README.md\ndata/public/log";
  mkdirSync(dirname(join(tree.path, twoLines)), { recursive: true });
  writeFileSync(join(tree.path, twoLines), "hand-written\n");
  const refused = {
    exit: 1,
    stdout: "",
    stderr: "refused: a path under data/ carries a newline, which this check does not judge\n",
  };

  expect(run(["git", "add", "--force", "--", twoLines], tree.path).exit).toBe(0);
  expect(run([hook], tree.path)).toEqual(refused);
  expect(run([hook, "--tracked"], tree.path)).toEqual(refused);
});

test("a wrong argument or a second one exits 2 with the usage, and a git that cannot list exits with git's own status in both modes rather than a clean 0", () => {
  using tree = mkdtempDisposableSync(SCRATCH_PREFIX);
  scratchRepository(tree.path, []);
  const hook = join(tree.path, HOOK);
  const usage = { exit: 2, stdout: "", stderr: `usage: ${hook} [--tracked]\n` };
  // GIT_DIR fails the first git call, the top-level read. GIT_INDEX_FILE at a file that is no index passes
  // that call and fails the listing itself, so a listing failure swallowed on its way to the filter shows.
  const noRepository = { GIT_DIR: join(tree.path, "nowhere") };
  const noIndex = { GIT_INDEX_FILE: join(tree.path, ".gitignore") };

  expect(run([hook, "--typo"], tree.path)).toEqual(usage);
  expect(run([hook, "--tracked", "--typo"], tree.path)).toEqual(usage);
  for (const env of [noRepository, noIndex]) {
    for (const args of [[], ["--tracked"]]) {
      const failed = run([hook, ...args], tree.path, env);
      expect(failed).toMatchObject({ exit: 128, stdout: "" });
      expect(failed.stderr).toContain("fatal: ");
    }
  }
});
