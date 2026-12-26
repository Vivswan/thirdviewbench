#!/usr/bin/env bun
// One implementation for the pre-commit hook, through the shim beside this file, and for the CI step,
// which runs it with --tracked. Bun's built-ins alone: a hook runs in a clone that may not have had
// its bun install yet.

import { readFileSync } from "node:fs";

const RULE = "refused: under data/ only data/public/ and data/README.md may be tracked, not:";
const SCRATCH_RULE =
  "refused: under tests/ a temp file or folder comes from tests/helpers/scratch.ts or pytest's tmp_path, never a raw call, found in:";
const USAGE = "usage: pre-commit.mts [--tracked]";
const STAGED = ["diff", "--cached", "--name-only", "-z", "--diff-filter=d", "--"];
const TRACKED = ["ls-files", "-z", "--"];

/** A raw temp allocation, in either language, which the scratch helpers alone may make. */
const RAW_TEMP =
  /\b(?:mkdtemp(?:DisposableSync|Sync)?|mkstemp|TemporaryDirectory|TemporaryFile|NamedTemporaryFile)\s*\(/;

/** The files under tests/ that may make a temp file or folder: the scratch helpers, the conftest and the reapers. */
const SCRATCH_OWNERS = new Set([
  "tests/helpers/scratch.ts",
  "tests/conftest.py",
  "tests/helpers/scratch_reaper.py",
  "tests/helpers/scratch-reaper.ts",
]);

/** The code files under tests/ the scratch rule reads, every extension bun test discovers and Python, not the data beside them. */
const CODE = /\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs|py)$/;

/** What git printed to stdout, or its first stderr line when it failed. */
type Answer = { readonly stdout: string } | { readonly failure: string };

/** Run git with `args`, from `cwd` when given. */
function git(args: readonly string[], cwd?: string): Answer {
  const child = Bun.spawnSync(["git", ...args], { cwd, stdout: "pipe", stderr: "pipe" });
  if (child.exitCode === 0) return { stdout: child.stdout.toString() };

  const [first = ""] = child.stderr.toString().split("\n");
  if (first !== "") return { failure: first };

  return { failure: `git exited ${child.exitCode}` };
}

/** Whether `path` may be tracked under data/. */
function allowed(path: string): boolean {
  return path.startsWith("data/public/") || path === "data/README.md";
}

/** The text of `path` as judged: the index's copy when staged, the work tree's when tracked, which CI checks out whole. */
function textOf(path: string, top: string, tracked: boolean): Answer {
  if (!tracked) return git(["show", `:${path}`], top);
  try {
    return { stdout: readFileSync(`${top}/${path}`, "utf8") };
  } catch (error) {
    return { failure: error instanceof Error ? error.message : String(error) };
  }
}

/** The lines of `path` holding a raw temp allocation, as path:line, none for a scratch owner or a data file, or why the text could not be read. */
function rawTemps(
  path: string,
  top: string,
  tracked: boolean,
): string[] | { readonly failure: string } {
  if (SCRATCH_OWNERS.has(path) || !CODE.test(path)) return [];
  const text = textOf(path, top, tracked);
  if ("failure" in text) return text;

  return text.stdout
    .split("\n")
    .flatMap((line, index) => (RAW_TEMP.test(line) ? [`${path}:${index + 1}`] : []));
}

/** The exit code, 0 clean, 1 refused or git failed, 2 usage, with the reason on stderr. */
function main(args: readonly string[]): number {
  const [mode, ...rest] = args;
  if (rest.length > 0 || (mode !== undefined && mode !== "--tracked")) {
    console.error(USAGE);
    return 2;
  }

  const top = git(["rev-parse", "--show-toplevel"]);
  if ("failure" in top) {
    console.error(top.failure);
    return 1;
  }

  // git ends the path with one newline. A blank at the end of the folder's own name is part of the path.
  const root = top.stdout.replace(/\n$/, "");
  const tracked = mode === "--tracked";
  const listed = git([...(tracked ? TRACKED : STAGED), "data", "tests"], root);
  if ("failure" in listed) {
    console.error(listed.failure);
    return 1;
  }

  // NUL-separated, so a newline inside a name is a character of the name, judged by the same rule.
  const paths = listed.stdout.split("\0").filter((path) => path !== "");
  // A file or a link named data itself falls under the rule too, as a path the data pathspec lists.
  const refused = paths.filter(
    (path) => (path === "data" || path.startsWith("data/")) && !allowed(path),
  );
  const raw: string[] = [];
  for (const path of paths.filter((path) => path.startsWith("tests/"))) {
    const found = rawTemps(path, root, tracked);
    if (!Array.isArray(found)) {
      console.error(found.failure);
      return 1;
    }
    raw.push(...found);
  }
  if (refused.length === 0 && raw.length === 0) return 0;

  const lines = [
    ...(refused.length === 0 ? [] : [RULE, ...refused]),
    ...(raw.length === 0 ? [] : [SCRATCH_RULE, ...raw]),
  ];
  console.error(lines.join("\n"));
  return 1;
}

process.exit(main(process.argv.slice(2)));
