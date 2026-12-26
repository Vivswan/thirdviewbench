#!/usr/bin/env bun
// One implementation for the pre-commit hook, through the shim beside this file, and for the CI step,
// which runs it with --tracked. Bun's built-ins alone: a hook runs in a clone that may not have had
// its bun install yet.

const RULE = "refused: under data/ only data/public/ and data/README.md may be tracked, not:";
const USAGE = "usage: pre-commit.mts [--tracked]";
const STAGED = ["diff", "--cached", "--name-only", "-z", "--diff-filter=d", "--", "data"];
const TRACKED = ["ls-files", "-z", "--", "data"];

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
  const listed = git(mode === "--tracked" ? TRACKED : STAGED, top.stdout.replace(/\n$/, ""));
  if ("failure" in listed) {
    console.error(listed.failure);
    return 1;
  }

  // NUL-separated, so a newline inside a name is a character of the name, judged by the same rule.
  const refused = listed.stdout.split("\0").filter((path) => path !== "" && !allowed(path));
  if (refused.length === 0) return 0;

  console.error([RULE, ...refused].join("\n"));
  return 1;
}

process.exit(main(process.argv.slice(2)));
