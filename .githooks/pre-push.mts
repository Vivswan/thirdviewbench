#!/usr/bin/env bun
// The pre-push hook, through the shim beside this file: the public tree's shape guard over every
// ref the push publishes, then the user's local script when one sits at the one place named below,
// under the user's configuration folder and outside any checkout, never committed. That file
// holds the user's local rules, so this tree names its place alone, and no file there is
// no finding. Either refusing refuses the push, and so does a run that fails, since a hook that
// could not judge never passes. Git gives the hook the remote's name and URL as arguments and one
// line per ref on stdin, the local ref and commit and the remote's: the guard runs once per line
// with the commits as --tip and --known, a deleted ref has no run, so a push of deletions alone
// runs no guard, and no stdin at all, a hand invocation, judges HEAD alone; the local script gets
// the arguments and the lines as given, and neither is printed here.
// The place is XDG's configuration folder, $HOME/.config when the variable is unset or empty, as
// the base directory specification reads it. Bun's built-ins alone, as the pre-commit hook.

import { lstatSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const GUARD = "scripts/public-guard.mts";
const CONFIG = process.env.XDG_CONFIG_HOME || join(homedir(), ".config");
const LOCAL = join(CONFIG, "thirdviewbench", "pre-push.mts");
const ZEROS = /^0+$/;

/** Whether anything sits at `path`: only nothing there is absent, so a file that cannot be read or run is still tried and refuses. */
function present(path: string): boolean {
  try {
    lstatSync(path);
    return true;
  } catch (error) {
    const code = error instanceof Error && "code" in error ? error.code : undefined;
    return code !== "ENOENT" && code !== "ENOTDIR";
  }
}

/** Why `script`, run under this hook's own bun with `args` and `stdin`, its output the hook's own, did not pass: its exit code or its signal; undefined when it did. */
function failureOf(script: string, args: readonly string[], stdin: string): string | undefined {
  const child = Bun.spawnSync([process.execPath, script, ...args], {
    cwd: ROOT,
    stdin: Buffer.from(stdin),
    stdout: "inherit",
    stderr: "inherit",
  });
  if (child.success) return undefined;

  return child.exitCode === null ? `signal ${child.signalCode}` : `exit ${child.exitCode}`;
}

/** The guard's arguments for each ref line of `lines` that publishes a commit, a deleted ref left out, so deletions alone run no guard; no stdin at all, a hand invocation, judges HEAD alone. */
function guardRuns(lines: string): string[][] {
  if (lines.trim() === "") return [[]];

  const runs: string[][] = [];
  for (const line of lines.split("\n")) {
    const [, local = "", , remote = ""] = line.split(" ");
    if (local !== "" && !ZEROS.test(local)) runs.push(["--tip", local, "--known", remote]);
  }

  return runs;
}

/** The exit code: 0 when the guard over every line and the local script, if present, passed, else 1 with one line naming which refused. */
async function main(args: readonly string[]): Promise<number> {
  const lines = await Bun.stdin.text();
  for (const run of guardRuns(lines)) {
    const guard = failureOf(join(ROOT, GUARD), run, "");
    if (guard !== undefined) {
      console.error(`pre-push: ${GUARD} refused the push (${guard})`);
      return 1;
    }
  }

  if (!present(LOCAL)) return 0;

  const local = failureOf(LOCAL, args, lines);
  if (local !== undefined) {
    console.error(`pre-push: the local script refused the push (${local})`);
    return 1;
  }

  return 0;
}

process.exit(await main(process.argv.slice(2)));
