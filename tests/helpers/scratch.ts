// One root for this test run under the OS temp dir, named by the process id: every scratch folder
// a test makes sits under it, and TMPDIR points there, so whatever a spawned script makes with the
// OS temp dir lands there too. The root is made on first use, or by the preload before the first
// test. The preload removes it after the last test, the handlers here on SIGINT and SIGTERM, a reaper
// process once this one is gone, whichever way, and the next run removes a root a killed run left, by
// its dead pid, so no test relies on the OS temp cleaner.

import { type Dirent, mkdirSync, mkdtempDisposableSync, readdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { alive, pidOf, removeTree } from "./scratch-common.ts";

/** A root's name: this prefix and the pid of the run that owns it. */
const PREFIX = "thirdviewbench-test-";

/** The OS temp dir as the run found it, read before TMPDIR is pointed at the root. */
const TEMP = tmpdir();

/** The script that removes the root once this process is gone, for an end no hook here sees: bun test's --bail exit, or a kill. */
const REAPER = join(import.meta.dir, "scratch-reaper.ts");

/** TMPDIR as the run found it, put back when the root goes. */
const GIVEN_TMPDIR = process.env.TMPDIR;

/** This run's root while it stands: undefined before it is made and once it is removed. */
let root: string | undefined;

/** The reaper of this run while the root stands, for an abrupt end alone, stopped when the root is removed here. */
let reaper: Bun.Subprocess<"ignore", "ignore", "ignore"> | undefined;

/** A scratch folder: its path, and its removal, by hand or at the end of a `using` scope. */
export type Scratch = ReturnType<typeof mkdtempDisposableSync>;

/** The pid a root's name carries, or undefined for any other entry of the temp dir: a link or a file under the prefix, which the Dirent tells without following, or a suffix no pid can be. */
function rootPid(entry: Dirent): number | undefined {
  if (!entry.isDirectory() || !entry.name.startsWith(PREFIX)) return undefined;

  return pidOf(entry.name.slice(PREFIX.length));
}

/** Remove the roots of runs whose process is gone, a killed run's among them, and a root of this pid, a dead run's since no live sibling has it. A live run's is left alone. */
function sweepStale(): void {
  for (const entry of readdirSync(TEMP, { withFileTypes: true })) {
    const pid = rootPid(entry);
    if (pid === undefined || (pid !== process.pid && alive(pid))) continue;
    removeTree(join(TEMP, entry.name));
  }
}

/** Stop the reaper, remove this run's root and everything under it, and put TMPDIR back. Nothing to do when no root stands. */
export function removeScratchRoot(): void {
  if (root === undefined) return;

  // SIGKILL, since a SIGTERM a parent ignores is handed down to the reaper and would leave it waiting on this process.
  reaper?.kill("SIGKILL");
  reaper = undefined;
  removeTree(root);
  root = undefined;
  if (GIVEN_TMPDIR === undefined) delete process.env.TMPDIR;
  else process.env.TMPDIR = GIVEN_TMPDIR;
}

/** The run's root, made on the first call: stale roots swept, the folder made and TMPDIR pointed at it. Later calls answer the path alone. */
export function prepareScratchRoot(): string {
  if (root !== undefined) return root;

  sweepStale();
  const made = join(TEMP, `${PREFIX}${process.pid}`);
  mkdirSync(made);
  process.env.TMPDIR = made;
  root = made;
  reaper = Bun.spawn(["bun", REAPER, String(process.pid), made], {
    stdin: "ignore",
    stdout: "ignore",
    stderr: "ignore",
    env: { ...process.env, TMPDIR: TEMP },
  });
  reaper.unref();

  return made;
}

/** A fresh folder under the root, named after `name`, removed when its `using` scope ends, however it ends. */
export function scratch(name: string): Scratch {
  return mkdtempDisposableSync(join(prepareScratchRoot(), `${name}-`));
}

// A signal ends the run with the root removed, where the preload's hook would not run.
for (const [signal, code] of [
  ["SIGINT", 130],
  ["SIGTERM", 143],
] as const) {
  process.once(signal, () => {
    removeScratchRoot();
    process.exit(code);
  });
}
