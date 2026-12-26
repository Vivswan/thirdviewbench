// What the scratch helper and the reaper share, so the two cannot drift: how a run's root is named
// and told alive, and how one is removed. The pid as the creator spells it, within the range a pid
// can have, a liveness probe that reads only EPERM as alive beside a delivered signal, and a removal
// that first gives a folder back to its owner, since a test killed right after a chmod(0) leaves one
// no one may read.

import { chmodSync, lstatSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";

/** The pid as the creator spells it, ASCII digits with no leading zero, so no other name under the prefix is taken for a root. */
const PID = /^[1-9][0-9]*$/;

/** The largest pid there can be, pid_t being a signed 32-bit number: a suffix beyond it names no process, and Bun's process.kill refuses it. */
const PID_MAX = 2 ** 31 - 1;

/** Read, write and enter for the owner, what a folder needs to be emptied and removed. */
const OWNER_ALL = 0o700;

/** The pid `text` spells, or undefined when it is no canonical pid within the range. */
export function pidOf(text: string): number | undefined {
  if (!PID.test(text)) return undefined;
  const pid = Number(text);

  return pid <= PID_MAX ? pid : undefined;
}

/** Whether a process with `pid` exists: signal 0 is delivered to none and tells. EPERM alone, another user's live process, counts as alive among the errors. */
export function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error instanceof Error && "code" in error && error.code === "EPERM";
  }
}

/** Whether `path` is a symbolic link, read without following it. A path that is not there is no link. */
function isLink(path: string): boolean {
  try {
    return lstatSync(path).isSymbolicLink();
  } catch {
    return false;
  }
}

/** Give every folder under `path`, itself included, back to its owner to read, write and enter, as far as the owner may, so a removal reaches everything. A link is never followed, so nothing outside the tree is touched. */
function opened(path: string): void {
  if (isLink(path)) return;
  let below: string[];
  try {
    chmodSync(path, OWNER_ALL);
    below = readdirSync(path, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => join(path, entry.name));
  } catch {
    return;
  }
  for (const folder of below) opened(folder);
}

/** Remove `path` and everything under it, a folder no one may read included, and say nothing of what could not be removed. A link is left alone, its target untouched. */
export function removeTree(path: string): void {
  if (isLink(path)) return;
  opened(path);
  try {
    rmSync(path, { recursive: true, force: true });
  } catch {
    return;
  }
}
