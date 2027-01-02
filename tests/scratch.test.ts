// The scratch root's teardown seen from outside, three cases, and the link guard a sweep never
// reaches: a bun test run of a stand-in, given a temp dir of its own, leaves nothing in it however
// the run ends, a SIGKILL included, which the reaper covers after the run, and a root a dead run
// left goes at the next run's start while a live run's stays. The reaper handed a link is read on
// the reaper itself, since both sweeps drop a link before the removal.

import { expect, setDefaultTimeout, test } from "bun:test";
import {
  chmodSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";
import { scratch } from "./helpers/scratch.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const FAILING = "tests/helpers/standins/scratch-failing.ts";
const SLEEPING = "tests/helpers/standins/scratch-sleeping.ts";
const PREFIX = "thirdviewbench-test-";
const BEYOND_ANY_PID = "9".repeat(40);

/** A bun test run of `standin` from the repository root, its temp dir `area`. */
function runOf(standin: string, area: string): Bun.Subprocess<"ignore", "pipe", "pipe"> {
  // The ./ form: bun test reads a bare path as a name filter, which a file outside the test pattern never matches.
  return Bun.spawn(["bun", "test", `./${standin}`], {
    cwd: ROOT,
    env: { ...process.env, TMPDIR: area },
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
}

/** The child's exit code and stderr once it ends, the child killed first if the wait fails. */
async function ended(child: Bun.Subprocess<"ignore", "pipe", "pipe">): Promise<[number, string]> {
  try {
    return await Promise.all([child.exited, new Response(child.stderr).text()]);
  } finally {
    if (child.exitCode === null) child.kill();
  }
}

/** Whether `area` empties within a few seconds, the time the reaper takes to see the run gone. */
async function emptied(area: string): Promise<boolean> {
  for (let waited = 0; waited < 5_000; waited += 50) {
    if (readdirSync(area).length === 0) return true;
    await Bun.sleep(50);
  }

  return false;
}

/** Wait until the child's root under `area` holds the stand-in's marker, so the signal lands while the root is in use. */
async function markerOf(area: string, pid: number): Promise<boolean> {
  const marker = join(area, `${PREFIX}${pid}`, "worker-left");
  for (let waited = 0; waited < 20_000; waited += 50) {
    if (existsSync(marker)) return true;
    await Bun.sleep(50);
  }

  return false;
}

/** The reaper processes started for the run with `pid`, read from the process table under /proc. */
function reapersOf(pid: number): number[] {
  const found: number[] = [];
  for (const name of readdirSync("/proc")) {
    if (!/^[0-9]+$/.test(name)) continue;
    let line: string;
    try {
      line = readFileSync(join("/proc", name, "cmdline"), "utf8");
    } catch {
      continue;
    }
    const args = line.split("\0");
    if (args.some((a) => a.endsWith("scratch-reaper.ts")) && args.includes(String(pid))) {
      found.push(Number(name));
    }
  }

  return found;
}

/** The pid of a process that has ended, for a root no live run owns. */
async function deadPid(): Promise<number> {
  const gone = Bun.spawn(["true"], { stdout: "ignore", stderr: "ignore" });
  await gone.exited;

  return gone.pid;
}

/** A folder outside any root, with a folder inside, both at mode 755, for a link under the prefix to point at. */
function linkedTarget(area: string): string {
  const target = join(area, "target");
  mkdirSync(join(target, "inside"), { recursive: true });
  chmodSync(target, 0o755);
  chmodSync(join(target, "inside"), 0o755);

  return target;
}

/** The permission bits of `target` and its inner folder. */
function modesOf(target: string): number[] {
  return [target, join(target, "inside")].map((path) => statSync(path).mode & 0o777);
}

test("a run whose test fails leaves nothing and no reaper: the stand-in saw its marker under the root, the run failed, the temp dir is empty after it, and the release stopped the reaper, which is for an abrupt end alone", async () => {
  using area = scratch("control");
  const child = runOf(FAILING, area.path);
  const [exit, stderr] = await ended(child);

  expect([exit, stderr.includes(" 1 pass"), stderr.includes(" 1 fail")]).toEqual([1, true, true]);
  expect(readdirSync(area.path)).toEqual([]);
  // The process table is read from /proc; on a system without one the reaper's end goes unread.
  if (existsSync("/proc")) expect(reapersOf(child.pid)).toEqual([]);
});

for (const [signal, code] of [
  ["SIGINT", 130],
  ["SIGTERM", 143],
  ["SIGKILL", 137],
] as const) {
  test(`a run ended by ${signal} while its root is in use leaves nothing: the temp dir is empty after it, by the run's own handler or by the reaper after a kill`, async () => {
    using area = scratch("control");
    const child = runOf(SLEEPING, area.path);
    let signalled = false;
    try {
      expect(await markerOf(area.path, child.pid)).toBe(true);
      child.kill(signal);
      signalled = true;
    } finally {
      if (!signalled) child.kill();
    }

    expect((await ended(child))[0]).toBe(code);
    expect(await emptied(area.path)).toBe(true);
  });
}

test("a root a dead run left goes at the next run's start, a folder no one may read inside it included; a live run's, one named beyond any pid and a dead-pid name that is a link stay, the link's target untouched", async () => {
  using area = scratch("swept");
  const locked = join(area.path, `${PREFIX}${await deadPid()}`, "locked");
  mkdirSync(locked, { recursive: true });
  writeFileSync(join(locked, "inside"), "");
  chmodSync(locked, 0);
  mkdirSync(join(area.path, `${PREFIX}${process.pid}`));
  mkdirSync(join(area.path, `${PREFIX}${BEYOND_ANY_PID}`));
  using outside = scratch("target");
  const target = linkedTarget(outside.path);
  const linkName = `${PREFIX}${await deadPid()}`;
  const link = join(area.path, linkName);
  symlinkSync(target, link);

  const [exit] = await ended(runOf(FAILING, area.path));

  expect(exit).toBe(1);
  expect(readdirSync(area.path).sort()).toEqual(
    [`${PREFIX}${process.pid}`, `${PREFIX}${BEYOND_ANY_PID}`, linkName].sort(),
  );
  expect([lstatSync(link).isSymbolicLink(), modesOf(target)]).toEqual([true, [0o755, 0o755]]);
});

test("the reaper given a link leaves it and its target alone: the link, the target and the target's modes stay as they were; the sweeps drop a link before the removal, so only the reaper reaches this guard", async () => {
  using area = scratch("target");
  const target = linkedTarget(area.path);
  const link = join(area.path, "link");
  symlinkSync(target, link);

  const reaper = Bun.spawn(
    ["bun", "tests/helpers/scratch-reaper.ts", String(await deadPid()), link],
    { cwd: ROOT, stdout: "ignore", stderr: "ignore" },
  );

  expect([await reaper.exited, lstatSync(link).isSymbolicLink(), modesOf(target)]).toEqual([
    0,
    true,
    [0o755, 0o755],
  ]);
});
