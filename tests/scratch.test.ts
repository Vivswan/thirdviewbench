// The scratch root's teardown seen from outside: a bun test run of a stand-in, given a temp dir of
// its own, leaves nothing in it however the run ends, a --bail exit and a SIGKILL included, which
// the reaper covers after the run, and a root a dead run left goes at the next run's start while a
// live run's stays.

import { expect, test } from "bun:test";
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

import { scratch } from "./helpers/scratch.ts";

const ROOT = join(import.meta.dir, "..");
const FAILING = "tests/helpers/standins/scratch-failing.ts";
const SLEEPING = "tests/helpers/standins/scratch-sleeping.ts";
const LOCKED = "tests/helpers/standins/scratch-locked.ts";
const PREFIX = "thirdviewbench-test-";

/** A suffix no pid can be, forty nines, which names no root and must survive a sweep. */
const BEYOND_ANY_PID = "9".repeat(40);

/** A bun test run of `standin` from the repository root with `flags`, its temp dir `area`. */
function runOf(
  standin: string,
  area: string,
  flags: readonly string[] = [],
): Bun.Subprocess<"ignore", "pipe", "pipe"> {
  // The ./ form: bun test reads a bare path as a name filter, which a file outside the test pattern never matches.
  return Bun.spawn(["bun", "test", ...flags, `./${standin}`], {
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

test("a run whose test fails leaves nothing: the stand-in saw its marker under the root, the run failed, and the temp dir is empty after it", async () => {
  using area = scratch("control");
  const [exit, stderr] = await ended(runOf(FAILING, area.path));

  expect([exit, stderr.includes(" 1 pass"), stderr.includes(" 1 fail")]).toEqual([1, true, true]);
  expect(readdirSync(area.path)).toEqual([]);
}, 30_000);

for (const [signal, code] of [
  ["SIGINT", 130],
  ["SIGTERM", 143],
  ["SIGKILL", 137],
] as const) {
  test(`a run ended by ${signal} while its root is in use leaves nothing: the temp dir is empty after it`, async () => {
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
  }, 30_000);
}

test("a --bail run, which bun test ends at the failure with no hook, leaves nothing: the temp dir empties once the run is gone", async () => {
  using area = scratch("control");
  const [exit, stderr] = await ended(runOf(FAILING, area.path, ["--bail"]));

  expect([exit, stderr.includes(" 1 fail")]).toEqual([1, true]);
  expect(await emptied(area.path)).toBe(true);
}, 30_000);

test("a root a dead run left goes at the next run's start, a live run's stays, and one named beyond any pid stays too", async () => {
  using area = scratch("control");
  const gone = Bun.spawn(["true"], { stdout: "ignore", stderr: "ignore" });
  await gone.exited;
  mkdirSync(join(area.path, `${PREFIX}${gone.pid}`));
  mkdirSync(join(area.path, `${PREFIX}${process.pid}`));
  mkdirSync(join(area.path, `${PREFIX}${BEYOND_ANY_PID}`));

  const [exit] = await ended(runOf(FAILING, area.path));

  expect(exit).toBe(1);
  expect(readdirSync(area.path).sort()).toEqual(
    [`${PREFIX}${process.pid}`, `${PREFIX}${BEYOND_ANY_PID}`].sort(),
  );
}, 30_000);

test.skipIf(!existsSync("/proc"))(
  "a completed run leaves no reaper: the run's removal stops it, since it is for an abrupt end alone",
  async () => {
    using area = scratch("control");
    const child = runOf(FAILING, area.path);
    const [exit] = await ended(child);

    expect([exit, reapersOf(child.pid)]).toEqual([1, []]);
  },
  30_000,
);

test.skipIf(!existsSync("/proc"))(
  "a parent that ignores SIGTERM hands that down, so the reaper is stopped with SIGKILL: no reaper is left and the temp dir is empty after the run",
  async () => {
    using area = scratch("control");
    // exec keeps bash's pid, so the run and its reaper are found by it.
    const child = Bun.spawn(["bash", "-c", `trap "" TERM; exec bun test ./${FAILING}`], {
      cwd: ROOT,
      env: { ...process.env, TMPDIR: area.path },
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
    });
    const [exit] = await ended(child);

    expect([exit, reapersOf(child.pid), readdirSync(area.path)]).toEqual([1, [], []]);
  },
  30_000,
);

test("a folder no one may read goes with the root and with a dead root: a test killed after a chmod(0) leaves one, and both removals give it back to its owner first", async () => {
  using area = scratch("control");
  const [exit] = await ended(runOf(LOCKED, area.path));
  expect([exit, readdirSync(area.path)]).toEqual([0, []]);

  const gone = Bun.spawn(["true"], { stdout: "ignore", stderr: "ignore" });
  await gone.exited;
  const locked = join(area.path, `${PREFIX}${gone.pid}`, "locked");
  mkdirSync(locked, { recursive: true });
  writeFileSync(join(locked, "inside"), "");
  chmodSync(locked, 0);
  const [again] = await ended(runOf(FAILING, area.path));

  expect([again, readdirSync(area.path)]).toEqual([1, []]);
}, 30_000);

test("a link under the prefix is left alone by the sweep and by the reaper, its target untouched: a dead-pid name that is a link is no root", async () => {
  using area = scratch("control");
  const gone = Bun.spawn(["true"], { stdout: "ignore", stderr: "ignore" });
  await gone.exited;
  const swept = join(area.path, "swept");
  mkdirSync(swept);
  const target = linkedTarget(area.path);
  const link = join(swept, `${PREFIX}${gone.pid}`);
  symlinkSync(target, link);
  const [exit] = await ended(runOf(FAILING, swept));
  expect([exit, lstatSync(link).isSymbolicLink(), readdirSync(swept), modesOf(target)]).toEqual([
    1,
    true,
    [`${PREFIX}${gone.pid}`],
    [0o755, 0o755],
  ]);

  const reaper = Bun.spawn(["bun", "tests/helpers/scratch-reaper.ts", String(gone.pid), link], {
    cwd: ROOT,
    stdout: "ignore",
    stderr: "ignore",
  });
  expect([await reaper.exited, lstatSync(link).isSymbolicLink(), modesOf(target)]).toEqual([
    0,
    true,
    [0o755, 0o755],
  ]);
}, 30_000);
