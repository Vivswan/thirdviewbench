// The bootstrap's steps through stand-ins for every command, the probe among them, so no test runs
// uv, Playwright's installers or sudo: the order of the three steps, the Linux library step in each
// of its outcomes, a probe that fails, sudo's refusals of the installer itself told from the
// installer's own failure, and the skip elsewhere. The hooks step's read before its write is pinned
// over one list of stored values three ways: the stand-in answering git's bytes, live git over a
// scratch repository and a linked worktree of it, and the script itself, whose own read is the one
// judged, under a PATH of command stand-ins whose git answers the bytes. Two calls are live on Linux
// alone: ldd over the Chromium Playwright's public API names, which the image CI tests in can load,
// and that script run, with no ldd on its PATH.

import { expect, setDefaultTimeout, test } from "bun:test";
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright";

import {
  bootstrap,
  type HeldRun,
  missingLibraries,
  notFound,
  type Tools,
} from "../scripts/bootstrap.mts";
import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";
import { scratch } from "./helpers/scratch.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SCRIPT = join(ROOT, "scripts", "bootstrap.mts");
const EMIT = "uv run thirdviewbench contracts emit";
const INSTALL_BROWSER = "bun node_modules/.bin/playwright install chromium";
const INSTALL_LIBRARIES = "bun node_modules/.bin/playwright install-deps chromium";
const READ_ARGS = ["config", "-z", "--get", "core.hooksPath"];
const READ_HOOKS_PATH = `git ${READ_ARGS.join(" ")}`;
const HOOKS_PATH = "git config core.hooksPath .githooks";
const SUDO_TRUE = "sudo -n true";
const SUDO_INSTALL = `sudo -n -- ${process.execPath} node_modules/.bin/playwright install-deps chromium`;
const SUDO_INSTALL_SHOWN = "sudo -n -- bun node_modules/.bin/playwright install-deps chromium";
const HELD = " [stderr held]";
const READ_ALONE = [READ_HOOKS_PATH];
const HOOKS_STEP = [READ_HOOKS_PATH, HOOKS_PATH];
const IDENTITY = ["-c", "user.name=octocat", "-c", "user.email=octocat@example.com"];
const PRE_COMMIT = "#!/bin/sh\nexit 0\n";
const ABSENT = Buffer.alloc(0);
const EXACT = Buffer.from(".githooks\0");
const PROBE = `probe ${chromium.executablePath()}`;
const LACKING = ["libnss3.so", "libatk-1.0.so.0"];
const LOADS = "bootstrap: chromium loads, every system library found";
const LACKS = "bootstrap: chromium cannot load without libnss3.so, libatk-1.0.so.0";
const OPERATOR = "run once with privileges: bunx playwright install-deps chromium";
const NO_LDD = new Error('Executable not found in $PATH: "ldd"');
const NO_LDD_LINE = `bootstrap: the library probe failed: ${NO_LDD.message}`;
const UNREADABLE = new Error(`ldd: ${chromium.executablePath()}: No such file or directory`);
const INSTALLED: HeldRun = { code: 0, printed: true, stderr: "" };
const NO_SUDO: HeldRun = { code: 127, printed: false, stderr: "" };
const PASSWORD_REQUIRED: HeldRun = {
  code: 1,
  printed: false,
  stderr: "sudo: a password is required\n",
};
const NOT_ALLOWED: HeldRun = {
  code: 1,
  printed: false,
  stderr:
    "Sorry, user example is not allowed to execute '/usr/local/bin/bun node_modules/.bin/playwright install-deps chromium' as root on host.\n",
};
const APT_FAILED: HeldRun = {
  code: 100,
  printed: true,
  stderr: "Reading package lists...\nE: Unable to locate package libnss3\n",
};
const LDD_LACKING = [
  "\tlinux-vdso.so.1 (0x00007ffd1a2b3000)",
  "\tlibnss3.so => not found",
  "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f3c2a000000)",
  "\tlibatk-1.0.so.0 => not found",
  "\t/lib64/ld-linux-x86-64.so.2 (0x00007f3c2a400000)",
  "",
].join("\n");
const LDD_WHOLE = [
  "\tlinux-vdso.so.1 (0x00007ffd1a2b3000)",
  "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f3c2a000000)",
  "\t/lib64/ld-linux-x86-64.so.2 (0x00007f3c2a400000)",
  "",
].join("\n");

interface Case {
  /** The outcome, in a few words. */
  readonly name: string;

  /** The platform bootstrap is told it runs on. */
  readonly platform: NodeJS.Platform;

  /** Whether bootstrap is told it runs as root. */
  readonly root: boolean;

  /** What each probe answers, in order, an Error thrown; a probe past the last answer fails the case. */
  readonly probes: readonly (readonly string[] | Error)[];

  /** The exit code of each command run on the terminal that does not pass; every other such command passes. */
  readonly codes: Readonly<Record<string, number>>;

  /** What each command run with its stderr held gives back; every other such command installed. */
  readonly held: Readonly<Record<string, HeldRun>>;

  /** The stand-in git's answer to `git config -z --get core.hooksPath`: the stored value's bytes and one NUL, none when the key is absent. */
  readonly hooksPath: Buffer;

  /** The exit code, every command and probe in order, and every line bootstrap said. */
  readonly expected: {
    readonly exit: number;
    readonly ran: readonly string[];
    readonly said: readonly string[];
  };
}

/** A value under core.hooksPath and what the hooks step does with it. */
interface Stored {
  /** The value, in a few words. */
  readonly name: string;

  /** The value as stored, undefined when the key is absent. */
  readonly value: string | undefined;

  /** What `git config -z --get core.hooksPath` prints for it: the value's bytes and one NUL, none when absent. */
  readonly printed: Buffer;

  /** The hooks step's commands in order: the read alone, or the read and the one write. */
  readonly step: readonly string[];
}

interface HooksCase extends Stored {
  /** The tree bootstrap runs in: the main repository, or a linked worktree of it. */
  readonly tree: "main" | "linked";
}

const STORED: Stored[] = [
  { name: "the key absent", value: undefined, printed: ABSENT, step: HOOKS_STEP },
  { name: "the exact value", value: ".githooks", printed: EXACT, step: READ_ALONE },
  {
    name: "another path",
    value: "elsewhere/hooks",
    printed: Buffer.from("elsewhere/hooks\0"),
    step: HOOKS_STEP,
  },
  {
    name: "an inner LF",
    value: ".githooks\n",
    printed: Buffer.from(".githooks\n\0"),
    step: HOOKS_STEP,
  },
  {
    name: "a trailing space",
    value: ".githooks ",
    printed: Buffer.from(".githooks \0"),
    step: HOOKS_STEP,
  },
  {
    name: "a trailing CR",
    value: ".githooks\r",
    printed: Buffer.from(".githooks\r\0"),
    step: HOOKS_STEP,
  },
  {
    name: "a leading BOM",
    value: "\uFEFF.githooks",
    printed: Buffer.from("\uFEFF.githooks\0"),
    step: HOOKS_STEP,
  },
];

const CASES: Case[] = [
  {
    name: "Linux with every library present: the three steps in order, the one passing line, exit 0",
    platform: "linux",
    root: false,
    probes: [[]],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: { exit: 0, ran: [EMIT, INSTALL_BROWSER, PROBE, ...HOOKS_STEP], said: [LOADS] },
  },
  {
    name: "Linux lacking libraries, sudo without a password: the installer under sudo -n as the one call, the re-probe, exit 0",
    platform: "linux",
    root: false,
    probes: [LACKING, []],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 0,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, PROBE, ...HOOKS_STEP],
      said: [LOADS],
    },
  },
  {
    name: "Linux where a command-restricted sudo denies true yet allows the installer: no preliminary check, the installer runs, exit 0",
    platform: "linux",
    root: false,
    probes: [LACKING, []],
    codes: {},
    held: { [SUDO_TRUE]: PASSWORD_REQUIRED, [SUDO_INSTALL]: INSTALLED },
    hooksPath: ABSENT,
    expected: {
      exit: 0,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, PROBE, ...HOOKS_STEP],
      said: [LOADS],
    },
  },
  {
    name: "Linux lacking libraries, as root: the installer once with no sudo asked, exit 0",
    platform: "linux",
    root: true,
    probes: [LACKING, []],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 0,
      ran: [EMIT, INSTALL_BROWSER, PROBE, INSTALL_LIBRARIES, PROBE, ...HOOKS_STEP],
      said: [LOADS],
    },
  },
  {
    name: "Linux where sudo wants a password for the installer: the one line naming the libraries and the command, the hooks path still set, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING],
    codes: {},
    held: { [SUDO_INSTALL]: PASSWORD_REQUIRED },
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, ...HOOKS_STEP],
      said: [`${LACKS}; ${OPERATOR}`],
    },
  },
  {
    name: "Linux where sudo refuses the installer outright: the same one line, never sudo's argv, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING],
    codes: {},
    held: { [SUDO_INSTALL]: NOT_ALLOWED },
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, ...HOOKS_STEP],
      said: [`${LACKS}; ${OPERATOR}`],
    },
  },
  {
    name: "Linux with no sudo at all: the same one line, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING],
    codes: {},
    held: { [SUDO_INSTALL]: NO_SUDO },
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, ...HOOKS_STEP],
      said: [`${LACKS}; ${OPERATOR}`],
    },
  },
  {
    name: "Linux where sudo granted and the installer itself failed: named as bun with its code and last complaint, no re-probe, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING],
    codes: {},
    held: { [SUDO_INSTALL]: APT_FAILED },
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, ...HOOKS_STEP],
      said: [`bootstrap: ${SUDO_INSTALL_SHOWN} exited 100: E: Unable to locate package libnss3`],
    },
  },
  {
    name: "Linux where a library is still missing after the installer: named, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING, ["libnss3.so"]],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, PROBE, ...HOOKS_STEP],
      said: [`bootstrap: chromium still cannot load without libnss3.so after ${INSTALL_LIBRARIES}`],
    },
  },
  {
    name: "Linux where the probe finds no ldd: one line, no trace, the hooks path still set, exit 1",
    platform: "linux",
    root: false,
    probes: [NO_LDD],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: { exit: 1, ran: [EMIT, INSTALL_BROWSER, PROBE, ...HOOKS_STEP], said: [NO_LDD_LINE] },
  },
  {
    name: "Linux where ldd cannot read the executable: one line naming Playwright's own path alone, exit 1",
    platform: "linux",
    root: false,
    probes: [UNREADABLE],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, ...HOOKS_STEP],
      said: [`bootstrap: the library probe failed: ${UNREADABLE.message}`],
    },
  },
  {
    name: "Linux where the second probe fails after the installer: one line, the hooks path still set, exit 1",
    platform: "linux",
    root: false,
    probes: [LACKING, NO_LDD],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, SUDO_INSTALL + HELD, PROBE, ...HOOKS_STEP],
      said: [NO_LDD_LINE],
    },
  },
  {
    name: "Linux where the browser install failed: no probe, the hooks path still set, exit 1",
    platform: "linux",
    root: false,
    probes: [],
    codes: { [INSTALL_BROWSER]: 7 },
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, ...HOOKS_STEP],
      said: [`bootstrap: ${INSTALL_BROWSER} exited 7`],
    },
  },
  {
    name: "Linux where the emit failed: the browser step and the hooks path still run, exit 1",
    platform: "linux",
    root: false,
    probes: [[]],
    codes: { [EMIT]: 2 },
    held: {},
    hooksPath: ABSENT,
    expected: {
      exit: 1,
      ran: [EMIT, INSTALL_BROWSER, PROBE, ...HOOKS_STEP],
      said: [`bootstrap: ${EMIT} exited 2`, LOADS],
    },
  },
  {
    name: "macOS: no probe, no sudo, no installer, exit 0",
    platform: "darwin",
    root: false,
    probes: [],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: { exit: 0, ran: [EMIT, INSTALL_BROWSER, ...HOOKS_STEP], said: [] },
  },
  {
    name: "Windows: no probe, no sudo, no installer, exit 0",
    platform: "win32",
    root: false,
    probes: [],
    codes: {},
    held: {},
    hooksPath: ABSENT,
    expected: { exit: 0, ran: [EMIT, INSTALL_BROWSER, ...HOOKS_STEP], said: [] },
  },
  ...STORED.map(
    (stored): Case => ({
      name: `macOS with core.hooksPath ${stored.name}: the hooks step over the stand-in's bytes, exit 0`,
      platform: "darwin",
      root: false,
      probes: [],
      codes: {},
      held: {},
      hooksPath: stored.printed,
      expected: { exit: 0, ran: [EMIT, INSTALL_BROWSER, ...stored.step], said: [] },
    }),
  ),
];

const HOOKS_CASES: HooksCase[] = (["main", "linked"] as const).flatMap((tree) =>
  STORED.map((stored) => ({ ...stored, tree })),
);

/** The tools of `c` as stand-ins, recording every command and probe into `ran` and every line into `said`. */
function standIn(c: Case, ran: string[], said: string[]): Tools {
  const answers = [...c.probes];
  const held = async (argv: readonly string[]): Promise<HeldRun> => {
    const command = argv.join(" ");
    ran.push(command + HELD);
    return c.held[command] ?? INSTALLED;
  };

  return {
    run: async (argv) => {
      const command = argv.join(" ");
      ran.push(command);
      return c.codes[command] ?? 0;
    },
    runHeld: held,
    read: async (argv) => {
      ran.push(argv.join(" "));
      return c.hooksPath;
    },
    missing: async (executable) => {
      ran.push(`probe ${executable}`);
      const answer = answers.shift();
      if (answer === undefined) throw new Error("probed once more than the case answers");
      if (answer instanceof Error) throw answer;
      return [...answer];
    },
    platform: c.platform,
    root: c.root,
    say: (line) => {
      said.push(line);
    },
  };
}

/** `name` as an executable under `folder`: appends its name and arguments to `record`, runs `body`, exits 0. */
function standInCommand(folder: string, name: string, record: string, body = ""): void {
  const path = join(folder, name);
  writeFileSync(path, `#!/bin/sh\nprintf '%s\\n' "${name} $*" >> "${record}"\n${body}exit 0\n`);
  chmodSync(path, 0o755);
}

/** git as an executable under `folder`: appends its arguments to `record` and answers `-z --get core.hooksPath` with the bytes of the file `answer`. */
function standInGit(folder: string, record: string, answer: string): void {
  standInCommand(
    folder,
    "git",
    record,
    `[ "$*" = "${READ_ARGS.join(" ")}" ] && /bin/cat "${answer}"\n`,
  );
}

/** git with `args` run in `cwd` to its end, the machine's own global and system config left out, so a core.hooksPath set there never stands in for the scratch repository's; the exit code and the bytes of its stdout. */
function git(args: readonly string[], cwd: string): { exit: number; stdout: Buffer } {
  const child = Bun.spawnSync(["git", ...args], {
    cwd,
    env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" },
    stdout: "pipe",
    stderr: "pipe",
  });

  // A signal death has no exit code, and counts as a failure here.
  return { exit: child.exitCode ?? 1, stdout: child.stdout };
}

/** A scratch repository at `main` holding a committed pre-commit hook under .githooks, a linked worktree of it at `linked`, and `value` under core.hooksPath in its config, absent when undefined. */
function scratchRepository(main: string, linked: string, value: string | undefined): void {
  const steps = [
    ["init", "-q", "-b", "main"],
    ["add", "--", ".githooks/pre-commit"],
    [...IDENTITY, "commit", "-q", "-m", "first"],
    ["worktree", "add", "-q", "--detach", linked],
  ];
  if (value !== undefined) steps.push(["config", "core.hooksPath", value]);

  mkdirSync(join(main, ".githooks"), { recursive: true });
  writeFileSync(join(main, ".githooks", "pre-commit"), PRE_COMMIT, { mode: 0o755 });
  for (const args of steps) expect(git(args, main).exit).toBe(0);
}

/** Tools whose git runs live in `cwd` and whose every other command passes untouched, recording each command into `ran` and every line into `said`. */
function gitIn(cwd: string, ran: string[], said: string[]): Tools {
  return {
    run: async (argv) => {
      ran.push(argv.join(" "));
      return argv[0] === "git" ? git(argv.slice(1), cwd).exit : 0;
    },
    runHeld: async () => INSTALLED,
    read: async (argv) => {
      ran.push(argv.join(" "));
      return argv[0] === "git" ? git(argv.slice(1), cwd).stdout : ABSENT;
    },
    missing: async () => [],
    // macOS, so the browser step is its install alone and the hooks step follows it at once.
    platform: "darwin",
    root: false,
    say: (line) => {
      said.push(line);
    },
  };
}

test.each(CASES)("$name", async (c) => {
  const ran: string[] = [];
  const said: string[] = [];

  const exit = await bootstrap(standIn(c, ran, said));
  const observed: Case["expected"] = { exit, ran, said };

  expect(observed).toEqual(c.expected);
});

test.each(HOOKS_CASES)(
  "the hooks step compares core.hooksPath's bytes before writing it, since a linked worktree's write lands in the main repository's config and a decode would pass a value git cannot find: from the $tree tree, $name",
  async (c) => {
    using tree = scratch("bootstrap-hooks");
    const main = join(tree.path, "main");
    const linked = join(tree.path, "linked");
    const cwd = c.tree === "main" ? main : linked;
    scratchRepository(main, linked, c.value);
    // The hand-written bytes the stand-ins answer are what git prints for the stored value.
    expect(git(READ_ARGS, main).stdout).toEqual(c.printed);
    const config = join(main, ".git", "config");
    const before = readFileSync(config);
    const ran: string[] = [];
    const said: string[] = [];

    const exit = await bootstrap(gitIn(cwd, ran, said));
    const touched = !readFileSync(config).equals(before);
    const seen = [main, linked].map((at) => git(READ_ARGS, at).stdout);
    const hook = git(["hook", "run", "pre-commit"], cwd).exit;

    expect({ exit, ran, said, touched, seen, hook }).toEqual({
      exit: 0,
      ran: [EMIT, INSTALL_BROWSER, ...c.step],
      said: [],
      touched: c.value !== ".githooks",
      seen: [EXACT, EXACT],
      hook: 0,
    });
  },
);

test("ldd's own 'not found' form is an external fact: a probe reading it wrong would pass a browser that cannot load", () => {
  expect([notFound(LDD_LACKING), notFound(LDD_WHOLE), notFound("")]).toEqual([LACKING, [], []]);
});

test.if(process.platform === "linux")(
  "the live probe, on Linux alone: the Chromium Playwright names loads on this machine, as the render tests need, and a file ldd cannot read is refused, never passed",
  async () => {
    expect(await missingLibraries(chromium.executablePath())).toEqual([]);
    await expect(missingLibraries("/nonexistent/chrome")).rejects.toThrow(/^ldd: /);
  },
);

test.if(process.platform === "linux")(
  "through the script itself with a uv stand-in whose interpreter lacks the execute bit: the spawn's EACCES is the emit step's exit 126 in the step's own line, the browser and hooks steps still run, exit 1",
  async () => {
    const [stored] = STORED;
    if (stored === undefined) throw new Error("no stored value to run the hooks step with");
    using tree = scratch("bootstrap");
    const record = join(tree.path, "record");
    const answer = join(tree.path, "answer");
    const interpreter = join(tree.path, "interpreter");
    writeFileSync(answer, stored.printed);
    writeFileSync(interpreter, "#!/bin/sh\nexit 0\n", { mode: 0o644 });
    writeFileSync(join(tree.path, "uv"), `#!${interpreter}\n`, { mode: 0o755 });
    standInCommand(tree.path, "bun", record);
    standInGit(tree.path, record, answer);

    const child = Bun.spawn([process.execPath, SCRIPT], {
      cwd: ROOT,
      env: { ...process.env, PATH: tree.path },
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
    });
    const [stdout, stderr, exit] = await Promise.all([
      new Response(child.stdout).text(),
      new Response(child.stderr).text(),
      child.exited,
    ]);
    const ran = readFileSync(record, "utf8")
      .split("\n")
      .filter((line) => line !== "");

    expect({ exit, stdout, stderr, ran }).toEqual({
      exit: 1,
      stdout: `bootstrap: ${EMIT} exited 126\n${NO_LDD_LINE}\n`,
      stderr: "",
      ran: [INSTALL_BROWSER, ...stored.step],
    });
  },
);

test.if(process.platform === "linux").each(STORED)(
  "through the script itself under a PATH of stand-ins and no ldd, so its own read is the one judged, with core.hooksPath $name: the probe's one line on stdout, nothing on stderr, the hooks step's commands, exit 1",
  async (stored) => {
    using tree = scratch("bootstrap");
    const record = join(tree.path, "record");
    const answer = join(tree.path, "answer");
    writeFileSync(answer, stored.printed);
    for (const name of ["uv", "bun"]) standInCommand(tree.path, name, record);
    standInGit(tree.path, record, answer);

    const child = Bun.spawn([process.execPath, SCRIPT], {
      cwd: ROOT,
      env: { ...process.env, PATH: tree.path },
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
    });
    const [stdout, stderr, exit] = await Promise.all([
      new Response(child.stdout).text(),
      new Response(child.stderr).text(),
      child.exited,
    ]);
    const ran = readFileSync(record, "utf8")
      .split("\n")
      .filter((line) => line !== "");

    expect({ exit, stdout, stderr, ran }).toEqual({
      exit: 1,
      stdout: `${NO_LDD_LINE}\n`,
      stderr: "",
      ran: [EMIT, INSTALL_BROWSER, ...stored.step],
    });
  },
);
