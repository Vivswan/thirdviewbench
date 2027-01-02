#!/usr/bin/env bun
// The bootstrap of a clone, three steps in order: the record schemas into the gateway's generated/, Playwright's
// Chromium build into its cache, the hooks path. On Linux the browser step then asks ldd whether
// that Chromium can load, its lines read as Playwright's own ldd parser reads them, and installs
// the system libraries it lacks where no password is needed: as root directly, else under sudo -n
// on the installer itself, the one call that is also the privilege test. sudo refuses with its
// message on stderr before the installer printed anything, while the installer announces itself
// on stdout before it can fail, so a failed run with nothing on stdout is sudo's refusal and takes
// the operator's line, and any other failed run is the installer's own. The emit runs first and
// the hooks path last, both whatever the browser step did, and the exit is 1 whatever steps
// failed, several in one run included, so an incomplete bootstrap is never silent.

import { join } from "node:path";
import { chromium } from "playwright";

const ROOT = join(import.meta.dir, "..");
const EMIT = ["uv", "run", "thirdviewbench", "contracts", "emit"];
const INSTALL_BROWSER = ["bun", "node_modules/.bin/playwright", "install", "chromium"];
const PLAYWRIGHT_INSTALL_DEPS = ["node_modules/.bin/playwright", "install-deps", "chromium"];
const INSTALL_LIBRARIES = ["bun", ...PLAYWRIGHT_INSTALL_DEPS];
const SUDO_INSTALL_LIBRARIES = ["sudo", "-n", "--", "bun", ...PLAYWRIGHT_INSTALL_DEPS];
const HOOKS_DIR = ".githooks";
const HOOKS_DIR_Z = Buffer.from(`${HOOKS_DIR}\0`);
const READ_HOOKS_PATH = ["git", "config", "-z", "--get", "core.hooksPath"];
const HOOKS_PATH = ["git", "config", "core.hooksPath", HOOKS_DIR];
const OPERATOR_COMMAND = "bunx playwright install-deps chromium";
const LOADS = "bootstrap: chromium loads, every system library found";
const NOT_FOUND = /^\s*(\S+)\s*=>\s*not found\s*$/;

/** A command's run with its stderr held back: the exit code, whether anything reached stdout, and that stderr. */
export interface HeldRun {
  readonly code: number;
  readonly printed: boolean;
  readonly stderr: string;
}

/** What bootstrap reaches out to, so a test stands in for each and no real command runs. */
export interface Tools {
  /** Runs `argv` from the repository root on this process's terminal; its exit code, 127 when the command is not there and 126 when it cannot be run, as a shell reports them. */
  readonly run: (argv: readonly string[]) => Promise<number>;

  /** Runs `argv` the same way with its stdout passed through and its stderr held back, so sudo's refusal is read and not shown; the exit code, whether it printed, and that stderr. */
  readonly runHeld: (argv: readonly string[]) => Promise<HeldRun>;

  /** Runs `argv` the same way with its stdout captured as bytes, so a value is read whole and not shown; those bytes, none when the command is not there or cannot be run. */
  readonly read: (argv: readonly string[]) => Promise<Uint8Array>;

  /** The libraries the Chromium at `executable` cannot load, none when it loads; rejects when it cannot tell. */
  readonly missing: (executable: string) => Promise<string[]>;

  /** The platform, since only Linux needs system packages for Playwright's Chromium. */
  readonly platform: NodeJS.Platform;

  /** Whether the process is root's, which installs the libraries with no sudo. */
  readonly root: boolean;

  /** Where bootstrap's own lines go. */
  readonly say: (line: string) => void;
}

/** How the installer ended: the libraries installed, sudo refusing to run it, or a failure of its own already said. */
type Installed = "installed" | "refused" | "failed";

/** The libraries ldd's `text` reports as not found, in ldd's order. */
export function notFound(text: string): string[] {
  return text.split("\n").flatMap((line) => {
    const library = NOT_FOUND.exec(line)?.[1];
    return library === undefined ? [] : [library];
  });
}

/**
 * The libraries the Chromium at `executable` cannot load, by ldd, its lines read as Playwright's own ldd parser reads them.
 *
 * @throws {Error} the spawn of ldd failed, ldd not on PATH among the causes, or ldd could not read the file, with ldd's own first line
 */
export async function missingLibraries(executable: string): Promise<string[]> {
  const ldd = Bun.spawn(["ldd", executable], { stdout: "pipe", stderr: "pipe" });
  const [report, complaint] = await Promise.all([
    new Response(ldd.stdout).text(),
    new Response(ldd.stderr).text(),
  ]);
  const code = await ldd.exited;
  const missing = notFound(report);

  // ldd exits 1 over a file it cannot read, which must never pass as a browser with every library.
  if (code !== 0 && missing.length === 0) {
    const [first = ""] = complaint.split("\n");
    throw new Error(first === "" ? `ldd exited ${code}` : first);
  }

  return missing;
}

/** The exit a shell reports for a command it could not start: 127 when it is not there, which the spawn reports as ENOENT, and 126 when it is there and cannot be run, which the spawn reports as EACCES. */
type NotStarted = 126 | 127;

/** The child `start` spawns, or the shell's exit for a command the spawn could not start, ENOENT as 127 and EACCES as 126; any other failure of the spawn is thrown. */
function spawned<Child>(start: () => Child): Child | NotStarted {
  try {
    return start();
  } catch (error) {
    if (error instanceof Error && "code" in error) {
      if (error.code === "ENOENT") return 127;
      if (error.code === "EACCES") return 126;
    }

    throw error;
  }
}

/** Runs `argv` from the repository root on this process's terminal; its exit code, 127 when the command is not there and 126 when it cannot be run, as a shell reports them. */
async function onTerminal(argv: readonly string[]): Promise<number> {
  const child = spawned(() =>
    Bun.spawn([...argv], { cwd: ROOT, stdin: "inherit", stdout: "inherit", stderr: "inherit" }),
  );
  if (typeof child === "number") return child;

  return await child.exited;
}

/** `stream` written through to this process's stdout as it arrives; whether anything arrived. */
async function passedThrough(stream: ReadableStream<Uint8Array>): Promise<boolean> {
  let printed = false;
  for await (const chunk of stream) {
    process.stdout.write(chunk);
    printed = true;
  }

  return printed;
}

/** Runs `argv` from the repository root, stdin on this process's terminal, stdout passed through and stderr held back; the exit code, 127 when the command is not there and 126 when it cannot be run, whether it printed, and that stderr. */
async function onTerminalHeld(argv: readonly string[]): Promise<HeldRun> {
  const child = spawned(() =>
    Bun.spawn([...argv], { cwd: ROOT, stdin: "inherit", stdout: "pipe", stderr: "pipe" }),
  );
  if (typeof child === "number") return { code: child, printed: false, stderr: "" };

  const [printed, stderr, code] = await Promise.all([
    passedThrough(child.stdout),
    new Response(child.stderr).text(),
    child.exited,
  ]);

  return { code, printed, stderr };
}

/** Runs `argv` from the repository root, stdin and stderr on this process's terminal, stdout captured as bytes; those bytes, none when the command is not there or cannot be run. */
async function onTerminalRead(argv: readonly string[]): Promise<Uint8Array> {
  const child = spawned(() =>
    Bun.spawn([...argv], { cwd: ROOT, stdin: "inherit", stdout: "pipe", stderr: "inherit" }),
  );
  if (typeof child === "number") return new Uint8Array();

  const [output] = await Promise.all([new Response(child.stdout).bytes(), child.exited]);

  return output;
}

/** The last non-empty line of `text`, or the empty string. */
function lastLine(text: string): string {
  return (
    text
      .split("\n")
      .filter((line) => line !== "")
      .at(-1) ?? ""
  );
}

/** Runs `argv` and names it with its exit code when it failed; whether it passed. */
async function passed(tools: Tools, argv: readonly string[]): Promise<boolean> {
  const code = await tools.run(argv);
  if (code !== 0) tools.say(`bootstrap: ${argv.join(" ")} exited ${code}`);

  return code === 0;
}

/** The libraries missing by one probe, or undefined once the probe's failure is said in one line. */
async function missingOrSaid(tools: Tools, executable: string): Promise<string[] | undefined> {
  try {
    return await tools.missing(executable);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    tools.say(`bootstrap: the library probe failed: ${reason}`);
    return undefined;
  }
}

/** The installer where no password is needed: as root directly, else under sudo -n, the one call that is also the privilege test. */
async function installLibraries(tools: Tools): Promise<Installed> {
  if (tools.root) return (await passed(tools, INSTALL_LIBRARIES)) ? "installed" : "failed";

  // sudo resets PATH, so the bun running this script is executed by its path and shown as bun.
  const elevated = ["sudo", "-n", "--", process.execPath, ...PLAYWRIGHT_INSTALL_DEPS];
  const { code, printed, stderr } = await tools.runHeld(elevated);
  if (code === 0) return "installed";
  if (!printed) return "refused";

  const complaint = lastLine(stderr);
  const suffix = complaint === "" ? "" : `: ${complaint}`;
  tools.say(`bootstrap: ${SUDO_INSTALL_LIBRARIES.join(" ")} exited ${code}${suffix}`);
  return "failed";
}

/** The library step: Chromium's system libraries present, or installed where no password is needed; whether it loads now. */
async function librariesPresent(tools: Tools): Promise<boolean> {
  // The full build's libraries are a superset of the headless shell's, the one a headless launch
  // runs, and Playwright's public API locates the full build alone.
  const executable = chromium.executablePath();
  const missing = await missingOrSaid(tools, executable);
  if (missing === undefined) return false;
  if (missing.length === 0) {
    tools.say(LOADS);
    return true;
  }

  const installed = await installLibraries(tools);
  if (installed === "refused") {
    tools.say(
      `bootstrap: chromium cannot load without ${missing.join(", ")}; run once with privileges: ${OPERATOR_COMMAND}`,
    );
    return false;
  }
  if (installed === "failed") return false;

  const still = await missingOrSaid(tools, executable);
  if (still === undefined) return false;
  if (still.length > 0) {
    tools.say(
      `bootstrap: chromium still cannot load without ${still.join(", ")} after ${INSTALL_LIBRARIES.join(" ")}`,
    );
    return false;
  }

  tools.say(LOADS);
  return true;
}

/** The browser step: Playwright's Chromium in its cache and, on Linux, its system libraries; whether both hold. */
async function browserReady(tools: Tools): Promise<boolean> {
  if (!(await passed(tools, INSTALL_BROWSER))) return false;
  if (tools.platform !== "linux") return true;

  return librariesPresent(tools);
}

/** The hooks step: core.hooksPath at .githooks, written only when it is not there already; whether it holds now. */
async function hooksPathSet(tools: Tools): Promise<boolean> {
  // A linked worktree's write lands in the main repository's config, so the key is set once.
  // The -z form prints the value's bytes and one NUL, transforming nothing, where a decode would.
  const output = await tools.read(READ_HOOKS_PATH);
  if (HOOKS_DIR_Z.equals(output)) return true;

  return passed(tools, HOOKS_PATH);
}

/** The exit code of a bootstrap through `tools`: 0 when every step passed, else 1 with each failed step named. */
export async function bootstrap(tools: Tools): Promise<number> {
  const emitted = await passed(tools, EMIT);
  const browser = await browserReady(tools);
  const hooked = await hooksPathSet(tools);

  return emitted && browser && hooked ? 0 : 1;
}

if (import.meta.main) {
  process.exit(
    await bootstrap({
      run: onTerminal,
      runHeld: onTerminalHeld,
      read: onTerminalRead,
      missing: missingLibraries,
      platform: process.platform,
      root: process.getuid?.() === 0,
      say: console.log,
    }),
  );
}
