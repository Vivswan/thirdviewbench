// One run of a bun script, read the way the Python side will read it: the exit code, the bytes of
// stdout, one stderr line; or the live child of one, for a run read while it goes, its stdout read
// up to a point. Shared by every script's test file.

import { join } from "node:path";

import { prepareScratchRoot } from "../../../../tests/helpers/scratch.ts";

const ROOT = join(import.meta.dir, "..", "..");

/** A child's environment; a variable set to undefined is left out of it. */
type Env = Readonly<Record<string, string | undefined>>;

/** What the Python side reads back from one run. */
export interface Run {
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
}

/** One run of the script and the whole of what the Python side will read back from it. */
export interface Case extends Run {
  /** The fact the case pins, in the test's name. */
  readonly name: string;

  /** The command line after the script. */
  readonly args: readonly string[];

  /** What stdin holds; /dev/null when absent. */
  readonly stdin?: string;

  /** Laid over the environment the test file gives its script. */
  readonly env?: Env;
}

/** How the script is started. */
export interface SpawnOptions {
  /** The script's whole environment, the test's own when absent. */
  readonly env?: Env;

  /** The directory the script runs in, the gateway member's root when absent; a relative positional resolves against it. */
  readonly cwd?: string;

  /** A shell command the script's stdout is piped into, so it writes into a real pipe. */
  readonly pipe?: string;

  /** A module bun loads before the script, relative to the gateway member's root: a plugin that serves the script another module. */
  readonly preload?: string;
}

/** How the script is run to its end: how it is started, and what stdin holds, closed after it; /dev/null when absent. */
export interface RunOptions extends SpawnOptions {
  readonly stdin?: string;
}

/** What a live child's stdout reader offers: a chunk, or the end. */
interface ChunkReader {
  read(): Promise<{ done: true } | { done: false; value: Uint8Array }>;
}

/** The command line: the script itself, or the script piped through a shell into `pipe`. Under pipefail the status is the last non-zero one along the pipe, so the script's own when `pipe` exits 0. */
function commandOf(script: string, args: readonly string[], options: SpawnOptions): string[] {
  const bun =
    options.preload === undefined ? ["bun"] : ["bun", "--preload", join(ROOT, options.preload)];
  if (options.pipe === undefined) return [...bun, script, ...args];

  return [
    "bash",
    "-o",
    "pipefail",
    "-c",
    `${bun.join(" ")} "${script}" "$@" | ${options.pipe}`,
    "bun",
    ...args,
  ];
}

function start<Stdin extends "pipe" | "ignore" | Buffer>(
  script: string,
  args: readonly string[],
  stdin: Stdin,
  options: SpawnOptions,
): Bun.Subprocess<Stdin, "pipe", "pipe"> {
  return Bun.spawn(commandOf(join(ROOT, script), args, options), {
    cwd: options.cwd ?? ROOT,
    // The run's scratch root as the child's temp dir, whatever environment the test gives it, so a folder the script makes there goes with the run.
    env: { TMPDIR: prepareScratchRoot(), ...(options.env ?? process.env) },
    stdin,
    stdout: "pipe",
    stderr: "pipe",
  });
}

/**
 * The whole of `stream` as UTF-8, every byte kept: Response.text() would drop a leading byte order
 * mark, and an exact-output pin must see one.
 */
export async function textOf(stream: ReadableStream<Uint8Array>): Promise<string> {
  return Buffer.from(await new Response(stream).arrayBuffer()).toString();
}

/** The stream's text up to the point `enough` first holds of it, or to its end, decoded as UTF-8 with every byte kept. */
export async function readUntil(
  reader: ChunkReader,
  enough: (text: string) => boolean,
): Promise<string> {
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  let text = "";
  while (!enough(text)) {
    const chunk = await reader.read();
    if (chunk.done) break;
    text += decoder.decode(chunk.value, { stream: true });
  }

  return text;
}

/**
 * Start `script` with `args`, from the gateway member's root unless `options.cwd` says otherwise, its stdin
 * left to the test.
 *
 * @param script - the script's path relative to the gateway member's root
 * @returns the child, its stdin, stdout and stderr all piped
 */
export function spawn(
  script: string,
  args: readonly string[],
  options: SpawnOptions = {},
): Bun.Subprocess<"pipe", "pipe", "pipe"> {
  return start(script, args, "pipe", options);
}

/**
 * Run `script` with `args` to its end, from the gateway member's root unless `options.cwd` says otherwise,
 * awaited rather than blocked on, so a server in the test's own process can answer it.
 *
 * @param script - the script's path relative to the gateway member's root
 * @returns the exit code and the whole of stdout and stderr, decoded as UTF-8
 */
export async function run(
  script: string,
  args: readonly string[],
  options: RunOptions = {},
): Promise<Run> {
  const stdin = options.stdin === undefined ? "ignore" : Buffer.from(options.stdin);
  const child = start(script, args, stdin, options);

  const [stdout, stderr, exitCode] = await Promise.all([
    textOf(child.stdout),
    textOf(child.stderr),
    child.exited,
  ]);

  return { exitCode, stdout, stderr };
}
