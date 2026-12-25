// One run of a bun script, read the way the Python side will read it: the exit code, the bytes of
// stdout, one stderr line. Shared by every script's test file.

import { join } from "node:path";

const ROOT = join(import.meta.dir, "..", "..");

/** What the Python side reads back from one run. */
export interface Run {
  readonly exitCode: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

/** One run of the script and the whole of what the Python side will read back from it. */
export interface Case extends Run {
  readonly name: string;
  readonly args: readonly string[];
  readonly stdin?: string;
  readonly env?: Readonly<Record<string, string>>;
}

/**
 * Run `script` from the repository root with `args`, `stdin` when given, and `env` laid over the test's own.
 *
 * @param script - the script's path relative to the repository root
 * @returns the exit code and the whole of stdout and stderr, decoded as UTF-8
 */
export function run(
  script: string,
  args: readonly string[],
  stdin?: string,
  env?: Readonly<Record<string, string>>,
): Run {
  const child = Bun.spawnSync(["bun", script, ...args], {
    cwd: ROOT,
    env: { ...process.env, ...env },
    stdin: stdin === undefined ? "ignore" : Buffer.from(stdin),
    stdout: "pipe",
    stderr: "pipe",
  });

  return {
    exitCode: child.exitCode,
    stdout: child.stdout.toString(),
    stderr: child.stderr.toString(),
  };
}
