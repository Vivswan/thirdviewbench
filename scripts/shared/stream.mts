// The JSON Lines streams the scripts share: the lines of a file or of stdin as they arrive,
// the items of any source until the reader leaves, and the records written to stdout one line at a
// time until the reader leaves, a record carrying a lone surrogate refused rather than written. A
// script's own line parse and its error class stay with the script.

import { closeSync, createReadStream, openSync } from "node:fs";
import { createInterface } from "node:readline";
import type { Readable } from "node:stream";

const ABORTED = Symbol("aborted");

/** The reader closed stdout, so the run ends quietly: nothing more to write, nothing to report. */
export class ReaderGone extends Error {}

/** What a refused record's failure says, the runner's line and the sessions worker's turn before it. */
export const ILL_FORMED_RECORD = "the record carries an ill-formed string, a lone surrogate";

/** Thrown by writeRecord for a record carrying a lone surrogate, which no worker may write to stdout, since the escape JSON.stringify makes of it is one a strict JSON reader refuses. */
export class IllFormedRecord extends Error {
  constructor() {
    super(ILL_FORMED_RECORD);
  }
}

/** One line of the input with its 1-based number, which a refusal names. */
export interface Line {
  readonly number: number;
  readonly text: string;
}

/** Where the source's pull stands: none in flight, one in flight, or none to come, the source having ended on its own. */
type Pull = "idle" | "pending" | "exhausted";

/** The first line of `text`, whatever its line ending, LF, CRLF or a lone CR: the one line a failure's message is. */
export function firstLine(text: string): string {
  const [first = text] = text.split(/\r\n|\r|\n/);

  return first;
}

/**
 * `value` as one JSON line, or undefined when a string in it, a key included, is not well formed.
 * JSON.stringify writes a lone surrogate as an escape the Python side's reader refuses, so the
 * replacer, which sees every key and every string value, asks the platform's own isWellFormed of
 * each on the way, and a line that would carry one is never made.
 */
export function wellFormedJson(value: unknown): string | undefined {
  let wellFormed = true;
  const line = JSON.stringify(value, (key: string, item: unknown) => {
    if (!key.isWellFormed() || (typeof item === "string" && !item.isWellFormed())) {
      wellFormed = false;
    }
    return item;
  });

  return wellFormed ? line : undefined;
}

/** An error's code, the one part of a failure of the OS the stderr line carries, "unknown" for an error without one. */
export function errorCode(error: unknown): string {
  return error instanceof Error && "code" in error ? String(error.code) : "unknown";
}

/**
 * The lines of `input`, each as it arrives, until the input ends, fails, or `signal` aborts. A final
 * newline closes the last line rather than opening an empty one. The input is released once it ends,
 * the consumer stops, or the signal aborts: the line reader is closed and the stream destroyed, so a
 * caller holding stdin open does not hold the process.
 *
 * @param signal - aborted, the reader yields nothing more and releases the input; already aborted, it yields nothing
 * @throws the input's own error, its code on it, once the lines read before it are out
 */
export async function* linesOf(input: Readable, signal: AbortSignal): AsyncGenerator<Line> {
  const lines = createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY });
  const release = (): void => {
    lines.close();
    input.destroy();
  };
  signal.addEventListener("abort", release, { once: true });

  // Node's readline iterator does not forward the input's error, so it is taken here: the reader
  // closes, the loop ends on the lines already read, and the error is thrown after them.
  let failure: unknown;
  input.once("error", (error) => {
    failure = error;
    lines.close();
  });

  let number = 0;
  try {
    if (signal.aborted) return;

    for await (const text of lines) {
      if (signal.aborted) return;

      number += 1;
      yield { number, text };
    }
  } finally {
    signal.removeEventListener("abort", release);
    release();
  }

  if (failure !== undefined) throw failure;
}

/** The file at `path` as a stream over a descriptor opened here, and closed again should the stream not take it. */
function openFile(path: string): Readable {
  const fd = openSync(path, "r");
  try {
    return createReadStream("", { fd });
  } catch (error) {
    closeSync(fd);
    throw error;
  }
}

/**
 * The lines of the file at `path`, or of stdin, through `linesOf`. The file is opened here, before a
 * line is read, so what the OS refuses (a missing file, a trailing slash on one) is refused with its
 * code for every script alike.
 *
 * @param path - the file, or "-" for stdin
 * @param signal - as for `linesOf`; already aborted, nothing is opened
 * @throws the open's error, its code on it, or the input's as `linesOf` throws it
 */
export async function* readLines(path: string, signal: AbortSignal): AsyncGenerator<Line> {
  if (signal.aborted) return;

  const input = path === "-" ? process.stdin : openFile(path);
  yield* linesOf(input, signal);
}

/**
 * The items of `source` until it ends or `signal` aborts. After an abort nothing is pulled again. A
 * pull in flight cannot be cancelled, so it is left to the source and no longer waited on. Each pull
 * listens for the abort on its own, from before it starts until it settles: a source aborting inside
 * its own pull is heard, and a finished item is not kept reachable by the run.
 *
 * @param signal - undefined, the source is iterated as `for await` would, never aborted
 */
export async function* until<T>(
  source: Iterable<T> | AsyncIterable<T>,
  signal: AbortSignal | undefined,
): AsyncGenerator<T> {
  if (signal === undefined) return yield* source;

  const iterator =
    Symbol.asyncIterator in source ? source[Symbol.asyncIterator]() : source[Symbol.iterator]();
  let pull: Pull = "idle";

  try {
    while (!signal.aborted) {
      pull = "pending";
      const next = await new Promise<IteratorResult<T> | typeof ABORTED>((resolve, reject) => {
        const onAbort = (): void => resolve(ABORTED);
        signal.addEventListener("abort", onAbort, { once: true });
        new Promise<IteratorResult<T>>((pulled) => pulled(iterator.next()))
          .finally(() => {
            pull = "idle";
            signal.removeEventListener("abort", onAbort);
          })
          .then(resolve, reject);
      });
      if (next === ABORTED) return;

      if (next.done === true) {
        pull = "exhausted";
        return;
      }

      yield next.value;
    }
  } finally {
    // The source's own return runs on an early exit only, as for await has it: awaited, unless a pull
    // is still pending, behind which it would queue, so then it is only started.
    if (pull === "pending") void Promise.resolve(iterator.return?.()).catch(() => undefined);
    else if (pull === "idle") await iterator.return?.();
  }
}

/**
 * The controller a script's streams end on once the reader closes stdout. A reader that leaves early
 * breaks the pipe, and bun reports the EPIPE after the write that met it, as the write's own error and
 * as a stdout event. The event aborts the controller, and any other stdout error is thrown.
 */
export function readerDeparture(): AbortController {
  const departure = new AbortController();
  process.stdout.on("error", (error: unknown) => {
    if (errorCode(error) !== "EPIPE") throw error;
    departure.abort();
  });

  return departure;
}

/**
 * Write `line` and a newline to stdout and wait until stdout has taken it, so a slow reader paces
 * the run.
 *
 * @throws {ReaderGone} the reader has closed stdout
 */
async function writeLine(line: string): Promise<void> {
  if (!process.stdout.writable) throw new ReaderGone();

  try {
    await new Promise<void>((resolve, reject) => {
      process.stdout.write(`${line}\n`, (error) => {
        if (error) reject(error);
        else resolve();
      });
    });
  } catch (error) {
    if (errorCode(error) === "EPIPE") throw new ReaderGone();
    throw error;
  }
}

/**
 * `record` as one JSON line on stdout, through writeLine, the one way a worker writes a record there:
 * one carrying a lone surrogate is refused here, so no worker's stdout carries a line a strict JSON
 * reader refuses.
 *
 * @throws {IllFormedRecord} a string in `record`, a key included, is not well formed
 * @throws {ReaderGone} the reader has closed stdout
 */
export async function writeRecord(record: unknown): Promise<void> {
  const line = wellFormedJson(record);
  if (line === undefined) throw new IllFormedRecord();
  await writeLine(line);
}
