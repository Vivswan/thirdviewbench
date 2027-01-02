// The JSON Lines streams the scripts share: the lines of a file or of stdin as they arrive,
// the items of any source until the reader leaves, and the records written to stdout one line at a
// time until the reader leaves, a record carrying a lone surrogate refused rather than written. A
// script's own line parse and its error class stay with the script.

import { closeSync, createReadStream, openSync } from "node:fs";
import type { Readable } from "node:stream";
import { OS_WORDS } from "../../generated/os_words.ts";

const ABORTED = Symbol("aborted");

/** The reader closed stdout, so the run ends quietly: nothing more to write, nothing to report. */
export class ReaderGone extends Error {}

/** What a refused record's failure says, the runner's line and the sessions worker's turn before it. */
export const ILL_FORMED_RECORD = "the record carries an ill-formed string, a lone surrogate";

/** Thrown by writeRecord for a record carrying a lone surrogate, which no worker may write to stdout, since the escape JSON.stringify makes of it is one a strict JSON reader refuses. */
class IllFormedRecord extends Error {
  constructor() {
    super(ILL_FORMED_RECORD);
  }
}

/** What a refused record's failure says when its line would not read back as one JSON line. */
export const UNFRAMED_RECORD = "the record is no one JSON line";

/** Thrown by writeRecord for a record whose line would not read back as one JSON line: a value kept as written that spans lines or does not parse, which no worker may write to stdout. */
export class UnframedRecord extends Error {
  constructor() {
    super(UNFRAMED_RECORD);
  }
}

/** A value a record carries as the JSON text it was read from, verbatim: a number past 2^53 and an object's integer-like keys in their written order, which no JS value holds whole; with the strings it decodes to, for the well-formedness check. */
export class AsWritten {
  constructor(
    readonly text: string,
    readonly strings: readonly string[],
  ) {}
}

/** One line of the input with its 1-based number, which a refusal names. */
export interface Line {
  readonly number: number;
  readonly text: string;
}

/** Where the source's pull stands: none in flight, one in flight, or none to come, the source having ended on its own. */
type Pull = "idle" | "pending" | "exhausted";

/** Every string `value` would write, the keys included, and for a value kept as written the strings it decodes to. */
function stringsOf(value: unknown): string[] {
  if (value instanceof AsWritten) return [...value.strings];
  if (typeof value === "string") return [value];
  if (Array.isArray(value)) return value.flatMap(stringsOf);
  if (typeof value !== "object" || value === null) return [];

  return Object.entries(value).flatMap(([key, item]) => [key, ...stringsOf(item)]);
}

/** `value` as JSON.stringify writes it, but a value kept as written is its text verbatim: a scalar and a string are JSON.stringify's own, an array and an object are walked here, a member with no value left out as JSON.stringify leaves it. */
function jsonOf(value: unknown): string {
  if (value instanceof AsWritten) return value.text;
  if (Array.isArray(value)) return `[${value.map(jsonOf).join(",")}]`;
  if (typeof value !== "object" || value === null) return JSON.stringify(value) ?? "null";

  const members = Object.entries(value).filter(([, item]) => item !== undefined);
  return `{${members.map(([key, item]) => `${JSON.stringify(key)}:${jsonOf(item)}`).join(",")}}`;
}

/**
 * `value` as one JSON line, or undefined when a string in it, a key included, is not well formed.
 * JSON.stringify writes a lone surrogate as an escape the Python side's reader refuses, so every
 * string the line would carry is asked the platform's own isWellFormed first, and a line that
 * would carry one is never made.
 */
export function wellFormedJson(value: unknown): string | undefined {
  return stringsOf(value).every((text) => text.isWellFormed()) ? jsonOf(value) : undefined;
}

/** Whether `line` reads back as one JSON line: no line break in it, and a text JSON.parse takes, which only a value kept as written can fail. */
function framed(line: string): boolean {
  if (line.includes("\n") || line.includes("\r")) return false;

  try {
    JSON.parse(line);
    return true;
  } catch {
    return false;
  }
}

/**
 * `value` as the one JSON line writeRecord writes, checked as a reader takes it back.
 *
 * @throws {IllFormedRecord} a string in `value`, a key included, is not well formed
 * @throws {UnframedRecord} the line would not read back as one JSON line
 */
export function recordLine(value: unknown): string {
  const line = wellFormedJson(value);
  if (line === undefined) throw new IllFormedRecord();
  if (!framed(line)) throw new UnframedRecord();

  return line;
}

/** An error's code, by which this module tells one failure of the OS from another, "unknown" for an error without one; a line says the kind through osWords, never the code's name. */
function errorCode(error: unknown): string {
  return error instanceof Error && "code" in error ? String(error.code) : "unknown";
}

/**
 * An OS error's kind as a line says it: the system's words for its code, from the table the
 * contracts emit from the Python side's own, so a worker's line and a Python line say one failure
 * alike. Never the error's own message, which names the path, and never the code's name, which is
 * no reader's words; an error outside the table is said by its name alone, as the Python side says
 * an OS error with no errno by its class.
 */
export function osWords(error: unknown): string {
  return OS_WORDS[errorCode(error)] ?? (error instanceof Error ? error.name : "unknown");
}

/**
 * The lines of `chunks`, UTF-8 bytes, each ended by "\n" alone, the one ending the Python side
 * writes; a last line without one comes out too. Not node:readline, which under bun ends a line at
 * U+2028 and U+2029 as well, two characters JSON carries raw inside a string, and whose line-ending
 * set takes no option.
 */
async function* splitLines(chunks: AsyncIterable<Uint8Array>): AsyncGenerator<string> {
  // ignoreBOM keeps the bytes as written: a leading U+FEFF stays a character of the first line.
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  let carry = "";

  for await (const chunk of chunks) {
    const text = decoder.decode(chunk, { stream: true });
    let start = 0;
    let end = text.indexOf("\n");
    while (end !== -1) {
      yield carry + text.slice(start, end);
      carry = "";
      start = end + 1;
      end = text.indexOf("\n", start);
    }

    carry += text.slice(start);
  }

  carry += decoder.decode();
  if (carry !== "") yield carry;
}

/**
 * The lines of `input`, each as it arrives, until the input ends, fails, or `signal` aborts. A final
 * newline closes the last line rather than opening an empty one. The input is released once it ends,
 * the consumer stops, or the signal aborts: the stream is destroyed, so a caller holding stdin open
 * does not hold the process.
 *
 * @param signal - aborted, the reader yields nothing more and releases the input; already aborted, it yields nothing
 * @throws the input's own error, its code on it, once the lines read before it are out
 */
export async function* linesOf(input: Readable, signal: AbortSignal): AsyncGenerator<Line> {
  const release = (): void => {
    input.destroy();
  };
  signal.addEventListener("abort", release, { once: true });

  let number = 0;
  try {
    if (signal.aborted) return;

    for await (const text of splitLines(input)) {
      if (signal.aborted) return;

      number += 1;
      yield { number, text };
    }
  } catch (error) {
    // An abort destroys the input under its read, which the stream's iterator reports as a premature
    // close: after an abort nothing more is wanted, and an error before one is the input's own.
    if (!signal.aborted) throw error;
  } finally {
    signal.removeEventListener("abort", release);
    release();
  }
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
 * @throws {UnframedRecord} the line would not read back as one JSON line
 * @throws {ReaderGone} the reader has closed stdout
 */
export async function writeRecord(record: unknown): Promise<void> {
  await writeLine(recordLine(record));
}
