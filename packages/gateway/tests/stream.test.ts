// The shared stream module against plain sources and a scratch file, with no browser or route behind
// them: how until ends a run when the reader leaves and what it does to the source on the way out,
// and what the line reader refuses, yields and throws. The scripts' own CLI cases pin the reader
// and the record writer through each command.

import { afterAll, beforeAll, expect, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Readable } from "node:stream";
import { type Scratch, scratch } from "../../../tests/helpers/scratch.ts";
import {
  AsWritten,
  linesOf,
  osWords,
  readLines,
  recordLine,
  UnframedRecord,
  until,
  wellFormedJson,
} from "../src/shared/stream.mts";
import { counting } from "./helpers/source.ts";

const ITEMS = 300;
const LINES = "lines.jsonl";
const MISSING = "missing.jsonl";

/** One item of a source, an object of its own so a WeakRef can watch it. */
interface Item {
  readonly index: number;
}

// Allocated in beforeAll so a filter matching no test here creates no directory.
let root: Scratch | undefined;
let folder = "";

/** A fresh timeout for one race, so an earlier test's clock never calls a later generator hung. */
function hung(): Promise<"hung"> {
  return Bun.sleep(1_000).then(() => "hung");
}

/** A sync source with no return method, as an array's iterator has none: an item per pull, counted. */
function endless(): { readonly source: Iterable<Item>; pulls: number } {
  const state = {
    pulls: 0,
    source: {
      [Symbol.iterator]: () => ({
        next: (): IteratorResult<Item> => {
          state.pulls += 1;
          return { value: { index: state.pulls }, done: false };
        },
      }),
    },
  };
  return state;
}

/**
 * How many of the first 299 of 300 distinct items are still reachable when the 300th arrives and the
 * run is still open: a stream that keeps its finished items shows here, not after the run has let go
 * of everything.
 */
async function survivors(
  signal: AbortSignal | undefined,
): Promise<{ count: number; alive: number }> {
  const refs: WeakRef<Item>[] = [];
  async function* items(): AsyncGenerator<Item> {
    for (let index = 0; index < ITEMS; index += 1) {
      const item: Item = { index };
      if (index < ITEMS - 1) refs.push(new WeakRef(item));
      yield item;
    }
  }

  let count = 0;
  let alive = -1;
  for await (const { index } of until(items(), signal)) {
    count += 1;
    if (index === ITEMS - 1) {
      Bun.gc(true);
      alive = refs.filter((ref) => ref.deref() !== undefined).length;
    }
  }

  return { count, alive };
}

beforeAll(() => {
  root = scratch("stream");
  folder = root.path;
  writeFileSync(join(folder, LINES), "one\r\ntwo\n\nfour\n");
});

afterAll(() => {
  root?.remove();
});

test("an abort between pulls pulls the source again silently: after one item and an abort, the next ask is done and a sync source with no return method was pulled once", async () => {
  const source = endless();
  const departure = new AbortController();
  const items = until(source.source, departure.signal);

  expect((await items.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([items.next(), hung()]);

  expect([second, source.pulls]).toEqual([{ value: undefined, done: true }, 1]);
});

test("an abort with no pull pending skips the source's own return silently: after one item and an abort, the next ask is done only once the source's return has run", async () => {
  const source = counting<Item>({ index: 0 }, "stall");
  const departure = new AbortController();
  const items = until(source.source, departure.signal);

  expect((await items.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([items.next(), hung()]);

  expect([second, source.pulls, source.returnState]).toEqual([
    { value: undefined, done: true },
    1,
    "completed",
  ]);
});

test("an abort during a pull leaves the run pending silently: with the second pull in flight, an abort ends the generator at once, the source's return called but not waited for", async () => {
  const source = counting<Item>({ index: 0 }, "stall");
  const departure = new AbortController();
  const items = until(source.source, departure.signal);

  expect((await items.next()).done).toBe(false);
  const pending = items.next();
  await Bun.sleep(10);
  expect(source.pulls).toBe(2);
  departure.abort();
  const second = await Promise.race([pending, hung()]);

  expect([second, source.pulls, source.returnState]).toEqual([
    { value: undefined, done: true },
    2,
    "pending",
  ]);
});

test("a consumer's early return skips the source's own return silently: the generator's return resolves only once the source's has run, the source pulled once", async () => {
  const source = counting<Item>({ index: 0 }, "stall");
  const items = until(source.source, new AbortController().signal);

  expect((await items.next()).done).toBe(false);
  await items.return(undefined);

  expect([source.returnState, source.pulls]).toEqual(["completed", 1]);
});

test("a run keeps every finished item reachable silently: with the 300th of 300 items just delivered under a signal, under a tenth of the earlier ones survive a full collection, as without a signal", async () => {
  const withSignal = await survivors(new AbortController().signal);
  const control = await survivors(undefined);

  expect([withSignal.count, control.count]).toEqual([ITEMS, ITEMS]);
  expect(withSignal.alive, "with a signal").toBeLessThan(ITEMS / 10);
  expect(control.alive, "without a signal").toBeLessThan(ITEMS / 10);
});

test("a source that aborts inside its own pull hangs the run silently: the consumer's second ask is done without waiting for the source's shutdown", async () => {
  const departure = new AbortController();
  let shuttingDown = false;
  async function* aborting(): AsyncGenerator<Item> {
    yield { index: 0 };
    departure.abort();
    shuttingDown = true;
    await new Promise<void>(() => {});
    yield { index: 1 };
  }
  const items = until(aborting(), departure.signal);

  expect((await items.next()).done).toBe(false);
  const second = await Promise.race([items.next(), hung()]);

  expect([second, shuttingDown]).toEqual([{ value: undefined, done: true }, true]);
});

test("a source that ends on its own is returned anyway silently: after its last item the source's own return was never called, as for await has it", async () => {
  const source = counting<Item>({ index: 0 }, "end");

  const items = await Array.fromAsync(until(source.source, new AbortController().signal));

  expect([items.length, source.pulls, source.returnState]).toEqual([1, 2, "uncalled"]);
});

test("the reader's lines drift from the scripts' line numbers silently: the newline alone ends a line, so a CR before it stays on the line, a blank line counts, and a final newline opens no empty line", async () => {
  const lines = await Array.fromAsync(readLines(join(folder, LINES), new AbortController().signal));

  expect(lines).toEqual([
    { number: 1, text: "one\r" },
    { number: 2, text: "two" },
    { number: 3, text: "" },
    { number: 4, text: "four" },
  ]);
});

// The probe behind the pin, bun 1.5.0 readline: 3 lines from 1: ["{\"t\":\"a","b","c\"}"]
test("a line holding U+2028 or U+2029 is cut there silently, as node:readline under bun cuts it: a JSON line holding both, split across two chunks inside the U+2028, is one line as written, and a last line with no newline comes once", async () => {
  const line = '{"id":"r-1","text":"alpha\u2028beta\u2029gamma"}';
  const bytes = Buffer.from(`${line}\ntail`, "utf8");
  // One byte into the U+2028's three, so the decoder carries a partial character across the chunks too.
  const cut = bytes.indexOf("\u2028") + 1;
  const input = new Readable({ read: () => undefined });
  input.push(bytes.subarray(0, cut));
  input.push(bytes.subarray(cut));
  input.push(null);

  const lines = await Array.fromAsync(linesOf(input, new AbortController().signal));

  expect(lines).toEqual([
    { number: 1, text: line },
    { number: 2, text: "tail" },
  ]);
});

test("a path the OS refuses is read anyway silently: a trailing slash on a file, a missing file and a directory are each refused with the OS's code before a line is read", async () => {
  const refusals = [
    { path: `${join(folder, LINES)}/`, code: "ENOTDIR" },
    { path: join(folder, MISSING), code: "ENOENT" },
    { path: folder, code: "EISDIR" },
  ];

  for (const { path, code } of refusals) {
    const lines = readLines(path, new AbortController().signal);
    await expect(lines.next(), path).rejects.toMatchObject({ code });
  }
});

/** What `action` throws, since the words are read off the error alone. */
function caught(action: () => unknown): unknown {
  try {
    action();
  } catch (error) {
    return error;
  }

  throw new Error("nothing was thrown");
}

test("a line says an OS error by the code's name or its own message silently: a missing file, a denial and a folder get the emitted table's words, the denial planted since root is refused nothing, an error outside the table its name", () => {
  const denied = Object.assign(new Error("EACCES: permission denied, open '/planted/path'"), {
    code: "EACCES",
  });
  const words = [
    osWords(caught(() => readFileSync(join(folder, MISSING)))),
    osWords(denied),
    osWords(caught(() => readFileSync(folder))),
  ];

  expect(words).toEqual(["No such file or directory", "Permission denied", "Is a directory"]);
  expect(osWords(new TypeError("no code"))).toBe("TypeError");
});

test("an input that fails after a line hangs the reader silently: a stream that errors after its first line yields that line, then throws the error with its code", async () => {
  const input = new Readable({ read: () => undefined });
  const lines = linesOf(input, new AbortController().signal);
  input.push("first\n");

  const first = await lines.next();
  const second = lines.next();
  input.destroy(Object.assign(new Error("the input broke"), { code: "EBROKE" }));

  expect(first).toEqual({ value: { number: 1, text: "first" }, done: false });
  await expect(second).rejects.toMatchObject({ code: "EBROKE" });
});

test("a consumer that leaves early leaves the input open silently: after the first line of a stream that stays open, the consumer's return destroys the input", async () => {
  const input = new Readable({ read: () => undefined });
  const lines = linesOf(input, new AbortController().signal);
  input.push("first\n");

  expect((await lines.next()).done).toBe(false);
  await lines.return(undefined);

  expect(input.destroyed).toBe(true);
});

test("a reader given a signal already aborted opens the file anyway silently: over a missing path it ends with done and no throw", async () => {
  const departure = new AbortController();
  departure.abort();

  const missing = join(folder, MISSING);

  const result = await Promise.race([readLines(missing, departure.signal).next(), hung()]);

  expect(result).toEqual({ value: undefined, done: true });
});

test("a lone surrogate anywhere in a value, a key included, makes no line, and a well-formed pair, an escaped backslash before a u or plain text makes the line JSON.stringify makes, the pair as the character itself", () => {
  const refused: unknown[] = [
    "half \ud83d",
    "\ude00 alone",
    "\ud83d\ud83d",
    { "\ud83d": 1 },
    { a: ["x", "\ud83d"] },
  ];
  const written: unknown[] = [["\ud83d\ude00"], "\\ud83d as text", "plain"];

  expect(refused.map(wellFormedJson)).toEqual(refused.map(() => undefined));
  expect(written.map(wellFormedJson)).toEqual(written.map((value) => JSON.stringify(value)));
  expect(wellFormedJson(["\ud83d\ude00"])).toBe('["\u{1F600}"]');
});

test("a value kept as written that is no one JSON line is refused before the write silently: a text with a line break and a text that does not parse each throw, where a compact one is the line itself, its keys in their written order", () => {
  const spanning = new AsWritten('{"a":\n1}', ["a"]);
  const broken = new AsWritten('{"a":', ["a"]);
  const compact = new AsWritten('{"z":1,"10":2}', ["z", "10"]);

  expect(() => recordLine({ arguments: spanning })).toThrow(UnframedRecord);
  expect(() => recordLine({ arguments: broken })).toThrow(UnframedRecord);
  expect(recordLine({ arguments: compact })).toBe('{"arguments":{"z":1,"10":2}}');
});
