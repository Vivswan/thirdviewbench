// The window the shared runner gives every worker, render's today: the flag's parse through the render
// worker's command line, and the exported function's own contract: the size refused before any pull, an
// aborted signal starting nothing, an abort ending a pending pull or handler, a source's return on an
// early exit, and a pull that throws delivered in its turn.

import { expect, setDefaultTimeout, test } from "bun:test";
import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { windowed } from "../src/shared/runner.mts";
import { run } from "./helpers/cli.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const SCRIPT = "src/render.mts";

test("--window refuses zero, a fraction and text as usage, exit 2", async () => {
  const refusals = [];
  for (const value of ["0", "1.5", "four"]) {
    refusals.push(await run(SCRIPT, ["--out", "out", "--window", value]));
  }

  expect(refusals.map((refusal) => [refusal.exitCode, refusal.stdout])).toEqual([
    [2, ""],
    [2, ""],
    [2, ""],
  ]);
  expect(refusals.every((refusal) => refusal.stderr.includes("a whole number, one or more"))).toBe(
    true,
  );
});

test("the shared window refuses a size that is not a whole number of one or more through the exported function, before any pull: zero, a fraction and a negative", async () => {
  const sizes = [0, 1.5, -1];
  const refusals = [];
  for (const size of sizes) {
    let pulls = 0;
    const source = {
      async *[Symbol.asyncIterator]() {
        pulls += 1;
        yield 1;
      },
    };
    const outcome = await Array.fromAsync(
      windowed(source, (item) => Promise.resolve(item), size),
    ).then(
      () => "ran",
      (error: unknown) => (error instanceof RangeError ? "refused" : error),
    );
    refusals.push([outcome, pulls]);
  }

  expect(refusals).toEqual(sizes.map(() => ["refused", 0]));
});

test("the shared window starts nothing under a signal already aborted through the exported function: no pull, no handler, done at once", async () => {
  let pulls = 0;
  let handled = 0;
  const source = {
    async *[Symbol.asyncIterator]() {
      pulls += 1;
      yield 1;
      pulls += 1;
      yield 2;
    },
  };
  const departure = new AbortController();
  departure.abort();

  const results = await Array.fromAsync(
    windowed(
      source,
      (item) => {
        handled += 1;
        return Promise.resolve(item);
      },
      4,
      departure.signal,
    ),
  );

  expect([results, pulls, handled]).toEqual([[], 0, 0]);
});

test("the shared window ends when its signal aborts while the source's pull, or the only handler, is still pending, through the exported function: no result, and no wait on either", async () => {
  const stalledPull: AsyncIterable<number> = {
    [Symbol.asyncIterator]() {
      return { next: () => new Promise<IteratorResult<number>>(() => undefined) };
    },
  };
  const oneItem: AsyncIterable<number> = {
    async *[Symbol.asyncIterator]() {
      yield 1;
    },
  };
  const stalledHandler = (): Promise<string> => new Promise<string>(() => undefined);
  const outcomes = [];
  for (const [source, handle] of [
    [stalledPull, (item: number) => Promise.resolve(String(item))],
    [oneItem, stalledHandler],
  ] as const) {
    const departure = new AbortController();
    setTimeout(() => departure.abort(), 20);
    const run = Array.fromAsync(windowed(source, handle, 4, departure.signal));
    outcomes.push(await Promise.race([run, Bun.sleep(2_000).then(() => "hung")]));
  }

  expect(outcomes).toEqual([[], []]);
});

test("a source whose return() throws is a clean run through the exported window once it reported done, empty or not, and its error on an early exit, as for await has it", async () => {
  const throwing = (items: number[]): AsyncIterable<number> => ({
    [Symbol.asyncIterator]() {
      const left = [...items];
      return {
        next: () => {
          const value = left.shift();
          if (value === undefined) return Promise.resolve({ value: undefined, done: true });
          return Promise.resolve({ value, done: false });
        },
        return: () => {
          throw new Error("return broke");
        },
      };
    },
  });
  const handle = (item: number): Promise<number> => Promise.resolve(item);

  const empty = await Array.fromAsync(windowed(throwing([]), handle, 4));
  const whole = await Array.fromAsync(windowed(throwing([1, 2]), handle, 4));
  let early: unknown;
  try {
    for await (const item of windowed(throwing([1, 2]), handle, 4)) {
      if (item === 1) break;
    }
  } catch (error) {
    early = error;
  }

  expect([empty, whole, early instanceof Error ? early.message : early]).toEqual([
    [],
    [1, 2],
    "return broke",
  ]);
});

test("a pull that throws instead of rejecting is delivered in its turn through the exported window: a slow first handler's result comes first, then the second pull's error", async () => {
  let pulls = 0;
  const source: AsyncIterable<number> = {
    [Symbol.asyncIterator]() {
      return {
        next() {
          pulls += 1;
          if (pulls === 1) return Promise.resolve({ value: 1, done: false });
          throw new Error("pull two broke");
        },
      };
    },
  };
  const seen: string[] = [];
  let thrown: unknown;

  try {
    for await (const result of windowed(source, () => Bun.sleep(50).then(() => "one"), 4)) {
      seen.push(result);
    }
  } catch (error) {
    thrown = error;
  }

  expect([seen, thrown instanceof Error ? thrown.message : thrown]).toEqual([
    ["one"],
    "pull two broke",
  ]);
});
