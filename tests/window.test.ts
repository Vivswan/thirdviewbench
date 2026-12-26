// The window the shared runner gives every worker, through the embed worker against the loopback,
// which counts the calls in flight at once: how many run at once under --window, the records in
// request order whatever the route's delays, and a bad line taking only the records before it.

import { expect, test } from "bun:test";

import { windowed } from "../scripts/shared/runner.mts";
import { run } from "./helpers/cli.ts";
import { type Canned, loopbackEnv, serve } from "./helpers/gateway.ts";

const SCRIPT = "scripts/embed.mts";
const RESPONSES = "tests/data/embed/responses";
const MODEL = "example-embedding-model";
const VECTOR: Canned = { file: "vector.json" };
const REQUESTS = 12;

/** `count` embed requests, ids e-1 to e-count, as stdin lines. */
function requestLines(count: number): string {
  return Array.from({ length: count }, (_, index) => {
    const request = { id: `e-${index + 1}`, text: `text ${index + 1}` };
    return `${JSON.stringify(request)}\n`;
  }).join("");
}

/** The ids of the records on `stdout`, in order. */
function idsOf(stdout: string): string[] {
  return stdout
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => (JSON.parse(line) as { id: string }).id);
}

/** A delay the route's calls take in turn: the first longest, so an out-of-order write would show. */
function staggered(call: number): number {
  return 5 + ((REQUESTS - call) % 4) * 20;
}

test("under --window 4 the route sees four calls in flight at once and more than one, under the default one at most, and the records come in request order either way though the first call takes longest", async () => {
  const answers = Array.from({ length: REQUESTS }, () => VECTOR);
  using windowed = serve(RESPONSES, answers, staggered);
  using single = serve(RESPONSES, answers, staggered);

  const four = await run(SCRIPT, ["--model", MODEL, "--window", "4"], {
    stdin: requestLines(REQUESTS),
    env: loopbackEnv(windowed),
  });
  const one = await run(SCRIPT, ["--model", MODEL], {
    stdin: requestLines(REQUESTS),
    env: loopbackEnv(single),
  });
  const expected = Array.from({ length: REQUESTS }, (_, index) => `e-${index + 1}`);

  expect([four.exitCode, four.stderr, idsOf(four.stdout), windowed.peak()]).toEqual([
    0,
    "",
    expected,
    4,
  ]);
  expect([one.exitCode, one.stderr, idsOf(one.stdout), single.peak()]).toEqual([
    0,
    "",
    expected,
    1,
  ]);
}, 30_000);

test("a refusal on line 2 while line 1 is slow and lines 3 and 4 are in flight comes in its turn and ends the run at once: record 1 on stdout, the failure line naming line 2, and the slow siblings not waited for", async () => {
  const delays = [300, 0, 3000, 3000];
  using server = serve(
    RESPONSES,
    [VECTOR, { file: "declined.json", status: 400 }, VECTOR, VECTOR],
    (call) => delays[call - 1] ?? 0,
  );

  const started = performance.now();
  const result = await run(SCRIPT, ["--model", MODEL, "--window", "4"], {
    stdin: requestLines(4),
    env: loopbackEnv(server),
  });
  const elapsed = performance.now() - started;

  expect([result.exitCode, idsOf(result.stdout), server.calls()]).toEqual([1, ["e-1"], 4]);
  expect(result.stderr).toContain('"line":2');
  expect(result.stderr).toContain("400");
  expect(elapsed).toBeLessThan(2_000);
}, 10_000);

test("a bad line under --window 4 takes only the records before it: three records on stdout in order, then the failure line naming line 4, exit 1", async () => {
  using server = serve(RESPONSES, [VECTOR, VECTOR, VECTOR], staggered);

  const result = await run(SCRIPT, ["--model", MODEL, "--window", "4"], {
    stdin: `${requestLines(3)}not json\n`,
    env: loopbackEnv(server),
  });

  expect([result.exitCode, idsOf(result.stdout)]).toEqual([1, ["e-1", "e-2", "e-3"]]);
  expect(result.stderr).toBe(
    `{"error":"line 4 is not JSON","path":"-","kind":"refused","line":4,"id":null}\n`,
  );
});

test("--window refuses zero, a fraction and text as usage, exit 2", async () => {
  using server = serve(RESPONSES, []);
  const refusals = [];
  for (const value of ["0", "1.5", "four"]) {
    refusals.push(
      await run(SCRIPT, ["--model", MODEL, "--window", value], { env: loopbackEnv(server) }),
    );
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
