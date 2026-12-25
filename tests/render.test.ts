// The render script against its hand-written fixture trio and the replies written here for what the
// fixture cannot show, read the way the Python side will read it: the bytes of stdout, the PNG files the
// record names, the exit code, one stderr line. Every renderReplies call launches one browser, so the
// cases share four runs made up front.

import { afterAll, beforeAll, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { Browser } from "playwright";

import {
  openSession,
  pngSize,
  type Render,
  type RenderRequest,
  renderOne,
  renderReplies,
} from "../scripts/render.mts";
import { type Case, run } from "./helpers/cli.ts";
import { blueOverRed, inkPixels } from "./helpers/png.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/render.mts";
const SYNOPSIS = "bun scripts/render.mts --out <dir> [--force] [<requests.jsonl>]";
const REPLY = "tests/fixtures/render/reply.md";
const REQUESTS = "tests/fixtures/render/requests.jsonl";
const EXPECTED = "tests/fixtures/render/render.jsonl";
const MISSING = "tests/fixtures/render/missing.jsonl";

const REPLY_TEXT = readFileSync(join(ROOT, REPLY), "utf8");
const REQUESTS_TEXT = readFileSync(join(ROOT, REQUESTS), "utf8");
const EXPECTED_TEXT = readFileSync(join(ROOT, EXPECTED), "utf8");

const FIXTURE: RenderRequest = { text: REPLY_TEXT };
const CODE_ONLY: RenderRequest = { text: "```python\nprint(1)\n```\n" };
const CAPITAL_CODE: RenderRequest = { text: "```Python\nprint(1)\n```\n" };
const GOOD_DIAGRAM: RenderRequest = {
  text: "```mermaid\nflowchart LR\n    hello --> world\n```\n",
};
const OTHER_DIAGRAM: RenderRequest = { text: "```mermaid\nflowchart TD\n    a --> b\n```\n" };
const BROKEN_DIAGRAM: RenderRequest = { text: "```mermaid\nflowchart LR\n    hello --> \n```\n" };
const DEEP_CODE: RenderRequest = {
  text: `${"A paragraph of the reply.\n\n".repeat(100)}\`\`\`python\n${"x = 1\n".repeat(100)}\`\`\`\n`,
};
const WIDE_WORD: RenderRequest = {
  text: `${"x".repeat(100)}\n\nAnd \`${"y".repeat(100)}\` in a code span.\n`,
};
const EMPTY_FENCE: RenderRequest = { text: "```python\n\n```\n" };
const CLOSED_DETAILS: RenderRequest = {
  text: "<details>\n<summary>More</summary>\n\n```mermaid\nflowchart LR\n    a --> b\n```\n\n</details>\n",
};
const OPEN_DETAILS: RenderRequest = {
  text: CLOSED_DETAILS.text.replace("<details>", "<details open>"),
};
const BATCH = [
  FIXTURE,
  CODE_ONLY,
  CAPITAL_CODE,
  GOOD_DIAGRAM,
  OTHER_DIAGRAM,
  BROKEN_DIAGRAM,
  DEEP_CODE,
  WIDE_WORD,
  EMPTY_FENCE,
  CLOSED_DETAILS,
  OPEN_DETAILS,
];

const CLI_OUT = mkdtempSync(join(tmpdir(), "thirdviewbench-render-test-"));
const BATCH_OUT = mkdtempSync(join(tmpdir(), "thirdviewbench-render-test-"));
const SECOND_OUT = mkdtempSync(join(tmpdir(), "thirdviewbench-render-test-"));
const THIRD_OUT = mkdtempSync(join(tmpdir(), "thirdviewbench-render-test-"));
const UNUSED_OUT = join(CLI_OUT, "unused");

const RUNS: readonly Case[] = [
  {
    name: "no --out",
    args: [REQUESTS],
    exitCode: 2,
    stdout: "",
    stderr: `usage: --out <dir> is required\n  ${SYNOPSIS}\nnext: rerun with --help\n`,
  },
  {
    name: "two requests files",
    args: ["--out", UNUSED_OUT, REQUESTS, REQUESTS],
    exitCode: 2,
    stdout: "",
    stderr: `usage: one requests file at most, got 2\n  ${SYNOPSIS}\nnext: rerun with --help\n`,
  },
  {
    name: "a requests file that is not there",
    args: ["--out", UNUSED_OUT, MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the requests","path":"${MISSING}"}\n`,
  },
  {
    name: "a line that is not JSON",
    args: ["--out", UNUSED_OUT],
    stdin: '{"text"\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1 is not JSON","path":"-"}\n',
  },
  {
    name: "a line whose text is not a string",
    args: ["--out", UNUSED_OUT],
    stdin: '{"text":5}\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1: data/text must be string","path":"-"}\n',
  },
  {
    name: "an --out that is a file",
    args: ["--out", REPLY, REQUESTS],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"EEXIST: cannot write under --out","path":"${REQUESTS}"}\n`,
  },
  {
    name: "a temp directory that is not there",
    args: ["--out", UNUSED_OUT, REQUESTS],
    env: { TMPDIR: join(CLI_OUT, "missing") },
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot create the build directory","path":"${REQUESTS}"}\n`,
  },
];

/** The reply's three files under its directory. */
interface Files {
  readonly full: string;
  readonly first: string;
  readonly record: string;
}

/** The inode, size and mtime of a file: what a rewrite changes and a cache hit leaves alone. */
interface Identity {
  readonly ino: number;
  readonly size: number;
  readonly mtimeMs: number;
}

let cliRun: ReturnType<typeof run>;
let batch: Render[];
let second: Render[];
let third: Render[];

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function linesOf<T>(jsonl: string): T[] {
  return jsonl
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line) as T);
}

/** The one item of `items`; anything else fails the test naming `what`. */
function one<T>(items: readonly T[], what: string): T {
  const [item, ...rest] = items;
  if (item === undefined || rest.length > 0) {
    throw new Error(`expected one ${what}, got ${items.length}`);
  }

  return item;
}

function recordOf(records: readonly Render[], request: RenderRequest): Render {
  const hash = sha256(request.text);
  return one(
    records.filter((candidate) => candidate.text_hash === hash),
    `record for ${JSON.stringify(request.text.slice(0, 24))}`,
  );
}

function filesOf(record: Render): Files {
  return {
    full: record.full_page,
    first: record.first_screen,
    record: join(dirname(record.full_page), `${record.text_hash}.json`),
  };
}

/** An input of requests that reports how it was driven. */
interface Counting {
  readonly input: AsyncIterable<RenderRequest>;
  pulls: number;
  returned: boolean;
}

/**
 * One cached request, then a second pull that either never resolves or ends the input; its return
 * settles after a pause, so one not awaited shows.
 */
function countingInput(then: "stall" | "end"): Counting {
  const state: Counting = {
    pulls: 0,
    returned: false,
    input: {
      [Symbol.asyncIterator]: () => ({
        next: (): Promise<IteratorResult<RenderRequest>> => {
          state.pulls += 1;
          if (state.pulls === 1) return Promise.resolve({ value: FIXTURE, done: false });
          if (then === "end") return Promise.resolve({ value: undefined, done: true });
          return new Promise(() => {});
        },
        return: async (): Promise<IteratorResult<RenderRequest>> => {
          await Bun.sleep(100);
          state.returned = true;
          return { value: undefined, done: true };
        },
      }),
    },
  };
  return state;
}

/**
 * How many of the first 299 of 300 distinct request objects, each the cached fixture's text, are
 * still reachable when the 300th record arrives and the run is still open: a stream that keeps its
 * finished items shows here, not after the run has let go of everything.
 */
async function survivors(signal: AbortSignal | undefined): Promise<number> {
  const refs: WeakRef<RenderRequest>[] = [];
  async function* requests(): AsyncGenerator<RenderRequest> {
    for (let index = 0; index < 300; index += 1) {
      const request: RenderRequest = { text: REPLY_TEXT };
      if (index < 299) refs.push(new WeakRef(request));
      yield request;
    }
  }

  let records = 0;
  let alive = -1;
  for await (const record of renderReplies(requests(), { out: CLI_OUT, signal })) {
    expect(record.text_hash).toBe(sha256(REPLY_TEXT));
    records += 1;
    if (records === 300) {
      Bun.gc(true);
      alive = refs.filter((ref) => ref.deref() !== undefined).length;
    }
  }
  expect(records).toBe(300);

  return alive;
}

function identitiesOf(record: Render): Identity[] {
  return Object.values(filesOf(record)).map((path) => {
    const { ino, size, mtimeMs } = statSync(path);
    return { ino, size, mtimeMs };
  });
}

function sameBytes(left: string, right: string): boolean {
  return readFileSync(left).equals(readFileSync(right));
}

function samePngs(left: Render, right: Render): boolean {
  return (
    sameBytes(left.full_page, right.full_page) && sameBytes(left.first_screen, right.first_screen)
  );
}

beforeAll(
  async () => {
    cliRun = run(SCRIPT, ["--out", CLI_OUT, REQUESTS]);
    batch = await Array.fromAsync(renderReplies(BATCH, { out: BATCH_OUT }));
    second = await Array.fromAsync(
      renderReplies([CODE_ONLY, OTHER_DIAGRAM, OPEN_DETAILS, FIXTURE], { out: SECOND_OUT }),
    );
    third = await Array.fromAsync(renderReplies([BROKEN_DIAGRAM], { out: THIRD_OUT }));
  },
  { timeout: 120_000 },
);

afterAll(() => {
  for (const dir of [CLI_OUT, BATCH_OUT, SECOND_OUT, THIRD_OUT]) {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the script and the fixture trio drift apart silently: requests.jsonl holds reply.md and renders to render.jsonl's record and two PNG files of the declared size", async () => {
  expect(linesOf<RenderRequest>(REQUESTS_TEXT)).toEqual([FIXTURE]);
  expect(cliRun).toEqual({
    exitCode: 0,
    stdout: EXPECTED_TEXT.replaceAll("<out>", CLI_OUT),
    stderr: "",
  });

  const record = one(linesOf<Render>(cliRun.stdout), "record on stdout");
  expect(record.text_hash).toBe(sha256(REPLY_TEXT));
  expect(await pngSize(record.full_page)).toEqual({ width: 720, height: record.page_height });
  expect(await pngSize(record.first_screen)).toEqual({ width: 720, height: 900 });
  expect(record.page_height).toBeGreaterThan(900);
});

test("a render stops being reproducible silently: the fixture and a lone code fence are the same bytes from a browser's first render and from one that had rendered before", () => {
  const cli = one(linesOf<Render>(cliRun.stdout), "record on stdout");
  const cold = recordOf(batch, FIXTURE);
  const warm = recordOf(second, FIXTURE);

  expect(cold).toEqual({ ...cli, full_page: cold.full_page, first_screen: cold.first_screen });
  expect(warm).toEqual({ ...cli, full_page: warm.full_page, first_screen: warm.first_screen });
  expect(samePngs(cold, cli)).toBe(true);
  expect(samePngs(warm, cli)).toBe(true);
  expect(samePngs(recordOf(second, CODE_ONLY), recordOf(batch, CODE_ONLY))).toBe(true);
});

test("a code fence is captured before shiki colours it silently: a lone fence's PNG carries the blue of its highlighted tokens, and a fence whose language is capitalised is the same bytes", () => {
  expect(blueOverRed(recordOf(batch, CODE_ONLY).full_page)).toBeGreaterThan(10_000);
  expect(samePngs(recordOf(batch, CAPITAL_CODE), recordOf(batch, CODE_ONLY))).toBe(true);
});

test("a reply leaks into the next silently: a diagram after another diagram is the same bytes as after a code fence, and a broken diagram after two is the same bytes as rendered alone", () => {
  const otherAfterGood = recordOf(batch, OTHER_DIAGRAM);
  const brokenAfterTwo = recordOf(batch, BROKEN_DIAGRAM);
  const otherAfterCode = recordOf(second, OTHER_DIAGRAM);
  const brokenAlone = recordOf(third, BROKEN_DIAGRAM);

  expect(otherAfterGood.page_height).toBe(otherAfterCode.page_height);
  expect(samePngs(otherAfterGood, otherAfterCode)).toBe(true);
  expect(brokenAfterTwo.page_height).toBe(brokenAlone.page_height);
  expect(samePngs(brokenAfterTwo, brokenAlone)).toBe(true);
});

test("a diagram inside a closed details is waited for silently: the closed reply shows no diagram where the open one shows its lavender boxes, byte-stable across browsers", () => {
  const closed = recordOf(batch, CLOSED_DETAILS);
  const open = recordOf(batch, OPEN_DETAILS);

  expect(closed.page_height).toBe(900);
  const drawn = blueOverRed(open.full_page);
  expect(drawn).toBeGreaterThan(100_000);
  expect(Math.abs(blueOverRed(closed.full_page))).toBeLessThan(drawn / 100);
  expect(samePngs(open, recordOf(second, OPEN_DETAILS))).toBe(true);
});

test("a block far below the fold goes unpainted silently: a code fence at the foot of a tall reply has ink in the last 100 rows", () => {
  const record = recordOf(batch, DEEP_CODE);

  expect(record.page_height).toBeGreaterThan(4000);
  expect(inkPixels(record.full_page, record.page_height - 100, record.page_height)).toBeGreaterThan(
    0,
  );
});

test("the layout widens the capture silently: a word and a code span wider than the page still give a 720 px PNG, and an empty fence settles", async () => {
  const wide = recordOf(batch, WIDE_WORD);
  expect(await pngSize(wide.full_page)).toEqual({ width: 720, height: wide.page_height });
  expect(await pngSize(wide.first_screen)).toEqual({ width: 720, height: 900 });

  expect(recordOf(batch, EMPTY_FENCE).page_height).toBe(900);
});

test("the cache stops being one silently: a second run leaves a current reply's files alone, renders a reply whose record names other settings or is gone, and force rewrites each to the same bytes", async () => {
  const kept = recordOf(batch, CODE_ONLY);
  const stale = recordOf(batch, BROKEN_DIAGRAM);
  const gone = recordOf(batch, FIXTURE);
  const goneBytes = readFileSync(gone.full_page);
  const keptBefore = identitiesOf(kept);
  const staleBefore = identitiesOf(stale);
  writeFileSync(filesOf(stale).record, `${JSON.stringify({ ...stale, settings_hash: "other" })}\n`);
  rmSync(filesOf(gone).record);
  copyFileSync(gone.first_screen, gone.full_page);
  expect(readFileSync(gone.full_page).equals(goneBytes)).toBe(false);

  const again = await Array.fromAsync(renderReplies(BATCH, { out: BATCH_OUT }));
  expect(again).toEqual(batch);
  expect(identitiesOf(kept)).toEqual(keptBefore);
  for (const [index, after] of identitiesOf(stale).entries()) {
    expect(after.mtimeMs, `file ${index}`).toBeGreaterThan(staleBefore[index]?.mtimeMs ?? Infinity);
  }
  expect(linesOf<Render>(readFileSync(filesOf(stale).record, "utf8"))).toEqual([stale]);
  expect(readFileSync(gone.full_page).equals(goneBytes)).toBe(true);
  expect(linesOf<Render>(readFileSync(filesOf(gone).record, "utf8"))).toEqual([gone]);

  const forced = await Array.fromAsync(renderReplies(BATCH, { out: BATCH_OUT, force: true }));
  expect(forced).toEqual(batch);
  for (const [index, after] of identitiesOf(kept).entries()) {
    expect(after.mtimeMs, `file ${index}`).toBeGreaterThan(keptBefore[index]?.mtimeMs ?? Infinity);
  }
  expect(samePngs(gone, recordOf(second, FIXTURE))).toBe(true);
}, 120_000);

test("a bad line takes the records before it with it silently: the first request's record is on stdout when the second line is refused", () => {
  const record = EXPECTED_TEXT.replaceAll("<out>", CLI_OUT);

  expect(run(SCRIPT, ["--out", CLI_OUT], `${REQUESTS_TEXT}{"text"\n`)).toEqual({
    exitCode: 1,
    stdout: record,
    stderr: '{"error":"line 2 is not JSON","path":"-"}\n',
  });
});

test("a run that stops on a bad line still owes the reader every record before it: two hundred cached records written ahead of the bad line all reach a reader that starts late", async () => {
  const child = Bun.spawn(["bun", SCRIPT, "--out", CLI_OUT], {
    cwd: ROOT,
    stdin: "pipe",
    stdout: "pipe",
    stderr: "pipe",
  });
  child.stdin.write(`${REQUESTS_TEXT.repeat(200)}{"text"\n`);
  child.stdin.end();
  await Bun.sleep(3_000);

  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  expect(exitCode).toBe(1);
  expect(stderr).toBe('{"error":"line 201 is not JSON","path":"-"}\n');
  expect(stdout).toBe(EXPECTED_TEXT.replaceAll("<out>", CLI_OUT).repeat(200));
}, 60_000);

test("a caller that keeps stdin open after the error line holds the process silently: one bad line on a stdin that stays open ends the run within 4 s", async () => {
  const child = Bun.spawn(["bun", SCRIPT, "--out", CLI_OUT], {
    cwd: ROOT,
    stdin: "pipe",
    stdout: "pipe",
    stderr: "pipe",
  });
  child.stdin.write('{"text"\n');
  child.stdin.flush();

  const outcome = await Promise.race([child.exited, Bun.sleep(4_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  expect(outcome).toBe(1);
  expect(await new Response(child.stderr).text()).toBe(
    '{"error":"line 1 is not JSON","path":"-"}\n',
  );
  expect(await new Response(child.stdout).text()).toBe("");
}, 10_000);

test("a reader that leaves early crashes the run silently: stdout closed after the first of two records ends the run with exit 0 and nothing on stderr", async () => {
  const child = Bun.spawn(["bun", SCRIPT, "--out", CLI_OUT], {
    cwd: ROOT,
    stdin: "pipe",
    stdout: "pipe",
    stderr: "pipe",
  });
  child.stdin.write(`${REQUESTS_TEXT}${JSON.stringify(OTHER_DIAGRAM)}\n`);
  child.stdin.end();
  const reader = child.stdout.getReader();
  const first = new TextDecoder().decode((await reader.read()).value);
  await reader.cancel();

  const outcome = await Promise.race([child.exited, Bun.sleep(15_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  expect(first).toBe(EXPECTED_TEXT.replaceAll("<out>", CLI_OUT));
  expect(outcome).toBe(0);
  expect(await new Response(child.stderr).text()).toBe("");
}, 20_000);

test("a reader that leaves mid-stream keeps the run rendering silently: stdout cancelled after the first of three records, stdin held open, ends the run with exit 0, nothing on stderr, and the third reply never rendered", async () => {
  const child = Bun.spawn(["bun", SCRIPT, "--out", CLI_OUT], {
    cwd: ROOT,
    stdin: "pipe",
    stdout: "pipe",
    stderr: "pipe",
  });
  child.stdin.write(
    `${REQUESTS_TEXT}${JSON.stringify(GOOD_DIAGRAM)}\n${JSON.stringify(WIDE_WORD)}\n`,
  );
  child.stdin.flush();
  const reader = child.stdout.getReader();
  const first = new TextDecoder().decode((await reader.read()).value);
  await reader.cancel();

  const outcome = await Promise.race([child.exited, Bun.sleep(15_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  child.stdin.end();
  expect(first).toBe(EXPECTED_TEXT.replaceAll("<out>", CLI_OUT));
  expect(outcome).toBe(0);
  expect(await new Response(child.stderr).text()).toBe("");
  const third = sha256(WIDE_WORD.text);
  expect(readdirSync(CLI_OUT).filter((name) => name.startsWith(third))).toEqual([]);
}, 20_000);

test("an abort during a pull leaves the run pending silently: with the second pull in flight, an abort ends the generator at once, the input left pending after two pulls", async () => {
  const stalling = countingInput("stall");
  const departure = new AbortController();
  const generator = renderReplies(stalling.input, { out: CLI_OUT, signal: departure.signal });

  expect((await generator.next()).done).toBe(false);
  const pending = generator.next();
  await Bun.sleep(100);
  expect(stalling.pulls).toBe(2);
  departure.abort();
  const second = await Promise.race([pending, Bun.sleep(5_000).then(() => "hung")]);
  expect(second).toEqual({ value: undefined, done: true });
  expect(stalling.pulls).toBe(2);
}, 20_000);

test("a consumer's early return skips the input's own return silently: the generator's return resolves only once the input's has run", async () => {
  const stalling = countingInput("stall");
  const departure = new AbortController();
  const generator = renderReplies(stalling.input, { out: CLI_OUT, signal: departure.signal });

  expect((await generator.next()).done).toBe(false);
  await generator.return(undefined);
  expect(stalling.returned).toBe(true);
  expect(stalling.pulls).toBe(1);
}, 20_000);

test("an aborted run asks the caller for one more request, or skips the input's own return, silently: after the first record and an abort, asking for the next is done, the input pulled once and its return already run", async () => {
  const stalling = countingInput("stall");
  const departure = new AbortController();
  const generator = renderReplies(stalling.input, { out: CLI_OUT, signal: departure.signal });

  expect((await generator.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([generator.next(), Bun.sleep(5_000).then(() => "hung")]);
  expect(second).toEqual({ value: undefined, done: true });
  expect(stalling.returned).toBe(true);
  expect(stalling.pulls).toBe(1);
}, 20_000);

test("a run keeps every finished request reachable silently: with the 300th of 300 cached requests just delivered under a signal, under a tenth of the earlier ones survive a full collection, as without a signal", async () => {
  const withSignal = await survivors(new AbortController().signal);
  const control = await survivors(undefined);

  expect(withSignal, "with a signal").toBeLessThan(30);
  expect(control, "without a signal").toBeLessThan(30);
}, 60_000);

test("a source that aborts inside its own pull hangs the run silently: the consumer's second next() is done without waiting for the source's shutdown", async () => {
  const departure = new AbortController();
  let shuttingDown = false;
  async function* source(): AsyncGenerator<RenderRequest> {
    yield FIXTURE;
    departure.abort();
    shuttingDown = true;
    await new Promise<void>(() => {});
    yield FIXTURE;
  }
  const generator = renderReplies(source(), { out: CLI_OUT, signal: departure.signal });

  expect((await generator.next()).done).toBe(false);
  const second = await Promise.race([generator.next(), Bun.sleep(5_000).then(() => "hung")]);
  expect(second).toEqual({ value: undefined, done: true });
  expect(shuttingDown).toBe(true);
}, 20_000);

test("a source that ends on its own is returned anyway silently: after its last item the input's own return was not called", async () => {
  const ending = countingInput("end");
  const departure = new AbortController();

  const records = await Array.fromAsync(
    renderReplies(ending.input, { out: CLI_OUT, signal: departure.signal }),
  );
  expect(records).toHaveLength(1);
  expect(ending.pulls).toBe(2);
  expect(ending.returned).toBe(false);
}, 20_000);

test("a browser gone before the context opens escapes the JSON error line silently: a reply whose context cannot open is refused as a RenderError naming the reply with Playwright's words", async () => {
  await using session = await openSession();
  await session.browser.close();
  const hash = sha256(FIXTURE.text);
  const files = {
    full: join(CLI_OUT, "faulty-full.png"),
    first: join(CLI_OUT, "faulty-first.png"),
    record: join(CLI_OUT, "faulty.json"),
  };

  const failure: unknown = await renderOne(session, FIXTURE.text, files, hash).then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(failure).toBeInstanceOf(Error);
  expect((failure as Error).constructor.name).toBe("RenderError");
  expect(failure).toMatchObject({ textHash: hash });
  expect((failure as Error).message).toMatch(new RegExp(`^reply ${hash}: .*has been closed`));
}, 20_000);

test("a page that fails at the capture, after the render, escapes the JSON error line silently: a page whose screenshot rejects is refused as a RenderError naming the reply with the page's words", async () => {
  const page = {
    goto: () => Promise.resolve(null),
    waitForFunction: () => Promise.resolve(undefined),
    evaluate: () => Promise.resolve(undefined),
    screenshot: () => Promise.reject(new Error("page.screenshot: Target crashed")),
  };
  const context = {
    route: () => Promise.resolve(),
    newPage: () => Promise.resolve(page),
    [Symbol.asyncDispose]: () => Promise.resolve(),
  };
  const session = {
    browser: { newContext: () => Promise.resolve(context) } as unknown as Browser,
    url: "file:///unused/index.html",
    settings: { rendererVersion: "0", browser: "none", hash: "0" },
    [Symbol.asyncDispose]: () => Promise.resolve(),
  };
  const hash = sha256(FIXTURE.text);
  const files = {
    full: join(CLI_OUT, "crashed-full.png"),
    first: join(CLI_OUT, "crashed-first.png"),
    record: join(CLI_OUT, "crashed.json"),
  };

  const failure: unknown = await renderOne(session, FIXTURE.text, files, hash).then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(failure).toBeInstanceOf(Error);
  expect((failure as Error).constructor.name).toBe("RenderError");
  expect(failure).toMatchObject({ textHash: hash });
  expect((failure as Error).message).toBe(`reply ${hash}: page.screenshot: Target crashed`);
});

for (const { name, args, stdin, env, ...expected } of RUNS) {
  test(`the exit codes and the stderr contract the Python side reads: ${name}`, () => {
    expect(run(SCRIPT, args, stdin, env)).toEqual(expected);
  });
}
