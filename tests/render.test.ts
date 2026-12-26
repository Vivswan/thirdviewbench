// The render script against its three hand-written test data files and the replies written here
// for what they cannot show, read the way the Python side will read it: the bytes of stdout, the
// PNG files the record names, the exit code, one stderr line. Every renderReplies call launches
// one browser, so the cases share four runs made up front.

import { afterAll, beforeAll, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  lstatSync,
  mkdtempDisposableSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { type Browser, errors } from "playwright";
import {
  failureLine,
  openSession,
  pngSize,
  type Render,
  RenderError,
  type RenderRequest,
  renderOne,
  renderReplies,
} from "../scripts/render.mts";
import { type Case, type Run, run, spawn, textOf } from "./helpers/cli.ts";
import { blueOverRed, inkPixels } from "./helpers/png.ts";
import { counting } from "./helpers/source.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/render.mts";
const REPLY = "tests/data/render/reply.md";
const REQUESTS = "tests/data/render/requests.jsonl";
const EXPECTED = "tests/data/render/render.jsonl";
const MISSING = "tests/data/render/missing.jsonl";

const REPLY_TEXT = readFileSync(join(ROOT, REPLY), "utf8");
const REQUESTS_TEXT = readFileSync(join(ROOT, REQUESTS), "utf8");
const EXPECTED_TEXT = readFileSync(join(ROOT, EXPECTED), "utf8");

const REPLY_REQUEST: RenderRequest = { text: REPLY_TEXT };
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
  REPLY_REQUEST,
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

const SCRATCH_PREFIX = join(tmpdir(), "thirdviewbench-render-test-");
const DECODER = new TextDecoder("utf-8", { ignoreBOM: true });

// An --out for a usage case, made by the run and read by nothing afterwards, and a temp directory
// that is not there, both under the case's own scratch.
const UNUSED_OUT = "<scratch>/unused";
const MISSING_TMPDIR = "<scratch>/missing";

const RUNS: readonly Case[] = [
  {
    name: "no --out",
    args: [REQUESTS],
    exitCode: 2,
    stdout: "",
    stderr: "error: required option '--out <dir>' not specified\nnext: rerun with --help\n",
  },
  {
    name: "a requests file that is not there",
    args: ["--out", UNUSED_OUT, MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the requests","path":"${MISSING}","kind":"refused"}\n`,
  },
  {
    name: "a line that is not JSON",
    args: ["--out", UNUSED_OUT],
    stdin: '{"text"\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1 is not JSON","path":"-","kind":"refused"}\n',
  },
  {
    name: "a line whose text is not a string",
    args: ["--out", UNUSED_OUT],
    stdin: '{"text":5}\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1: data/text must be string","path":"-","kind":"refused"}\n',
  },
  {
    name: "an --out that is a file",
    args: ["--out", REPLY, REQUESTS],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"EEXIST: cannot write under --out","path":"${REQUESTS}","kind":"refused"}\n`,
  },
  {
    name: "a temp directory that is not there",
    args: ["--out", UNUSED_OUT, REQUESTS],
    env: { TMPDIR: MISSING_TMPDIR },
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot create the build directory","path":"${REQUESTS}","kind":"refused"}\n`,
  },
];

// The capture failures, each at the step the real one fails at: a crash, final for the reply; two
// deadlines a run again may get past, Playwright's own at the screenshot and the page's settle
// deadline, which render reports as a value; and an unrelated render error that merely quotes the
// settle words, final too. The timeout's message is multi-line, as Playwright words it, and the
// failure line carries its first line alone.
const CAPTURE_FAILURES = [
  {
    name: "crashes",
    step: "screenshot",
    page: { screenshot: () => Promise.reject(new Error("page.screenshot: Target crashed")) },
    kind: "refused",
    message: "page.screenshot: Target crashed",
  },
  {
    name: "times out",
    step: "screenshot",
    page: {
      screenshot: () =>
        Promise.reject(
          new errors.TimeoutError(
            "page.screenshot: Timeout 30000ms exceeded.\nCall log:\n  - taking page screenshot",
          ),
        ),
    },
    kind: "timeout",
    message: "page.screenshot: Timeout 30000ms exceeded.",
  },
  {
    name: "settles too late",
    step: "render",
    page: { evaluate: () => Promise.resolve({ settled: false, pending: 2 }) },
    kind: "timeout",
    message: "2 block(s) still rendering at the settle deadline",
  },
  {
    name: "throws words like the settle deadline's",
    step: "render",
    page: {
      evaluate: () =>
        Promise.reject(
          new Error("evaluate: Error: 2 block(s) still rendering at the settle deadline"),
        ),
    },
    kind: "refused",
    message: "evaluate: Error: 2 block(s) still rendering at the settle deadline",
  },
] as const;

/** The reply's three files under its directory. */
interface Files {
  readonly full: string;
  readonly first: string;
  readonly record: string;
}

/** The steps of a page the capture takes, as the fake page offers them. */
type FakePage = Record<
  "goto" | "waitForFunction" | "evaluate" | "screenshot",
  () => Promise<unknown>
>;

/** The inode, size and mtime of a file: what a rewrite changes and a cache hit leaves alone. */
interface Identity {
  readonly ino: number;
  readonly size: number;
  readonly mtimeMs: number;
}

// The four render runs made up front, each under its own directory of the scratch root. Allocated in
// beforeAll so a filter matching no test here creates no directory.
let scratch = "";
let cliOut = "";
let batchOut = "";
let secondOut = "";
let thirdOut = "";
let cliRun: Run;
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

/** `text` with <scratch> standing for `dir`. */
function under(dir: string, text: string): string {
  return text.replaceAll("<scratch>", dir);
}

/** A page whose steps all resolve, the render settled, but for `overrides`. */
function fakePage(overrides: Partial<FakePage>): FakePage {
  return {
    goto: () => Promise.resolve(null),
    waitForFunction: () => Promise.resolve(undefined),
    evaluate: () => Promise.resolve({ settled: true }),
    screenshot: () => Promise.resolve(new Uint8Array()),
    ...overrides,
  };
}

beforeAll(
  async () => {
    scratch = mkdtempSync(SCRATCH_PREFIX);
    cliOut = join(scratch, "cli");
    batchOut = join(scratch, "batch");
    secondOut = join(scratch, "second");
    thirdOut = join(scratch, "third");

    cliRun = await run(SCRIPT, ["--out", cliOut, REQUESTS]);
    batch = await Array.fromAsync(renderReplies(BATCH, { out: batchOut }));
    second = await Array.fromAsync(
      renderReplies([CODE_ONLY, OTHER_DIAGRAM, OPEN_DETAILS, REPLY_REQUEST], { out: secondOut }),
    );
    third = await Array.fromAsync(renderReplies([BROKEN_DIAGRAM], { out: thirdOut }));
  },
  { timeout: 120_000 },
);

afterAll(() => {
  if (scratch !== "") rmSync(scratch, { recursive: true, force: true });
});

test("the script and its test data drift apart silently: requests.jsonl holds reply.md and renders to render.jsonl's record and two PNG files of the declared size", async () => {
  expect(linesOf<RenderRequest>(REQUESTS_TEXT)).toEqual([REPLY_REQUEST]);
  expect(cliRun).toEqual({
    exitCode: 0,
    stdout: EXPECTED_TEXT.replaceAll("<out>", cliOut),
    stderr: "",
  });

  const record = one(linesOf<Render>(cliRun.stdout), "record on stdout");
  expect(record.text_hash).toBe(sha256(REPLY_TEXT));
  expect(await pngSize(record.full_page)).toEqual({ width: 720, height: record.page_height });
  expect(await pngSize(record.first_screen)).toEqual({ width: 720, height: 900 });
  expect(record.page_height).toBeGreaterThan(900);
});

test("a render stops being reproducible silently: reply.md and a lone code fence are the same bytes from a browser's first render and from one that had rendered before", () => {
  const cli = one(linesOf<Render>(cliRun.stdout), "record on stdout");
  const cold = recordOf(batch, REPLY_REQUEST);
  const warm = recordOf(second, REPLY_REQUEST);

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
  const gone = recordOf(batch, REPLY_REQUEST);
  const goneBytes = readFileSync(gone.full_page);
  const keptBefore = identitiesOf(kept);
  const staleBefore = identitiesOf(stale);
  writeFileSync(filesOf(stale).record, `${JSON.stringify({ ...stale, settings_hash: "other" })}\n`);
  rmSync(filesOf(gone).record);
  copyFileSync(gone.first_screen, gone.full_page);
  expect(readFileSync(gone.full_page).equals(goneBytes)).toBe(false);

  const again = await Array.fromAsync(renderReplies(BATCH, { out: batchOut }));
  expect(again).toEqual(batch);
  expect(identitiesOf(kept)).toEqual(keptBefore);
  for (const [index, after] of identitiesOf(stale).entries()) {
    expect(after.mtimeMs, `file ${index}`).toBeGreaterThan(staleBefore[index]?.mtimeMs ?? Infinity);
  }
  expect(linesOf<Render>(readFileSync(filesOf(stale).record, "utf8"))).toEqual([stale]);
  expect(readFileSync(gone.full_page).equals(goneBytes)).toBe(true);
  expect(linesOf<Render>(readFileSync(filesOf(gone).record, "utf8"))).toEqual([gone]);

  const forced = await Array.fromAsync(renderReplies(BATCH, { out: batchOut, force: true }));
  expect(forced).toEqual(batch);
  for (const [index, after] of identitiesOf(kept).entries()) {
    expect(after.mtimeMs, `file ${index}`).toBeGreaterThan(keptBefore[index]?.mtimeMs ?? Infinity);
  }
  expect(samePngs(gone, recordOf(second, REPLY_REQUEST))).toBe(true);
}, 120_000);

test("a bad line takes the records before it with it silently: the first request's record is on stdout when the second line is refused", async () => {
  const record = EXPECTED_TEXT.replaceAll("<out>", cliOut);

  expect(await run(SCRIPT, ["--out", cliOut], { stdin: `${REQUESTS_TEXT}{"text"\n` })).toEqual({
    exitCode: 1,
    stdout: record,
    stderr: '{"error":"line 2 is not JSON","path":"-","kind":"refused"}\n',
  });
});

test("a run that stops on a bad line still owes the reader every record before it: two hundred cached records written ahead of the bad line all reach a reader that starts late", async () => {
  const child = spawn(SCRIPT, ["--out", cliOut]);
  child.stdin.write(`${REQUESTS_TEXT.repeat(200)}{"text"\n`);
  child.stdin.end();
  await Bun.sleep(3_000);

  const [stdout, stderr, exitCode] = await Promise.all([
    textOf(child.stdout),
    textOf(child.stderr),
    child.exited,
  ]);
  expect(exitCode).toBe(1);
  expect(stderr).toBe('{"error":"line 201 is not JSON","path":"-","kind":"refused"}\n');
  expect(stdout).toBe(EXPECTED_TEXT.replaceAll("<out>", cliOut).repeat(200));
}, 60_000);

test("a caller that keeps stdin open after the error line holds the process silently: one bad line on a stdin that stays open ends the run within 4 s", async () => {
  const child = spawn(SCRIPT, ["--out", cliOut]);
  child.stdin.write('{"text"\n');
  child.stdin.flush();

  const outcome = await Promise.race([child.exited, Bun.sleep(4_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  expect(outcome).toBe(1);
  expect(await textOf(child.stderr)).toBe(
    '{"error":"line 1 is not JSON","path":"-","kind":"refused"}\n',
  );
  expect(await textOf(child.stdout)).toBe("");
}, 10_000);

test("a reader that leaves early crashes the run silently: stdout closed after the first of two records ends the run with exit 0 and nothing on stderr", async () => {
  const child = spawn(SCRIPT, ["--out", cliOut]);
  child.stdin.write(`${REQUESTS_TEXT}${JSON.stringify(OTHER_DIAGRAM)}\n`);
  child.stdin.end();
  const reader = child.stdout.getReader();
  const first = DECODER.decode((await reader.read()).value);
  await reader.cancel();

  const outcome = await Promise.race([child.exited, Bun.sleep(15_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  expect(first).toBe(EXPECTED_TEXT.replaceAll("<out>", cliOut));
  expect(outcome).toBe(0);
  expect(await textOf(child.stderr)).toBe("");
}, 20_000);

test("a reader that leaves mid-stream keeps the run rendering silently: stdout cancelled after the first of three records, stdin held open, ends the run with exit 0, nothing on stderr, and the third reply never rendered", async () => {
  const child = spawn(SCRIPT, ["--out", cliOut]);
  child.stdin.write(
    `${REQUESTS_TEXT}${JSON.stringify(GOOD_DIAGRAM)}\n${JSON.stringify(WIDE_WORD)}\n`,
  );
  child.stdin.flush();
  const reader = child.stdout.getReader();
  const first = DECODER.decode((await reader.read()).value);
  await reader.cancel();

  const outcome = await Promise.race([child.exited, Bun.sleep(15_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();
  child.stdin.end();
  expect(first).toBe(EXPECTED_TEXT.replaceAll("<out>", cliOut));
  expect(outcome).toBe(0);
  expect(await textOf(child.stderr)).toBe("");
  const third = sha256(WIDE_WORD.text);
  expect(readdirSync(cliOut).filter((name) => name.startsWith(third))).toEqual([]);
}, 20_000);

test("the run stops honouring its signal silently: after the first record and an abort, asking for the next is done, the input pulled once and its return already run", async () => {
  const stalling = counting(REPLY_REQUEST, "stall");
  const departure = new AbortController();
  const generator = renderReplies(stalling.source, { out: cliOut, signal: departure.signal });

  expect((await generator.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([generator.next(), Bun.sleep(5_000).then(() => "hung")]);
  expect(second).toEqual({ value: undefined, done: true });
  expect(stalling.returnState).toBe("completed");
  expect(stalling.pulls).toBe(1);
}, 20_000);

test("a browser gone before the context opens escapes the JSON error line silently: a reply whose context cannot open is refused as a RenderError naming the reply with Playwright's words", async () => {
  await using session = await openSession();
  await session.browser.close();
  const hash = sha256(REPLY_REQUEST.text);
  const files = {
    full: join(cliOut, "faulty-full.png"),
    first: join(cliOut, "faulty-first.png"),
    record: join(cliOut, "faulty.json"),
  };

  const failure: unknown = await renderOne(session, REPLY_REQUEST.text, files, hash).then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(failure).toBeInstanceOf(RenderError);
  expect(failure).toMatchObject({ textHash: hash, kind: "refused" });
  expect((failure as Error).message).toMatch(new RegExp(`^reply ${hash}: .*has been closed`));
}, 20_000);

for (const { name, step, page: overrides, kind, message } of CAPTURE_FAILURES) {
  test(`a capture failure escapes the JSON error line or its kind silently: a page whose ${step} ${name} is reported as a RenderError of kind ${kind} naming the reply and the page's first line, and as the stderr line Python reads`, async () => {
    const page = fakePage(overrides);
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
    const hash = sha256(REPLY_REQUEST.text);
    // Never written: the capture fails before any file is.
    const files = {
      full: join(cliOut, "unwritten-full.png"),
      first: join(cliOut, "unwritten-first.png"),
      record: join(cliOut, "unwritten.json"),
    };

    const failure: unknown = await renderOne(session, REPLY_REQUEST.text, files, hash).then(
      () => undefined,
      (thrown: unknown) => thrown,
    );
    expect(failure).toBeInstanceOf(RenderError);
    expect(failure).toMatchObject({ textHash: hash, kind });
    expect((failure as Error).message).toBe(`reply ${hash}: ${message}`);
    expect(failureLine(failure as RenderError, "-")).toBe(
      `{"error":"reply ${hash}: ${message}","path":"-","kind":"${kind}","text_hash":"${hash}"}`,
    );
  });
}

for (const { name, args, stdin, env, ...expected } of RUNS) {
  test(`the exit codes and the stderr contract the Python side reads: ${name}`, async () => {
    using own = mkdtempDisposableSync(SCRATCH_PREFIX);
    const given = args.map((arg) => under(own.path, arg));
    const vars = Object.fromEntries(
      Object.entries(env ?? {}).map(([key, value]) => [key, value && under(own.path, value)]),
    );

    expect(await run(SCRIPT, given, { stdin, env: { ...process.env, ...vars } })).toEqual(expected);
  });
}

test("a greedy --out would take the next flag as its directory and write there: --out --force exits 2 and creates nothing", async () => {
  using own = mkdtempDisposableSync(SCRATCH_PREFIX);

  expect(await run(SCRIPT, ["--out", "--force", join(ROOT, REQUESTS)], { cwd: own.path })).toEqual({
    exitCode: 2,
    stdout: "",
    stderr:
      "error: option '--out <dir>' argument '--force' is invalid. a flag, not a value\nnext: rerun with --help\n",
  });
  expect(lstatSync(join(own.path, "--force"), { throwIfNoEntry: false })).toBeUndefined();
});
