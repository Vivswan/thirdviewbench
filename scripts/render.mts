#!/usr/bin/env bun
// Markdown replies to PNG screenshots, a JSON Lines stream in and one out, the form the Python side
// will spawn. Every reply renders in a browser context of its own: Chromium rasterises a block's
// edges differently once a page has rendered something before. The shapes are the pydantic models in
// src/thirdviewbench/contracts/render.py, read here through generated/render.schema.ts.

import { createHash } from "node:crypto";
import {
  createReadStream,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import tailwind from "bun-plugin-tailwind";
import type { FromSchema } from "json-schema-to-ts";
import { type Browser, type BrowserContext, chromium, type Page } from "playwright";

import { renderRequestSchema, renderSchema } from "../generated/render.schema.ts";
import packageJson from "../package.json" with { type: "json" };

const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

const SYNOPSIS = "bun scripts/render.mts --out <dir> [--force] [<requests.jsonl>]";
const USAGE = [
  `usage: ${SYNOPSIS}`,
  "  renders each reply to two PNG files under --out and prints its JSON line as soon as rendered or",
  "  found there, in input order; the requests are read one line at a time, so a caller may write one",
  "  and read its record before the next",
  '  <requests.jsonl>  the replies, one {"text": <markdown>} per line (default: stdin, recorded as',
  '                    path "-")',
  "  --out <dir>       where the PNG files go: <text_hash>-full.png and <text_hash>-first.png,",
  "                    beside the reply's record <text_hash>.json; a reply already there is not",
  "                    rendered again",
  "  --force           render every reply again",
  "  --help, -h        print this block",
  "a reply: the Render of src/thirdviewbench/contracts/render.py, checked against",
  "         generated/render.schema.ts",
  "exits:  0  every reply rendered, or found under --out",
  '        1  one JSON line on stderr, {"error": <message>, "path": <requests>, "text_hash"?: <hash>},',
  "           when the requests could not be read, a line is not a RenderRequest, the page failed to",
  "           build or load, --out or the build directory could not be made, or a reply failed to",
  "           render, overflowed the page's width, or failed the schema; text_hash names the reply",
  "           when one did, and the records printed before it stand",
  "        2  usage",
].join("\n");

const FLAGS = {
  out: { type: "string" },
  force: { type: "boolean", default: false },
  help: { type: "boolean", short: "h" },
} as const;

const WIDTH = 720;
const FIRST_SCREEN_HEIGHT = 900;
const THEME = "light";
const RENDERER = "streamdown";
const PAGE_DIR = join(import.meta.dir, "render");
const PAGE_SOURCES = ["index.html", "app.css", "main.tsx"];
const BUILD_PREFIX = join(tmpdir(), "thirdviewbench-render-");

// The packages whose version can move a pixel, so each is part of the settings hash.
const PINS = { ...packageJson.dependencies, ...packageJson.devDependencies };
const PAGE_PACKAGES = [
  "streamdown",
  "@streamdown/code",
  "@streamdown/math",
  "@streamdown/mermaid",
  "katex",
  "mermaid",
  "shiki",
  "tailwindcss",
] as const satisfies readonly (keyof typeof PINS)[];

// A tile rastered in two passes shades an edge one level off a tile rastered whole.
const LAUNCH = { args: ["--disable-partial-raster"] };
const CONTEXT = {
  viewport: { width: WIDTH, height: FIRST_SCREEN_HEIGHT },
  deviceScaleFactor: 1,
  colorScheme: THEME,
  reducedMotion: "reduce",
} as const;
const SCREENSHOT = { animations: "disabled", scale: "css" } as const;
const FIRST_SCREEN = { x: 0, y: 0, width: WIDTH, height: FIRST_SCREEN_HEIGHT };

const ABORTED = Symbol("aborted");

const AJV = new Ajv2020();
const validateRequest = AJV.compile<RenderRequest>(renderRequestSchema);
const validateRender = AJV.compile<Render>(renderSchema);

/** One reply to render, the shape generated/render.schema.ts declares. */
export type RenderRequest = FromSchema<typeof renderRequestSchema>;

/** One rendered reply, the shape generated/render.schema.ts declares. */
export type Render = FromSchema<typeof renderSchema>;

/** Where the PNG files go, whether replies already there are rendered again, and the signal whose abort pulls no further request. */
export interface RenderOptions {
  readonly out: string;
  readonly force?: boolean;
  readonly signal?: AbortSignal;
}

/** A PNG's size in CSS px, as its header declares it. */
export interface Size {
  readonly width: number;
  readonly height: number;
}

type Args = ReturnType<typeof parseArgs<{ options: typeof FLAGS; allowPositionals: true }>>;

/** The reply's two captures before anything is checked or written. */
interface Captures {
  readonly full: Uint8Array;
  readonly first: Uint8Array;
}

/** The three files of one reply under --out. */
interface Files {
  readonly full: string;
  readonly first: string;
  readonly record: string;
}

/** What this run renders under, fixed once the browser is up. */
interface Settings {
  readonly rendererVersion: string;
  readonly browser: string;
  readonly hash: string;
}

/** The built page and the browser that opens it; disposing closes the browser and removes the build directory. */
interface Session extends AsyncDisposable {
  readonly browser: Browser;
  readonly url: string;
  readonly settings: Settings;
}

/** A failure the command reports as one JSON line on stderr, naming the reply when one reply failed. */
class RenderError extends Error {
  constructor(
    message: string,
    readonly textHash?: string,
  ) {
    super(message);
  }
}

/** The reader closed stdout, so the run ends quietly: nothing more to write, nothing to report. */
class ReaderGone extends Error {}

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function firstLine(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  return message.split("\n")[0] ?? message;
}

/** An fs error's code, the one part of it the stderr line carries. */
function errorCode(error: unknown): string {
  return error instanceof Error && "code" in error ? String(error.code) : "unknown";
}

/**
 * The size a PNG's header declares, by path or by bytes. Only the header is read, so a file cut
 * after it still answers.
 *
 * @throws {RenderError} the file is missing, cut inside its header, or not a PNG
 */
export async function pngSize(png: string | Uint8Array): Promise<Size> {
  const name = typeof png === "string" ? png : "the capture";
  let metadata: Awaited<ReturnType<Bun.Image["metadata"]>>;
  try {
    metadata = await new Bun.Image(png).metadata();
  } catch (error) {
    throw new RenderError(`${name}: ${firstLine(error)}`);
  }

  if (metadata.format !== "png") throw new RenderError(`${name} is not a PNG`);
  return { width: metadata.width, height: metadata.height };
}

/** Write `bytes` to `path`; an fs failure becomes the reply's RenderError, carrying the error's code. */
function writeOrRefuse(path: string, bytes: Uint8Array | string, textHash?: string): void {
  try {
    writeFileSync(path, bytes);
  } catch (error) {
    throw new RenderError(`${errorCode(error)}: cannot write ${path}`, textHash);
  }
}

/** Remove the reply's record before its PNG files are overwritten: a hit needs the record, so a write that stops short is never served. */
function invalidate(files: Files, textHash: string): void {
  try {
    rmSync(files.record, { force: true });
  } catch (error) {
    throw new RenderError(`${errorCode(error)}: cannot remove ${files.record}`, textHash);
  }
}

/** The settings hash the record at `path` carries, or undefined when there is no readable record. */
// A cache probe: a missing, unreadable or malformed record is a miss, never an error.
function recordedSettingsHash(path: string): string | undefined {
  let text: string;
  try {
    text = readFileSync(path, "utf8");
  } catch {
    return undefined;
  }

  try {
    const record: unknown = JSON.parse(text);
    if (typeof record !== "object" || record === null) return undefined;
    if (!("settings_hash" in record) || typeof record.settings_hash !== "string") return undefined;
    return record.settings_hash;
  } catch {
    return undefined;
  }
}

/** The full page's height when the reply's three files are in place and were rendered under this run's settings. */
async function cachedHeight(files: Files, settings: Settings): Promise<number | undefined> {
  if (recordedSettingsHash(files.record) !== settings.hash) return undefined;

  try {
    const full = await pngSize(files.full);
    await pngSize(files.first);
    return full.width === WIDTH ? full.height : undefined;
  } catch {
    return undefined;
  }
}

function filesOf(out: string, textHash: string): Files {
  return {
    full: join(out, `${textHash}-full.png`),
    first: join(out, `${textHash}-first.png`),
    record: join(out, `${textHash}.json`),
  };
}

/** Build the page into `dir` as one self-contained index.html. */
async function buildPage(dir: string): Promise<string> {
  const result = await Bun.build({
    entrypoints: [join(PAGE_DIR, "index.html")],
    outdir: dir,
    compile: true,
    target: "browser",
    minify: true,
    define: { "process.env.NODE_ENV": '"production"' },
    plugins: [tailwind],
  });
  if (!result.success) {
    throw new RenderError(`the page failed to build: ${result.logs.map(String).join("; ")}`);
  }

  return join(dir, "index.html");
}

/** The settings this run renders under, hashed in one fixed order; the page's own sources stand for every pin inside them. */
function settingsOf(browser: Browser): Settings {
  const versions = Object.fromEntries(PAGE_PACKAGES.map((name) => [name, PINS[name]]));
  const page = sha256(
    PAGE_SOURCES.map((name) => readFileSync(join(PAGE_DIR, name), "utf8")).join("\n"),
  );
  const browserName = `${chromium.name()} ${browser.version()}`;

  const settings = {
    versions,
    page,
    width: WIDTH,
    first_screen_height: FIRST_SCREEN_HEIGHT,
    theme: THEME,
    browser: browserName,
    launch: LAUNCH,
  };
  return {
    rendererVersion: PINS.streamdown,
    browser: browserName,
    hash: sha256(JSON.stringify(settings)),
  };
}

/**
 * Build the page and launch the browser; whatever fails on the way is cleaned up here.
 *
 * @returns the session, which closes the browser and removes the build directory when disposed
 * @throws {RenderError} the build directory could not be made, or the page failed to build or the browser to launch
 */
export async function openSession(): Promise<Session> {
  await using stack = new AsyncDisposableStack();
  let buildDir: string;
  try {
    buildDir = stack.adopt(mkdtempSync(BUILD_PREFIX), (dir) =>
      rmSync(dir, { recursive: true, force: true }),
    );
  } catch (error) {
    throw new RenderError(`${errorCode(error)}: cannot create the build directory`);
  }

  try {
    const url = pathToFileURL(await buildPage(buildDir)).href;
    const browser = stack.use(await chromium.launch(LAUNCH));
    const settings = settingsOf(browser);

    const owned = stack.move();
    return { browser, url, settings, [Symbol.asyncDispose]: () => owned.disposeAsync() };
  } catch (error) {
    if (error instanceof RenderError) throw error;
    throw new RenderError(`the page failed to open: ${firstLine(error)}`);
  }
}

/** Open the built page in `context`, with every request but the page itself refused so nothing reaches the network. */
async function openPage(context: BrowserContext, url: string): Promise<Page> {
  await context.route("**/*", (route) => {
    if (route.request().url() === url) return route.continue();
    return route.abort();
  });

  const page = await context.newPage();
  await page.goto(url);
  await page.waitForFunction(() => typeof window.render === "function");
  return page;
}

/** The reply's two captures from a browser context of its own. */
async function capture(session: Session, text: string): Promise<Captures> {
  await using context = await session.browser.newContext(CONTEXT);
  const page = await openPage(context, session.url);
  await page.evaluate((reply) => window.render(reply), text);

  const full = await page.screenshot({ fullPage: true, ...SCREENSHOT });
  const first = await page.screenshot({ clip: FIRST_SCREEN, ...SCREENSHOT });
  return { full, first };
}

/**
 * Render `text` in a context of its own and write its two PNG files.
 *
 * @returns the full page's height
 * @throws {RenderError} the browser step failed anywhere from the context to the second capture, the layout overflowed the width, or a PNG could not be written
 */
export async function renderOne(
  session: Session,
  text: string,
  files: Files,
  textHash: string,
): Promise<number> {
  let captures: Captures;
  try {
    captures = await capture(session, text);
  } catch (error) {
    throw new RenderError(`reply ${textHash}: ${firstLine(error)}`, textHash);
  }

  const size = await pngSize(captures.full);
  if (size.width !== WIDTH) {
    throw new RenderError(
      `reply ${textHash}: the page is ${size.width} px wide, not ${WIDTH}`,
      textHash,
    );
  }

  writeOrRefuse(files.full, captures.full, textHash);
  writeOrRefuse(files.first, captures.first, textHash);
  return size.height;
}

/** The reply's record, refused when it fails the schema. */
function recordOf(textHash: string, files: Files, settings: Settings, pageHeight: number): Render {
  const record: Render = {
    text_hash: textHash,
    full_page: files.full,
    first_screen: files.first,
    width: WIDTH,
    first_screen_height: FIRST_SCREEN_HEIGHT,
    page_height: pageHeight,
    theme: THEME,
    renderer: RENDERER,
    renderer_version: settings.rendererVersion,
    browser: settings.browser,
    settings_hash: settings.hash,
  };
  if (!validateRender(record)) {
    throw new RenderError(`reply ${textHash}: ${AJV.errorsText(validateRender.errors)}`, textHash);
  }

  return record;
}

/** The reply's record: read back from `out` when it is there under this run's settings, else rendered and written. */
async function recordFor(
  session: Session,
  options: RenderOptions,
  request: RenderRequest,
): Promise<Render> {
  const textHash = sha256(request.text);
  const files = filesOf(options.out, textHash);

  const kept = options.force === true ? undefined : await cachedHeight(files, session.settings);
  if (kept !== undefined) return recordOf(textHash, files, session.settings, kept);

  invalidate(files, textHash);
  const height = await renderOne(session, request.text, files, textHash);
  const record = recordOf(textHash, files, session.settings, height);
  writeOrRefuse(files.record, `${JSON.stringify(record)}\n`, textHash);
  return record;
}

/**
 * The items of `source` until it ends or `signal` aborts: after an abort nothing is pulled again, and
 * a pull in flight, which cannot be cancelled, is left to the source and no longer waited on. Each
 * pull listens for the abort on its own, from before it starts until it settles, so a source aborting
 * inside its own pull is heard and a finished item is not kept reachable by the run.
 */
async function* until<T>(
  source: Iterable<T> | AsyncIterable<T>,
  signal: AbortSignal | undefined,
): AsyncGenerator<T> {
  if (signal === undefined) return yield* source;

  const iterator =
    Symbol.asyncIterator in source ? source[Symbol.asyncIterator]() : source[Symbol.iterator]();
  let pending = false;
  let exhausted = false;

  try {
    while (!signal.aborted) {
      const next = await new Promise<IteratorResult<T> | typeof ABORTED>((resolve, reject) => {
        const onAbort = (): void => resolve(ABORTED);
        signal.addEventListener("abort", onAbort, { once: true });
        pending = true;
        new Promise<IteratorResult<T>>((pulled) => pulled(iterator.next()))
          .finally(() => {
            pending = false;
            signal.removeEventListener("abort", onAbort);
          })
          .then(resolve, reject);
      });
      if (next === ABORTED) return;

      if (next.done === true) {
        exhausted = true;
        return;
      }

      yield next.value;
    }
  } finally {
    // The source's own return runs on an early exit only, as for await has it: awaited, unless a pull
    // is still pending, behind which it would queue, so then it is only started.
    if (pending) void Promise.resolve(iterator.return?.()).catch(() => undefined);
    else if (!exhausted) await iterator.return?.();
  }
}

/**
 * Render each reply to its full-page and first-screen PNG files under `options.out`, yielding its record
 * as soon as it is rendered or found there, in input order, until the requests end or the signal
 * aborts.
 *
 * @param requests - the replies, each rendered once; a reply already under `out` is read back unless `options.force`
 * @throws {RenderError} `out` cannot be written, the page failed to build or open, or a reply failed to render or to fit the schema
 */
export async function* renderReplies(
  requests: Iterable<RenderRequest> | AsyncIterable<RenderRequest>,
  options: RenderOptions,
): AsyncGenerator<Render> {
  try {
    mkdirSync(options.out, { recursive: true });
  } catch (error) {
    throw new RenderError(`${errorCode(error)}: cannot write under --out`);
  }

  // A run already aborted launches no browser; from here on the signal is until's.
  if (options.signal?.aborted === true) return;
  await using session = await openSession();

  for await (const request of until(requests, options.signal)) {
    yield await recordFor(session, options, request);
  }
}

function usage(message: string): never {
  console.error(`usage: ${message}\n  ${SYNOPSIS}\nnext: rerun with --help`);
  process.exit(EXIT_USAGE);
}

function readArgs(argv: readonly string[]): Args {
  try {
    return parseArgs({ args: [...argv], options: FLAGS, allowPositionals: true, strict: true });
  } catch (error) {
    usage(error instanceof Error ? error.message : String(error));
  }
}

/** The request on line `index` of the input, refused when the line is not JSON or not a RenderRequest. */
function requestOf(line: string, index: number): RenderRequest {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    throw new RenderError(`line ${index} is not JSON`);
  }

  if (!validateRequest(parsed)) {
    throw new RenderError(`line ${index}: ${AJV.errorsText(validateRequest.errors)}`);
  }

  return parsed;
}

/**
 * The requests, one per line as the lines arrive, from stdin for "-", until the input ends or `signal`
 * aborts. A final newline closes the last line rather than opening an empty one. A read error is
 * reported by its code alone; the stderr line names the path.
 */
async function* readRequests(path: string, signal: AbortSignal): AsyncGenerator<RenderRequest> {
  const input = path === "-" ? process.stdin : createReadStream(path);
  const lines = createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY });
  const stop = (): void => {
    lines.close();
    input.destroy();
  };
  signal.addEventListener("abort", stop, { once: true });

  let index = 0;
  try {
    for await (const line of lines) {
      index += 1;
      yield requestOf(line, index);
    }
  } catch (error) {
    if (error instanceof RenderError) throw error;
    throw new RenderError(`${errorCode(error)}: cannot read the requests`);
  } finally {
    // A caller still holding stdin open after the error line must not hold the process with it.
    signal.removeEventListener("abort", stop);
    stop();
  }
}

/**
 * Write one record line and wait until stdout has taken it, so a slow reader paces the run.
 *
 * @throws {ReaderGone} the reader has closed stdout
 */
async function writeRecord(record: Render): Promise<void> {
  if (!process.stdout.writable) throw new ReaderGone();

  try {
    await new Promise<void>((resolve, reject) => {
      process.stdout.write(`${JSON.stringify(record)}\n`, (error) => {
        if (error) reject(error);
        else resolve();
      });
    });
  } catch (error) {
    if (errorCode(error) === "EPIPE") throw new ReaderGone();
    throw error;
  }
}

if (import.meta.main) {
  const { values, positionals } = readArgs(process.argv.slice(2));
  if (values.help === true) {
    console.log(USAGE);
    process.exit(0);
  }

  if (values.out === undefined) usage("--out <dir> is required");
  if (positionals.length > 1) usage(`one requests file at most, got ${positionals.length}`);
  const path = positionals[0] ?? "-";

  // A reader that leaves early breaks the pipe, and bun reports the EPIPE after the write that met it.
  // The departure aborts the run: no further reply starts, the input closes, nothing more is written.
  const departure = new AbortController();
  process.stdout.on("error", (error: NodeJS.ErrnoException) => {
    if (error.code !== "EPIPE") throw error;
    departure.abort();
  });

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const options = { out: values.out, force: values.force, signal: departure.signal };
    for await (const record of renderReplies(readRequests(path, departure.signal), options)) {
      if (departure.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      departure.abort();
    } else if (error instanceof RenderError) {
      console.error(JSON.stringify({ error: error.message, path, text_hash: error.textHash }));
      process.exitCode = EXIT_FAILED;
    } else {
      throw error;
    }
  }
}
