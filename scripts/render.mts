#!/usr/bin/env bun
// Markdown replies to PNG screenshots, a JSON Lines stream in and one out, the form the Python side
// will spawn. Every reply renders in a browser context of its own: Chromium rasterises a block's
// edges differently once a page has rendered something before. The shapes are the pydantic models in
// src/thirdviewbench/contracts/render.py, read here through generated/render.schema.ts.

import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { Ajv2020 } from "ajv/dist/2020.js";
import type { BunPlugin } from "bun";
import tailwind from "bun-plugin-tailwind";
import type { FromSchema } from "json-schema-to-ts";
import { type Browser, type BrowserContext, chromium, errors, type Page } from "playwright";

import { renderRequestSchema, renderSchema } from "../generated/render.schema.ts";
import packageJson from "../package.json" with { type: "json" };
import type { RenderWindow } from "./render/window.ts";
import {
  command,
  EXIT_FAILED,
  type FailureLine,
  type HelpText,
  type WindowFlag,
  withWindowOption,
} from "./shared/cli.mts";
import { windowed } from "./shared/runner.mts";
import {
  errorCode,
  ReaderGone,
  readerDeparture,
  readLines,
  until,
  writeRecord,
} from "./shared/stream.mts";

const HELP: HelpText = {
  description:
    "renders each reply to two PNG files under --out and prints its JSON line as soon as rendered " +
    "or found there, in input order, up to --window replies at once, each in a browser context of " +
    "its own; a request is read only while a slot is free, so a caller may write one and read its " +
    "record before the next",
  input: ["requests.jsonl", 'one reply {"text": <markdown>} per line'],
  footer: {
    "Records:": {
      reply:
        "the Render of src/thirdviewbench/contracts/render.py, checked against " +
        "generated/render.schema.ts",
    },
    "Exits:": {
      0: "every reply rendered, or found under --out",
      1:
        "one JSON line on stderr, the FailureLine of src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "timeout" | "refused", ' +
        '"line"?: <n>, "text_hash"?: <hash>}, when the requests could not be read, a line is not a ' +
        "RenderRequest, the page failed to build or load, --out or the build directory could not " +
        "be made, or a reply failed to render, overflowed the page's width, or failed the schema; " +
        "text_hash names the reply when one did, kind is timeout when a browser step or the " +
        "page's settle deadline ran out on that reply, which a run again may get past, and refused " +
        "otherwise, and the records printed before it stand",
      2: "usage",
    },
  },
};

const WIDTH = 720;
const FIRST_SCREEN_HEIGHT = 900;
const THEME = "light";
const RENDERER = "streamdown";
const PAGE_DIR = join(import.meta.dir, "render");
const PAGE_SOURCES = ["index.html", "app.css", "main.tsx", "window.ts"];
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

const AJV = new Ajv2020();
const validateRequest = AJV.compile<RenderRequest>(renderRequestSchema);
const validateRender = AJV.compile<Render>(renderSchema);

/** One reply to render, the shape generated/render.schema.ts declares. */
export type RenderRequest = FromSchema<typeof renderRequestSchema>;

/** One rendered reply, the shape generated/render.schema.ts declares. */
export type Render = FromSchema<typeof renderSchema>;

/** Where the PNG files go, whether replies already there are rendered again, how many replies render at once, and the signal whose abort pulls no further request. */
export interface RenderOptions {
  readonly out: string;
  readonly force?: boolean;
  readonly window?: number;
  readonly signal?: AbortSignal;
}

/** A PNG's size in CSS px, as its header declares it. */
export interface Size {
  readonly width: number;
  readonly height: number;
}

/** The flags, as commander hands them to `main`. */
interface Flags extends WindowFlag {
  readonly out: string;
  readonly force?: boolean;
}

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

/** What the failure line says of a failure: a deadline that ran out on the reply, a browser step's or the page's settle deadline, which a run again may get past, or anything else, final for that reply. */
type FailureKind = FailureLine["kind"];

/** A failure the command reports as one JSON line on stderr, naming the reply when one reply failed, with its kind and the request's 1-based line when it is known. */
export class RenderError extends Error {
  constructor(
    message: string,
    readonly textHash?: string,
    readonly kind: FailureKind = "refused",
    readonly line?: number,
  ) {
    super(message);
  }

  /** The same failure, naming the request's line. */
  at(line: number): RenderError {
    return new RenderError(this.message, this.textHash, this.kind, line);
  }
}

/** The page's settle deadline passed with blocks still rendering: a deadline like the screenshot's, which a run again may get past. */
class SettleTimeout extends Error {
  constructor(pending: number) {
    super(`${pending} block(s) still rendering at the settle deadline`);
  }
}

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function firstLine(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  return message.split("\n")[0] ?? message;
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

/**
 * The CSS root the build sees: a one-line file in `dir` importing app.css. The tailwind plugin skips a
 * root whose path holds /.bun/, where an isolated install puts this package, while app.css's own
 * imports and @source globs still resolve from where it is.
 */
function cssRoot(dir: string): BunPlugin {
  const root = join(dir, "page.css");
  writeFileSync(root, `@import ${JSON.stringify(join(PAGE_DIR, "app.css"))};\n`);

  return {
    name: "css root outside the install",
    setup(build) {
      build.onResolve({ filter: /(^|\/)app\.css$/ }, () => ({ path: root }));
    },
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
    plugins: [cssRoot(dir), tailwind],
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
  await page.waitForFunction(() => typeof (globalThis as RenderWindow).render === "function");
  return page;
}

/** Whether a capture failure is a deadline that ran out, Playwright's own or the page's settle deadline, which a run again may get past. */
function timedOut(error: unknown): boolean {
  return error instanceof errors.TimeoutError || error instanceof SettleTimeout;
}

/** The reply's two captures from a browser context of its own. */
async function capture(session: Session, text: string): Promise<Captures> {
  await using context = await session.browser.newContext(CONTEXT);
  const page = await openPage(context, session.url);
  const rendered = await page.evaluate((reply) => (globalThis as RenderWindow).render(reply), text);
  if (!rendered.settled) throw new SettleTimeout(rendered.pending);

  const full = await page.screenshot({ fullPage: true, ...SCREENSHOT });
  const first = await page.screenshot({ clip: FIRST_SCREEN, ...SCREENSHOT });
  return { full, first };
}

/**
 * Render `text` in a context of its own and write its two PNG files.
 *
 * @returns the full page's height
 * @throws {RenderError} the browser step failed anywhere from the context to the second capture, kind timeout when a deadline ran out, the layout overflowed the width, or a PNG could not be written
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
    const kind = timedOut(error) ? "timeout" : "refused";
    throw new RenderError(`reply ${textHash}: ${firstLine(error)}`, textHash, kind);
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

/** The renders in flight by text hash, so a reply repeated within one window renders once and the later requests take its record. */
type Rendering = Map<string, Promise<Render>>;

/** The record for `request`, from the render of the same reply already in flight when there is one, else from a render of its own kept in flight until it settles. */
function recordOnce(
  session: Session,
  options: RenderOptions,
  request: RenderRequest,
  rendering: Rendering,
): Promise<Render> {
  const textHash = sha256(request.text);
  const inFlight = rendering.get(textHash);
  if (inFlight !== undefined) return inFlight;

  const started = recordFor(session, options, request).finally(() => {
    rendering.delete(textHash);
  });
  rendering.set(textHash, started);
  return started;
}

/** The record for the request on `line`, any failure naming the line; undefined when the run was aborted meanwhile. */
async function recordAt(
  session: Session,
  options: RenderOptions,
  request: RenderRequest,
  line: number,
  rendering: Rendering,
): Promise<Render | undefined> {
  try {
    return await recordOnce(session, options, request, rendering);
  } catch (error) {
    if (options.signal?.aborted === true) return undefined;
    if (error instanceof RenderError) throw error.at(line);
    throw error;
  }
}

/**
 * Render each reply to its full-page and first-screen PNG files under `options.out`, yielding its record
 * as soon as it is rendered or found there, in input order, up to `options.window` replies at once,
 * each in a browser context of its own and a reply repeated within the window rendered once, until
 * the requests end or the signal aborts.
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
  const rendering: Rendering = new Map();

  yield* windowed(
    until(requests, options.signal),
    (request, line) => recordAt(session, options, request, line, rendering),
    options.window ?? 1,
    options.signal,
  );
}

/** The request on line `index` of the input, refused when the line is not JSON or not a RenderRequest. */
function requestOf(line: string, index: number): RenderRequest {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    throw new RenderError(`line ${index} is not JSON`, undefined, "refused", index);
  }

  if (!validateRequest(parsed)) {
    const fault = AJV.errorsText(validateRequest.errors);
    throw new RenderError(`line ${index}: ${fault}`, undefined, "refused", index);
  }

  return parsed;
}

/** The requests, one per line as the lines arrive, until the input ends or `signal` aborts. A read error is reported by its code alone; the stderr line names the path. */
async function* readRequests(path: string, signal: AbortSignal): AsyncGenerator<RenderRequest> {
  try {
    for await (const { number, text } of readLines(path, signal)) yield requestOf(text, number);
  } catch (error) {
    if (error instanceof RenderError) throw error;
    throw new RenderError(`${errorCode(error)}: cannot read the requests`);
  }
}

/** The failure as the one JSON line the Python side reads: the message, the input path, the kind, and the reply's text_hash when one reply failed. */
export function failureLine(error: RenderError, path: string): string {
  const line: FailureLine = {
    error: error.message,
    path,
    kind: error.kind,
    line: error.line,
    text_hash: error.textHash,
  };
  return JSON.stringify(line);
}

/** The command past its flags: each record written as it comes, or a failure as one JSON line on stderr and EXIT_FAILED. */
async function main(path: string, flags: Flags): Promise<void> {
  // The reader's departure aborts the run: no further reply starts, the input closes, nothing more is written.
  const departure = readerDeparture();

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const options = {
      out: flags.out,
      force: flags.force,
      window: flags.window,
      signal: departure.signal,
    };
    for await (const record of renderReplies(readRequests(path, departure.signal), options)) {
      if (departure.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      departure.abort();
    } else if (error instanceof RenderError) {
      console.error(failureLine(error, path));
      process.exitCode = EXIT_FAILED;
      // The replies still in flight beside the failed one end now, and the input is released.
      departure.abort();
    } else {
      throw error;
    }
  }
}

if (import.meta.main) {
  await withWindowOption(
    command(HELP)
      .requiredOption(
        "--out <dir>",
        "where the PNG files go: <text_hash>-full.png and <text_hash>-first.png, beside the reply's " +
          "record <text_hash>.json; a reply already there is not rendered again",
      )
      .option("--force", "render every reply again"),
  )
    .action(main)
    .parseAsync();
}
