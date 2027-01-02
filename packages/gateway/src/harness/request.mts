// The harness worker's work, callable in process, the module package.json exports as "./harness": each
// request a cell's cut trajectory, harness, model, turn and files, each answer the request verbatim
// derives for it, provider-neutral, with its map, its profile and what the write dropped. The shapes
// are the pydantic models in packages/bench/src/thirdviewbench/contracts/harness.py, read here
// through packages/gateway/generated/harness.schema.ts.
//
// One request at a time over one fixed root: the workspace and the user home sit at fixed paths under
// the root, so the working directory the harness prints is the same in every run and a context's hash
// reproduces. The worker removes what it laid and nothing else: each request's files once it is
// answered, and the folders it made once the run is done; the cleanup's only input is the list of
// paths this run laid, empty until the first lay, never a reserved name, so content already under
// the root is the caller's and stays. A measurement's context depends on no file this run's
// worker did not lay: a request names every path any served harness reads under the workspace or
// the user home that it lays nothing at (the driver's table, held to verbatim's own discovery), and
// the worker refuses the derive when a file or a folder sits at one, without touching it; and a
// stopped worker (SIGTERM, SIGINT) removes what it laid before it goes. verbatim's cache sits
// under the bench's own cache
// folder, keyed by the verified version, so a bump fetches beside the old one; the shell slot is
// the library's own reading: for Antigravity bash on Linux whatever SHELL names, since build 872,
// and for the other three the login shell as each harness reads it. The derive runs no harness
// binary: it reads the stored
// profile; the first need of a harness fetches its binary into the cache and builds the profile,
// which runs the harness in verbatim's sandbox against a recorder. A failure names its place and
// kind, an OS failure by the system's words for its errno, never the OS's own text: every call of
// node:fs in this module goes through onDisk, the one step that words a failure so, and a cleanup
// that fails never outranks the run's own refusal.

import { createHash } from "node:crypto";
import * as fs from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import type { FromSchema } from "json-schema-to-ts";

import { harnessContextSchema, harnessRequestSchema } from "../../generated/harness.schema.ts";
import { AJV } from "../sessions/adapter.mts";
import { type Line, osWords, readLines, until } from "../shared/stream.mts";

/** One cell as asked, the shape generated/harness.schema.ts declares. */
export type HarnessRequest = FromSchema<typeof harnessRequestSchema>;

/** One cell's answer, the shape generated/harness.schema.ts declares; a field the contract leaves absent is optional here, as verbatim leaves it. */
export type HarnessContext = FromSchema<
  typeof harnessContextSchema,
  { keepDefaultedPropertiesOptional: true }
>;

/** Where the worker lays a request's placement and keeps verbatim's cache. */
export interface Roots {
  /** The folder the workspace and the user home sit under, at fixed names. */
  readonly root: string;

  /** The folder verbatim's cache tree sits under, as XDG_CACHE_HOME names one. */
  readonly cache: string;
}

/** The package verbatim's library is imported from, the exact prerelease package.json pins. */
const PACKAGE = "@vivswan/verbatim";

/** The two roots a placement file goes under, by the request's word for each. */
const WORKSPACE = "workspace";
const USER_HOME = "home";

/** The folder under the cache folder XDG names, or ~/.cache, that the bench's caches sit under, and the harness cache's own folder in it. */
const BENCH_CACHE = "thirdviewbench";
const HARNESS_CACHE = "harness";

/** The folder under the OS temp dir the fixed workspace and user home sit under. */
const DEFAULT_ROOT = "thirdviewbench-harness";

/** Checks a request against the contract before anything is laid. */
const validateRequest = AJV.compile<HarnessRequest>(harnessRequestSchema);

/** Checks an answer against the contract before it is written. */
const validateContext = AJV.compile<HarnessContext>(harnessContextSchema);

/** The library as this module imports it: the four calls the derive makes and the verbatim types they take. */
type Verbatim = typeof import("@vivswan/verbatim");

/** The library once imported, after the cache root is set in the environment it reads. */
let library: Promise<Verbatim> | undefined;

/** The settled harnesses by name, each settled once per process. */
const settled = new Map<string, Promise<Awaited<ReturnType<Verbatim["resolveHarness"]>>>>();

/**
 * A request refused, or the derive failed, for one request: its place and kind, a line's number, a
 * step on the file system by the system's words for the error's kind, or the library's class, never
 * a path and never the OS's or the library's own message; and the request's 1-based position among
 * the requests, or the line's number, where one is known.
 */
export class HarnessError extends Error {
  readonly request: number | undefined;
  readonly line: number | undefined;

  constructor(message: string, request?: number, line?: number) {
    super(message);
    this.request = request;
    this.line = line;
  }
}

/**
 * One step on the file system, the one way this module takes one: `step` names what the step does,
 * and a failure is refused under that name by the system's words for the error's kind, never the
 * OS's own text, which names the path. Every call of node:fs in this module goes through here, so a
 * step added tomorrow is inside by construction.
 *
 * @throws {HarnessError} the step failed, by its name and the system's words for its kind
 */
function onDisk<T>(step: string, call: () => T): T {
  try {
    return call();
  } catch (error) {
    throw new HarnessError(`cannot ${step}: ${osWords(error)}`);
  }
}

/** The roots a run uses when the flags name none: the fixed folder under the OS temp dir, and the harness cache under the bench's cache folder. */
export function defaultRoots(
  env: Readonly<Record<string, string | undefined>> = process.env,
): Roots {
  const xdg = env.XDG_CACHE_HOME;
  const cacheHome = xdg !== undefined && xdg !== "" ? xdg : join(homedir(), ".cache");

  return {
    root: join(tmpdir(), DEFAULT_ROOT),
    cache: join(cacheHome, BENCH_CACHE, HARNESS_CACHE),
  };
}

/** verbatim's library, imported once after the environment it reads is set: the cache root under XDG_CACHE_HOME. */
function libraryUnder(roots: Roots): Promise<Verbatim> {
  if (library === undefined) {
    process.env.XDG_CACHE_HOME = roots.cache;
    library = import(PACKAGE);
  }

  return library;
}

/** verbatim's exact version as npm names the release installed, read from the package's own package.json beside its entry. */
export function verbatimVersion(): string {
  const entry = fileURLToPath(import.meta.resolve(PACKAGE));
  const text = onDisk("read verbatim's package.json", () =>
    fs.readFileSync(join(dirname(entry), "..", "package.json"), "utf8"),
  );
  const released = JSON.parse(text) as { version: string };

  return released.version;
}

/** The first problem Ajv found, by its place and keyword alone, never the value. */
function problemOf(errors: typeof validateRequest.errors): string {
  const [first] = errors ?? [];
  if (first === undefined) return "outside its contract";

  return `${first.instancePath === "" ? "the record" : first.instancePath} ${first.keyword}`;
}

/** The request on one line, checked against the contract; a line that is no JSON object or no request is refused by its line. */
export function requestOf(line: Line): HarnessRequest {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line.text);
  } catch {
    throw new HarnessError(`line ${line.number} is not JSON`, undefined, line.number);
  }

  if (!validateRequest(parsed)) {
    throw new HarnessError(
      `line ${line.number} is no HarnessRequest: ${problemOf(validateRequest.errors)}`,
      undefined,
      line.number,
    );
  }

  return parsed;
}

/** The requests of the file at `path`, or of stdin, one per line, until the reader leaves. A failure of the input is refused by the system's words for its kind, with no request. */
export async function* readRequests(
  path: string,
  signal: AbortSignal,
): AsyncGenerator<HarnessRequest> {
  try {
    for await (const line of until(readLines(path, signal), signal)) yield requestOf(line);
  } catch (error) {
    if (error instanceof HarnessError) throw error;
    throw new HarnessError(`cannot read the requests: ${osWords(error)}`);
  }
}

/** The workspace and the user home under the root, and every path this run laid, in the order laid: the cleanup's only input. */
interface Placement {
  readonly workspace: string;
  readonly userHome: string;
  readonly laid: string[];
}

/** Make `path` with every missing parent, each folder made recorded as laid; a folder already there is the caller's, left as it is and never recorded. */
function madeFolder(path: string, laid: string[]): void {
  const missing: string[] = [];
  for (let current = path; !fs.existsSync(current); current = dirname(current))
    missing.unshift(current);
  for (const folder of missing) {
    fs.mkdirSync(folder);
    laid.push(folder);
  }
}

/**
 * The placement under the root: the workspace and the user home made where missing and recorded as
 * laid, content already there left as the caller's.
 *
 * @throws {HarnessError} a folder cannot be made, by the system's words for its kind
 */
function openedPlacement(root: string): Placement {
  const placement: Placement = {
    workspace: join(root, WORKSPACE),
    userHome: join(root, USER_HOME),
    laid: [],
  };
  onDisk("make the workspace and the user home", () => {
    madeFolder(placement.workspace, placement.laid);
    madeFolder(placement.userHome, placement.laid);
  });

  return placement;
}

/**
 * Read each path the request lays nothing at and refuse the derive when anything sits there: a stale
 * placement of a run that stopped, or a file or folder of the caller's, would reach the context as if
 * laid; it is never removed, since it is not this run's.
 *
 * @throws {HarnessError} a file or a folder sits at one of those paths, by the root it is under and its kind
 */
function absentChecked(request: HarnessRequest, placement: Placement): void {
  for (const absent of request.absent) {
    const under = absent.home === "workspace" ? placement.workspace : placement.userHome;
    const found = onDisk("read a path a harness reads", () =>
      fs.statSync(join(under, absent.path), { throwIfNoEntry: false }),
    );
    if (found !== undefined) {
      const root = absent.home === "workspace" ? "workspace" : "user home";
      const kind = found.isDirectory() ? "folder" : "file";
      throw new HarnessError(
        `the ${root} holds a ${kind} at a read path this request lays nothing at`,
      );
    }
  }
}

/**
 * Lay each file of the request under its root, folders made on the way, every path recorded as laid
 * once it exists. A file is created and never overwritten: a caller's file already at the placement
 * path is a refusal by the place and the system's words for the kind, its bytes untouched.
 *
 * @throws {HarnessError} a file cannot be created, or one is already there, by the system's words for its kind
 */
function laid(request: HarnessRequest, placement: Placement): void {
  for (const file of request.files) {
    const path = join(
      file.home === "workspace" ? placement.workspace : placement.userHome,
      file.path,
    );
    onDisk("lay the placement", () => {
      madeFolder(dirname(path), placement.laid);
      fs.writeFileSync(path, file.content, { encoding: "utf8", flag: "wx" });
      placement.laid.push(path);
    });
  }
}

/**
 * Remove what this run laid from entry `from` on, the last laid first: a file, or a folder this run
 * made with whatever came into it since; nothing else under the root is touched.
 *
 * @throws {HarnessError} a path cannot be removed, by the system's words for its kind
 */
function removedLaid(placement: Placement, from: number): void {
  for (const path of placement.laid.splice(from).reverse())
    onDisk("remove what was laid", () => fs.rmSync(path, { recursive: true, force: true }));
}

/** Whether an error carries a code, as the OS's errors do. */
function hasCode(error: unknown): boolean {
  return error instanceof Error && "code" in error;
}

/**
 * How a derive's failure is worded, by its place and kind alone: the system's words for an OS error's
 * errno, else the class of verbatim's refusal; never its message, which names the files and ids it read.
 */
export function kindOf(error: unknown): string {
  if (hasCode(error)) return `the derive failed on the file system: ${osWords(error)}`;
  if (error instanceof Error) return `the derive failed: ${error.name}`;

  return "the derive failed";
}

/** The answer for one request: the files laid, the request derived, mapped and its profile read, checked against the contract. */
async function answered(
  request: HarnessRequest,
  placement: Placement,
  verbatim: Verbatim,
): Promise<HarnessContext> {
  const { workspace, userHome } = placement;
  absentChecked(request, placement);
  laid(request, placement);
  let harness = settled.get(request.harness);
  if (harness === undefined) {
    harness = verbatim.resolveHarness({ harness: { name: request.harness } });
    settled.set(request.harness, harness);
  }
  const options = {
    harness: await harness,
    atif: request.atif,
    turn: { type: "user" as const, text: request.turn },
    userHome,
    workspace,
    model: request.model,
    history: request.history,
  };
  const result = await verbatim.request(options);
  const map = await verbatim.requestMap(options);
  const profile = await verbatim.profileShow({ harness: options.harness, model: request.model });
  const answer = {
    harness: result.harness,
    verbatim: verbatimVersion(),
    profile: {
      sha256: createHash("sha256").update(JSON.stringify(profile)).digest("hex"),
      exact: verbatim.openUnder(profile, request.history).length === 0,
    },
    system: result.request.system ?? [],
    tools: result.request.tools ?? [],
    messages: result.request.messages ?? [],
    params: result.request.params,
    map_lines: map.report.split("\n").filter((line) => line !== ""),
    dropped: result.dropped.map((field) => ({
      path: field.path,
      why: field.why,
      ...(field.readsBackAs === undefined ? {} : { reads_back_as: field.readsBackAs }),
    })),
  };
  if (!validateContext(answer)) {
    throw new HarnessError(
      `the derived request is outside the HarnessContext contract: ${problemOf(validateContext.errors)}`,
    );
  }

  return answer;
}

/** A request's failure as the run refuses it: a HarnessError of the worker's own with the request's position, any other error by its kind. */
function refusalOf(error: unknown, number: number): HarnessError {
  if (error instanceof HarnessError) return new HarnessError(error.message, number);

  return new HarnessError(kindOf(error), number);
}

/** What one request came to: its answer, or the refusal the run ends on. */
type Outcome = { readonly answer: HarnessContext } | { readonly failure: HarnessError };

/**
 * One request answered and its files removed again, whichever way the derive went: the derive's own
 * refusal outranks a removal's, and on a clean derive a removal that fails is the request's refusal.
 *
 * @throws {HarnessError} the derive failed, its answer is outside the contract, or what was laid cannot be removed
 */
async function answeredAndCleared(
  request: HarnessRequest,
  placement: Placement,
  verbatim: Verbatim,
  number: number,
): Promise<HarnessContext> {
  const from = placement.laid.length;
  const outcome: Outcome = await answered(request, placement, verbatim).then(
    (answer) => ({ answer }),
    (error: unknown) => ({ failure: refusalOf(error, number) }),
  );
  let removal: unknown = null;
  try {
    removedLaid(placement, from);
  } catch (error) {
    removal = error;
  }
  if ("failure" in outcome) throw outcome.failure;
  if (removal !== null) throw removal;

  return outcome.answer;
}

/** The placement of the run in progress, for the stop handlers; null outside a run. */
let active: Placement | null = null;

/** The signals a stop arrives by, each handled the same way. */
const STOPS = ["SIGTERM", "SIGINT"] as const;

/**
 * The stop handler: remove what the run laid, synchronously, then go by the signal itself with the
 * handlers off, so the process ends as a stopped one does and the placement holds nothing of the
 * run's. A removal that fails cannot be said to anyone here; the run is being stopped.
 */
function stoppedBy(signal: NodeJS.Signals): void {
  const placement = active;
  active = null;
  for (const stop of STOPS) process.removeListener(stop, stoppedBy);
  if (placement !== null) {
    try {
      removedLaid(placement, 0);
    } catch {
      // The stop goes on.
    }
  }
  process.kill(process.pid, signal);
}

/**
 * The placement opened for the run, the stop handlers on from here, so a stop removes what the run
 * lays; a failure to open it is the first request's refusal.
 *
 * @throws {HarnessError} the workspace or the user home cannot be made, by the system's words for its kind
 */
function startedPlacement(root: string, number: number): Placement {
  let placement: Placement;
  try {
    placement = openedPlacement(root);
  } catch (error) {
    throw refusalOf(error, number);
  }
  active = placement;
  for (const stop of STOPS) process.on(stop, stoppedBy);

  return placement;
}

/** The run's end: the stop handlers off, what the run laid removed; the removal's failure returned, never thrown, so the caller ranks it under the run's own. */
function closedPlacement(placement: Placement | null): unknown {
  active = null;
  for (const stop of STOPS) process.removeListener(stop, stoppedBy);
  if (placement === null) return null;
  try {
    removedLaid(placement, 0);
    return null;
  } catch (error) {
    return error;
  }
}

/**
 * The answers to `requests`, one per request in order, each derived after the one before it; a
 * failure on one request ends the run on it, named by its position and its kind alone. Each
 * request's files are removed once it is answered and the folders this run made once the run is
 * done, nothing else, a stop by signal included; a removal that fails is the run's refusal on a
 * clean run and never outranks a refusal the run already carries.
 *
 * @throws {HarnessError} a request's derive failed, its answer is outside the contract, or what was laid cannot be removed
 */
export async function* contextsOf(
  requests: AsyncIterable<HarnessRequest>,
  roots: Roots,
): AsyncGenerator<HarnessContext> {
  const verbatim = await libraryUnder(roots);
  let number = 0;
  let placement: Placement | null = null;
  let failure: unknown = null;
  try {
    for await (const request of requests) {
      number += 1;
      placement ??= startedPlacement(roots.root, number);
      yield await answeredAndCleared(request, placement, verbatim, number);
    }
  } catch (error) {
    failure = error;
  } finally {
    const removal = closedPlacement(placement);
    // The run's own refusal stands; on a clean run the removal's is the run's.
    failure ??= removal;
  }
  if (failure !== null) throw failure;
}
