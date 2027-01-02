// The harness worker's work, callable in process, the module package.json exports as "./harness": each
// request a cell's cut trajectory, harness, model, turn and files, each answer the request verbatim
// derives for it, provider-neutral, with its map, its profile and what the write dropped. The shapes
// are the pydantic models in packages/bench/src/thirdviewbench/contracts/harness.py, read here
// through packages/gateway/generated/harness.schema.ts.
//
// One request at a time over one fixed root: the workspace and the user home sit at fixed paths under
// the root, emptied before each request and removed after the run, so the working directory the
// harness prints is the same in every run and a context's hash reproduces; the worker makes and
// removes those two folders by name and nothing else under the root. verbatim's cache sits under the bench's own cache
// folder, keyed by the verified version, so a bump fetches beside the old one; the shell is bash,
// which every harness's derive accepts. The derive runs no harness binary: it reads the stored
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

/** The shell every harness's derive accepts; antigravity refuses under a zsh login shell. */
const SHELL = "/bin/bash";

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

/** The library once imported, after the cache and shell are set in the environment it reads. */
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

/** verbatim's library, imported once after the environment it reads is set: the cache root under XDG_CACHE_HOME, the shell. */
function libraryUnder(roots: Roots): Promise<Verbatim> {
  if (library === undefined) {
    process.env.XDG_CACHE_HOME = roots.cache;
    process.env.SHELL = SHELL;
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

/**
 * Remove the two folders the worker made under the root, by name, and the root itself where nothing
 * else is left in it; a root the caller named with content of its own keeps that content, and a root
 * never made is left as it is.
 *
 * @throws {HarnessError} a folder cannot be removed or the root cannot be read, by the system's words for its kind
 */
function removedPlacement(root: string): void {
  for (const folder of [WORKSPACE, USER_HOME])
    onDisk("remove the workspace and the user home", () =>
      fs.rmSync(join(root, folder), { recursive: true, force: true }),
    );
  const left = onDisk("read the root", () => (fs.existsSync(root) ? fs.readdirSync(root) : null));
  if (left !== null && left.length === 0) onDisk("remove the root", () => fs.rmdirSync(root));
}

/**
 * The workspace and the user home under the root, each made fresh and empty.
 *
 * @throws {HarnessError} a folder cannot be emptied or made, by the system's words for its kind
 */
function freshPlacement(root: string): { workspace: string; userHome: string } {
  const workspace = join(root, WORKSPACE);
  const userHome = join(root, USER_HOME);
  for (const folder of [workspace, userHome]) {
    onDisk("empty the workspace and the user home", () =>
      fs.rmSync(folder, { recursive: true, force: true }),
    );
    onDisk("make the workspace and the user home", () => fs.mkdirSync(folder, { recursive: true }));
  }

  return { workspace, userHome };
}

/**
 * Lay each file of the request under its root, folders made on the way.
 *
 * @throws {HarnessError} a file cannot be written, by the system's words for its kind
 */
function laid(request: HarnessRequest, workspace: string, userHome: string): void {
  for (const file of request.files) {
    const path = join(file.home === "workspace" ? workspace : userHome, file.path);
    onDisk("lay the placement", () => {
      fs.mkdirSync(dirname(path), { recursive: true });
      fs.writeFileSync(path, file.content, "utf8");
    });
  }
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

/** The answer for one request: the placement emptied and the files laid, the request derived, mapped and its profile read, checked against the contract. */
async function answered(
  request: HarnessRequest,
  roots: Roots,
  verbatim: Verbatim,
): Promise<HarnessContext> {
  const { workspace, userHome } = freshPlacement(roots.root);
  laid(request, workspace, userHome);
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

/**
 * The answers to `requests`, one per request in order, each derived after the one before it; a
 * failure on one request ends the run on it, named by its position and its kind alone. The
 * placement's folders are removed on every way out; a removal that fails is the run's refusal on a
 * clean run and never outranks a refusal the run already carries.
 *
 * @throws {HarnessError} a request's derive failed, its answer is outside the contract, or the placement cannot be removed
 */
export async function* contextsOf(
  requests: AsyncIterable<HarnessRequest>,
  roots: Roots,
): AsyncGenerator<HarnessContext> {
  const verbatim = await libraryUnder(roots);
  let number = 0;
  let failure: unknown = null;
  try {
    for await (const request of requests) {
      number += 1;
      try {
        yield await answered(request, roots, verbatim);
      } catch (error) {
        if (error instanceof HarnessError) throw new HarnessError(error.message, number);

        throw new HarnessError(kindOf(error), number);
      }
    }
  } catch (error) {
    failure = error;
  } finally {
    try {
      removedPlacement(roots.root);
    } catch (error) {
      // The run's own refusal stands; on a clean run the removal's is the run's.
      failure ??= error;
    }
  }
  if (failure !== null) throw failure;
}
