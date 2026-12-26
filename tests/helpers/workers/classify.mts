#!/usr/bin/env bun
// A stand-in for scripts/classify.mts in the Python tests: no network, the answers read off the
// state. Each request is checked against the ClassifyRequest schema as the real worker checks it,
// and the flags are the real worker's. The state's texts, joined, decide the answers:
//   [<question name>]  that yes-or-no question answers 0.9, every other one 0.1
//   [refuse]           every question is refused
//   [retried]          attempts 2, answered on the second try, [retried x<k>] for the first k alone
//   [<status>]         a retried status (429, 408, 5xx) fails every attempt: a failed record with
//                      attempts --retries + 1. Any other status is refused: a JSON line, exit 1
//   [<status> x<k>]    the same for the first k requests that carry this text, then answered. The
//                      count sits under $STAND_IN_COUNTS, one file per marker and text, across runs
//   [fail]             the run ends as on a refusal: a JSON line on stderr naming the line, exit 1
//   [crash]            the run dies once another request is in flight, or alone past a short bound:
//                      exit 3, the count in flight appended to $STAND_IN_COUNTS/crash-in-flight
//   [crash x<k>]       the same for the first k requests that carry this text, then answered
//   [hold <s> x<k>]    the first k requests carrying this text are held: a held record whose reset
//                      is <s> s past the clock on budget example-budget, then answered
//   [usage]            the run refuses as on a bad command line: a usage line on stderr, exit 2
//   [slow]             the answer takes a short random time, so a window shows its order and peak
//   [delay <ms>]       the answer takes <ms> milliseconds, so a sibling's record is read before it
//   [mark <n>] [after <n>]  the arrival marked under $STAND_IN_COUNTS/<n>, an answer waiting for it
// A hold marker is read before [crash] and a status marker, a status marker before [fail]. Up to
// --window requests run at once through the shared runner's window. Under $STAND_IN_COUNTS the pid
// goes to pid at the start and the peak in flight to peak at the end. The clock is Date.now(), or
// STAND_IN_NOW in seconds since the epoch when set, so a test pins a reset instant. input_tokens is
// the state's characters plus 1000 per image, output_tokens the question count.

import { appendFileSync, existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { classificationSchema, classifyRequestSchema } from "../../../generated/classify.schema.ts";
import type { FailureLine } from "../../../scripts/shared/cli.mts";
import { windowed } from "../../../scripts/shared/runner.mts";
import { readLines } from "../../../scripts/shared/stream.mts";
import { firing } from "./counts.ts";

const YES = 0.9;
const NO = 0.1;
const IMAGE_TOKENS = 1000;
const ROUTE = "POST /v1/decisions";
const STATUS_MARKER = /\[(?<status>\d{3})(?: x(?<count>\d+))?\]/;
const CRASH_MARKER = /\[crash(?: x(?<count>\d+))?\]/;
const HOLD_MARKER = /\[hold (?<seconds>\d+) x(?<count>\d+)\]/;
const RETRIED_MARKER = /\[retried(?: x(?<count>\d+))?\]/;
const DELAY_MARKER = /\[delay (?<ms>\d+)\]/;
const MARK_MARKER = /\[mark (?<name>[a-z-]+)\]/;
const AFTER_MARKER = /\[after (?<name>[a-z-]+)\]/;
const BUDGET = "example-budget";
const SLOW_MS = 20;
const COUNTS = process.env.STAND_IN_COUNTS;

/** How long a crash waits for another request to arrive before it goes alone: well past a window's next pull, well short of a test's patience. */
const CRASH_COMPANY_MS = 250;

/** How often an answer waiting on a marked arrival looks for it, and how long it waits at most before it goes on, short of a test's patience. */
const ARRIVAL_POLL_MS = 10;
const ARRIVAL_BOUND_MS = 5000;

/** The statuses the real worker retries: 429, 408 and every 5xx. */
const RETRIED_STATUSES = new Set([408, 429]);

/** The real worker's grammar for a flag's seconds, scripts/classify.mts: digits with an optional decimal part, never an exponent or a sign. */
const SECONDS = /^\d+(?:\.\d+)?$/;

const AJV = new Ajv2020({ discriminator: true });
const validateRequest = AJV.compile<ClassifyRequest>(classifyRequestSchema);
const validateClassification = AJV.compile<Classification>(classificationSchema);

type ClassifyRequest = FromSchema<typeof classifyRequestSchema>;
type Classification = FromSchema<typeof classificationSchema>;
type Question = ClassifyRequest["questions"][number];
type Answer = Classification["answers"][string];

function fail(error: string, line: number): never {
  const report: FailureLine = { error, path: "-", kind: "refused", line };
  console.error(JSON.stringify(report));
  process.exit(1);
}

/** The stand-in's clock in seconds since the epoch: STAND_IN_NOW when the test set it, so a reset instant is pinned, else the wall clock. */
function now(): number {
  const fixed = process.env.STAND_IN_NOW;
  return fixed === undefined ? Date.now() / 1000 : Number(fixed);
}

/** The status the state asks the route to answer with for this request, or undefined. */
function statusOf(text: string): number | undefined {
  const match = firing(STATUS_MARKER, text);
  if (match === undefined) return undefined;

  return Number(match.groups?.status);
}

function answerOf(question: Question, text: string): Answer {
  if (question.type !== "predicate" || text.includes("[refuse]")) return { type: "refusal" };

  const probability = text.includes(`[${question.name}]`) ? YES : NO;
  return { type: "predicate", probability, confidence: null };
}

/** The calls the state says this request took: 2 under a retried marker that fires, else 1. */
function attemptsOf(text: string): number {
  return firing(RETRIED_MARKER, text) === undefined ? 1 : 2;
}

/** The seconds the state asks the route to hold this request for, or undefined. */
function holdOf(text: string): number | undefined {
  const match = firing(HOLD_MARKER, text);
  if (match === undefined) return undefined;

  return Number(match.groups?.seconds);
}

function retried(status: number): boolean {
  return status >= 500 || RETRIED_STATUSES.has(status);
}

function heldRecord(seconds: number, attempts: number, model: string): Classification {
  return {
    requested_model: model,
    model: null,
    backend: "decisions",
    calibrated: true,
    input_tokens: null,
    output_tokens: null,
    attempts,
    failure: null,
    hold: { reset_at: now() + seconds, budget: BUDGET },
    answers: {},
  };
}

function failedRecord(status: number, model: string, retries: number): Classification {
  return {
    requested_model: model,
    model: null,
    backend: "decisions",
    calibrated: true,
    input_tokens: null,
    output_tokens: null,
    attempts: retries + 1,
    failure: { kind: "status", status, message: `${ROUTE}: ${status} status code (no body)` },
    hold: null,
    answers: {},
  };
}

function recordOf(
  request: ClassifyRequest,
  text: string,
  attempts: number,
  model: string,
): Classification {
  const images = request.images ?? [];
  return {
    requested_model: model,
    model: `${model}-stand-in`,
    backend: "decisions",
    calibrated: true,
    input_tokens: text.length + IMAGE_TOKENS * images.length,
    output_tokens: request.questions.length,
    attempts,
    failure: null,
    hold: null,
    answers: Object.fromEntries(request.questions.map((q) => [q.name, answerOf(q, text)])),
  };
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: {
    model: { type: "string" },
    retries: { type: "string", default: "5" },
    backoff: { type: "string", default: "1" },
    "backoff-cap": { type: "string", default: "60" },
    window: { type: "string", default: "1" },
  },
  strict: true,
});
const model = values.model ?? "unset";
const retries = Number(values.retries);
const window = Number(values.window);
for (const [flag, text] of [
  ["--backoff", values.backoff],
  ["--backoff-cap", values["backoff-cap"]],
] as const) {
  if (SECONDS.test(text)) continue;

  console.error(
    `error: option '${flag} <seconds>' argument '${text}' is invalid. a number of seconds, zero or more`,
  );
  process.exit(2);
}

// The pid first, so a test can signal this worker by it as a terminal's interrupt reaches the whole process group.
if (COUNTS !== undefined) appendFileSync(join(COUNTS, "pid"), `${process.pid}\n`);

let inFlight = 0;
let peak = 0;

/** The crash a request is waiting to take in company: fired by the next request to arrive, or alone once the bound passes. */
let crashing: (() => never) | undefined;

/** Die as the real worker dies on a bug of its own: the count in flight appended under $STAND_IN_COUNTS, a plain line on stderr, exit 3. */
function crash(): never {
  if (COUNTS !== undefined) appendFileSync(join(COUNTS, "crash-in-flight"), `${inFlight}\n`);
  console.error("the stand-in crashed");
  process.exit(3);
}

/** Wait for company, then crash: the next request to arrive fires it with both in flight, so the overlap is certain under a window of two or more, and a window of one crashes alone once the bound passes. */
function crashInCompany(): Promise<never> {
  crashing = crash;
  setTimeout(crash, CRASH_COMPANY_MS);
  return new Promise<never>(() => undefined);
}

/** The marks' folder, or the usage exit as counts.ts takes it. */
function marksFolder(): string {
  if (COUNTS === undefined) {
    console.error("usage: a mark or after marker needs STAND_IN_COUNTS, a folder for the marks");
    process.exit(2);
  }

  return COUNTS;
}

/** Mark the request's arrival when the state asks, as a file named by the marker under $STAND_IN_COUNTS. */
function marked(stateText: string): void {
  const mark = MARK_MARKER.exec(stateText);
  if (mark !== null) writeFileSync(join(marksFolder(), String(mark.groups?.name)), "");
}

/** Wait for the arrival the state names, when it names one, up to the bound. */
async function afterArrival(stateText: string): Promise<void> {
  const after = AFTER_MARKER.exec(stateText);
  if (after === null) return;

  const file = join(marksFolder(), String(after.groups?.name));
  const deadline = Date.now() + ARRIVAL_BOUND_MS;
  while (!existsSync(file) && Date.now() < deadline) await Bun.sleep(ARRIVAL_POLL_MS);
}

/** The wait the state asks for before the answer: a fixed delay, or a short random one. */
async function delayed(stateText: string): Promise<void> {
  const delay = DELAY_MARKER.exec(stateText);
  if (delay !== null) await Bun.sleep(Number(delay.groups?.ms));
  else if (stateText.includes("[slow]")) await Bun.sleep(1 + Math.floor(Math.random() * SLOW_MS));
}

/** The record for the request on `line`, after the wait the state asks for, or the crash it asks for once another request is in flight. */
async function answered(text: string, line: number): Promise<Classification> {
  inFlight += 1;
  peak = Math.max(peak, inFlight);
  if (crashing !== undefined) crashing();
  try {
    const request: unknown = JSON.parse(text);
    if (!validateRequest(request))
      fail(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`, line);

    const stateText = Object.values(request.state).join("\n");
    marked(stateText);

    // Read once per request, in this order: a counted marker fires for the record written, not for each builder tried.
    // The crash arms before any wait, so the next request to arrive is the company it crashes in.
    const held = holdOf(stateText);
    if (held === undefined && firing(CRASH_MARKER, stateText) !== undefined) await crashInCompany();

    await afterArrival(stateText);
    await delayed(stateText);
    return recordFor(request, stateText, held, line);
  } finally {
    inFlight -= 1;
  }
}

/** The record the markers in `stateText` ask for, `held` the seconds of its hold when one fired, or the exit they ask for. */
function recordFor(
  request: ClassifyRequest,
  stateText: string,
  held: number | undefined,
  line: number,
): Classification {
  if (stateText.includes("[usage]")) {
    console.error("usage: the stand-in was asked for its usage\n  bun classify.mts --model <id>");
    process.exit(2);
  }

  const status = held === undefined ? statusOf(stateText) : undefined;
  if (status !== undefined && !retried(status)) {
    fail(`${ROUTE}: ${status} status code (no body)`, line);
  }
  if (held === undefined && status === undefined && stateText.includes("[fail]")) {
    fail(`${ROUTE}: the stand-in was asked to fail`, line);
  }

  const attempts = attemptsOf(stateText);
  let record = recordOf(request, stateText, attempts, model);
  if (held !== undefined) record = heldRecord(held, attempts, model);
  else if (status !== undefined) record = failedRecord(status, model, retries);
  if (!validateClassification(record)) {
    fail(`the record fails the schema: ${AJV.errorsText(validateClassification.errors)}`, line);
  }

  return record;
}

const lines = readLines("-", new AbortController().signal);
for await (const record of windowed(lines, ({ text }, line) => answered(text, line), window)) {
  await Bun.write(Bun.stdout, `${JSON.stringify(record)}\n`);
}

if (COUNTS !== undefined) appendFileSync(join(COUNTS, "peak"), `${peak}\n`);
