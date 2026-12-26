#!/usr/bin/env bun
// One state and its questions, answered in one call by a route of the Copilot API, chosen by --model
// through the catalog in scripts/classify/: a choice with a probability per class, a yes-or-no with
// the probability of yes. The request and the record are the pydantic models in
// src/thirdviewbench/contracts/classify.py, read here through generated/classify.schema.ts.

import { readFileSync } from "node:fs";

import { Ajv2020 } from "ajv/dist/2020.js";
import { type Command, InvalidArgumentError, Option } from "commander";
import { APIError, type default as OpenAI } from "openai";

import { classificationSchema, classifyRequestSchema } from "../generated/classify.schema.ts";
import {
  type Answered,
  type Backend,
  type Classification,
  ClassifyError,
  type ClassifyRequest,
  classesOf,
} from "./classify/backend.ts";
import { backendFor, type Catalog, DECISION_MODELS } from "./classify/catalog.ts";
import {
  ENV_API_KEY,
  ENV_HEADERS,
  ENV_URL,
  gatewayClient,
  PROFILE_EVAL,
  rooted,
  UsageError,
} from "./classify/gateway.ts";
import {
  type Clock,
  DEFAULT_POLICY,
  type Failure,
  type Outcome,
  type Policy,
  REAL_CLOCK,
  withRetries,
} from "./classify/retry.ts";
import { command, EXIT_FAILED, type HelpText, refuse } from "./shared/cli.mts";
import {
  errorCode,
  ReaderGone,
  readerDeparture,
  readLines,
  until,
  writeRecord,
} from "./shared/stream.mts";

export type { Classification, ClassifyRequest } from "./classify/backend.ts";

/** The flag as commander spells it, in the help and in its errors. */
const MODEL_FLAG = "--model <id>";

/** A flag's whole number, as digits alone, since Number() would take a sign, an exponent or a hex form. Digits enough to read as Infinity are refused after Number(). */
const WHOLE_NUMBER = /^\d+$/;

/** A flag's seconds, as digits with an optional decimal part, for the same reason. */
const SECONDS = /^\d+(?:\.\d+)?$/;

/** The decision models as the --model help lists them, each by its id and route, from the catalog alone. */
const DECISION_MODEL_HELP = [...DECISION_MODELS]
  .map(([id, backend]) => `${id} (POST ${backend.route})`)
  .join(", ");

/** What the help says beyond the flags: the description, the input, the credentials, the records, the exits. */
const HELP: HelpText = {
  description:
    "answers every question of each request line in one call, a choice with a probability per " +
    "class and a yes-or-no with the probability of yes; one JSON line per request, in order. A " +
    "429, 408, 5xx, connection or timeout failure is tried again with exponential backoff and " +
    "full jitter, the route's Retry-After honoured, and a request whose attempts are spent is " +
    "recorded with failure set, not fatal",
  input: ["requests.jsonl", "the requests to answer"],
  footer: {
    [`Credentials: the environment alone, set by ${PROFILE_EVAL}`]: {
      [ENV_API_KEY]: "the bearer token",
      [ENV_URL]: "an http or https URL whose scheme and authority are the host",
      [ENV_HEADERS]: "a JSON object of request headers, sent as given",
    },
    "Records:": {
      request:
        "the ClassifyRequest of src/thirdviewbench/contracts/classify.py: a state, its questions",
      record:
        "its Classification, one answer per question, or with failure set and no answers once a " +
        "request's attempts are spent, checked against generated/classify.schema.ts",
    },
    "Exits:": {
      0: "every request answered, or recorded with failure set once its attempts were spent",
      1:
        'one JSON line on stderr, {"error": <message>, "path": <requests>, "line": <n or null>}, ' +
        "when the requests could not be read, a line is not a request, an image cannot be read, " +
        "the route refuses the request with a status the policy does not retry, or a record " +
        "fails the schema, with every record answered before the failure already on stdout",
      2: "usage, a missing --model or environment variable included",
    },
  },
};

// The contract's two schemas, compiled once: the request is checked before any call, the record before it is written.
const AJV = new Ajv2020({ discriminator: true });
const validateRequest = AJV.compile<ClassifyRequest>(classifyRequestSchema);
const validateClassification = AJV.compile<Classification>(classificationSchema);

/** The three flags of the retry policy, as commander hands them to `main`: the calls after the first, and the base and the cap of the sleeps in seconds. */
export interface RetryFlags {
  readonly retries: number;
  readonly backoff: number;
  readonly backoffCap: number;
}

/** The flags, as commander hands them to `main`. */
interface Flags extends RetryFlags {
  readonly model: string;
}

/** What `classify` needs beyond the requests: the model asked for, the client that reaches the host, which backend each model reaches, and a way to stop. */
export interface ClassifyOptions {
  /** The model id, as --model gives it. */
  readonly model: string;

  /** The client every route is posted through, its base URL the host alone, as gatewayClient builds it. */
  readonly client: OpenAI;

  /** Which backend each decision model id reaches; the repository's own catalog when absent. */
  readonly catalog?: Catalog;

  /** Aborted, the run ends: no further question is asked and the one in flight is abandoned. */
  readonly signal?: AbortSignal;

  /** How a failed call is tried again; the owner's numbers, DEFAULT_POLICY, when absent. */
  readonly policy?: Policy;

  /** The sleep, the random number and the wall clock the retries use; the real ones when absent. */
  readonly clock?: Clock;
}

/** The PNG at `path` as a data URL. A path that cannot be read is refused by its code. */
function dataUrl(path: string): string {
  try {
    return `data:image/png;base64,${readFileSync(path).toString("base64")}`;
  } catch (error) {
    throw new ClassifyError(`${errorCode(error)}: cannot read the image ${path}`);
  }
}

/** The backend's answers for one request: the body it builds, posted to its route under the retry policy, and its reading of the reply, or the last failure once the attempts were spent. */
async function asked(
  request: ClassifyRequest,
  backend: Backend,
  options: ClassifyOptions,
): Promise<Outcome<Answered>> {
  const images = (request.images ?? []).map(dataUrl);
  const body = backend.body(request, options.model, images);
  // maxRetries 0 on the request itself: a client built elsewhere would otherwise retry under the policy.
  const outcome = await withRetries(
    () =>
      options.client.post<unknown>(backend.route, {
        body,
        signal: options.signal,
        maxRetries: 0,
      }),
    options.policy ?? DEFAULT_POLICY,
    options.clock ?? REAL_CLOCK,
    options.signal,
  );
  if ("failure" in outcome) return outcome;

  // An answered record names its model, which the contract holds and the schema cannot: a 200 without one is outside the route's shape.
  const answered = backend.answers(outcome.value, request);
  if (typeof answered.model !== "string" || answered.model === "") {
    throw new ClassifyError("the route answered outside its shape: no model name");
  }

  return { value: answered, attempts: outcome.attempts };
}

/** The route's error as one message: the backend's own reading of it where it has one, else the message as sent. */
function routeMessage(error: APIError, backend: Backend): string {
  const message = backend.explanation?.(error) ?? error.message;

  return `POST ${backend.route}: ${message}`;
}

/** One request's failure, naming its line: a route's error by its message, anything else as an answer outside the route's shape. */
function failedAt(error: unknown, line: number, backend: Backend): ClassifyError {
  if (error instanceof ClassifyError) return new ClassifyError(error.message, line);
  if (error instanceof APIError) return new ClassifyError(routeMessage(error, backend), line);

  const detail = error instanceof Error ? error.message : String(error);
  const [first = detail] = detail.split("\n");
  return new ClassifyError(`the route answered outside its shape: ${first}`, line);
}

/** The record as the contract has it, refused as a schema failure otherwise. */
function checkedRecord(record: Classification): Classification {
  if (!validateClassification(record)) {
    throw new ClassifyError(
      `the record fails the schema: ${AJV.errorsText(validateClassification.errors)}`,
    );
  }

  return record;
}

/** The record of a request the route answered, after `attempts` calls. */
function answeredRecord(
  answered: Answered,
  attempts: number,
  backend: Backend,
  model: string,
): Classification {
  return checkedRecord({
    requested_model: model,
    model: answered.model,
    backend: backend.name,
    calibrated: backend.calibrated,
    input_tokens: answered.input_tokens,
    output_tokens: answered.output_tokens,
    attempts,
    failure: null,
    answers: answered.answers,
  });
}

/** The record of a request whose attempts were spent: the last failure, with no model, tokens or answers. */
function exhaustedRecord(
  failure: Failure,
  attempts: number,
  backend: Backend,
  model: string,
): Classification {
  return checkedRecord({
    requested_model: model,
    model: null,
    backend: backend.name,
    calibrated: backend.calibrated,
    input_tokens: null,
    output_tokens: null,
    attempts,
    failure,
    answers: {},
  });
}

/** The first value `values` holds twice, or undefined. */
function repeated(values: Iterable<string>): string | undefined {
  const seen = new Set<string>();
  for (const value of values) {
    if (seen.has(value)) return value;
    seen.add(value);
  }

  return undefined;
}

/** What the schema cannot say of objects: two questions of one name, or a class a question offers twice. */
function repetitionIn(request: ClassifyRequest): string | undefined {
  const name = repeated(request.questions.map((question) => question.name));
  if (name !== undefined) return `two questions are named ${name}`;

  for (const question of request.questions) {
    if (question.type !== "choice") continue;

    const cls = repeated(classesOf(question));
    if (cls !== undefined) return `question ${question.name} offers the class ${cls} twice`;
  }

  return undefined;
}

/** The request as the contract has it: the schema, then the repetitions the schema cannot say; refused by its line otherwise. */
function checked(request: ClassifyRequest, line: number): ClassifyRequest {
  if (!validateRequest(request)) {
    throw new ClassifyError(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`, line);
  }

  const repetition = repetitionIn(request);
  if (repetition !== undefined) throw new ClassifyError(`line ${line}: ${repetition}`, line);

  return request;
}

/** The record for one request, any failure carrying the request's 1-based position; undefined when the run was aborted meanwhile. */
async function answered(
  request: ClassifyRequest,
  line: number,
  backend: Backend,
  options: ClassifyOptions,
): Promise<Classification | undefined> {
  checked(request, line);

  try {
    const outcome = await asked(request, backend, options);
    if ("failure" in outcome) {
      return exhaustedRecord(outcome.failure, outcome.attempts, backend, options.model);
    }

    return answeredRecord(outcome.value, outcome.attempts, backend, options.model);
  } catch (error) {
    if (options.signal?.aborted) return undefined;
    throw failedAt(error, line, backend);
  }
}

/**
 * Answer every request in order with the model asked for, through the backend `options.catalog`
 * gives its id, the repository's own catalog when none is given. One call per request answers all
 * of its questions.
 *
 * @yields one record per request, in request order, each as soon as its route answers or its
 *   attempts are spent, then with failure set and no answers, until the requests end or
 *   `options.signal` aborts
 * @throws {UsageError} the client would not post the backend's route from the host's root, before
 *   any request is read
 * @throws {ClassifyError} an image cannot be read, the route refuses with a status the policy does
 *   not retry or answers outside its shape, or a record fails the schema; `line` is the request's
 *   1-based position, and every record before it was already yielded
 */
export async function* classify(
  requests: Iterable<ClassifyRequest> | AsyncIterable<ClassifyRequest>,
  options: ClassifyOptions,
): AsyncGenerator<Classification> {
  const backend = backendFor(options.model, options.catalog ?? DECISION_MODELS);
  const routed = { ...options, client: rooted(options.client, backend.route) };
  let line = 0;

  for await (const request of until(requests, options.signal)) {
    line += 1;
    const record = await answered(request, line, backend, routed);
    if (record === undefined) return;

    yield record;
  }
}

/** One line parsed, refused by its line when it is not JSON; the contract is checked where the request is answered. */
function requestOf(text: string, line: number): ClassifyRequest {
  try {
    return JSON.parse(text) as ClassifyRequest;
  } catch {
    throw new ClassifyError(`line ${line} is not JSON`, line);
  }
}

/** The requests, one per line, each parsed as it arrives, so an answer goes out before the next line is written; a failure of the input is refused by its code, with no line. */
async function* readRequests(path: string, signal: AbortSignal): AsyncGenerator<ClassifyRequest> {
  try {
    for await (const { number, text } of readLines(path, signal)) yield requestOf(text, number);
  } catch (error) {
    if (error instanceof ClassifyError) throw error;
    throw new ClassifyError(`${errorCode(error)}: cannot read the requests`);
  }
}

/** A whole number, zero or more, for a flag; anything else is refused as commander refuses an invalid argument. */
function wholeNumber(text: string): number {
  const digits = text.trim();
  if (!WHOLE_NUMBER.test(digits) || !Number.isFinite(Number(digits))) {
    throw new InvalidArgumentError("a whole number, zero or more");
  }

  return Number(digits);
}

/** A number of seconds, zero or more, decimals allowed, for a flag; anything else is refused as commander refuses an invalid argument. */
function seconds(text: string): number {
  const figure = text.trim();
  if (!SECONDS.test(figure) || !Number.isFinite(Number(figure))) {
    throw new InvalidArgumentError("a number of seconds, zero or more");
  }

  return Number(figure);
}

/** The policy the three flags name, the seconds made milliseconds. */
export function policyOf(flags: RetryFlags): Policy {
  return {
    retries: flags.retries,
    backoffMs: flags.backoff * 1000,
    capMs: flags.backoffCap * 1000,
  };
}

/** The gateway client, or the refusal naming the eval line that sets what is missing. */
function clientOrRefusal(program: Command, env: NodeJS.ProcessEnv): OpenAI {
  try {
    return gatewayClient(env);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    refuse(program, error.message, `run ${PROFILE_EVAL}, then rerun`);
  }
}

/**
 * The command past its flags: an empty model id and the environment refused before any output, then
 * each record written as it comes, or a failure as one JSON line on stderr and EXIT_FAILED. A reader
 * that leaves early (head -n 1, a cancelled pipe) ends the run quietly: exit 0, nothing on stderr, no
 * further question asked, the input released.
 */
async function main(path: string, flags: Flags, program: Command): Promise<void> {
  if (flags.model === "") refuse(program, `option '${MODEL_FLAG}' is empty`, "rerun with --help");
  const client = clientOrRefusal(program, process.env);
  const reader = readerDeparture();

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const requests = readRequests(path, reader.signal);
    const options = { model: flags.model, client, signal: reader.signal, policy: policyOf(flags) };
    for await (const record of classify(requests, options)) {
      if (reader.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      reader.abort();
      return;
    }

    if (!(error instanceof ClassifyError)) throw error;
    console.error(JSON.stringify({ error: error.message, path, line: error.line }));
    process.exitCode = EXIT_FAILED;
  }
}

if (import.meta.main) {
  await command(HELP)
    .requiredOption(
      MODEL_FLAG,
      `${DECISION_MODEL_HELP}, or a chat model that supports Structured Outputs (a JSON schema ` +
        "response format) and, when images are given, vision (POST /chat/completions)",
    )
    .addOption(
      new Option(
        "--retries <n>",
        "the calls after the first on a 429, 408, 5xx, connection or timeout failure",
      )
        .argParser(wholeNumber)
        .default(DEFAULT_POLICY.retries),
    )
    .addOption(
      new Option(
        "--backoff <seconds>",
        "the first sleep's window, doubled per attempt, each sleep a random share of it unless the " +
          "route sends Retry-After",
      )
        .argParser(seconds)
        .default(DEFAULT_POLICY.backoffMs / 1000),
    )
    .addOption(
      new Option("--backoff-cap <seconds>", "the cap on any one sleep, Retry-After included")
        .argParser(seconds)
        .default(DEFAULT_POLICY.capMs / 1000),
    )
    .action(main)
    .parseAsync();
}
