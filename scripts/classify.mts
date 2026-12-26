#!/usr/bin/env bun
// One state and its questions, answered in one call by a route of the Copilot API, chosen by --model
// through the catalog in scripts/classify/: a choice with a probability per class, a yes-or-no with
// the probability of yes. The request and the record are the pydantic models in
// src/thirdviewbench/contracts/classify.py, read here through generated/classify.schema.ts.

import { readFileSync } from "node:fs";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { Command } from "commander";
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
  command,
  type HelpText,
  policyOf,
  type RetryFlags,
  refuse,
  type WindowFlag,
  withRetryOptions,
  withWindowOption,
} from "./shared/cli.mts";
import {
  ENV_API_KEY,
  ENV_HEADERS,
  ENV_URL,
  PROFILE_EVAL,
  posted,
  rooted,
} from "./shared/gateway.ts";
import type { Clock, Failure, Hold, Outcome, Policy } from "./shared/retry.ts";
import { gatewayClientOrRefusal, runWorker, windowed } from "./shared/runner.mts";
import { errorCode, firstLine, until } from "./shared/stream.mts";

export type { Classification, ClassifyRequest } from "./classify/backend.ts";

/** The flag as commander spells it, in the help and in its errors. */
const MODEL_FLAG = "--model <id>";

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
    "full jitter, the route's Retry-After honoured within --backoff-cap, and a request whose " +
    "attempts are spent is recorded with failure set, not fatal. A Retry-After past the cap is a " +
    "budget hold: the request is recorded with hold set, the reset instant and the budget class, for the " +
    "caller to wait out and ask again",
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
        "its Classification, one answer per question, or with no answers and failure set once a " +
        "request's attempts are spent or hold set when the route's Retry-After is past the cap, " +
        "checked against generated/classify.schema.ts",
    },
    "Exits:": {
      0: "every request answered, or recorded with failure set once spent, or with hold set once held",
      1:
        "one JSON line on stderr, the FailureLine of src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "refused", "line": ' +
        "<n or null>}, when the requests could not be read, a line is not a request, an image " +
        "cannot be read, the route refuses the request with a status the policy does not retry, " +
        "or a record fails the schema, with every record answered before the failure already on " +
        "stdout",
      2: "usage, a missing --model or environment variable included",
    },
  },
};

// The contract's two schemas, compiled once: the request is checked before any call, the record before it is written.
const AJV = new Ajv2020({ discriminator: true });
const validateRequest = AJV.compile<ClassifyRequest>(classifyRequestSchema);
const validateClassification = AJV.compile<Classification>(classificationSchema);

/** The flags, as commander hands them to `main`. */
interface Flags extends RetryFlags, WindowFlag {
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

  /** How many requests are answered at once, their records in request order; one when absent. */
  readonly window?: number;
}

/** The PNG at `path` as a data URL. A path that cannot be read is refused by its code. */
function dataUrl(path: string): string {
  try {
    return `data:image/png;base64,${readFileSync(path).toString("base64")}`;
  } catch (error) {
    throw new ClassifyError(`${errorCode(error)}: cannot read the image ${path}`);
  }
}

/** The backend's answers for one request: the body it builds, posted to its route under the retry policy, and its reading of the reply, or the last failure once the attempts were spent, or the hold the route asked for. */
async function asked(
  request: ClassifyRequest,
  backend: Backend,
  options: ClassifyOptions,
): Promise<Outcome<Answered>> {
  const images = (request.images ?? []).map(dataUrl);
  const body = backend.body(request, options.model, images);
  const outcome = await posted(backend.route, body, options);
  if (!("value" in outcome)) return outcome;

  // An answered record names its model: a 200 without one is outside the route's shape, said here by name rather than as the schema failure checkedRecord would raise.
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
  return new ClassifyError(`the route answered outside its shape: ${firstLine(detail)}`, line);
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
    hold: null,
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
    hold: null,
    answers: {},
  });
}

/** The record of a request the route held: the hold, with no model, tokens or answers, for the caller to ask again after it. */
function heldRecord(hold: Hold, attempts: number, backend: Backend, model: string): Classification {
  return checkedRecord({
    requested_model: model,
    model: null,
    backend: backend.name,
    calibrated: backend.calibrated,
    input_tokens: null,
    output_tokens: null,
    attempts,
    failure: null,
    hold,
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
    if ("hold" in outcome)
      return heldRecord(outcome.hold, outcome.attempts, backend, options.model);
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
 * of its questions, up to `options.window` calls at once.
 *
 * @yields one record per request, in request order, each as soon as its route answers, its
 *   attempts are spent, then with failure set and no answers, or the route holds it, then with
 *   hold set and no answers, until the requests end or `options.signal` aborts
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

  yield* windowed(
    until(requests, options.signal),
    (request, line) => answered(request, line, backend, routed),
    options.window ?? 1,
    options.signal,
  );
}

/** The command past its flags: an empty model id and the environment refused before any output, then the run the workers share. */
async function main(path: string, flags: Flags, program: Command): Promise<void> {
  if (flags.model === "") refuse(program, `option '${MODEL_FLAG}' is empty`, "rerun with --help");
  const client = gatewayClientOrRefusal(program, process.env);

  await runWorker(path, {
    failed: (error): error is ClassifyError => error instanceof ClassifyError,
    failure: (message, line) => new ClassifyError(message, line),
    fields: (error) => ({ line: error.line }),
    records: (requests: AsyncIterable<ClassifyRequest>, signal) =>
      classify(requests, {
        model: flags.model,
        client,
        signal,
        policy: policyOf(flags),
        window: flags.window,
      }),
  });
}

if (import.meta.main) {
  await withWindowOption(
    withRetryOptions(
      command(HELP).requiredOption(
        MODEL_FLAG,
        `${DECISION_MODEL_HELP}, or a chat model that supports Structured Outputs (a JSON schema ` +
          "response format) and, when images are given, vision (POST /chat/completions)",
      ),
    ),
  )
    .action(main)
    .parseAsync();
}
