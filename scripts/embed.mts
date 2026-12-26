#!/usr/bin/env bun
// One vector per request line, from POST /embeddings of the Copilot API under the retry policy
// every worker shares: the text as a one-element list, so the usage's prompt_tokens is that text's
// own count, and the vector as the route returns it. The request and the record are the pydantic
// models in src/thirdviewbench/contracts/embed.py, read here through generated/embed.schema.ts.

import { Ajv2020 } from "ajv/dist/2020.js";
import type { Command } from "commander";
import type { FromSchema } from "json-schema-to-ts";
import { APIError, type default as OpenAI } from "openai";

import { embeddingSchema, embedRequestSchema } from "../generated/embed.schema.ts";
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
import type { Clock, Hold, Policy } from "./shared/retry.ts";
import { gatewayClientOrRefusal, runWorker, windowed } from "./shared/runner.mts";
import { firstLine, until } from "./shared/stream.mts";

/** One request, the shape generated/embed.schema.ts declares. */
export type EmbedRequest = FromSchema<typeof embedRequestSchema>;

/** One record written, the shape generated/embed.schema.ts declares. */
export type Embedding = FromSchema<typeof embeddingSchema>;

/** The route every text is posted to, the SDK's own path for embeddings. */
const ROUTE = "/embeddings";

/** The flag as commander spells it, in the help and in its errors. */
const MODEL_FLAG = "--model <id>";

/** What the help says beyond the flags: the description, the input, the credentials, the records, the exits. */
const HELP: HelpText = {
  description:
    "writes one vector per request line through POST /embeddings: the text as a one-element list, " +
    "the model from the flag or the request's own, the width when the request asks one. One JSON " +
    "line per request, in order. A 429, 408, 5xx, connection or timeout failure is tried again " +
    "with exponential backoff and full jitter, the route's Retry-After honoured within " +
    "--backoff-cap, and a request whose attempts are spent is recorded with failure set, not " +
    "fatal. A Retry-After past the cap is a budget hold: the request is recorded with hold set, " +
    "for the caller to wait out and ask again. The route takes an " +
    "allow-list of names, text-embedding-3-small among them, that all select one model, and " +
    "reports none, so the record carries the name asked for. An unknown name is a 400 that ends " +
    "the run",
  input: ["requests.jsonl", "the texts to embed"],
  footer: {
    [`Credentials: the environment alone, set by ${PROFILE_EVAL}`]: {
      [ENV_API_KEY]: "the bearer token",
      [ENV_URL]: "an http or https URL whose scheme and authority are the host",
      [ENV_HEADERS]: "a JSON object of request headers, sent as given",
    },
    "Records:": {
      request:
        "the EmbedRequest of src/thirdviewbench/contracts/embed.py: an id, the text, and a model " +
        "and a width when wanted",
      record:
        "its Embedding, the vector and the text's token count, or with an empty vector and " +
        "failure set once the attempts are spent or hold set when the route's Retry-After is past " +
        "the cap, checked against generated/embed.schema.ts",
    },
    "Exits:": {
      0: "every request answered, or recorded with failure or hold set",
      1:
        "one JSON line on stderr, the FailureLine of src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "refused", "line": ' +
        '<n or null>, "id": <id or null>}, when the requests could not be read, a line is not a ' +
        "request, the " +
        "route refuses the request with a status the policy does not retry or answers outside its " +
        "shape, a vector not the width asked included, or a record fails the schema, with every " +
        "record answered before the failure already on stdout",
      2: "usage, a missing --model or environment variable included",
    },
  },
};

// The contract's two schemas, compiled once: the request is checked before any call, the record before it is written.
const AJV = new Ajv2020();
const validateRequest = AJV.compile<EmbedRequest>(embedRequestSchema);
const validateEmbedding = AJV.compile<Embedding>(embeddingSchema);

/** The flags, as commander hands them to `main`. */
interface Flags extends RetryFlags, WindowFlag {
  readonly model: string;
}

/** What `embed` needs beyond the requests: the model asked for, the client that reaches the host, a way to stop, and the retry policy with its clock. */
export interface EmbedOptions {
  /** The model id, as --model gives it. */
  readonly model: string;

  /** The client the route is posted through, its base URL the host alone, as gatewayClient builds it. */
  readonly client: OpenAI;

  /** Aborted, the run ends: no further request is sent and the one in flight is abandoned. */
  readonly signal?: AbortSignal;

  /** How a failed call is tried again; the owner's numbers, DEFAULT_POLICY, when absent. */
  readonly policy?: Policy;

  /** The sleep, the random number and the wall clock the retries use; the real ones when absent. */
  readonly clock?: Clock;

  /** How many requests are answered at once, their records in request order; one when absent. */
  readonly window?: number;
}

/** What the route answered for one request, read off the response. */
interface Answered {
  readonly vector: number[];
  readonly input_tokens: number;
}

/** A failure the command reports as one JSON line on stderr, naming the 1-based request it failed on and the request's id when it had one. */
export class EmbedError extends Error {
  constructor(
    message: string,
    readonly line: number | null = null,
    readonly id: string | null = null,
  ) {
    super(message);
  }
}

/** The id of a line read as a request, when it carries one, for the failure line of a request the contract refuses. */
function idOf(request: unknown): string | null {
  if (typeof request !== "object" || request === null || !("id" in request)) return null;

  return typeof request.id === "string" ? request.id : null;
}

/** The model a request is sent to: its own when it names one, else the flag's. */
function modelOf(request: EmbedRequest, flag: string): string {
  return request.model ?? flag;
}

/** The request as the contract has it, refused by its line otherwise. */
function checked(request: EmbedRequest, line: number): EmbedRequest {
  if (!validateRequest(request)) {
    throw new EmbedError(
      `line ${line}: ${AJV.errorsText(validateRequest.errors)}`,
      line,
      idOf(request),
    );
  }

  return request;
}

/** The body posted for `request` to `model`: the text as a one-element list, since the route takes a list and refuses a bare string, and the width when asked. */
function bodyOf(request: EmbedRequest, model: string): OpenAI.EmbeddingCreateParams {
  const body: OpenAI.EmbeddingCreateParams = { model, input: [request.text] };
  if (request.dimensions !== undefined && request.dimensions !== null) {
    body.dimensions = request.dimensions;
  }

  return body;
}

/** Whether `value` is a finite number. */
function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * The reply read into what the record needs, its envelope checked where the record relies on it: a
 * data list of one object whose embedding is a list of numbers, as wide as the request asked when
 * it asked, and a usage with the prompt's token count. Anything else is the route answering
 * outside its shape.
 */
function answeredOf(reply: unknown, request: EmbedRequest): Answered {
  const response = reply as OpenAI.CreateEmbeddingResponse;
  const data: unknown = response.data;
  if (!Array.isArray(data) || data.length !== 1) {
    throw new EmbedError("the route answered outside its shape: no list of one embedding");
  }

  const [first] = data as unknown[];
  const vector: unknown =
    typeof first === "object" && first !== null
      ? (first as { embedding?: unknown }).embedding
      : undefined;
  if (!Array.isArray(vector) || vector.length === 0 || !vector.every(isNumber)) {
    throw new EmbedError(
      "the route answered outside its shape: the embedding is not a list of numbers",
    );
  }
  if (
    request.dimensions !== undefined &&
    request.dimensions !== null &&
    vector.length !== request.dimensions
  ) {
    throw new EmbedError(
      `the route answered outside its shape: ${vector.length} numbers where ${request.dimensions} were asked`,
    );
  }

  const input_tokens: unknown = response.usage?.prompt_tokens;
  if (!isNumber(input_tokens) || !Number.isInteger(input_tokens) || input_tokens < 0) {
    throw new EmbedError(
      "the route answered outside its shape: no whole prompt token count in the usage",
    );
  }

  return { vector, input_tokens };
}

/** The record as the contract has it, refused as a schema failure otherwise. */
function checkedRecord(record: Embedding): Embedding {
  if (!validateEmbedding(record)) {
    throw new EmbedError(
      `the record fails the schema: ${AJV.errorsText(validateEmbedding.errors)}`,
    );
  }

  return record;
}

/** The record of a request the route answered, after `attempts` calls. */
function answeredRecord(
  request: EmbedRequest,
  answered: Answered,
  attempts: number,
  model: string,
): Embedding {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    vector: answered.vector,
    input_tokens: answered.input_tokens,
    attempts,
    failure: null,
    hold: null,
  });
}

/** The record of a request whose attempts were spent: the failure, with no vector and no token count. */
function failedRecord(
  request: EmbedRequest,
  failure: NonNullable<Embedding["failure"]>,
  attempts: number,
  model: string,
): Embedding {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    vector: [],
    input_tokens: null,
    attempts,
    failure,
    hold: null,
  });
}

/** The record of a request the route held: the hold, with no vector and no token count, for the caller to ask again after it. */
function heldRecord(request: EmbedRequest, hold: Hold, attempts: number, model: string): Embedding {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    vector: [],
    input_tokens: null,
    attempts,
    failure: null,
    hold,
  });
}

/** One request's failure, naming its line and id: a route's error by its message, anything else as an answer outside the route's shape. */
function failedAt(error: unknown, line: number, id: string): EmbedError {
  if (error instanceof EmbedError) return new EmbedError(error.message, line, id);
  if (error instanceof APIError) return new EmbedError(`POST ${ROUTE}: ${error.message}`, line, id);

  const detail = error instanceof Error ? error.message : String(error);
  return new EmbedError(`the route answered outside its shape: ${firstLine(detail)}`, line, id);
}

/** The record for one request, any failure carrying the request's 1-based position and id; undefined when the run was aborted meanwhile. */
async function embedded(
  request: EmbedRequest,
  line: number,
  options: EmbedOptions,
): Promise<Embedding | undefined> {
  checked(request, line);
  const model = modelOf(request, options.model);

  try {
    const outcome = await posted(ROUTE, bodyOf(request, model), options);
    if ("hold" in outcome) return heldRecord(request, outcome.hold, outcome.attempts, model);
    if ("failure" in outcome)
      return failedRecord(request, outcome.failure, outcome.attempts, model);

    return answeredRecord(request, answeredOf(outcome.value, request), outcome.attempts, model);
  } catch (error) {
    if (options.signal?.aborted) return undefined;
    throw failedAt(error, line, request.id);
  }
}

/**
 * Embed every request's text in order with the model asked for, one call per request under the
 * retry policy.
 *
 * @yields one record per request, in request order, as soon as its route answers, its attempts
 *   are spent or the route holds it, until the requests end or `options.signal` aborts
 * @throws {UsageError} the client would not post the route from the host's root
 * @throws {EmbedError} a request outside the contract, a route refusal the policy does not retry,
 *   a 200 outside the route's shape, or a record failing the schema, `line` and `id` naming the
 *   request, every record before it already yielded
 */
export async function* embed(
  requests: Iterable<EmbedRequest> | AsyncIterable<EmbedRequest>,
  options: EmbedOptions,
): AsyncGenerator<Embedding> {
  const routed = { ...options, client: rooted(options.client, ROUTE) };
  yield* windowed(
    until(requests, options.signal),
    (request, line) => embedded(request, line, routed),
    options.window ?? 1,
    options.signal,
  );
}

/** The command past its flags: an empty model id and the environment refused before any output, then the run the workers share. */
async function main(path: string, flags: Flags, program: Command): Promise<void> {
  if (flags.model === "") refuse(program, `option '${MODEL_FLAG}' is empty`, "rerun with --help");
  const client = gatewayClientOrRefusal(program, process.env);

  await runWorker(path, {
    failed: (error): error is EmbedError => error instanceof EmbedError,
    failure: (message, line) => new EmbedError(message, line),
    fields: (error) => ({ line: error.line, id: error.id }),
    records: (requests: AsyncIterable<EmbedRequest>, signal) =>
      embed(requests, {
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
        "an embedding model of the gateway, POST /embeddings",
      ),
    ),
  )
    .action(main)
    .parseAsync();
}
