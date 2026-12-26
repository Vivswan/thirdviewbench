#!/usr/bin/env bun
// One reply per request line, written by a chat model through POST /chat/completions of the Copilot
// API under the retry policy every worker shares: the messages as given, the text that came back
// and, when the request carries a JSON Schema, the reply parsed once it satisfies it. The request
// and the record are the pydantic models in src/thirdviewbench/contracts/draft.py, read here
// through generated/draft.schema.ts.

import type { ValidateFunction } from "ajv";
import { Ajv2020 } from "ajv/dist/2020.js";
import type { Command } from "commander";
import type { FromSchema } from "json-schema-to-ts";
import { APIError, type default as OpenAI } from "openai";

import { draftRequestSchema, draftSchema } from "../generated/draft.schema.ts";
import { DECISION_MODELS } from "./classify/catalog.ts";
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
import { firstLine, until, wellFormedJson } from "./shared/stream.mts";

/** One request, the shape generated/draft.schema.ts declares. */
export type DraftRequest = FromSchema<typeof draftRequestSchema>;

/** One record written, the shape generated/draft.schema.ts declares. */
export type Draft = FromSchema<typeof draftSchema>;

/** The route every draft is posted to. */
const ROUTE = "/chat/completions";

/** The flag as commander spells it, in the help and in its errors. */
const MODEL_FLAG = "--model <id>";

/** How much of a reply that is not JSON the failure's message quotes. */
const QUOTED = 80;

/** The shape fault of a reply carrying a lone surrogate anywhere, in its content or its refusal, which the record would write as an escape pydantic refuses. */
const ILL_FORMED = "the reply carries an ill-formed string, a lone surrogate";

/** Why a decision model is refused, named by the flag's or a request's own. */
const NOT_CHAT = `is a decision model, which draft does not post to ${ROUTE}`;

/** What the help says beyond the flags: the description, the input, the credentials, the records, the exits. */
const HELP: HelpText = {
  description:
    "writes one reply per request line through POST /chat/completions: the messages as given, the " +
    "model from the flag or the request's own, temperature, max_tokens and the reasoning effort " +
    "when given, the reply's text and, under the request's JSON Schema, its parsed JSON once it " +
    "satisfies it; one JSON line per request, in order. A 429, 408, 5xx, connection or timeout " +
    "failure is tried again with exponential backoff and full jitter, the route's Retry-After " +
    "honoured within --backoff-cap, and a request whose attempts are spent, or whose reply is " +
    "refused, not JSON or outside its schema, is recorded with failure set, not fatal. A " +
    "Retry-After past the cap is a budget hold: the request is recorded with hold set, for the " +
    "caller to wait out and ask again. A seed is not taken: the SDK " +
    "calls it best effort, and the route showed no reproduction at one seed and no " +
    "system_fingerprint",
  input: ["requests.jsonl", "the requests to draft"],
  footer: {
    [`Credentials: the environment alone, set by ${PROFILE_EVAL}`]: {
      [ENV_API_KEY]: "the bearer token",
      [ENV_URL]: "an http or https URL whose scheme and authority are the host",
      [ENV_HEADERS]: "a JSON object of request headers, sent as given",
    },
    "Records:": {
      request:
        "the DraftRequest of src/thirdviewbench/contracts/draft.py: an id, the messages, and a " +
        "model, a schema (draft 2020-12 as Ajv reads it in strict mode, no format keyword), a " +
        "temperature, a max_tokens sent as max_completion_tokens, and a reasoning effort when wanted",
      record:
        "its Draft, the text and its parsed JSON under a schema, or with no text and failure set " +
        "once the attempts are spent or the reply is outside its schema, or hold set when the " +
        "route's Retry-After is past the cap, checked against generated/draft.schema.ts",
    },
    "Exits:": {
      0: "every request answered, or recorded with failure or hold set",
      1:
        "one JSON line on stderr, the FailureLine of src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "refused", "line": ' +
        '<n or null>, "id": <id or null>}, when the requests could not be read, a line is not a ' +
        "request, its " +
        "schema does not compile under Ajv's strict mode or carries $async, its model is a decision " +
        "model, the route refuses the request with a status the policy does not retry or answers " +
        "outside its shape, or a record fails the schema, with every record answered before the " +
        "failure already on stdout",
      2: "usage, a missing --model or environment variable included",
    },
  },
};

// The contract's two schemas, compiled once: the request is checked before any call, the record before it is written.
const AJV = new Ajv2020();
const validateRequest = AJV.compile<DraftRequest>(draftRequestSchema);
const validateDraft = AJV.compile<Draft>(draftSchema);

// One validator per distinct reply schema, each on an Ajv of its own: Ajv keeps a schema under its $id for the
// instance's life, so two requests naming one $id, or a $ref one of them would resolve, must never meet.
const REPLY_VALIDATORS = new Map<string, ValidateFunction>();

/** The flags, as commander hands them to `main`. */
interface Flags extends RetryFlags, WindowFlag {
  readonly model: string;
}

/** What `draft` needs beyond the requests: the model asked for, the client that reaches the host, a way to stop, and the retry policy with its clock. */
export interface DraftOptions {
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

/** What the route answered for one request, read off the chat completion. */
interface Answered {
  readonly model: string;
  readonly text: string;
  readonly refusal: string | null;
  readonly input_tokens: number | null;
  readonly output_tokens: number | null;
}

/** The reply read for a request: its text and, under a schema, its JSON, or the fault of its shape that fails the request. */
type Read = { readonly text: string; readonly json: unknown } | { readonly shape: string };

/** The failure of a reply's shape, the kind the contract adds to the policy's three. */
type Shape = NonNullable<Draft["failure"]>;

/** A failure the command reports as one JSON line on stderr, naming the 1-based request it failed on and the request's id when it had one. */
export class DraftError extends Error {
  constructor(
    message: string,
    readonly line: number | null = null,
    readonly id: string | null = null,
  ) {
    super(message);
  }
}

/** The first line of an error's message, the one a refusal quotes. */
function firstLineOf(error: unknown): string {
  return firstLine(error instanceof Error ? error.message : String(error));
}

/** Whether `value` is a string or absent, the two shapes a message's content or refusal may take on the wire. */
function textOrNone(value: unknown): value is string | null | undefined {
  return value === undefined || value === null || typeof value === "string";
}

/**
 * The validator of `schema`, compiled once per distinct schema. Strict, so a schema Ajv would only
 * warn about is refused instead and nothing reaches stderr beside the one failure line. Own
 * properties alone, so an empty reply satisfies no required "constructor". Without the $async
 * keyword, so a schema carrying it by any value is unknown to strict mode and refused, where Ajv
 * itself reads a truthy value, true or "true", as async and answers with a promise a truthiness
 * check takes for valid, and a false, 0, null or empty one as a plain schema.
 */
function replyValidator(schema: Record<string, unknown>): ValidateFunction {
  const key = JSON.stringify(schema);
  const known = REPLY_VALIDATORS.get(key);
  if (known !== undefined) return known;

  const ajv = new Ajv2020({ strict: true, ownProperties: true }).removeKeyword("$async");
  const validate = ajv.compile(schema);
  REPLY_VALIDATORS.set(key, validate);
  return validate;
}

/** The id of a line read as a request, when it carries one, for the failure line of a request the contract refuses. */
function idOf(request: unknown): string | null {
  if (typeof request !== "object" || request === null || !("id" in request)) return null;

  return typeof request.id === "string" ? request.id : null;
}

/** The model a request is sent to: its own when it names one, else the flag's. */
function modelOf(request: DraftRequest, flag: string): string {
  return request.model ?? flag;
}

/** The request as the contract has it, its schema compiling and its model a chat model, refused by its line otherwise. */
function checked(request: DraftRequest, line: number, flag: string): DraftRequest {
  if (!validateRequest(request)) {
    throw new DraftError(
      `line ${line}: ${AJV.errorsText(validateRequest.errors)}`,
      line,
      idOf(request),
    );
  }

  const model = modelOf(request, flag);
  if (DECISION_MODELS.has(model)) {
    throw new DraftError(`line ${line}: ${model} ${NOT_CHAT}`, line, request.id);
  }

  if (request.schema !== undefined && request.schema !== null) {
    try {
      replyValidator(request.schema);
    } catch (error) {
      throw new DraftError(
        `line ${line}: the schema does not compile: ${firstLineOf(error)}`,
        line,
        request.id,
      );
    }
  }

  return request;
}

/** The body posted for `request` to `model`: the messages as given, temperature, the reply's cap and the reasoning effort when the request names them. */
function bodyOf(
  request: DraftRequest,
  model: string,
): OpenAI.ChatCompletionCreateParamsNonStreaming {
  // The contract's three roles are three of the SDK's six message shapes, each with a text content, which the SDK's union spells per role.
  const messages = request.messages as OpenAI.ChatCompletionMessageParam[];
  const body: OpenAI.ChatCompletionCreateParamsNonStreaming = { model, messages };
  if (request.temperature !== undefined && request.temperature !== null) {
    body.temperature = request.temperature;
  }
  // The cap goes as max_completion_tokens: the SDK deprecates max_tokens in its favour and calls it incompatible with the o-series models.
  if (request.max_tokens !== undefined && request.max_tokens !== null) {
    body.max_completion_tokens = request.max_tokens;
  }
  if (request.reasoning !== undefined && request.reasoning !== null) {
    body.reasoning_effort = request.reasoning;
  }

  return body;
}

/**
 * The reply read into what the record needs, its envelope checked where the record relies on it: a
 * list of choices whose first holds a message object, a content and a refusal that are text or
 * absent, and a model name. Anything else is the route answering outside its shape.
 */
function answeredOf(reply: unknown): Answered {
  const response = reply as OpenAI.ChatCompletion;
  if (!Array.isArray(response.choices)) {
    throw new DraftError("the route answered outside its shape: no list of choices");
  }

  const message: unknown = response.choices[0]?.message;
  if (typeof message !== "object" || message === null || Array.isArray(message)) {
    throw new DraftError(
      "the route answered outside its shape: no message object in the first choice",
    );
  }

  const { content, refusal } = message as { content?: unknown; refusal?: unknown };
  if (!textOrNone(content)) {
    throw new DraftError("the route answered outside its shape: the content is not text");
  }
  if (!textOrNone(refusal)) {
    throw new DraftError("the route answered outside its shape: the refusal is not text");
  }
  if (typeof response.model !== "string" || response.model === "") {
    throw new DraftError("the route answered outside its shape: no model name");
  }

  // An empty refusal is none, as classify's chat backend reads it, so the content beside it stands.
  return {
    model: response.model,
    text: content ?? "",
    refusal: refusal === undefined || refusal === "" ? null : refusal,
    input_tokens: response.usage?.prompt_tokens ?? null,
    output_tokens: response.usage?.completion_tokens ?? null,
  };
}

/** The reply read for `request`: a refusal or an empty reply is a fault of its shape, under a schema so is text that is not JSON or JSON outside it, else the text and, under a schema, the JSON. */
function readOf(answered: Answered, request: DraftRequest): Read {
  // Asked first, whatever the reply's shape: a lone surrogate in the content or the refusal would reach
  // the record as an escape the Python side refuses, and only well-formed text may follow into a message.
  const illFormed = !answered.text.isWellFormed() || answered.refusal?.isWellFormed() === false;
  if (illFormed) return { shape: ILL_FORMED };
  if (answered.refusal !== null) return { shape: firstLine(answered.refusal) };
  if (answered.text === "") return { shape: "the reply has no text" };

  const schema = request.schema;
  if (schema === undefined || schema === null) return { text: answered.text, json: null };

  let parsed: unknown;
  try {
    parsed = JSON.parse(answered.text);
  } catch {
    // Cut by code points, so a character past the basic plane is never split into a lone surrogate.
    const quoted = Array.from(firstLine(answered.text)).slice(0, QUOTED).join("");
    return { shape: `the reply is not JSON: ${quoted}` };
  }

  // A lone surrogate the content spelt as a JSON escape appears only once parsed, so the parsed value is checked the same way, its keys included.
  if (wellFormedJson(parsed) === undefined) return { shape: ILL_FORMED };

  const validate = replyValidator(schema);
  if (!validate(parsed)) {
    return {
      shape: firstLine(`the reply is outside its schema: ${AJV.errorsText(validate.errors)}`),
    };
  }

  return { text: answered.text, json: parsed };
}

/** The record as the contract has it, refused as a schema failure otherwise. */
function checkedRecord(record: Draft): Draft {
  if (!validateDraft(record)) {
    throw new DraftError(`the record fails the schema: ${AJV.errorsText(validateDraft.errors)}`);
  }

  return record;
}

/** The record of a request the route answered, after `attempts` calls. */
function answeredRecord(
  request: DraftRequest,
  answered: Answered,
  read: { readonly text: string; readonly json: unknown },
  attempts: number,
  model: string,
): Draft {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    reasoning: request.reasoning ?? null,
    model: answered.model,
    text: read.text,
    json: read.json,
    input_tokens: answered.input_tokens,
    output_tokens: answered.output_tokens,
    attempts,
    failure: null,
    hold: null,
  });
}

/** The record of a request that failed, after `attempts` calls: the failure, with no model, text, JSON or tokens. */
function failedRecord(
  request: DraftRequest,
  failure: NonNullable<Draft["failure"]>,
  attempts: number,
  model: string,
): Draft {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    reasoning: request.reasoning ?? null,
    model: null,
    text: "",
    json: null,
    input_tokens: null,
    output_tokens: null,
    attempts,
    failure,
    hold: null,
  });
}

/** The record of a request the route held: the hold, with no model, text, JSON or tokens, for the caller to ask again after it. */
function heldRecord(request: DraftRequest, hold: Hold, attempts: number, model: string): Draft {
  return checkedRecord({
    id: request.id,
    requested_model: model,
    reasoning: request.reasoning ?? null,
    model: null,
    text: "",
    json: null,
    input_tokens: null,
    output_tokens: null,
    attempts,
    failure: null,
    hold,
  });
}

/** One request's failure, naming its line and id: a route's error by its message, anything else as an answer outside the route's shape. */
function failedAt(error: unknown, line: number, id: string): DraftError {
  if (error instanceof DraftError) return new DraftError(error.message, line, id);
  if (error instanceof APIError) return new DraftError(`POST ${ROUTE}: ${error.message}`, line, id);

  return new DraftError(`the route answered outside its shape: ${firstLineOf(error)}`, line, id);
}

/** The record for one request, any failure carrying the request's 1-based position and id; undefined when the run was aborted meanwhile. */
async function drafted(
  request: DraftRequest,
  line: number,
  options: DraftOptions,
): Promise<Draft | undefined> {
  checked(request, line, options.model);
  const model = modelOf(request, options.model);

  try {
    const outcome = await posted(ROUTE, bodyOf(request, model), options);
    if ("hold" in outcome) return heldRecord(request, outcome.hold, outcome.attempts, model);
    if ("failure" in outcome)
      return failedRecord(request, outcome.failure, outcome.attempts, model);

    const answered = answeredOf(outcome.value);
    const read = readOf(answered, request);
    if ("shape" in read) {
      const failure: Shape = { kind: "shape", status: null, message: read.shape };
      return failedRecord(request, failure, outcome.attempts, model);
    }

    return answeredRecord(request, answered, read, outcome.attempts, model);
  } catch (error) {
    if (options.signal?.aborted) return undefined;
    throw failedAt(error, line, request.id);
  }
}

/**
 * Draft a reply to every request in order with the model asked for, one call per request under
 * the retry policy.
 *
 * @yields one record per request, in request order, as soon as its route answers, it fails, or
 *   the route holds it, then with hold set, until the requests end or `options.signal` aborts
 * @throws {UsageError} the client would not post the route from the host's root
 * @throws {DraftError} a request outside the contract, a route refusal the policy does not retry,
 *   a 200 outside the route's shape, or a record failing the schema, `line` and `id` naming the
 *   request, every record before it already yielded
 */
export async function* draft(
  requests: Iterable<DraftRequest> | AsyncIterable<DraftRequest>,
  options: DraftOptions,
): AsyncGenerator<Draft> {
  const routed = { ...options, client: rooted(options.client, ROUTE) };
  yield* windowed(
    until(requests, options.signal),
    (request, line) => drafted(request, line, routed),
    options.window ?? 1,
    options.signal,
  );
}

/** The command past its flags: an empty or decision model id and the environment refused before any output, then the run the workers share. */
async function main(path: string, flags: Flags, program: Command): Promise<void> {
  if (flags.model === "") refuse(program, `option '${MODEL_FLAG}' is empty`, "rerun with --help");
  if (DECISION_MODELS.has(flags.model)) {
    refuse(program, `option '${MODEL_FLAG}' ${NOT_CHAT}`, "rerun with a chat model");
  }
  const client = gatewayClientOrRefusal(program, process.env);

  await runWorker(path, {
    failed: (error): error is DraftError => error instanceof DraftError,
    failure: (message, line) => new DraftError(message, line),
    fields: (error) => ({ line: error.line, id: error.id }),
    records: (requests: AsyncIterable<DraftRequest>, signal) =>
      draft(requests, {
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
        "a chat model of the gateway, POST /chat/completions",
      ),
    ),
  )
    .action(main)
    .parseAsync();
}
