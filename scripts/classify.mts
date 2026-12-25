#!/usr/bin/env bun
// One state and its questions, answered in one call by one of three routes of the Copilot API,
// chosen by --model: a choice with a probability per class, a yes-or-no with the probability of yes.
// The request and the record are the pydantic models in src/thirdviewbench/contracts/classify.py,
// read here through generated/classify.schema.ts.

import { createReadStream, openSync, readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import type { Readable } from "node:stream";
import { parseArgs } from "node:util";

import type { ValidateFunction } from "ajv";
import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";
import OpenAI, { APIError, type ClientOptions } from "openai";

import { classificationSchema, classifyRequestSchema } from "../generated/classify.schema.ts";

const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

const SYNOPSIS = "bun scripts/classify.mts --model <id> [<requests.jsonl>]";
const PROFILE_EVAL = 'eval "$(~/.copilot-env/bin/agent profile env)"';
const USAGE = [
  `usage: ${SYNOPSIS}`,
  "  answers every question of each request line in one call, a choice with a probability per class",
  "  and a yes-or-no with the probability of yes; one JSON line per request, in order",
  "  --model <id>      microsoft-decision-1-1 (POST /v1/systemone, text only), gpt-6-luna-decisions",
  "                    (POST /v1/decisions), or a chat model that supports Structured Outputs (a JSON",
  "                    schema response format) and, when images are given, vision",
  "                    (POST /chat/completions)",
  '  <requests.jsonl>  the requests to answer (default: stdin, recorded as path "-")',
  "  --help, -h        print this block",
  `credentials: the environment alone, set by ${PROFILE_EVAL}`,
  "  AGY_LLM_GATEWAY_API_KEY  the bearer token",
  "  AGY_LLM_GATEWAY_URL      an http or https URL whose scheme and authority are the host",
  "  AGY_LLM_GATEWAY_HEADERS  a JSON object of request headers, sent as given",
  "a request: the ClassifyRequest of src/thirdviewbench/contracts/classify.py: a state, its questions",
  "a record:  its Classification, one answer per question, checked against generated/classify.schema.ts",
  "exits:  0  every request answered",
  '        1  one JSON line on stderr, {"error": <message>, "path": <requests>, "line": <n or null>},',
  "           when the requests could not be read, a line is not a request, an image cannot be read,",
  "           systemone is given an image, the route answers with an error, or a record fails the",
  "           schema, with every record answered before the failure already on stdout",
  "        2  usage, a missing --model or environment variable included",
].join("\n");

const FLAGS = { model: { type: "string" }, help: { type: "boolean", short: "h" } } as const;

const ENV_API_KEY = "AGY_LLM_GATEWAY_API_KEY";
const ENV_URL = "AGY_LLM_GATEWAY_URL";
const ENV_HEADERS = "AGY_LLM_GATEWAY_HEADERS";

const SCHEMA_FAILURE_CODE = "invalid_request_body";
const ABORTED = Symbol("aborted");
const DECISION_BACKENDS = new Map<string, Backend>([
  ["microsoft-decision-1-1", "systemone"],
  ["gpt-6-luna-decisions", "decisions"],
]);
const ROUTES: Record<Backend, string> = {
  systemone: "/v1/systemone",
  decisions: "/v1/decisions",
  chat: "/chat/completions",
};

const PREDICATE_REPLY_SCHEMA = {
  type: "object",
  properties: { probability: { type: "number", minimum: 0, maximum: 1 } },
  required: ["probability"],
  additionalProperties: false,
};

const AJV = new Ajv2020({ discriminator: true });
const validateRequest = AJV.compile<ClassifyRequest>(classifyRequestSchema);
const validateClassification = AJV.compile<Classification>(classificationSchema);

// Three facts the code cannot show.
//   MAX_RETRIES       the SDK retries 408, 409, 429, 5xx and connection errors: 0.5 s, doubled, 8 s cap
//   SYSTEMONE_YES_NO  systemone's yes-or-no question type, and the answer field holding its probability
//   REPLY_VALIDATORS  Ajv keeps every schema it compiles, so one validator per reply schema is kept here
const MAX_RETRIES = 3;
const SYSTEMONE_YES_NO = "noul";
const REPLY_VALIDATORS = new Map<string, ValidateFunction<ChatReply>>();

/** One request, the shape generated/classify.schema.ts declares. */
export type ClassifyRequest = FromSchema<typeof classifyRequestSchema>;

/** One record written, the shape generated/classify.schema.ts declares. */
export type Classification = FromSchema<typeof classificationSchema>;

/** The fetch the client calls; a test's stands in for the global one. */
export type Fetch = NonNullable<ClientOptions["fetch"]>;

type Question = ClassifyRequest["questions"][number];
type ChoiceQuestion = Extract<Question, { type: "choice" }>;
type Answer = Classification["answers"][string];
type Answers = Record<string, Answer>;
type Backend = Classification["backend"];
type Args = ReturnType<typeof parseArgs<{ options: typeof FLAGS; allowPositionals: true }>>;

/** What `classify` needs beyond the requests: the model asked for, the client that reaches the host, and a way to stop. */
export interface ClassifyOptions {
  readonly model: string;
  readonly client: OpenAI;

  /** Aborted, the run ends: no further question is asked and the one in flight is abandoned. */
  readonly signal?: AbortSignal;
}

type Usage = Pick<Classification, "input_tokens" | "output_tokens">;

/** What a route answers, before the request's own fields complete the record. */
interface Answered extends Usage {
  readonly model: string;
  readonly answers: Answers;
}

/** One systemone answer: a choice's fields, or the probability of yes under the route's own name for it. */
interface SystemoneAnswer {
  readonly type: string;
  readonly choice?: string;
  readonly confidence?: number;
  readonly probabilities?: Record<string, number>;
  readonly noul?: number;
}

/** The systemone response, whose `model` carries a dot where the request's id carries a dash. */
interface SystemoneResponse {
  readonly answers: Record<string, SystemoneAnswer>;
  readonly usage?: { readonly input_tokens?: number; readonly output_tokens?: number };
  readonly model: string;
}

interface ChatChoiceReply {
  readonly choice: string;
  readonly probabilities: Record<string, number>;
}

interface ChatPredicateReply {
  readonly probability: number;
}

/** The JSON object a chat model is asked to reply with: one entry per question name. */
type ChatReply = Record<string, ChatChoiceReply | ChatPredicateReply>;

/** A refusal before any request is sent: a flag or an environment variable the command cannot go without. */
class UsageError extends Error {}

/** A failure the command reports as one JSON line on stderr, naming the 1-based request it failed on when it failed on one. */
class ClassifyError extends Error {
  constructor(
    message: string,
    readonly line: number | null = null,
  ) {
    super(message);
  }
}

function backendFor(model: string): Backend {
  return DECISION_BACKENDS.get(model) ?? "chat";
}

/** The PNG at `path` as a data URL. A path that cannot be read is refused by its code. */
function dataUrl(path: string): string {
  try {
    return `data:image/png;base64,${readFileSync(path).toString("base64")}`;
  } catch (error) {
    const code = error instanceof Error && "code" in error ? String(error.code) : "unknown";
    throw new ClassifyError(`${code}: cannot read the image ${path}`);
  }
}

/** The question's class values, in the order offered. */
function classesOf(question: ChoiceQuestion): string[] {
  return question.choices.map((choice) => choice.value);
}

/** The own property `key` of a route's object, or undefined: a name the prototype also has, `constructor` say, never reads through to it. */
function own<T>(record: Record<string, T>, key: string): T | undefined {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}

/** One probability per class of the question; a class the answer leaves out is refused. */
function probabilitiesOf(
  question: ChoiceQuestion,
  listed: (cls: string) => number | undefined,
): Record<string, number> {
  return Object.fromEntries(
    classesOf(question).map((cls) => {
      const probability = listed(cls);
      if (probability === undefined) {
        throw new ClassifyError(
          `the answer to ${question.name} lists no probability for the class ${cls}`,
        );
      }

      return [cls, probability];
    }),
  );
}

/** One answer per question, keyed by the question's name. */
function answersOf(request: ClassifyRequest, answerFor: (question: Question) => Answer): Answers {
  return Object.fromEntries(
    request.questions.map((question) => [question.name, answerFor(question)]),
  );
}

function refused(request: ClassifyRequest): Answers {
  return answersOf(request, () => ({ type: "refusal" }));
}

function systemoneQuestion(question: Question): Record<string, unknown> {
  if (question.type === "predicate") {
    return { type: SYSTEMONE_YES_NO, instructions: question.instructions };
  }

  return {
    type: "choice",
    instructions: question.instructions,
    criteria: Object.fromEntries(
      question.choices.map(({ value, description }) => [value, description]),
    ),
  };
}

function systemoneBody(request: ClassifyRequest, model: string): Record<string, unknown> {
  return {
    model,
    state: request.state,
    questions: Object.fromEntries(
      request.questions.map((question) => [question.name, systemoneQuestion(question)]),
    ),
  };
}

function systemoneAnswer(answer: SystemoneAnswer, question: Question): Answer {
  if (question.type === "predicate") {
    if (answer.noul === undefined) {
      throw new ClassifyError(
        `systemone gave no ${SYSTEMONE_YES_NO} probability for ${question.name}`,
      );
    }

    return { type: "predicate", probability: answer.noul, confidence: null };
  }

  const { choice, probabilities } = answer;
  if (choice === undefined || probabilities === undefined) {
    throw new ClassifyError(`systemone gave no choice for ${question.name}`);
  }

  return {
    type: "choice",
    choice,
    probabilities: probabilitiesOf(question, (cls) => own(probabilities, cls)),
    confidence: answer.confidence ?? null,
  };
}

function systemoneAnswers(response: SystemoneResponse, request: ClassifyRequest): Answered {
  const answers = answersOf(request, (question) => {
    const answer = own(response.answers, question.name);
    if (answer === undefined) {
      throw new ClassifyError(`systemone answered no question named ${question.name}`);
    }

    return systemoneAnswer(answer, question);
  });

  return {
    model: response.model,
    answers,
    input_tokens: response.usage?.input_tokens ?? null,
    output_tokens: response.usage?.output_tokens ?? null,
  };
}

/** systemone's answers. The route's image field never reaches the model, so a request with images is refused. */
async function askSystemone(request: ClassifyRequest, options: ClassifyOptions): Promise<Answered> {
  const images = request.images ?? [];
  if (images.length > 0) {
    throw new ClassifyError(
      `systemone reads text only and ${images.length} image(s) were given: use a decisions or chat model`,
    );
  }

  const body = systemoneBody(request, options.model);
  const response = await options.client.post<SystemoneResponse>("/systemone", {
    body,
    signal: options.signal,
  });

  return systemoneAnswers(response, request);
}

function decisionsBody(
  request: ClassifyRequest,
  model: string,
  images: readonly string[],
): OpenAI.DecisionCreateParams {
  const content: OpenAI.DecisionInputPart[] = [{ type: "input_json", data: request.state }];
  for (const image_url of images) content.push({ type: "input_image", image_url });

  return {
    model,
    input: [{ role: "user", content }],
    questions: request.questions,
  };
}

function decisionsAnswer(answer: OpenAI.Decision["answers"][number], question: Question): Answer {
  if (answer.type === "refusal") return { type: "refusal" };

  if (answer.type !== question.type) {
    throw new ClassifyError(
      `decisions answered ${question.name} as a ${answer.type} question, not the ${question.type} asked`,
    );
  }

  if (answer.type === "predicate") {
    return { type: "predicate", probability: answer.probability, confidence: null };
  }

  if (answer.type !== "choice" || question.type !== "choice") {
    throw new ClassifyError(`decisions answered ${question.name} as a ${answer.type} question`);
  }

  const listed = new Map(answer.probabilities.map((p) => [String(p.value), p.probability]));
  return {
    type: "choice",
    choice: String(answer.choice),
    probabilities: probabilitiesOf(question, (cls) => listed.get(cls)),
    confidence: answer.confidence,
  };
}

function decisionsAnswers(response: OpenAI.Decision, request: ClassifyRequest): Answered {
  const byName = new Map(response.answers.map((answer) => [answer.name, answer]));
  const answers = answersOf(request, (question) => {
    const answer = byName.get(question.name);
    if (answer === undefined) {
      throw new ClassifyError(`decisions answered no question named ${question.name}`);
    }

    return decisionsAnswer(answer, question);
  });

  return {
    model: response.model,
    answers,
    input_tokens: response.usage.input_tokens,
    output_tokens: response.usage.output_tokens,
  };
}

async function askDecisions(request: ClassifyRequest, options: ClassifyOptions): Promise<Answered> {
  const images = (request.images ?? []).map(dataUrl);
  const response = await options.client.decisions.create(
    decisionsBody(request, options.model, images),
    { signal: options.signal },
  );

  return decisionsAnswers(response, request);
}

/** The JSON Schema of a choice question's reply: the choice one of the classes, a non-negative number for every class, nothing else. */
function choiceReplySchema(question: ChoiceQuestion): Record<string, unknown> {
  const classes = classesOf(question);
  return {
    type: "object",
    properties: {
      choice: { type: "string", enum: classes },
      probabilities: {
        type: "object",
        properties: Object.fromEntries(classes.map((cls) => [cls, { type: "number", minimum: 0 }])),
        required: classes,
        additionalProperties: false,
      },
    },
    required: ["choice", "probabilities"],
    additionalProperties: false,
  };
}

/** The JSON Schema of a chat reply: one entry per question name, nothing else. */
function replySchema(request: ClassifyRequest): Record<string, unknown> {
  return {
    type: "object",
    properties: Object.fromEntries(
      request.questions.map((question) => [
        question.name,
        question.type === "choice" ? choiceReplySchema(question) : PREDICATE_REPLY_SCHEMA,
      ]),
    ),
    required: request.questions.map((question) => question.name),
    additionalProperties: false,
  };
}

function questionPrompt(question: Question): string[] {
  const lines = [`Question ${question.name}: ${question.instructions}`];
  if (question.type === "predicate") {
    lines.push("Answer yes or no, as the probability of yes.");
    return lines;
  }

  lines.push("Classes:");
  for (const { value, description } of question.choices) lines.push(`- ${value}: ${description}`);
  return lines;
}

function chatPrompt(request: ClassifyRequest): string {
  return [
    "Answer every question about the state below.",
    "",
    ...request.questions.flatMap((question) => [...questionPrompt(question), ""]),
    "State:",
    ...Object.entries(request.state).map(([name, value]) => `${name}: ${value}`),
    "",
    'Reply with a JSON object keyed by question name: a choice question takes "choice", the class, and "probabilities", a probability for every class; a yes-or-no question takes "probability", the probability of yes.',
  ].join("\n");
}

function chatBody(
  request: ClassifyRequest,
  model: string,
  images: readonly string[],
): OpenAI.ChatCompletionCreateParamsNonStreaming {
  const content: OpenAI.ChatCompletionContentPart[] = [{ type: "text", text: chatPrompt(request) }];
  for (const url of images) content.push({ type: "image_url", image_url: { url } });

  return {
    model,
    messages: [{ role: "user", content }],
    response_format: {
      type: "json_schema",
      json_schema: { name: "classification", strict: true, schema: replySchema(request) },
    },
  };
}

function replyValidator(request: ClassifyRequest): ValidateFunction<ChatReply> {
  const schema = replySchema(request);
  const key = JSON.stringify(schema);
  const known = REPLY_VALIDATORS.get(key);
  if (known !== undefined) return known;

  const validate = AJV.compile<ChatReply>(schema);
  REPLY_VALIDATORS.set(key, validate);
  return validate;
}

/** The reply's JSON object, refused when the text is not JSON or does not fit the schema the model was given. */
function chatReply(text: string, request: ClassifyRequest): ChatReply {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new ClassifyError(`chat replied with text that is not JSON: ${text.slice(0, 80)}`);
  }

  const validateReply = replyValidator(request);
  if (!validateReply(parsed)) {
    throw new ClassifyError(
      `chat replied outside its schema: ${AJV.errorsText(validateReply.errors)}`,
    );
  }

  return parsed;
}

/** The probabilities scaled to sum to one, since a chat model's figures are its own words. */
function normalized(probabilities: Record<string, number>): Record<string, number> {
  const total = Object.values(probabilities).reduce((sum, p) => sum + p, 0);
  if (total === 0) throw new ClassifyError("chat gave every class a probability of zero");

  return Object.fromEntries(Object.entries(probabilities).map(([cls, p]) => [cls, p / total]));
}

function chatAnswer(entry: ChatReply[string], question: Question): Answer {
  if (question.type === "predicate") {
    if (!("probability" in entry)) {
      throw new ClassifyError(`chat gave no probability for ${question.name}`);
    }

    return { type: "predicate", probability: entry.probability, confidence: null };
  }

  if (!("choice" in entry)) throw new ClassifyError(`chat gave no choice for ${question.name}`);

  return {
    type: "choice",
    choice: entry.choice,
    probabilities: normalized(probabilitiesOf(question, (cls) => own(entry.probabilities, cls))),
    confidence: null,
  };
}

function chatAnswers(response: OpenAI.ChatCompletion, request: ClassifyRequest): Answered {
  const usage = {
    input_tokens: response.usage?.prompt_tokens ?? null,
    output_tokens: response.usage?.completion_tokens ?? null,
  };
  const message = response.choices[0]?.message;
  if (message === undefined) throw new ClassifyError("chat answered with no choices");
  if (message.refusal) return { model: response.model, answers: refused(request), ...usage };
  if (message.content === null) throw new ClassifyError("chat answered with no text");

  const reply = chatReply(message.content, request);
  const answers = answersOf(request, (question) => {
    const entry = own(reply, question.name);
    if (entry === undefined) {
      throw new ClassifyError(`chat answered no question named ${question.name}`);
    }

    return chatAnswer(entry, question);
  });

  return { model: response.model, answers, ...usage };
}

async function askChat(request: ClassifyRequest, options: ClassifyOptions): Promise<Answered> {
  const images = (request.images ?? []).map(dataUrl);
  const response = await options.client.chat.completions.create(
    chatBody(request, options.model, images),
    { signal: options.signal },
  );

  return chatAnswers(response, request);
}

/** The client for the backend's route: chat sits at the host's root, the two decision routes under the /v1 of the client's baseURL. */
function clientFor(client: OpenAI, backend: Backend): OpenAI {
  if (backend !== "chat") return client;
  return client.withOptions({ baseURL: new URL(client.baseURL).origin });
}

function ask(
  request: ClassifyRequest,
  backend: Backend,
  options: ClassifyOptions,
): Promise<Answered> {
  if (backend === "systemone") return askSystemone(request, options);
  if (backend === "decisions") return askDecisions(request, options);
  return askChat(request, options);
}

/** The route's error as one message. Copilot's /v1/decisions reports a body outside its schema as invalid JSON. */
function routeMessage(error: APIError, backend: Backend): string {
  const route = `POST ${ROUTES[backend]}`;
  if (backend === "decisions" && error.code === SCHEMA_FAILURE_CODE) {
    return `${route}: ${error.message} (the route says this of a body outside its schema, not of malformed JSON)`;
  }

  return `${route}: ${error.message}`;
}

/** One request's failure, naming its line: a route's error by its message, anything else as an answer outside the route's shape. */
function failedAt(error: unknown, line: number, backend: Backend): ClassifyError {
  if (error instanceof ClassifyError) return new ClassifyError(error.message, line);
  if (error instanceof APIError) return new ClassifyError(routeMessage(error, backend), line);

  const detail = error instanceof Error ? error.message : String(error);
  const [first = detail] = detail.split("\n");
  return new ClassifyError(`the route answered outside its shape: ${first}`, line);
}

function recordOf(answered: Answered, backend: Backend, model: string): Classification {
  const record: Classification = {
    requested_model: model,
    model: answered.model,
    backend,
    calibrated: backend !== "chat",
    input_tokens: answered.input_tokens,
    output_tokens: answered.output_tokens,
    answers: answered.answers,
  };
  if (!validateClassification(record)) {
    throw new ClassifyError(
      `the record fails the schema: ${AJV.errorsText(validateClassification.errors)}`,
    );
  }

  return record;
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
    return recordOf(await ask(request, backend, options), backend, options.model);
  } catch (error) {
    if (options.signal?.aborted) return undefined;
    throw failedAt(error, line, backend);
  }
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
 * Answer every request in order with the model asked for, through the route its id selects:
 * microsoft-decision-1-1 on /v1/systemone, gpt-6-luna-decisions on /v1/decisions, any other id on
 * /chat/completions. One call per request answers all of its questions.
 *
 * @yields one record per request, in request order, each as soon as its route answers, until the
 *   requests end or `options.signal` aborts
 * @throws {ClassifyError} an image cannot be read or is given to systemone, the route answers with
 *   an error, or a record fails the schema; `line` is the request's 1-based position, and every
 *   record before it was already yielded
 */
export async function* classify(
  requests: Iterable<ClassifyRequest> | AsyncIterable<ClassifyRequest>,
  options: ClassifyOptions,
): AsyncGenerator<Classification> {
  const backend = backendFor(options.model);
  const routed = { ...options, client: clientFor(options.client, backend) };
  let line = 0;

  for await (const request of until(requests, options.signal)) {
    line += 1;
    const record = await answered(request, line, backend, routed);
    if (record === undefined) return;

    yield record;
  }
}

function required(env: NodeJS.ProcessEnv, name: string): string {
  const value = env[name];
  if (value === undefined || value === "") throw new UsageError(`${name} is not set`);
  return value;
}

/** The scheme and authority of the gateway URL. A value that is not an http or https URL is refused without being printed. */
function hostOf(url: string): string {
  let parsed: URL | undefined;
  try {
    parsed = new URL(url);
  } catch {
    parsed = undefined;
  }

  if (parsed === undefined || (parsed.protocol !== "http:" && parsed.protocol !== "https:")) {
    throw new UsageError(`${ENV_URL} is not an http or https URL`);
  }

  return parsed.origin;
}

function headersOf(text: string): Record<string, string> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    parsed = undefined;
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new UsageError(`${ENV_HEADERS} is not a JSON object`);
  }

  return parsed as Record<string, string>;
}

/**
 * The client for the host the environment names, sending its bearer token and its headers on every
 * request and nothing read from an OPENAI_* variable. The SDK's own retries cover 429 and 5xx
 * (MAX_RETRIES).
 *
 * @param fetch - stands in for the global fetch; the tests answer through it without a network
 * @throws {UsageError} a variable is missing, AGY_LLM_GATEWAY_URL is not an http or https URL, or
 *   AGY_LLM_GATEWAY_HEADERS is not a JSON object
 */
export function gatewayClient(env: NodeJS.ProcessEnv, fetch?: Fetch): OpenAI {
  const apiKey = required(env, ENV_API_KEY);
  const host = hostOf(required(env, ENV_URL));
  const headers = headersOf(required(env, ENV_HEADERS));

  // The SDK merges OPENAI_CUSTOM_HEADERS from process.env into every request, with no option to refuse it.
  delete process.env.OPENAI_CUSTOM_HEADERS;

  // Every option the SDK would otherwise fill from an OPENAI_* variable is pinned here.
  return new OpenAI({
    apiKey,
    baseURL: `${host}/v1`,
    defaultHeaders: headers,
    organization: null,
    project: null,
    adminAPIKey: null,
    webhookSecret: null,
    logLevel: "off",
    maxRetries: MAX_RETRIES,
    fetch,
  });
}

function usage(message: string, next = "rerun with --help"): never {
  console.error(`usage: ${message}\n  ${SYNOPSIS}\nnext: ${next}`);
  process.exit(EXIT_USAGE);
}

function readArgs(argv: readonly string[]): Args {
  try {
    return parseArgs({ args: [...argv], options: FLAGS, allowPositionals: true, strict: true });
  } catch (error) {
    usage(error instanceof Error ? error.message : String(error));
  }
}

/** The requests stream, stdin for "-". A path that cannot be opened is refused by its code alone; the stderr line names the path. */
function openRequests(path: string): Readable {
  if (path === "-") return process.stdin;

  try {
    return createReadStream("", { fd: openSync(path, "r") });
  } catch (error) {
    const code = error instanceof Error && "code" in error ? String(error.code) : "unknown";
    throw new ClassifyError(`${code}: cannot read the requests`);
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

/** A failure of the requests stream as a refusal by its code; a request's own refusal, or an error with no code, passes through. */
function readFailure(error: unknown): unknown {
  if (error instanceof ClassifyError) return error;

  const code = error instanceof Error && "code" in error ? String(error.code) : undefined;
  if (code === undefined) return error;

  return new ClassifyError(`${code}: cannot read the requests`);
}

/**
 * The requests, one per line, each read and parsed as it arrives, so an answer goes out before the
 * next line is written. The input is closed once the stream ends, a request fails, or `signal`
 * aborts, so a caller holding stdin open does not hold the process.
 */
async function* readRequests(path: string, signal?: AbortSignal): AsyncGenerator<ClassifyRequest> {
  const input = openRequests(path);
  const lines = createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY });
  const release = (): void => {
    lines.close();
    input.destroy();
  };
  signal?.addEventListener("abort", release, { once: true });
  let failure: unknown;
  input.once("error", (error) => {
    failure = error;
    lines.close();
  });
  let line = 0;

  try {
    for await (const text of lines) {
      if (signal?.aborted) return;

      line += 1;
      yield requestOf(text, line);
    }
  } catch (error) {
    throw readFailure(error);
  } finally {
    signal?.removeEventListener("abort", release);
    release();
  }

  if (failure !== undefined) throw readFailure(failure);
}

function clientOrUsage(env: NodeJS.ProcessEnv): OpenAI {
  try {
    return gatewayClient(env);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    usage(error.message, `run ${PROFILE_EVAL}, then rerun`);
  }
}

function isBrokenPipe(error: unknown): boolean {
  return error instanceof Error && "code" in error && error.code === "EPIPE";
}

/** One record line to stdout, awaited through: a reader that has left rejects this write itself, before the next question is asked. */
function writeRecord(line: string): Promise<void> {
  return new Promise((resolve, reject) => {
    process.stdout.write(line, (error) => (error ? reject(error) : resolve()));
  });
}

/**
 * The command: usage refused before any output, then each record written as it comes; the exit code.
 * A reader that leaves early (head -n 1, a cancelled pipe) ends the run quietly: exit 0, nothing on
 * stderr, no further question asked, the input released.
 */
async function main(argv: readonly string[]): Promise<number> {
  const { values, positionals } = readArgs(argv);
  if (values.help === true) {
    console.log(USAGE);
    return 0;
  }

  if (values.model === undefined || values.model === "") usage("--model <id> is required");
  if (positionals.length > 1) usage(`one requests file at most, got ${positionals.length}`);
  const path = positionals[0] ?? "-";
  const client = clientOrUsage(process.env);

  // The failing write rejects with the broken pipe; stdout also reports it as an event, routed here too.
  const reader = new AbortController();
  process.stdout.on("error", (error: unknown) => {
    if (!isBrokenPipe(error)) throw error;
    reader.abort();
  });

  try {
    const requests = readRequests(path, reader.signal);
    const options = { model: values.model, client, signal: reader.signal };
    for await (const record of classify(requests, options)) {
      if (reader.signal.aborted) break;
      await writeRecord(`${JSON.stringify(record)}\n`);
    }
  } catch (error) {
    if (isBrokenPipe(error)) {
      reader.abort();
      return 0;
    }

    if (!(error instanceof ClassifyError)) throw error;
    console.error(JSON.stringify({ error: error.message, path, line: error.line }));
    return EXIT_FAILED;
  }

  return 0;
}

// The exit is the process's own, so every record written before a failure drains through a slow pipe.
if (import.meta.main) {
  process.exitCode = await main(process.argv.slice(2));
}
