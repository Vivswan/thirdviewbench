// The classify script against its hand-written fixtures, with nothing beyond the loopback: the body
// each route must receive, the record each canned answer must become, and the exit code, stdout, and
// stderr line the Python side reads. The routes are answered by a fetch handed to the script's own
// client builder, or by a loopback server where the whole command must run.

import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { Ajv2020 } from "ajv/dist/2020.js";
import type OpenAI from "openai";

import { classifyRequestSchema } from "../generated/classify.schema.ts";
import {
  type Classification,
  type ClassifyRequest,
  classify,
  type Fetch,
  gatewayClient,
} from "../scripts/classify.mts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/classify.mts";
const FIXTURES = "tests/fixtures/classify";
const REQUESTS = `${FIXTURES}/requests.jsonl`;
const MISSING = `${FIXTURES}/missing.jsonl`;

const SYSTEMONE = "microsoft-decision-1-1";
const DECISIONS = "gpt-6-luna-decisions";
const CHAT = "example-vision-model";

// A loopback port nothing listens on: every test answers through the fake fetch or refuses before any request.
const HOST = "http://127.0.0.1:9";
const GATEWAY_ENV = {
  AGY_LLM_GATEWAY_API_KEY: "test-token",
  AGY_LLM_GATEWAY_URL: `${HOST}/chat/completions#`,
  AGY_LLM_GATEWAY_HEADERS:
    '{"Openai-Intent":"test-intent","Copilot-Integration-Id":"test-integration"}',
};
const GATEWAY_HEADERS = {
  authorization: "Bearer test-token",
  "openai-intent": "test-intent",
  "copilot-integration-id": "test-integration",
};
const LEAK_NAMES = ["openai-organization", "openai-project", "x-invented"];
const NAME_PATTERN = classifyRequestSchema.$defs.Choice.properties.value.pattern;

// The real route's 400 for a body outside its schema: a plain-text content type around an OpenAI-shaped error.
const DECISIONS_400: Canned = {
  file: "decisions-400.json",
  status: 400,
  contentType: "text/plain; charset=utf-8",
};

const [TEXT_LINE = "", IMAGE_LINE = ""] = readFileSync(join(ROOT, REQUESTS), "utf8").split("\n");
const ROUTE_FAILURE_400 = `{"error":"POST /v1/decisions: 400 The request body is not valid JSON. (the route says this of a body outside its schema, not of malformed JSON)","path":"-","line":2}\n`;
const TEXT_REQUEST: ClassifyRequest = JSON.parse(TEXT_LINE);
const IMAGE_REQUEST: ClassifyRequest = JSON.parse(IMAGE_LINE);
const KIND = TEXT_REQUEST.questions.at(-1) as Extract<Question, { type: "choice" }>;
const EXPECTED: Classification[] = readFileSync(join(ROOT, FIXTURES, "expected.jsonl"), "utf8")
  .split("\n")
  .filter((line) => line !== "")
  .map((line) => JSON.parse(line));
const DOT_DATA_URL = `data:image/png;base64,${readFileSync(join(ROOT, FIXTURES, "dot.png")).toString("base64")}`;
const DECISIONS_RECORD = `${JSON.stringify(EXPECTED[1])}\n`;
const CHAT_RECORD = `${JSON.stringify(EXPECTED[3])}\n`;

// A question and a class named with one underscore, which the contract takes and both routes carry whole.
const UNDERSCORE_LINE = withQuestions([
  {
    ...KIND,
    name: "_proto",
    choices: [
      { value: "_proto", description: "one underscore" },
      { value: "other", description: "any other" },
    ],
  },
]);
const UNDERSCORE_ANSWER = {
  type: "choice",
  choice: "_proto",
  probabilities: { _proto: 0.8, other: 0.2 },
};
const UNDERSCORE_DECISIONS = `${JSON.stringify({ requested_model: DECISIONS, model: "gpt-6-luna", backend: "decisions", calibrated: true, input_tokens: 150, output_tokens: 0, answers: { _proto: { ...UNDERSCORE_ANSWER, confidence: 0.8 } } })}\n`;
const UNDERSCORE_CHAT = `${JSON.stringify({ requested_model: CHAT, model: "example-vision-model-2026-01-01", backend: "chat", calibrated: false, input_tokens: 200, output_tokens: 40, answers: { _proto: { ...UNDERSCORE_ANSWER, confidence: null } } })}\n`;

const ANSWERS: readonly AnswerCase[] = [
  {
    name: "systemone's noul answers and choice answer, keyed by name",
    model: SYSTEMONE,
    route: "/v1/systemone",
    body: "systemone.json",
    response: "systemone.json",
    expected: 0,
  },
  {
    name: "decisions' predicate and choice answers, listed out of the question order and the probabilities out of the class order",
    model: DECISIONS,
    route: "/v1/decisions",
    body: "decisions.json",
    response: "decisions.json",
    expected: 1,
  },
  {
    name: "a decisions refusal of one question beside the others' answers",
    model: DECISIONS,
    route: "/v1/decisions",
    body: "decisions.json",
    response: "decisions-refusal.json",
    expected: 2,
  },
  {
    name: "a chat JSON answer, the choice weights normalized to sum to one, the yes probabilities as given",
    model: CHAT,
    route: "/chat/completions",
    body: "chat.json",
    response: "chat.json",
    expected: 3,
  },
  {
    name: "a chat refusal, which refuses every question",
    model: CHAT,
    route: "/chat/completions",
    body: "chat.json",
    response: "chat-refusal.json",
    expected: 4,
  },
];

const RUNS: readonly RunCase[] = [
  {
    name: "systemone given an image: refused before any request, naming the backend",
    args: ["--model", SYSTEMONE],
    stdin: `${IMAGE_LINE}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"systemone reads text only and 1 image(s) were given: use a decisions or chat model","path":"-","line":1}\n`,
  },
  {
    name: "a line that is not a request",
    args: ["--model", DECISIONS],
    stdin: '{"state":{"text":"hi"}}\n',
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data must have required property 'questions'","path":"-","line":1}\n`,
  },
  {
    name: "a requests file that is not there",
    args: ["--model", DECISIONS, MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the requests","path":"${MISSING}","line":null}\n`,
  },
  {
    name: "a requests path that opens but cannot be read, a directory, whose failure comes from the stream",
    args: ["--model", DECISIONS, FIXTURES],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"EISDIR: cannot read the requests","path":"${FIXTURES}","line":null}\n`,
  },
  {
    name: "no --model",
    args: [],
    exitCode: 2,
    stdout: "",
    stderr:
      "usage: --model <id> is required\n  bun scripts/classify.mts --model <id> [<requests.jsonl>]\nnext: rerun with --help\n",
  },
  {
    name: "an empty --model",
    args: ["--model", ""],
    exitCode: 2,
    stdout: "",
    stderr:
      "usage: --model <id> is required\n  bun scripts/classify.mts --model <id> [<requests.jsonl>]\nnext: rerun with --help\n",
  },
  {
    name: "a request with no questions is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data/questions must NOT have fewer than 1 items","path":"-","line":1}\n`,
  },
  {
    name: "a choice question with one class is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: KIND.choices.slice(0, 1) }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data/questions/0/choices must NOT have fewer than 2 items","path":"-","line":1}\n`,
  },
  {
    name: "two questions of one name are refused before any request, which the schema cannot say of objects",
    args: ["--model", CHAT],
    stdin: `${withQuestions([KIND, KIND])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: two questions are named kind","path":"-","line":1}\n`,
  },
  {
    name: "a class offered twice is refused before any request, which the schema cannot say of objects",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: [...KIND.choices, { value: "length", description: "again" }] }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: question kind offers the class length twice","path":"-","line":1}\n`,
  },
  {
    name: "a question named __proto__ is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, name: "__proto__" }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `${JSON.stringify({ error: `line 1: data/questions/0/name must match pattern "${NAME_PATTERN}"`, path: "-", line: 1 })}\n`,
  },
  {
    name: "a class named __proto__ is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: [{ value: "__proto__", description: "the prototype's own name" }, ...KIND.choices] }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `${JSON.stringify({ error: `line 1: data/questions/0/choices/0/value must match pattern "${NAME_PATTERN}"`, path: "-", line: 1 })}\n`,
  },
  {
    name: "a missing environment variable, named with the eval line that sets it",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_API_KEY: undefined },
    exitCode: 2,
    stdout: "",
    stderr:
      'usage: AGY_LLM_GATEWAY_API_KEY is not set\n  bun scripts/classify.mts --model <id> [<requests.jsonl>]\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
  {
    name: "a gateway URL that is not a URL, named without its value",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_URL: "not-a-url" },
    exitCode: 2,
    stdout: "",
    stderr:
      'usage: AGY_LLM_GATEWAY_URL is not an http or https URL\n  bun scripts/classify.mts --model <id> [<requests.jsonl>]\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
  {
    name: "a gateway URL with a file scheme, whose origin would be the word null",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_URL: "file:///x" },
    exitCode: 2,
    stdout: "",
    stderr:
      'usage: AGY_LLM_GATEWAY_URL is not an http or https URL\n  bun scripts/classify.mts --model <id> [<requests.jsonl>]\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
];

const OPEN_STDIN: readonly OpenStdinCase[] = [
  {
    name: "a malformed line, refused before any request",
    line: "{}",
    answers: [],
    stderr: `{"error":"line 1: data must have required property 'state'","path":"-","line":1}\n`,
  },
  {
    name: "a request the route answers with a 400",
    line: TEXT_LINE,
    answers: [DECISIONS_400],
    stderr: ROUTE_FAILURE_400.replace('"line":2', '"line":1'),
  },
];

const HEAD: readonly HeadCase[] = [
  {
    name: "five requests, so no third gateway call is made",
    stdin: `${TEXT_LINE}\n`.repeat(5),
    answers: 5,
  },
  {
    name: "a malformed line 3 behind two requests, so the bad line is never parsed",
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n{}\n`,
    answers: 2,
  },
];

const LOOPBACK: readonly LoopbackCase[] = [
  {
    name: "a route failure on request 2 leaves request 1's record on stdout",
    model: DECISIONS,
    answers: [{ file: "decisions.json" }, DECISIONS_400],
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    exitCode: 1,
    stdout: DECISIONS_RECORD,
    stderr: ROUTE_FAILURE_400,
  },
  {
    name: "a malformed line 2 is reached only after request 1 was answered and written",
    model: DECISIONS,
    answers: [{ file: "decisions.json" }],
    stdin: `${TEXT_LINE}\n{}\n`,
    exitCode: 1,
    stdout: DECISIONS_RECORD,
    stderr: `{"error":"line 2: data must have required property 'state'","path":"-","line":2}\n`,
  },
  {
    name: "OPENAI_LOG=debug in the environment adds nothing to stdout",
    model: CHAT,
    answers: [{ file: "chat.json" }],
    stdin: `${TEXT_LINE}\n`,
    env: { OPENAI_LOG: "debug" },
    exitCode: 0,
    stdout: CHAT_RECORD,
    stderr: "",
  },
  {
    name: "a chat reply with a negative weight is refused",
    model: CHAT,
    answers: [{ file: "chat-negative.json" }],
    stdin: `${TEXT_LINE}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"chat replied outside its schema: data/kind/probabilities/structure must be >= 0","path":"-","line":1}\n`,
  },
  {
    name: "a question and a class named _proto pass the contract and come back whole from decisions",
    model: DECISIONS,
    answers: [{ file: "decisions-underscore.json" }],
    stdin: `${UNDERSCORE_LINE}\n`,
    exitCode: 0,
    stdout: UNDERSCORE_DECISIONS,
    stderr: "",
  },
  {
    name: "a question and a class named _proto pass the contract and come back whole from chat, its reply schema included",
    model: CHAT,
    answers: [{ file: "chat-underscore.json" }],
    stdin: `${UNDERSCORE_LINE}\n`,
    exitCode: 0,
    stdout: UNDERSCORE_CHAT,
    stderr: "",
  },
];

type Question = ClassifyRequest["questions"][number];

/** One run behind `head -n 1`: what stdin holds, how many answers the route has ready, and the fact the case names. */
interface HeadCase {
  readonly name: string;
  readonly stdin: string;
  readonly answers: number;
}

/** One failure met while the caller holds stdin open: the line sent, the route's answers if any, the stderr line due. */
interface OpenStdinCase {
  readonly name: string;
  readonly line: string;
  readonly answers: readonly Canned[];
  readonly stderr: string;
}

/** One canned answer: the body the route must receive for the text request and the record the answer must become. */
interface AnswerCase {
  readonly name: string;
  readonly model: string;
  readonly route: string;
  readonly body: string;
  readonly response: string;
  readonly expected: number;
}

type Env = Record<string, string | undefined>;

interface Run {
  readonly exitCode: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

/** How one run is made; with `pipe`, a shell command the output is piped into, the command writes into a real pipe. */
interface RunOptions {
  readonly stdin?: string;
  readonly env?: Env;
  readonly pipe?: string;
}

/** A loopback route answering its calls in order, counting them, stopped when disposed. */
interface Loopback extends Disposable {
  readonly port: number;
  readonly calls: () => number;
}

/** One run of the script and the whole of what the Python side will read back from it. */
interface RunCase extends Run {
  readonly name: string;
  readonly args: readonly string[];
  readonly stdin?: string;
  readonly env?: Env;
}

/** One run of the command against a loopback route answering its calls in order, and the whole of what comes back. */
interface LoopbackCase extends Run {
  readonly name: string;
  readonly model: string;
  readonly answers: readonly Canned[];
  readonly stdin: string;
  readonly env?: Env;
}

/** What the fake fetch answers on one route: a responses/ fixture, with the real route's status and content type. */
interface Canned {
  readonly file: string;
  readonly status?: number;
  readonly contentType?: string;
}

/** One request as the client sent it, the body parsed back. */
interface Sent {
  readonly method: string;
  readonly url: string;
  readonly headers: Record<string, string>;
  readonly body: unknown;
}

interface DecisionsBody {
  readonly input: readonly [{ readonly content: unknown[] }];
  readonly questions: readonly [{ readonly choices: unknown }];
}

interface ChatBody {
  readonly messages: readonly [{ readonly content: unknown[] }];
}

function fixture<T>(name: string): T {
  return JSON.parse(readFileSync(join(ROOT, FIXTURES, name), "utf8"));
}

/** The text request with its questions replaced, as one stdin line. */
function withQuestions(questions: readonly Question[]): string {
  return JSON.stringify({ ...TEXT_REQUEST, questions });
}

function loopbackEnv(server: Loopback): Env {
  return { AGY_LLM_GATEWAY_URL: `http://127.0.0.1:${server.port}/chat/completions#` };
}

/** The HTTP answer a canned fixture stands for. */
function answerOf(canned: Canned): Response {
  return new Response(readFileSync(join(ROOT, FIXTURES, "responses", canned.file)), {
    status: canned.status ?? 200,
    headers: { "content-type": canned.contentType ?? "application/json" },
  });
}

/** A loopback route answering its calls in order from the canned fixtures, each after `delayMs`; a call past the last is a 404. */
function serve(answers: readonly Canned[], delayMs = 0): Loopback {
  let calls = 0;
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch() {
      const canned = answers[calls];
      calls += 1;
      await Bun.sleep(delayMs);
      if (canned === undefined) return new Response("no canned answer", { status: 404 });
      return answerOf(canned);
    },
  });

  return { port: server.port ?? 0, calls: () => calls, [Symbol.dispose]: () => server.stop(true) };
}

/** A fetch that answers each route from its canned fixture and records what the client sent it. */
function fakeRoutes(routes: Record<string, Canned>): { fetch: Fetch; sent: Sent[] } {
  const sent: Sent[] = [];
  const fetch: Fetch = async (input, init) => {
    const url = String(input);
    sent.push({
      method: init?.method ?? "GET",
      url,
      headers: Object.fromEntries(new Headers(init?.headers)),
      body: JSON.parse(String(init?.body)),
    });

    const canned = routes[new URL(url).pathname];
    if (canned === undefined) throw new Error(`no canned answer for ${url}`);

    return answerOf(canned);
  };

  return { fetch, sent };
}

/** A client whose decisions route answers from the canned fixture. */
function decisionsClient(): OpenAI {
  return gatewayClient(
    GATEWAY_ENV,
    fakeRoutes({ "/v1/decisions": { file: "decisions.json" } }).fetch,
  );
}

/** A source yielding the text request once and leaving its second pull pending, its pulls counted. */
function pendingSource(): { requests: AsyncIterable<ClassifyRequest>; pulls: () => number } {
  let pulls = 0;
  return {
    pulls: () => pulls,
    requests: {
      [Symbol.asyncIterator]: () => ({
        next: () => {
          pulls += 1;
          if (pulls === 1) return Promise.resolve({ done: false, value: TEXT_REQUEST });
          return new Promise(() => {});
        },
      }),
    },
  };
}

/** A source answering each pull with the text request, `limit` times at most, whose own `return` takes a moment and records that it ran. */
function returningSource(limit = Number.POSITIVE_INFINITY): {
  requests: AsyncIterable<ClassifyRequest>;
  returned: () => boolean;
} {
  let returned = false;
  let pulls = 0;
  return {
    returned: () => returned,
    requests: {
      [Symbol.asyncIterator]: () => ({
        next: () => {
          pulls += 1;
          if (pulls > limit) return Promise.resolve({ done: true, value: undefined });
          return Promise.resolve({ done: false, value: TEXT_REQUEST });
        },
        return: async () => {
          await Bun.sleep(20);
          returned = true;
          return { done: true, value: undefined };
        },
      }),
    },
  };
}

function gatewayHeadersOf(headers: Record<string, string>): Record<string, string | undefined> {
  return Object.fromEntries(Object.keys(GATEWAY_HEADERS).map((name) => [name, headers[name]]));
}

async function rejection(promise: Promise<unknown>): Promise<{ message: string; line: unknown }> {
  try {
    await promise;
  } catch (error) {
    const { message, line } = error as { message: string; line: unknown };
    return { message, line };
  }

  throw new Error("resolved");
}

/** The command line: the script itself, or the script piped through a shell into `pipe`, with the script's own exit status. */
function commandOf(args: readonly string[], pipe: string | undefined): string[] {
  if (pipe === undefined) return ["bun", SCRIPT, ...args];

  return ["bash", "-o", "pipefail", "-c", `bun ${SCRIPT} "$@" | ${pipe}`, "bun", ...args];
}

function spawnCli<Stdin extends "pipe" | "ignore" | Buffer>(
  args: readonly string[],
  env: Env | undefined,
  stdin: Stdin,
  pipe?: string,
) {
  return Bun.spawn(commandOf(args, pipe), {
    cwd: ROOT,
    env: { PATH: process.env.PATH, HOME: process.env.HOME, ...GATEWAY_ENV, ...env },
    stdin,
    stdout: "pipe",
    stderr: "pipe",
  });
}

/** One run of the command, awaited rather than blocked on, so a loopback server in this process can answer it. */
async function run(args: readonly string[], options: RunOptions = {}): Promise<Run> {
  const stdin = options.stdin === undefined ? "ignore" : Buffer.from(options.stdin);
  const child = spawnCli(args, options.env, stdin, options.pipe);

  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);

  return { exitCode, stdout, stderr };
}

/** The stream's text up to the point `enough` first holds of it, or to its end. */
async function readUntil(
  reader: { read(): Promise<{ done: true } | { done: false; value: Uint8Array }> },
  enough: (text: string) => boolean,
): Promise<string> {
  const decoder = new TextDecoder();
  let text = "";
  while (!enough(text)) {
    const chunk = await reader.read();
    if (chunk.done) break;
    text += decoder.decode(chunk.value, { stream: true });
  }

  return text;
}

for (const { name, model, route, body, response, expected } of ANSWERS) {
  test(`the wire contract of one route drifts silently in either direction: ${name}`, async () => {
    const fake = fakeRoutes({ [route]: { file: response } });
    const client = gatewayClient(GATEWAY_ENV, fake.fetch);

    const records = await Array.fromAsync(classify([TEXT_REQUEST], { model, client }));

    expect(fake.sent.map((sent) => ({ ...sent, headers: gatewayHeadersOf(sent.headers) }))).toEqual(
      [
        {
          method: "POST",
          url: `${HOST}${route}`,
          headers: GATEWAY_HEADERS,
          body: fixture(`bodies/${body}`),
        },
      ],
    );
    expect(records).toEqual([EXPECTED[expected] as Classification]);
  });
}

test("an image reaches each route in the part it takes, as a data URL: decisions input_image, chat image_url", async () => {
  const decisions = fakeRoutes({ "/v1/decisions": { file: "decisions.json" } });
  const chat = fakeRoutes({ "/chat/completions": { file: "chat.json" } });

  await Array.fromAsync(
    classify([IMAGE_REQUEST], {
      model: DECISIONS,
      client: gatewayClient(GATEWAY_ENV, decisions.fetch),
    }),
  );
  await Array.fromAsync(
    classify([IMAGE_REQUEST], { model: CHAT, client: gatewayClient(GATEWAY_ENV, chat.fetch) }),
  );

  const decisionsBody = fixture<DecisionsBody>("bodies/decisions.json");
  decisionsBody.input[0].content.push({ type: "input_image", image_url: DOT_DATA_URL });
  const chatBody = fixture<ChatBody>("bodies/chat.json");
  chatBody.messages[0].content.push({ type: "image_url", image_url: { url: DOT_DATA_URL } });
  expect(decisions.sent.map((sent) => sent.body)).toEqual([decisionsBody]);
  expect(chat.sent.map((sent) => sent.body)).toEqual([chatBody]);
});

test("a decisions 400 with the code invalid_request_body reads as a schema failure, since the route words it as bad JSON", async () => {
  const fake = fakeRoutes({ "/v1/decisions": DECISIONS_400 });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);

  expect(
    await rejection(Array.fromAsync(classify([TEXT_REQUEST], { model: DECISIONS, client }))),
  ).toEqual({
    message:
      "POST /v1/decisions: 400 The request body is not valid JSON. (the route says this of a body outside its schema, not of malformed JSON)",
    line: 1,
  });
});

for (const { name, args, stdin, env, ...expected } of RUNS) {
  test(`the exit code and stderr line the Python side reads: ${name}`, async () => {
    expect(await run(args, { stdin, env })).toEqual(expected);
  });
}

for (const { name, model, answers, stdin, env, ...expected } of LOOPBACK) {
  test(`what the Python side reads back once a route has answered: ${name}`, async () => {
    using server = serve(answers);

    expect(
      await run(["--model", model], { stdin, env: { ...loopbackEnv(server), ...env } }),
    ).toEqual(expected);
  });
}

test("a 200 outside the route's shape after a good request 1 leaves that record on stdout and names line 2", async () => {
  using server = serve([{ file: "decisions.json" }, { file: "empty.json" }]);

  const { stderr, ...rest } = await run(["--model", DECISIONS], {
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect(rest).toEqual({ exitCode: 1, stdout: DECISIONS_RECORD });
  expect(JSON.parse(stderr)).toEqual({
    error: expect.stringMatching(/^the route answered outside its shape: \S/),
    path: "-",
    line: 2,
  });
});

test("the three variables are the whole boundary: OPENAI_* variables in the process environment reach no request", async () => {
  const invented = {
    OPENAI_CUSTOM_HEADERS: "X-Invented: 1",
    OPENAI_ORG_ID: "org-invented",
    OPENAI_PROJECT_ID: "proj-invented",
  };
  Object.assign(process.env, invented);
  try {
    const fake = fakeRoutes({ "/v1/decisions": { file: "decisions.json" } });
    const client = gatewayClient(GATEWAY_ENV, fake.fetch);

    await Array.fromAsync(classify([TEXT_REQUEST], { model: DECISIONS, client }));

    const leaked = fake.sent.map((sent) => LEAK_NAMES.filter((name) => name in sent.headers));
    expect(leaked).toEqual([[]]);
  } finally {
    for (const name of Object.keys(invented)) delete process.env[name];
  }
});

test("a probability outside [0, 1] from any route fails the record's schema, since the contract bounds it", async () => {
  const fake = fakeRoutes({ "/v1/systemone": { file: "systemone-out-of-range.json" } });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);

  expect(
    await rejection(Array.fromAsync(classify([TEXT_REQUEST], { model: SYSTEMONE, client }))),
  ).toEqual({
    message: "the record fails the schema: data/answers/kind/probabilities/length must be <= 1",
    line: 1,
  });
});

test("numeric class names reach the route in the order offered, which an object keyed by them would not keep", async () => {
  const fake = fakeRoutes({ "/v1/decisions": { file: "decisions-numeric.json" } });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);
  const choices = [
    { value: "5", description: "five" },
    { value: "3", description: "three" },
    { value: "1", description: "one" },
  ];
  const request: ClassifyRequest = JSON.parse(withQuestions([{ ...KIND, choices }]));

  const records = await Array.fromAsync(classify([request], { model: DECISIONS, client }));

  expect(fake.sent.map((sent) => (sent.body as DecisionsBody).questions[0].choices)).toEqual([
    choices,
  ]);
  expect(records).toEqual([
    {
      requested_model: DECISIONS,
      model: "gpt-6-luna",
      backend: "decisions",
      calibrated: true,
      input_tokens: 150,
      output_tokens: 0,
      answers: {
        kind: {
          type: "choice",
          choice: "3",
          probabilities: { "5": 0.2, "3": 0.7, "1": 0.1 },
          confidence: 0.7,
        },
      },
    },
  ]);
});

test("the name pattern reads the same in Ajv as in Python's re: a name ending in a newline passes, __proto__ fails", () => {
  const validate = new Ajv2020({ discriminator: true }).compile(classifyRequestSchema);
  const named = (name: string): unknown => JSON.parse(withQuestions([{ ...KIND, name }]));

  expect([validate(named("kind\n")), validate(named("__proto__"))]).toEqual([true, false]);
});

test("a reader that cancels the pipe after the first record, stdin still open: exit 0 within bounded time, no stderr, no third question asked", async () => {
  using server = serve(
    Array.from({ length: 3 }, () => ({ file: "decisions.json" })),
    150,
  );
  const child = spawnCli(["--model", DECISIONS], loopbackEnv(server), "pipe");
  child.stdin.write(`${TEXT_LINE}\n`.repeat(3));
  child.stdin.flush();
  const stdout = child.stdout.getReader();

  const first = await readUntil(stdout, (text) => text.includes("\n"));
  await stdout.cancel();
  const exit = await Promise.race([child.exited, Bun.sleep(4000).then(() => "still running")]);
  const stderr = exit === "still running" ? "" : await new Response(child.stderr).text();
  child.kill();

  expect([first, exit, stderr, server.calls()]).toEqual([DECISIONS_RECORD, 0, "", 2]);
}, 10000);

for (const { name, stdin, answers } of HEAD) {
  test(`head -n 1 on a real pipe, ${name}: the first record, exit 0, no stderr, two calls`, async () => {
    using server = serve(
      Array.from({ length: answers }, () => ({ file: "decisions.json" })),
      150,
    );

    const result = await run(["--model", DECISIONS], {
      stdin,
      env: loopbackEnv(server),
      pipe: "head -n 1",
    });

    expect({ ...result, calls: server.calls() }).toEqual({
      exitCode: 0,
      stdout: DECISIONS_RECORD,
      stderr: "",
      calls: 2,
    });
  }, 10000);
}

test("an aborted classification ends without pulling the caller's iterable again", async () => {
  const source = pendingSource();
  const reader = new AbortController();
  const records = classify(source.requests, {
    model: DECISIONS,
    client: decisionsClient(),
    signal: reader.signal,
  });

  const first = await records.next();
  reader.abort();
  const second = await Promise.race([records.next(), Bun.sleep(2000).then(() => "still pending")]);

  expect([first.done, second, source.pulls()]).toEqual([
    false,
    { done: true, value: undefined },
    1,
  ]);
});

test("an abort while the pull of the next request is in flight ends the generator at once, the input left pending", async () => {
  const source = pendingSource();
  const reader = new AbortController();
  const records = classify(source.requests, {
    model: DECISIONS,
    client: decisionsClient(),
    signal: reader.signal,
  });

  await records.next();
  const second = records.next();
  await Bun.sleep(10);
  reader.abort();
  const result = await Promise.race([second, Bun.sleep(2000).then(() => "still pending")]);

  expect([result, source.pulls()]).toEqual([{ done: true, value: undefined }, 2]);
});

test("a finished request is not kept reachable by the run: with a signal as without, most are collected", async () => {
  const count = 300;
  const retained = async (signal: AbortSignal | undefined): Promise<number> => {
    const refs: WeakRef<ClassifyRequest>[] = [];
    async function* requests(): AsyncGenerator<ClassifyRequest> {
      for (let i = 0; i < count; i += 1) {
        const request = { ...TEXT_REQUEST, state: { ...TEXT_REQUEST.state, text: `request ${i}` } };
        refs.push(new WeakRef(request));
        yield request;
      }
    }
    for await (const record of classify(requests(), {
      model: DECISIONS,
      client: decisionsClient(),
      signal,
    }))
      void record;

    await Bun.sleep(0);
    Bun.gc(true);
    return refs.filter((ref) => ref.deref() !== undefined).length;
  };

  const withSignal = await retained(new AbortController().signal);
  const control = await retained(undefined);

  expect([withSignal < count / 10, control < count / 10]).toEqual([true, true]);
}, 20000);

test("through the exported function, a request the contract refuses is refused before any route call, naming the line", async () => {
  const fake = fakeRoutes({ "/v1/decisions": { file: "decisions.json" } });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);
  const q = { type: "predicate", name: "q", instructions: "is it" } as const;
  const cases = [
    {
      fact: "no questions, the schema's floor",
      line: withQuestions([]),
      message: "line 1: data/questions must NOT have fewer than 1 items",
    },
    {
      fact: "a question named __proto__, the schema's pattern",
      line: withQuestions([{ ...KIND, name: "__proto__" }]),
      message: `line 1: data/questions/0/name must match pattern "${NAME_PATTERN}"`,
    },
    {
      fact: "two questions of one name, the repetition check beside the schema",
      line: withQuestions([q, { ...q, instructions: "is it again" }]),
      message: "line 1: two questions are named q",
    },
  ];

  const failures = [];
  for (const { fact, line } of cases) {
    failures.push({
      fact,
      ...(await rejection(
        Array.fromAsync(classify([JSON.parse(line)], { model: DECISIONS, client })),
      )),
    });
  }

  expect([failures, fake.sent.length]).toEqual([
    cases.map(({ fact, message }) => ({ fact, message, line: 1 })),
    0,
  ]);
});

test("a consumer's early return runs the source's own return before the consumer's await resolves", async () => {
  const source = returningSource();
  const records = classify(source.requests, {
    model: DECISIONS,
    client: decisionsClient(),
    signal: new AbortController().signal,
  });

  await records.next();
  await records.return(undefined);

  expect(source.returned()).toBe(true);
});

test("an abort between a record and the next ask, with no pull pending, still awaits the source's own return", async () => {
  const source = returningSource();
  const reader = new AbortController();
  const records = classify(source.requests, {
    model: DECISIONS,
    client: decisionsClient(),
    signal: reader.signal,
  });

  await records.next();
  reader.abort();
  const result = await records.next();

  expect([result, source.returned()]).toEqual([{ done: true, value: undefined }, true]);
});

test("a source that ends on its own is not returned, as for await has it", async () => {
  const source = returningSource(1);
  const records = await Array.fromAsync(
    classify(source.requests, {
      model: DECISIONS,
      client: decisionsClient(),
      signal: new AbortController().signal,
    }),
  );

  expect([records.length, source.returned()]).toEqual([1, false]);
});

test("an abort during a route call ends the generator quietly, as its contract says, with no throw", async () => {
  const reader = new AbortController();
  let sent = 0;
  const fetch: Fetch = (_input, init) => {
    sent += 1;
    return new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => {
        reject(new DOMException("The operation was aborted.", "AbortError"));
      });
    });
  };
  const client = gatewayClient(GATEWAY_ENV, fetch);
  const records = classify([TEXT_REQUEST], { model: DECISIONS, client, signal: reader.signal });

  const pending = records.next();
  await Bun.sleep(50);
  reader.abort();

  expect([await pending, sent]).toEqual([{ done: true, value: undefined }, 1]);
});

test("a source that aborts inside its own pull does not hold the consumer: the abort is listened for before the pull starts", async () => {
  const reader = new AbortController();
  const { promise: shutdown, resolve: release } = Promise.withResolvers<void>();
  async function* requests(): AsyncGenerator<ClassifyRequest> {
    yield TEXT_REQUEST;
    reader.abort();
    await shutdown;
  }
  const records = classify(requests(), {
    model: DECISIONS,
    client: decisionsClient(),
    signal: reader.signal,
  });

  await records.next();
  const second = await Promise.race([records.next(), Bun.sleep(2000).then(() => "still pending")]);
  release();

  expect(second).toEqual({ done: true, value: undefined });
});

test("every record written before a failure reaches a slow reader whole, with the stderr line and exit 1", async () => {
  const count = 300;
  using server = serve(Array.from({ length: count }, () => ({ file: "decisions.json" })));

  const result = await run(["--model", DECISIONS], {
    stdin: `${`${TEXT_LINE}\n`.repeat(count)}{}\n`,
    env: loopbackEnv(server),
    pipe: "{ sleep 1.5; cat; }",
  });

  expect(result).toEqual({
    exitCode: 1,
    stdout: DECISIONS_RECORD.repeat(count),
    stderr: `{"error":"line ${count + 1}: data must have required property 'state'","path":"-","line":${count + 1}}\n`,
  });
}, 30000);

test("stdin is read as it arrives: a record comes back while stdin stays open for the next request", async () => {
  using server = serve([{ file: "decisions.json" }, { file: "decisions.json" }]);
  const child = spawnCli(["--model", DECISIONS], loopbackEnv(server), "pipe");
  const stdout = child.stdout.getReader();

  child.stdin.write(`${TEXT_LINE}\n`);
  child.stdin.flush();
  const first = await readUntil(stdout, (text) => text.includes("\n"));
  child.stdin.write(`${TEXT_LINE}\n`);
  child.stdin.end();
  const rest = await readUntil(stdout, () => false);

  expect([first, rest, await new Response(child.stderr).text(), await child.exited]).toEqual([
    DECISIONS_RECORD,
    DECISIONS_RECORD,
    "",
    0,
  ]);
}, 5000);

for (const { name, line, answers, stderr } of OPEN_STDIN) {
  test(`a failure while the caller holds stdin open still ends the process, exit 1 with the stderr line: ${name}`, async () => {
    using server = serve(answers);
    const child = spawnCli(["--model", DECISIONS], loopbackEnv(server), "pipe");
    child.stdin.write(`${line}\n`);
    child.stdin.flush();

    const exit = await Promise.race([child.exited, Bun.sleep(4000).then(() => "still running")]);
    const output =
      exit === "still running"
        ? ["", ""]
        : [await new Response(child.stdout).text(), await new Response(child.stderr).text()];
    child.kill();

    expect([exit, ...output]).toEqual([1, "", stderr]);
  }, 10000);
}
