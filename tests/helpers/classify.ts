// What the classify test files share: the hand-written test data under tests/data/classify,
// read once, and a gateway that answers from its canned replies without a network, recording what
// the client sent. Every route is reached through the script's own client builder.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import type {
  ChoiceQuestion,
  Classification,
  ClassifyRequest,
  Question,
} from "../../scripts/classify/backend.ts";
import { classify } from "../../scripts/classify.mts";
import { type Fetch, gatewayClient } from "../../scripts/shared/gateway.ts";
import { answerOf, type Canned, GATEWAY_ENV, HOST } from "./gateway.ts";

/** The repository root, which every test-data path is relative to. */
const ROOT = join(import.meta.dir, "..", "..");

/** The classify test data's folder, relative to the repository root. */
export const DATA = "tests/data/classify";

/** The folder of the hand-written replies the fake routes answer from. */
export const RESPONSES = join(ROOT, DATA, "responses");

/** The id of the one decision model the catalog names. */
export const DECISIONS = "gpt-6-luna-decisions";

/** A made-up chat model id, which the catalog does not name. */
export const CHAT = "example-vision-model";

/** The headers the three variables put on every request, lower-cased as a Headers object reads them. */
const GATEWAY_HEADERS = {
  authorization: "Bearer test-token",
  "openai-intent": "test-intent",
  "copilot-integration-id": "test-integration",
};

/** The real route's 400 for a body outside its schema: a plain-text content type around an OpenAI-shaped error. */
export const DECISIONS_400: Canned = {
  file: "decisions-400.json",
  status: 400,
  contentType: "text/plain; charset=utf-8",
};

/** The two hand-written requests as lines, the second with an image. */
export const [TEXT_LINE = "", IMAGE_LINE = ""] = readFileSync(
  join(ROOT, DATA, "requests.jsonl"),
  "utf8",
).split("\n");

/** The text request, parsed. */
export const TEXT_REQUEST: ClassifyRequest = JSON.parse(TEXT_LINE);

/** The image request, parsed. */
export const IMAGE_REQUEST: ClassifyRequest = JSON.parse(IMAGE_LINE);

/** The text request's one choice question, its last. */
export const KIND = TEXT_REQUEST.questions.at(-1) as ChoiceQuestion;

/** The record's three shapes, as the schema's oneOf types them, so a test can spread one and change a field of its own shape. */
export type Answered = Extract<Classification, { failure: null; hold: null }>;
export type Spent = Extract<Classification, { failure: object }>;
export type Held = Extract<Classification, { hold: object }>;

/** The records the canned replies must become, in the order of expected.jsonl. */
export const EXPECTED: Classification[] = readFileSync(join(ROOT, DATA, "expected.jsonl"), "utf8")
  .split("\n")
  .filter((line) => line !== "")
  .map((line) => JSON.parse(line));

/** The one-dot PNG as the routes receive it. */
export const DOT_DATA_URL = `data:image/png;base64,${readFileSync(join(ROOT, DATA, "dot.png")).toString("base64")}`;

/** A question and a class named with one underscore, which the contract takes and both routes carry whole. */
export const UNDERSCORE_REQUEST: ClassifyRequest = {
  ...TEXT_REQUEST,
  questions: [
    {
      ...KIND,
      name: "_proto",
      choices: [
        { value: "_proto", description: "one underscore" },
        { value: "other", description: "any other" },
      ],
    },
  ],
};

/** The underscore question's answer as both routes return it, before the route's own confidence. */
export const UNDERSCORE_ANSWER = {
  type: "choice" as const,
  choice: "_proto",
  probabilities: { _proto: 0.8, other: 0.2 },
};

/** One request as the client sent it, the body parsed back; a header a pin asks for that was not sent reads as undefined. */
export interface Sent {
  readonly method: string;
  readonly url: string;
  readonly headers: Record<string, string | undefined>;
  readonly body: unknown;
}

/** What came of one request through the fake gateway: what the client sent, the gateway's own headers alone, and the records yielded. */
export interface Exchange {
  readonly sent: readonly Sent[];
  readonly records: readonly Classification[];
}

/** The file `name` under the test data, parsed. */
export function readJson<T>(name: string): T {
  return JSON.parse(readFileSync(join(ROOT, DATA, name), "utf8"));
}

/** The text request with its questions replaced, as one stdin line. */
export function withQuestions(questions: readonly Question[]): string {
  return JSON.stringify({ ...TEXT_REQUEST, questions });
}

/** A fetch that answers each route from its canned reply and records what the client sent it. */
export function fakeRoutes(routes: Record<string, Canned>): { fetch: Fetch; sent: Sent[] } {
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

    return answerOf(RESPONSES, canned);
  };

  return { fetch, sent };
}

function gatewayHeadersOf(headers: Sent["headers"]): Sent["headers"] {
  return Object.fromEntries(Object.keys(GATEWAY_HEADERS).map((name) => [name, headers[name]]));
}

/**
 * One request answered by `model` through the fake gateway, `route` answering with `canned`: what
 * the client sent, the gateway's own headers alone, and the records that came back. Rejects as
 * `classify` does.
 */
export async function exchanged(
  model: string,
  route: string,
  canned: Canned,
  request: ClassifyRequest = TEXT_REQUEST,
): Promise<Exchange> {
  const fake = fakeRoutes({ [route]: canned });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);

  const records = await Array.fromAsync(classify([request], { model, client }));

  return {
    sent: fake.sent.map((sent) => ({ ...sent, headers: gatewayHeadersOf(sent.headers) })),
    records,
  };
}

/** What one text request through the fake gateway must come to: one POST to `route` with the gateway's headers and the body under `body`, and the record `expected`. */
export function wireOf(route: string, body: string, expected: Classification): Exchange {
  return {
    sent: [
      { method: "POST", url: `${HOST}${route}`, headers: GATEWAY_HEADERS, body: readJson(body) },
    ],
    records: [expected],
  };
}

/** The message and line `promise` rejects with; a promise that resolves fails the test. */
export async function rejection(
  promise: Promise<unknown>,
): Promise<{ message: string; line: unknown }> {
  try {
    await promise;
  } catch (error) {
    const { message, line } = error as { message: string; line: unknown };
    return { message, line };
  }

  throw new Error("resolved");
}
