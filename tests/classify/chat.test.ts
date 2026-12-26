// The chat backend against its hand-written test data, through the fake gateway: the prompt and
// reply schema POST /chat/completions must receive for a request, the record each canned reply must
// become, and the replies the schema refuses.

import { expect, test } from "bun:test";

import type { Classification } from "../../scripts/classify/backend.ts";

import {
  CHAT,
  DOT_DATA_URL,
  EXPECTED,
  exchanged,
  IMAGE_REQUEST,
  readJson,
  rejection,
  UNDERSCORE_ANSWER,
  UNDERSCORE_REQUEST,
  wireOf,
} from "../helpers/classify.ts";

const ROUTE = "/chat/completions";

const ANSWERS = [
  {
    name: "a JSON answer, the choice weights normalized to sum to one, the yes probabilities as given",
    response: "chat.json",
    expected: 2,
  },
  {
    name: "a refusal, which refuses every question",
    response: "chat-refusal.json",
    expected: 3,
  },
];

interface ChatBody {
  readonly messages: readonly [{ readonly content: unknown[] }];
}

for (const { name, response, expected } of ANSWERS) {
  test(`the wire contract of the chat route drifts silently in either direction: ${name}`, async () => {
    expect(await exchanged(CHAT, ROUTE, { file: response })).toEqual(
      wireOf(ROUTE, "bodies/chat.json", EXPECTED[expected] as Classification),
    );
  });
}

test("an image reaches the route as an image_url part holding its data URL", async () => {
  const { sent } = await exchanged(CHAT, ROUTE, { file: "chat.json" }, IMAGE_REQUEST);

  const body = readJson<ChatBody>("bodies/chat.json");
  body.messages[0].content.push({ type: "image_url", image_url: { url: DOT_DATA_URL } });
  expect(sent.map((request) => request.body)).toEqual([body]);
});

test("a reply with a negative weight is refused by the reply schema, naming the class", async () => {
  expect(await rejection(exchanged(CHAT, ROUTE, { file: "chat-negative.json" }))).toEqual({
    message: "chat replied outside its schema: data/kind/probabilities/structure must be >= 0",
    line: 1,
  });
});

test("a question and a class named _proto pass the contract and come back whole, the reply schema included", async () => {
  const { records } = await exchanged(
    CHAT,
    ROUTE,
    { file: "chat-underscore.json" },
    UNDERSCORE_REQUEST,
  );

  expect(records).toEqual([
    {
      requested_model: CHAT,
      model: "example-vision-model-2026-01-01",
      backend: "chat",
      calibrated: false,
      input_tokens: 200,
      output_tokens: 40,
      attempts: 1,
      failure: null,
      hold: null,
      answers: { _proto: { ...UNDERSCORE_ANSWER, confidence: null } },
    },
  ]);
});
