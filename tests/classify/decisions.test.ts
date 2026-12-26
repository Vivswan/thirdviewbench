// The decisions backend against its hand-written test data, through the fake gateway: the body
// POST /v1/decisions must receive for a request, the record each canned reply must become, and the
// route's own reading of its 400.

import { expect, test } from "bun:test";

import type { Classification } from "../../scripts/classify/backend.ts";

import {
  DECISIONS,
  DECISIONS_400,
  DOT_DATA_URL,
  EXPECTED,
  exchanged,
  IMAGE_REQUEST,
  KIND,
  readJson,
  rejection,
  UNDERSCORE_ANSWER,
  UNDERSCORE_REQUEST,
  wireOf,
  withQuestions,
} from "../helpers/classify.ts";

const ROUTE = "/v1/decisions";

const ANSWERS = [
  {
    name: "predicate and choice answers, listed out of the question order and the probabilities out of the class order",
    response: "decisions.json",
    expected: 0,
  },
  {
    name: "a refusal of one question beside the others' answers",
    response: "decisions-refusal.json",
    expected: 1,
  },
];

interface DecisionsBody {
  readonly input: readonly [{ readonly content: unknown[] }];
  readonly questions: readonly [{ readonly choices: unknown }];
}

for (const { name, response, expected } of ANSWERS) {
  test(`the wire contract of the decisions route drifts silently in either direction: ${name}`, async () => {
    expect(await exchanged(DECISIONS, ROUTE, { file: response })).toEqual(
      wireOf(ROUTE, "bodies/decisions.json", EXPECTED[expected] as Classification),
    );
  });
}

test("an image reaches the route as an input_image part holding its data URL", async () => {
  const { sent } = await exchanged(DECISIONS, ROUTE, { file: "decisions.json" }, IMAGE_REQUEST);

  const body = readJson<DecisionsBody>("bodies/decisions.json");
  body.input[0].content.push({ type: "input_image", image_url: DOT_DATA_URL });
  expect(sent.map((request) => request.body)).toEqual([body]);
});

test("a 400 with the code invalid_request_body reads as a schema failure, since the route words it as bad JSON", async () => {
  expect(await rejection(exchanged(DECISIONS, ROUTE, DECISIONS_400))).toEqual({
    message:
      "POST /v1/decisions: 400 The request body is not valid JSON. (the route says this of a body outside its schema, not of malformed JSON)",
    line: 1,
  });
});

test("numeric class names reach the route in the order offered, which an object keyed by them would not keep", async () => {
  const choices = [
    { value: "5", description: "five" },
    { value: "3", description: "three" },
    { value: "1", description: "one" },
  ];
  const request = JSON.parse(withQuestions([{ ...KIND, choices }]));

  const { sent, records } = await exchanged(
    DECISIONS,
    ROUTE,
    { file: "decisions-numeric.json" },
    request,
  );

  expect(sent.map((request) => (request.body as DecisionsBody).questions[0].choices)).toEqual([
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
      attempts: 1,
      failure: null,
      hold: null,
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

test("a question and a class named _proto pass the contract and come back whole", async () => {
  const { records } = await exchanged(
    DECISIONS,
    ROUTE,
    { file: "decisions-underscore.json" },
    UNDERSCORE_REQUEST,
  );

  expect(records).toEqual([
    {
      requested_model: DECISIONS,
      model: "gpt-6-luna",
      backend: "decisions",
      calibrated: true,
      input_tokens: 150,
      output_tokens: 0,
      attempts: 1,
      failure: null,
      hold: null,
      answers: { _proto: { ...UNDERSCORE_ANSWER, confidence: 0.8 } },
    },
  ]);
});
