// The draft command and its contract against the hand-written data under tests/data/draft, with
// nothing beyond the loopback: each kind of reply as a record, the failures the policy records and
// the ones that end the run, the body the route receives, and the record's keys in the contract's
// order, which the Python side reads back.

import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { Ajv2020 } from "ajv/dist/2020.js";

import { draftSchema } from "../generated/draft.schema.ts";
import { DECISION_MODELS } from "../scripts/classify/catalog.ts";
import { type Draft, type DraftRequest, draft } from "../scripts/draft.mts";
import { type Fetch, gatewayClient } from "../scripts/shared/gateway.ts";
import { run } from "./helpers/cli.ts";
import { answerOf, type Canned, GATEWAY_ENV, loopbackEnv, serve } from "./helpers/gateway.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/draft.mts";
const DATA = join(ROOT, "tests", "data", "draft");
const RESPONSES = join(DATA, "responses");
const MODEL = "example-chat-model";
const [TEXT_LINE = "", FACTS_LINE = "", REASONED_LINE = ""] = readFileSync(
  join(DATA, "requests.jsonl"),
  "utf8",
).split("\n");
const EXPECTED: Draft[] = readFileSync(join(DATA, "expected.jsonl"), "utf8")
  .split("\n")
  .filter((line) => line !== "")
  .map((line) => JSON.parse(line));
const TEXT_DRAFT = EXPECTED[0] as Answered;
const FACTS_DRAFT = EXPECTED[1] as Answered;
const NOT_JSON = EXPECTED[2] as Failed;
const WRONG_SHAPE = EXPECTED[3] as Failed;
const REFUSED = EXPECTED[4] as Failed;
const SPENT = EXPECTED[5] as Failed;
const REASONED = EXPECTED[6] as Answered;
const HELD = EXPECTED[7] as Held;
const TEXT: Canned = { file: "text.json" };
const FACTS: Canned = { file: "facts.json" };
const NO_WAIT = { "retry-after": "0" };
const RATE_LIMITED: Canned = { file: "rate-limited.json", status: 429, headers: NO_WAIT };
const UNAVAILABLE: Canned = { file: "unavailable.json", status: 503, headers: NO_WAIT };
// The route's hold as an HTTP-date, so the record's reset instant is the date itself, the same on every clock.
const HELD_429: Canned = {
  file: "rate-limited.json",
  status: 429,
  headers: {
    "retry-after": "Fri, 01 Jan 2100 00:00:00 GMT",
    "x-ratelimit-exceeded": "example-budget:u-0001",
  },
};
const SIX_FAILURES = Array.from({ length: 6 }, () => UNAVAILABLE);
const [DECISIONS_ID = ""] = DECISION_MODELS.keys();
const FACTS_SCHEMA = {
  $id: "urn:example:facts",
  type: "object",
  properties: { facts: { type: "array", items: { type: "string" } } },
  required: ["facts"],
  additionalProperties: false,
};
const OUTSIDE_SHAPE = "the route answered outside its shape";
const ILL_FORMED = "the reply carries an ill-formed string, a lone surrogate";
const UNCOMPILED = [
  {
    name: "required without a type, which Ajv's strict mode refuses",
    schema: { required: ["facts"] },
  },
  { name: "an unknown keyword", schema: { type: "object", foo: 1 } },
  {
    name: "$async as true, which Ajv alone would read as async",
    schema: { type: "object", $async: true },
  },
  {
    name: '$async as the string "true", which Ajv alone would read as async too',
    schema: { type: "string", $async: "true" },
  },
  {
    name: "$async as false, a plain schema to Ajv alone, refused all the same",
    schema: { type: "string", $async: false },
  },
];
const ENVELOPES = [
  {
    name: "a message that is a string",
    file: "message-string.json",
    fault: "no message object in the first choice",
  },
  {
    name: "a content that is an array of parts",
    file: "content-array.json",
    fault: "the content is not text",
  },
  {
    name: "no choices at all",
    file: "no-choices.json",
    fault: "no message object in the first choice",
  },
  { name: "no model name", file: "no-model.json", fault: "no model name" },
  {
    name: "a message that is an array",
    file: "message-array.json",
    fault: "no message object in the first choice",
  },
  {
    name: "choices as an object, not a list",
    file: "choices-object.json",
    fault: "no list of choices",
  },
];
const NO_TEXT: Failed["failure"] = {
  kind: "shape",
  status: null,
  message: "the reply has no text",
};

/** The record's three shapes, as the schema's oneOf types them, so a test can spread one and change a field of its own shape. */
type Answered = Extract<Draft, { failure: null; hold: null }>;
type Failed = Extract<Draft, { failure: object }>;
type Held = Extract<Draft, { hold: object }>;

/** One run against the loopback: what stdin holds, the route's answers in order, and the records due. */
interface DraftCase {
  readonly name: string;
  readonly stdin: string;
  readonly answers: readonly Canned[];
  readonly records: readonly Draft[];
}

const CASES: readonly DraftCase[] = [
  { name: "a plain text draft", stdin: TEXT_LINE, answers: [TEXT], records: [TEXT_DRAFT] },
  {
    name: "a JSON draft satisfying its schema, the text kept beside the parsed JSON",
    stdin: FACTS_LINE,
    answers: [FACTS],
    records: [FACTS_DRAFT],
  },
  {
    name: "a reply that is not JSON under a schema, a shape failure after the attempts made",
    stdin: FACTS_LINE,
    answers: [{ file: "not-json.json" }],
    records: [NOT_JSON],
  },
  {
    name: "a reply outside its schema, the first fault named",
    stdin: FACTS_LINE,
    answers: [{ file: "wrong-shape.json" }],
    records: [WRONG_SHAPE],
  },
  {
    name: "a JSON reply carrying a lone surrogate, a shape failure, since the record would write an escape the Python side refuses",
    stdin: FACTS_LINE,
    answers: [{ file: "lone-surrogate-json.json" }],
    records: [{ ...NOT_JSON, failure: { kind: "shape", status: null, message: ILL_FORMED } }],
  },
  {
    name: "a JSON reply carrying a paired surrogate, answered with the character whole",
    stdin: FACTS_LINE,
    answers: [{ file: "paired-surrogate-json.json" }],
    records: [
      {
        ...FACTS_DRAFT,
        text: '{"facts": ["\\ud83d\\ude00"]}',
        json: { facts: ["\u{1F600}"] },
        output_tokens: 6,
      },
    ],
  },
  {
    name: "a text reply carrying a lone surrogate, the same shape failure",
    stdin: TEXT_LINE,
    answers: [{ file: "lone-surrogate-text.json" }],
    records: [{ ...REFUSED, failure: { kind: "shape", status: null, message: ILL_FORMED } }],
  },
  {
    name: "a JSON reply carrying a lone surrogate in a key, which a walk of values would miss",
    stdin: FACTS_LINE,
    answers: [{ file: "lone-surrogate-key.json" }],
    records: [{ ...NOT_JSON, failure: { kind: "shape", status: null, message: ILL_FORMED } }],
  },
  {
    name: "a refusal carrying a lone surrogate, caught before its text could become the message",
    stdin: TEXT_LINE,
    answers: [{ file: "lone-surrogate-refusal.json" }],
    records: [{ ...REFUSED, failure: { kind: "shape", status: null, message: ILL_FORMED } }],
  },
  {
    name: "a refusal, a shape failure carrying the refusal's text",
    stdin: TEXT_LINE,
    answers: [{ file: "refusal.json" }],
    records: [REFUSED],
  },
  {
    name: "a refusal of two lines, the first kept, as every failure's message is one line",
    stdin: TEXT_LINE,
    answers: [{ file: "refusal-lines.json" }],
    records: [REFUSED],
  },
  {
    name: "a refusal broken by a lone carriage return, the first line kept as well",
    stdin: TEXT_LINE,
    answers: [{ file: "refusal-cr.json" }],
    records: [REFUSED],
  },
  {
    name: "an empty refusal beside a content is no refusal, as classify's chat backend reads it",
    stdin: TEXT_LINE,
    answers: [{ file: "empty-refusal.json" }],
    records: [TEXT_DRAFT],
  },
  {
    name: "a null content with no refusal, a shape failure with no text",
    stdin: TEXT_LINE,
    answers: [{ file: "content-null.json" }],
    records: [{ ...REFUSED, failure: NO_TEXT }],
  },
  {
    name: "an empty content with no refusal, the same",
    stdin: TEXT_LINE,
    answers: [{ file: "content-empty.json" }],
    records: [{ ...REFUSED, failure: NO_TEXT }],
  },
  {
    name: "a 429 then a 200, attempts 2",
    stdin: TEXT_LINE,
    answers: [RATE_LIMITED, TEXT],
    records: [{ ...TEXT_DRAFT, attempts: 2 }],
  },
  {
    name: "six 503s spend the attempts",
    stdin: TEXT_LINE,
    answers: SIX_FAILURES,
    records: [SPENT],
  },
  {
    name: "a 429 with a Retry-After past the cap, a held record after one call with the reset instant, the budget class kept and the per-user part after the last colon dropped, and the next request answered",
    stdin: [TEXT_LINE, TEXT_LINE].join("\n"),
    answers: [HELD_429, TEXT],
    records: [HELD, TEXT_DRAFT],
  },
  {
    name: "a request with its own model and a reasoning effort, both named on the record",
    stdin: REASONED_LINE,
    answers: [TEXT],
    records: [REASONED],
  },
  {
    name: "request order kept around a spent request in the middle",
    stdin: [TEXT_LINE, FACTS_LINE, TEXT_LINE].join("\n"),
    answers: [TEXT, ...SIX_FAILURES, TEXT],
    records: [TEXT_DRAFT, { ...SPENT, id: "c-1" }, TEXT_DRAFT],
  },
];

/** The lines the command writes for `records`, as the Python side reads them. */
function linesOf(records: readonly Draft[]): string {
  return records.map((record) => `${JSON.stringify(record)}\n`).join("");
}

/** The facts request with `schema` in place of its own, as one stdin line. */
function withSchema(schema: unknown, id = "c-1"): string {
  return JSON.stringify({ ...JSON.parse(FACTS_LINE), id, schema });
}

/** The stderr of a run as the Python side reads it: its lines, and the first parsed. */
function stderrOf(text: string): { lines: number; report: unknown } {
  const lines = text.split("\n").filter((line) => line !== "");
  return { lines: lines.length, report: JSON.parse(lines[0] ?? "null") };
}

for (const { name, stdin, answers, records } of CASES) {
  test(`what the Python side reads back, in order, exit 0: ${name}`, async () => {
    using server = serve(RESPONSES, answers);

    const result = await run(SCRIPT, ["--model", MODEL], {
      stdin: `${stdin}\n`,
      env: loopbackEnv(server),
    });

    expect({ ...result, calls: server.calls() }).toEqual({
      exitCode: 0,
      stdout: linesOf(records),
      stderr: "",
      calls: answers.length,
    });
  });
}

test("a 401 ends the run as a refusal the policy does not retry: exit 1, one call, the stderr line naming the line and the id", async () => {
  using server = serve(RESPONSES, [{ file: "declined.json", status: 401 }]);

  const result = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect({ ...result, calls: server.calls() }).toEqual({
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"POST /chat/completions: 401 The route declined.","path":"-","kind":"refused","line":1,"id":"q-1"}\n`,
    calls: 1,
  });
});

test("a request outside the contract, or one whose schema does not compile, is refused by its line before any call", async () => {
  using server = serve(RESPONSES, [TEXT]);
  const bare = JSON.stringify({ id: "", messages: [] });
  const broken = JSON.stringify({
    id: "s-1",
    messages: [{ role: "user", content: "hi" }],
    schema: { type: "nonsense" },
  });

  const refusedBare = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${bare}\n`,
    env: loopbackEnv(server),
  });
  const refusedBroken = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${broken}\n`,
    env: loopbackEnv(server),
  });

  expect([refusedBare, server.calls()]).toEqual([
    {
      exitCode: 1,
      stdout: "",
      stderr: `{"error":"line 1: data/id must NOT have fewer than 1 characters","path":"-","kind":"refused","line":1,"id":""}\n`,
    },
    0,
  ]);
  expect({ ...refusedBroken, stderr: JSON.parse(refusedBroken.stderr) }).toMatchObject({
    exitCode: 1,
    stdout: "",
    stderr: {
      error: expect.stringMatching(/^line 1: the schema does not compile: \S/),
      path: "-",
      kind: "refused",
      line: 1,
      id: "s-1",
    },
  });
});

test("a schema that does not compile, under Ajv's strict mode or carrying $async by any value, is refused by its line before any call, one stderr line and nothing else on it", async () => {
  using server = serve(RESPONSES, [FACTS]);

  const refusals = [];
  for (const { name, schema } of UNCOMPILED) {
    const result = await run(SCRIPT, ["--model", MODEL], {
      stdin: `${withSchema(schema)}\n`,
      env: loopbackEnv(server),
    });
    refusals.push({
      name,
      exit: result.exitCode,
      stdout: result.stdout,
      ...stderrOf(result.stderr),
    });
  }

  expect([refusals, server.calls()]).toEqual([
    UNCOMPILED.map(({ name }) => ({
      name,
      exit: 1,
      stdout: "",
      lines: 1,
      report: {
        error: expect.stringMatching(/^line 1: the schema does not compile: \S/),
        path: "-",
        kind: "refused",
        line: 1,
        id: "c-1",
      },
    })),
    0,
  ]);
});

test("each request's schema compiles on its own: two naming one $id in two key orders are both answered, and a $ref to that id resolves for neither", async () => {
  const reordered = {
    additionalProperties: false,
    required: ["facts"],
    properties: FACTS_SCHEMA.properties,
    type: "object",
    $id: FACTS_SCHEMA.$id,
  };
  // The control: the two spell one schema in two key orders, so the cache keys them apart.
  expect(JSON.stringify(reordered)).not.toBe(JSON.stringify(FACTS_SCHEMA));
  using twice = serve(RESPONSES, [FACTS, FACTS]);
  using once = serve(RESPONSES, [FACTS, FACTS]);

  const both = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${withSchema(FACTS_SCHEMA)}\n${withSchema(reordered, "c-2")}\n`,
    env: loopbackEnv(twice),
  });
  const referred = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${withSchema(FACTS_SCHEMA)}\n${withSchema({ $ref: FACTS_SCHEMA.$id }, "c-3")}\n`,
    env: loopbackEnv(once),
  });

  expect({ ...both, calls: twice.calls() }).toEqual({
    exitCode: 0,
    stdout: linesOf([FACTS_DRAFT, { ...FACTS_DRAFT, id: "c-2" }]),
    stderr: "",
    calls: 2,
  });
  expect({ ...referred, stderr: stderrOf(referred.stderr), calls: once.calls() }).toEqual({
    exitCode: 1,
    stdout: linesOf([FACTS_DRAFT]),
    stderr: {
      lines: 1,
      report: {
        error: expect.stringMatching(/^line 2: the schema does not compile: /),
        path: "-",
        kind: "refused",
        line: 2,
        id: "c-3",
      },
    },
    calls: 1,
  });
});

test("a 200 whose envelope is outside the route's shape ends the run at exit 1 rather than passing as the model's shape failure", async () => {
  const refusals = [];
  for (const { name, file } of ENVELOPES) {
    using server = serve(RESPONSES, [{ file }]);
    const result = await run(SCRIPT, ["--model", MODEL], {
      stdin: `${TEXT_LINE}\n`,
      env: loopbackEnv(server),
    });
    refusals.push({ name, ...result });
  }

  expect(refusals).toEqual(
    ENVELOPES.map(({ name, fault }) => ({
      name,
      exitCode: 1,
      stdout: "",
      stderr: `{"error":"${OUTSIDE_SHAPE}: ${fault}","path":"-","kind":"refused","line":1,"id":"q-1"}\n`,
    })),
  );
});

test("a reply that is not JSON is quoted up to 80 code points: 79 characters, then an emoji whole rather than split into a lone surrogate, and the character after it cut", async () => {
  using server = serve(RESPONSES, [{ file: "long-not-json.json" }]);

  const result = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${FACTS_LINE}\n`,
    env: loopbackEnv(server),
  });

  const message = `the reply is not JSON: ${"a".repeat(79)}\u{1F600}`;
  expect([message.isWellFormed(), result]).toEqual([
    true,
    {
      exitCode: 0,
      stdout: linesOf([{ ...NOT_JSON, failure: { kind: "shape", status: null, message } }]),
      stderr: "",
    },
  ]);
});

test("the reply is judged by its own properties: an empty object satisfies no required constructor", async () => {
  using server = serve(RESPONSES, [{ file: "empty-object.json" }]);

  const result = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${withSchema({
      type: "object",
      properties: { constructor: { type: "string" } },
      required: ["constructor"],
    })}\n`,
    env: loopbackEnv(server),
  });

  expect(result).toEqual({
    exitCode: 0,
    stdout: linesOf([
      {
        ...NOT_JSON,
        failure: {
          kind: "shape",
          status: null,
          message:
            "the reply is outside its schema: data must have required property 'constructor'",
        },
      },
    ]),
    stderr: "",
  });
});

test("a decision model is refused before any call, by the flag as usage and by a request's own model by its line, since draft posts to /chat/completions alone", async () => {
  using server = serve(RESPONSES, [TEXT]);
  const own = JSON.stringify({ ...JSON.parse(TEXT_LINE), id: "d-1", model: DECISIONS_ID });

  const byFlag = await run(SCRIPT, ["--model", DECISIONS_ID], {
    stdin: `${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });
  const byRequest = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${own}\n`,
    env: loopbackEnv(server),
  });

  expect([byFlag, byRequest, server.calls()]).toEqual([
    {
      exitCode: 2,
      stdout: "",
      stderr: `error: option '--model <id>' is a decision model, which draft does not post to /chat/completions\nnext: rerun with a chat model\n`,
    },
    {
      exitCode: 1,
      stdout: "",
      stderr: `{"error":"line 1: ${DECISIONS_ID} is a decision model, which draft does not post to /chat/completions","path":"-","kind":"refused","line":1,"id":"d-1"}\n`,
    },
    0,
  ]);
});

test("the route receives the messages as given, the flag's model or the request's own, temperature, the cap as max_completion_tokens and reasoning_effort when named, and never a seed or a response format", async () => {
  const sent: unknown[] = [];
  const fetch: Fetch = async (_input, init) => {
    sent.push(JSON.parse(String(init?.body)));
    return answerOf(RESPONSES, TEXT);
  };
  const client = gatewayClient(GATEWAY_ENV, fetch);
  const requests: DraftRequest[] = [TEXT_LINE, FACTS_LINE, REASONED_LINE].map((line) =>
    JSON.parse(line),
  );

  const records = await Array.fromAsync(draft(requests, { model: MODEL, client }));

  expect(sent).toEqual([
    { model: MODEL, messages: requests[0]?.messages, temperature: 0.2, max_completion_tokens: 64 },
    { model: MODEL, messages: requests[1]?.messages },
    { model: "example-reasoner", messages: requests[2]?.messages, reasoning_effort: "medium" },
  ]);
  expect(
    records.map(({ id, requested_model, reasoning }) => [id, requested_model, reasoning]),
  ).toEqual([
    ["q-1", MODEL, null],
    ["c-1", MODEL, null],
    ["r-1", "example-reasoner", "medium"],
  ]);
});

test("the schema itself refuses a record between the three shapes, as the contract does, so the worker's Ajv check catches a held record with a failure or an answer with a hold before it is written", () => {
  const validate = new Ajv2020({ discriminator: true }).compile(draftSchema);
  const between = [
    { ...HELD, failure: SPENT.failure },
    { ...TEXT_DRAFT, hold: HELD.hold },
    { ...HELD, text: "kept" },
    { ...SPENT, hold: HELD.hold },
  ];

  expect([
    EXPECTED.map((record) => validate(record)),
    between.map((record) => validate(record)),
  ]).toEqual([EXPECTED.map(() => true), between.map(() => false)]);
});

test("the record's keys come in the contract's order, which the Python side reads back and the audit's test data will mirror", async () => {
  using server = serve(RESPONSES, [TEXT, ...SIX_FAILURES]);

  const { stdout } = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  const keys = stdout
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => Object.keys(JSON.parse(line)));
  const contract = Object.keys(draftSchema.properties);
  expect(keys).toEqual([contract, contract]);
});
