// The embed command and its contract against the hand-written data under tests/data/embed, with
// nothing beyond the loopback: the vector as a record, the width asked and answered, the failures
// the policy records and the ones that end the run, the body the route receives with the text as
// a one-element list, and the record's keys in the contract's order. The vectors here are two and
// four floats of unit norm where the real route returns 1536, so a test reads whole.

import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { Ajv2020 } from "ajv/dist/2020.js";

import { embeddingSchema } from "../generated/embed.schema.ts";
import { type Embedding, type EmbedRequest, embed } from "../scripts/embed.mts";
import { type Fetch, gatewayClient } from "../scripts/shared/gateway.ts";
import { run } from "./helpers/cli.ts";
import { answerOf, type Canned, GATEWAY_ENV, HOST, loopbackEnv, serve } from "./helpers/gateway.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/embed.mts";
const DATA = join(ROOT, "tests", "data", "embed");
const RESPONSES = join(DATA, "responses");
const MODEL = "example-embedding-model";
const [PLAIN_LINE = "", SIZED_LINE = ""] = readFileSync(join(DATA, "requests.jsonl"), "utf8").split(
  "\n",
);
const EXPECTED: Embedding[] = readFileSync(join(DATA, "expected.jsonl"), "utf8")
  .split("\n")
  .filter((line) => line !== "")
  .map((line) => JSON.parse(line));
const PLAIN = EXPECTED[0] as Answered;
const SIZED = EXPECTED[1] as Answered;
const SPENT = EXPECTED[2] as Failed;
const HELD = EXPECTED[3] as Held;
const VECTOR: Canned = { file: "vector.json" };
const VECTOR_4: Canned = { file: "vector-4.json" };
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
const OUTSIDE_SHAPE = "the route answered outside its shape";

/** The record's three shapes, as the schema's oneOf types them, so a test can spread one and change a field of its own shape. */
type Answered = Extract<Embedding, { failure: null; hold: null }>;
type Failed = Extract<Embedding, { failure: object }>;
type Held = Extract<Embedding, { hold: object }>;
const ENVELOPES = [
  {
    name: "two embeddings where one text was sent",
    stdin: PLAIN_LINE,
    file: "data-two.json",
    id: "e-1",
    fault: "no list of one embedding",
  },
  {
    name: "an embedding of strings",
    stdin: PLAIN_LINE,
    file: "embedding-strings.json",
    id: "e-1",
    fault: "the embedding is not a list of numbers",
  },
  {
    name: "no usage",
    stdin: PLAIN_LINE,
    file: "no-usage.json",
    id: "e-1",
    fault: "no whole prompt token count in the usage",
  },
  {
    name: "a fractional token count",
    stdin: PLAIN_LINE,
    file: "usage-fraction.json",
    id: "e-1",
    fault: "no whole prompt token count in the usage",
  },
  {
    name: "a negative token count",
    stdin: PLAIN_LINE,
    file: "usage-negative.json",
    id: "e-1",
    fault: "no whole prompt token count in the usage",
  },
  {
    name: "two numbers where four were asked",
    stdin: SIZED_LINE,
    file: "vector.json",
    id: "e-2",
    fault: "2 numbers where 4 were asked",
  },
];

/** One run against the loopback: what stdin holds, the route's answers in order, and the records due. */
interface EmbedCase {
  readonly name: string;
  readonly stdin: string;
  readonly answers: readonly Canned[];
  readonly records: readonly Embedding[];
}

const CASES: readonly EmbedCase[] = [
  { name: "a plain request", stdin: PLAIN_LINE, answers: [VECTOR], records: [PLAIN] },
  {
    name: "a request with dimensions 4 answered with four numbers, its own model on the record",
    stdin: SIZED_LINE,
    answers: [VECTOR_4],
    records: [SIZED],
  },
  {
    name: "a 429 with Retry-After then a 200, attempts 2",
    stdin: PLAIN_LINE,
    answers: [RATE_LIMITED, VECTOR],
    records: [{ ...PLAIN, attempts: 2 }],
  },
  {
    name: "six 503s spend the attempts: the failure, an empty vector, no token count",
    stdin: PLAIN_LINE,
    answers: SIX_FAILURES,
    records: [SPENT],
  },
  {
    name: "a 429 with a Retry-After past the cap, a held record after one call with the reset instant, the budget class kept and the per-user part after the last colon dropped, and the next request answered",
    stdin: [PLAIN_LINE, PLAIN_LINE].join("\n"),
    answers: [HELD_429, VECTOR],
    records: [HELD, PLAIN],
  },
  {
    name: "request order kept around a spent request in the middle",
    stdin: [PLAIN_LINE, SIZED_LINE, PLAIN_LINE].join("\n"),
    answers: [VECTOR, ...SIX_FAILURES, VECTOR],
    records: [PLAIN, { ...SPENT, id: "e-2", requested_model: SIZED.requested_model }, PLAIN],
  },
];

/** The lines the command writes for `records`, as the Python side reads them. */
function linesOf(records: readonly Embedding[]): string {
  return records.map((record) => `${JSON.stringify(record)}\n`).join("");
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
    stdin: `${PLAIN_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect({ ...result, calls: server.calls() }).toEqual({
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"POST /embeddings: 401 The route declined.","path":"-","kind":"refused","line":1,"id":"e-1"}\n`,
    calls: 1,
  });
});

test("a 200 outside the route's shape ends the run at exit 1 naming line and id: the data list, the embedding's numbers, the usage, and a width not the one asked", async () => {
  const refusals = [];
  for (const { name, stdin, file } of ENVELOPES) {
    using server = serve(RESPONSES, [{ file }]);
    const result = await run(SCRIPT, ["--model", MODEL], {
      stdin: `${stdin}\n`,
      env: loopbackEnv(server),
    });
    refusals.push({ name, ...result });
  }

  expect(refusals).toEqual(
    ENVELOPES.map(({ name, id, fault }) => ({
      name,
      exitCode: 1,
      stdout: "",
      stderr: `{"error":"${OUTSIDE_SHAPE}: ${fault}","path":"-","kind":"refused","line":1,"id":"${id}"}\n`,
    })),
  );
});

test("a request outside the contract is refused by its line before any call", async () => {
  using server = serve(RESPONSES, [VECTOR]);

  const result = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${JSON.stringify({ id: "e-3", text: "" })}\n`,
    env: loopbackEnv(server),
  });

  expect({ ...result, calls: server.calls() }).toEqual({
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data/text must NOT have fewer than 1 characters","path":"-","kind":"refused","line":1,"id":"e-3"}\n`,
    calls: 0,
  });
});

test("the route receives, at /embeddings, the text as a one-element list, never a bare string, the flag's model or the request's own, dimensions when asked, and no encoding format, and the records are whole", async () => {
  const sent: { url: string; body: unknown }[] = [];
  const fetch: Fetch = async (input, init) => {
    sent.push({ url: String(input), body: JSON.parse(String(init?.body)) });
    return answerOf(RESPONSES, sent.length === 1 ? VECTOR : VECTOR_4);
  };
  const client = gatewayClient(GATEWAY_ENV, fetch);
  const requests: EmbedRequest[] = [PLAIN_LINE, SIZED_LINE].map((line) => JSON.parse(line));

  const records = await Array.fromAsync(embed(requests, { model: MODEL, client }));

  expect(sent).toEqual([
    { url: `${HOST}/embeddings`, body: { model: MODEL, input: [requests[0]?.text] } },
    {
      url: `${HOST}/embeddings`,
      body: { model: SIZED.requested_model, input: [requests[1]?.text], dimensions: 4 },
    },
  ]);
  expect(records).toEqual([PLAIN, SIZED]);
});

test("the schema itself refuses a record between the three shapes, as the contract does, so the worker's Ajv check catches a held record with a failure or an answer with a hold before it is written", () => {
  const validate = new Ajv2020({ discriminator: true }).compile(embeddingSchema);
  const between = [
    { ...HELD, failure: SPENT.failure },
    { ...PLAIN, hold: HELD.hold },
    { ...HELD, vector: PLAIN.vector },
    { ...SPENT, hold: HELD.hold },
  ];

  expect([
    EXPECTED.map((record) => validate(record)),
    between.map((record) => validate(record)),
  ]).toEqual([EXPECTED.map(() => true), between.map(() => false)]);
});

test("the record's keys come in the contract's order, which the Python side reads back", async () => {
  using server = serve(RESPONSES, [VECTOR, ...SIX_FAILURES]);

  const { stdout } = await run(SCRIPT, ["--model", MODEL], {
    stdin: `${PLAIN_LINE}\n${PLAIN_LINE}\n`,
    env: loopbackEnv(server),
  });

  const keys = stdout
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => Object.keys(JSON.parse(line)));
  const contract = Object.keys(embeddingSchema.properties);
  expect(keys).toEqual([contract, contract]);
});
