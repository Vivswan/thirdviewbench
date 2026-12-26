// The classify command and its contract against the hand-written test data, with nothing beyond the
// loopback: a request refused by its line, usage, the gateway's boundary, and the exit code, stdout,
// and stderr line the Python side reads, streamed as the records come. Each backend's own wire pins
// live under tests/classify/. The routes are answered by a fetch handed to the script's own client
// builder, or by a loopback server where the whole command must run.

import { expect, test } from "bun:test";

import { Ajv2020 } from "ajv/dist/2020.js";
import type OpenAI from "openai";

import { classificationSchema, classifyRequestSchema } from "../generated/classify.schema.ts";
import type { Classification } from "../scripts/classify/backend.ts";
import { classify } from "../scripts/classify.mts";
import { type Fetch, gatewayClient } from "../scripts/shared/gateway.ts";
import {
  CHAT,
  DATA,
  DECISIONS,
  DECISIONS_400,
  EXPECTED,
  exchanged,
  fakeRoutes,
  KIND,
  RESPONSES,
  rejection,
  TEXT_LINE,
  TEXT_REQUEST,
  withQuestions,
} from "./helpers/classify.ts";
import { type Case, type Env, type Run, readUntil, run, spawn, textOf } from "./helpers/cli.ts";
import { answerOf, type Canned, GATEWAY_ENV, HOST, loopbackEnv, serve } from "./helpers/gateway.ts";
import { counting } from "./helpers/source.ts";

const SCRIPT = "scripts/classify.mts";
const MISSING = `${DATA}/missing.jsonl`;

const LEAK_NAMES = ["openai-organization", "openai-project", "x-invented"];
const TOKEN = "example-token";
const NAME_PATTERN = classifyRequestSchema.$defs.Choice.properties.value.pattern;

const ROUTE_FAILURE_400 = `{"error":"POST /v1/decisions: 400 The request body is not valid JSON. (the route says this of a body outside its schema, not of malformed JSON)","path":"-","kind":"refused","line":2}\n`;
const DECISIONS_RECORD = `${JSON.stringify(EXPECTED[0])}\n`;
const CHAT_RECORD = `${JSON.stringify(EXPECTED[2])}\n`;

const RUNS: readonly Case[] = [
  {
    name: "a line that is not a request",
    args: ["--model", DECISIONS],
    stdin: '{"state":{"text":"hi"}}\n',
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data must have required property 'questions'","path":"-","kind":"refused","line":1}\n`,
  },
  {
    name: "a requests file that is not there",
    args: ["--model", DECISIONS, MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the requests","path":"${MISSING}","kind":"refused","line":null}\n`,
  },
  {
    name: "a requests path that opens but cannot be read, a directory, whose failure comes from the stream",
    args: ["--model", DECISIONS, DATA],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"EISDIR: cannot read the requests","path":"${DATA}","kind":"refused","line":null}\n`,
  },
  {
    name: "no --model",
    args: [],
    exitCode: 2,
    stdout: "",
    stderr: "error: required option '--model <id>' not specified\nnext: rerun with --help\n",
  },
  {
    name: "an empty --model",
    args: ["--model", ""],
    exitCode: 2,
    stdout: "",
    stderr: "error: option '--model <id>' is empty\nnext: rerun with --help\n",
  },
  {
    name: "a request with no questions is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data/questions must NOT have fewer than 1 items","path":"-","kind":"refused","line":1}\n`,
  },
  {
    name: "a choice question with one class is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: KIND.choices.slice(0, 1) }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data/questions/0/choices must NOT have fewer than 2 items","path":"-","kind":"refused","line":1}\n`,
  },
  {
    name: "two questions of one name are refused before any request, which the schema cannot say of objects",
    args: ["--model", CHAT],
    stdin: `${withQuestions([KIND, KIND])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: two questions are named kind","path":"-","kind":"refused","line":1}\n`,
  },
  {
    name: "a class offered twice is refused before any request, which the schema cannot say of objects",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: [...KIND.choices, { value: "length", description: "again" }] }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: question kind offers the class length twice","path":"-","kind":"refused","line":1}\n`,
  },
  {
    name: "a question named __proto__ is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, name: "__proto__" }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `${JSON.stringify({ error: `line 1: data/questions/0/name must match pattern "${NAME_PATTERN}"`, path: "-", kind: "refused", line: 1 })}\n`,
  },
  {
    name: "a class named __proto__ is refused by the contract before any request",
    args: ["--model", CHAT],
    stdin: `${withQuestions([{ ...KIND, choices: [{ value: "__proto__", description: "the prototype's own name" }, ...KIND.choices] }])}\n`,
    exitCode: 1,
    stdout: "",
    stderr: `${JSON.stringify({ error: `line 1: data/questions/0/choices/0/value must match pattern "${NAME_PATTERN}"`, path: "-", kind: "refused", line: 1 })}\n`,
  },
  {
    name: "a missing environment variable, named with the eval line that sets it",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_API_KEY: undefined },
    exitCode: 2,
    stdout: "",
    stderr:
      'error: AGY_LLM_GATEWAY_API_KEY is not set\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
  {
    name: "a gateway URL that is not a URL, named without its value",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_URL: "not-a-url" },
    exitCode: 2,
    stdout: "",
    stderr:
      'error: AGY_LLM_GATEWAY_URL is not an http or https URL\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
  {
    name: "a gateway URL with a file scheme, whose origin would be the word null",
    args: ["--model", DECISIONS],
    env: { AGY_LLM_GATEWAY_URL: "file:///x" },
    exitCode: 2,
    stdout: "",
    stderr:
      'error: AGY_LLM_GATEWAY_URL is not an http or https URL\nnext: run eval "$(~/.copilot-env/bin/agent profile env)", then rerun\n',
  },
];

const OPEN_STDIN: readonly OpenStdinCase[] = [
  {
    name: "a malformed line, refused before any request",
    line: "{}",
    answers: [],
    stderr: `{"error":"line 1: data must have required property 'state'","path":"-","kind":"refused","line":1}\n`,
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
    stderr: `{"error":"line 2: data must have required property 'state'","path":"-","kind":"refused","line":2}\n`,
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
];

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

/** One run of the command against a loopback route answering its calls in order, and the whole of what comes back. */
interface LoopbackCase extends Run {
  readonly name: string;
  readonly model: string;
  readonly answers: readonly Canned[];
  readonly stdin: string;
  readonly env?: Env;
}

/** The script's whole environment with no loopback: PATH and HOME, the gateway's three variables, then `env`; nothing else of the test's own reaches it. */
function envOf(env?: Env): Env {
  return { PATH: process.env.PATH, HOME: process.env.HOME, ...GATEWAY_ENV, ...env };
}

/** A client whose decisions route answers from the canned reply. */
function decisionsClient(): OpenAI {
  return gatewayClient(
    GATEWAY_ENV,
    fakeRoutes({ "/v1/decisions": { file: "decisions.json" } }).fetch,
  );
}

for (const { name, args, stdin, env, ...expected } of RUNS) {
  test(`the exit code and stderr line the Python side reads: ${name}`, async () => {
    expect(await run(SCRIPT, args, { stdin, env: envOf(env) })).toEqual(expected);
  });
}

test("help has its turn before the empty --model is refused: --model= --help prints the help and exits 0", async () => {
  const help = await run(SCRIPT, ["--help"]);

  expect(help).toMatchObject({ exitCode: 0, stderr: "" });
  expect(await run(SCRIPT, ["--model=", "--help"])).toEqual(help);
});

for (const { name, model, answers, stdin, env, ...expected } of LOOPBACK) {
  test(`what the Python side reads back once a route has answered: ${name}`, async () => {
    using server = serve(RESPONSES, answers);

    expect(
      await run(SCRIPT, ["--model", model], {
        stdin,
        env: loopbackEnv(server, env),
      }),
    ).toEqual(expected);
  });
}

test("a 200 outside the route's shape after a good request 1 leaves that record on stdout and names line 2", async () => {
  using server = serve(RESPONSES, [{ file: "decisions.json" }, { file: "empty.json" }]);

  const { stderr, ...rest } = await run(SCRIPT, ["--model", DECISIONS], {
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect(rest).toEqual({ exitCode: 1, stdout: DECISIONS_RECORD });
  expect(JSON.parse(stderr)).toEqual({
    error: expect.stringMatching(/^the route answered outside its shape: \S/),
    path: "-",
    kind: "refused",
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

test("a client that would not post the route from the host's root is refused before any request: the fault named, a bare path shown, never a query token or credentials, not even through the SDK's own error", async () => {
  const refused = [
    { base: `${HOST}/v1`, fault: "carries the path /v1" },
    { base: `${HOST}/#`, fault: "carries a fragment" },
    { base: `${HOST}/ `, fault: "has surrounding whitespace" },
    { base: `${HOST}/?api_key=${TOKEN}`, fault: "carries a query" },
    { base: `http://user:${TOKEN}@127.0.0.1:9`, fault: "carries credentials" },
    { base: `https://user:${TOKEN}@example.com `, fault: "carries credentials" },
  ];
  let sent = 0;
  const fetch: Fetch = async () => {
    sent += 1;
    return Response.json({});
  };

  const failures = [];
  for (const { base } of refused) {
    const client = gatewayClient(GATEWAY_ENV, fetch).withOptions({ baseURL: base });
    const failure = await rejection(
      Array.fromAsync(classify([TEXT_REQUEST], { model: DECISIONS, client })),
    );
    failures.push(failure.message);
  }

  expect([failures, sent, failures.some((message) => message.includes(TOKEN))]).toEqual([
    refused.map(
      ({ fault }) =>
        `the client's base URL ${fault}: the routes are posted from the host's root, as gatewayClient builds the client`,
    ),
    0,
    false,
  ]);
});

test("a base URL the SDK normalises to the host alone is accepted and posts the route there: an uppercase host, the default port, an empty query", async () => {
  const accepted = [
    { base: "http://LOCALHOST:9", posted: "http://localhost:9/v1/decisions" },
    { base: "http://localhost:80", posted: "http://localhost/v1/decisions" },
    { base: `${HOST}/?`, posted: `${HOST}/v1/decisions` },
  ];

  const results = [];
  for (const { base } of accepted) {
    const fake = fakeRoutes({ "/v1/decisions": { file: "decisions.json" } });
    const client = gatewayClient(GATEWAY_ENV, fake.fetch).withOptions({ baseURL: base });
    const records = await Array.fromAsync(classify([TEXT_REQUEST], { model: DECISIONS, client }));
    results.push({ posted: fake.sent.map((request) => request.url), records });
  }

  expect(results).toEqual(
    accepted.map(({ posted }) => ({ posted: [posted], records: [EXPECTED[0] as Classification] })),
  );
});

test("a 200 without a model name is outside the route's shape for either backend, refused at exit 1: the contract's answered record names its model, which the schema alone cannot hold", async () => {
  const cases = [
    { model: DECISIONS, route: "/v1/decisions", file: "decisions-no-model.json" },
    { model: CHAT, route: "/chat/completions", file: "chat-no-model.json" },
  ];

  const failures = [];
  for (const { model, route, file } of cases) {
    failures.push(await rejection(exchanged(model, route, { file })));
  }

  expect(failures).toEqual(
    cases.map(() => ({ message: "the route answered outside its shape: no model name", line: 1 })),
  );
});

test("a probability outside [0, 1] from any route fails the record's schema, since the contract bounds it", async () => {
  const fake = fakeRoutes({ "/v1/decisions": { file: "decisions-out-of-range.json" } });
  const client = gatewayClient(GATEWAY_ENV, fake.fetch);

  expect(
    await rejection(Array.fromAsync(classify([TEXT_REQUEST], { model: DECISIONS, client }))),
  ).toEqual({
    message: "the record fails the schema: data/answers/kind/probabilities/length must be <= 1",
    line: 1,
  });
});

test("the name pattern reads the same in Ajv as in Python's re: a name ending in a newline passes, __proto__ fails", () => {
  const validate = new Ajv2020({ discriminator: true }).compile(classifyRequestSchema);
  const named = (name: string): unknown => JSON.parse(withQuestions([{ ...KIND, name }]));

  expect([validate(named("kind\n")), validate(named("__proto__"))]).toEqual([true, false]);
});

test("a reader that cancels the pipe after the first record, stdin still open: exit 0 within bounded time, no stderr, no third question asked", async () => {
  using server = serve(
    RESPONSES,
    Array.from({ length: 3 }, () => ({ file: "decisions.json" })),
    150,
  );
  const child = spawn(SCRIPT, ["--model", DECISIONS], { env: loopbackEnv(server) });
  child.stdin.write(`${TEXT_LINE}\n`.repeat(3));
  child.stdin.flush();
  const stdout = child.stdout.getReader();

  const first = await readUntil(stdout, (text) => text.includes("\n"));
  await stdout.cancel();
  const exit = await Promise.race([child.exited, Bun.sleep(4000).then(() => "still running")]);
  const stderr = exit === "still running" ? "" : await textOf(child.stderr);
  child.kill();

  expect([first, exit, stderr, server.calls()]).toEqual([DECISIONS_RECORD, 0, "", 2]);
}, 10000);

for (const { name, stdin, answers } of HEAD) {
  test(`head -n 1 on a real pipe, ${name}: the first record, exit 0, no stderr, two calls`, async () => {
    using server = serve(
      RESPONSES,
      Array.from({ length: answers }, () => ({ file: "decisions.json" })),
      150,
    );

    const result = await run(SCRIPT, ["--model", DECISIONS], {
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
  const source = counting(TEXT_REQUEST, "stall");
  const reader = new AbortController();
  const records = classify(source.source, {
    model: DECISIONS,
    client: decisionsClient(),
    signal: reader.signal,
  });

  const first = await records.next();
  reader.abort();
  const second = await Promise.race([records.next(), Bun.sleep(2000).then(() => "still pending")]);

  expect([first.done, second, source.pulls]).toEqual([false, { done: true, value: undefined }, 1]);
});

/**
 * A fetch answering every call by its 1-based number through `answers`, the first call's answer
 * held back until `arrivals` calls have come in and a moment has passed for the later ones to be
 * answered, so an abort after the first record finds its siblings settled.
 */
function firstLast(
  arrivals: number,
  answers: (call: number) => Response,
): { fetch: Fetch; calls: () => number } {
  let calls = 0;
  let release = () => {};
  const arrived = new Promise<void>((resolve) => {
    release = resolve;
  });
  const fetch: Fetch = async () => {
    calls += 1;
    const call = calls;
    if (call === arrivals) release();
    if (call === 1) {
      await arrived;
      await Bun.sleep(20);
    }

    return answers(call);
  };

  return { fetch, calls: () => calls };
}

test("an abort after the first record under a window of four yields none of the siblings already answered: the generator is done at the next ask, every call made", async () => {
  const route = firstLast(4, () => answerOf(RESPONSES, { file: "decisions.json" }));
  const client = gatewayClient(GATEWAY_ENV, route.fetch);
  const reader = new AbortController();
  const records = classify(
    Array.from({ length: 4 }, () => TEXT_REQUEST),
    {
      model: DECISIONS,
      client,
      signal: reader.signal,
      window: 4,
    },
  );

  const first = await records.next();
  reader.abort();
  const second = await records.next();

  expect([first.done, second, route.calls()]).toEqual([false, { done: true, value: undefined }, 4]);
});

test("an abort after a slow first record leaves a sibling's refusal unthrown: with line 2 already refused by a 400 when the abort fires, the next ask is done, not the refusal", async () => {
  const route = firstLast(2, (call) =>
    answerOf(
      RESPONSES,
      call === 2 ? { file: "declined.json", status: 400 } : { file: "decisions.json" },
    ),
  );
  const client = gatewayClient(GATEWAY_ENV, route.fetch);
  const reader = new AbortController();
  const records = classify([TEXT_REQUEST, TEXT_REQUEST], {
    model: DECISIONS,
    client,
    signal: reader.signal,
    window: 4,
  });

  const first = await records.next();
  reader.abort();
  const second = await records.next().then(
    (result) => result,
    (error: unknown) => error,
  );

  expect([first.done, second, route.calls()]).toEqual([false, { done: true, value: undefined }, 2]);
});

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

test("every record written before a failure reaches a slow reader whole, with the stderr line and exit 1", async () => {
  const count = 300;
  using server = serve(
    RESPONSES,
    Array.from({ length: count }, () => ({ file: "decisions.json" })),
  );

  const result = await run(SCRIPT, ["--model", DECISIONS], {
    stdin: `${`${TEXT_LINE}\n`.repeat(count)}{}\n`,
    env: loopbackEnv(server),
    pipe: "{ sleep 1.5; cat; }",
  });

  expect(result).toEqual({
    exitCode: 1,
    stdout: DECISIONS_RECORD.repeat(count),
    stderr: `{"error":"line ${count + 1}: data must have required property 'state'","path":"-","kind":"refused","line":${count + 1}}\n`,
  });
}, 30000);

test("stdin is read as it arrives: a record comes back while stdin stays open for the next request", async () => {
  using server = serve(RESPONSES, [{ file: "decisions.json" }, { file: "decisions.json" }]);
  const child = spawn(SCRIPT, ["--model", DECISIONS], { env: loopbackEnv(server) });
  const stdout = child.stdout.getReader();

  child.stdin.write(`${TEXT_LINE}\n`);
  child.stdin.flush();
  const first = await readUntil(stdout, (text) => text.includes("\n"));
  child.stdin.write(`${TEXT_LINE}\n`);
  child.stdin.end();
  const rest = await readUntil(stdout, () => false);

  expect([first, rest, await textOf(child.stderr), await child.exited]).toEqual([
    DECISIONS_RECORD,
    DECISIONS_RECORD,
    "",
    0,
  ]);
}, 5000);

for (const { name, line, answers, stderr } of OPEN_STDIN) {
  test(`a failure while the caller holds stdin open still ends the process, exit 1 with the stderr line: ${name}`, async () => {
    using server = serve(RESPONSES, answers);
    const child = spawn(SCRIPT, ["--model", DECISIONS], { env: loopbackEnv(server) });
    child.stdin.write(`${line}\n`);
    child.stdin.flush();

    const exit = await Promise.race([child.exited, Bun.sleep(4000).then(() => "still running")]);
    const output =
      exit === "still running"
        ? ["", ""]
        : [await textOf(child.stdout), await textOf(child.stderr)];
    child.kill();

    expect([exit, ...output]).toEqual([1, "", stderr]);
  }, 10000);
}

test("the schema itself refuses a record between the three shapes, as the contract does, so the worker's Ajv check catches a held record with a failure or an answer with a hold before it is written", () => {
  const validate = new Ajv2020({ discriminator: true }).compile(classificationSchema);
  const [answered, spent, held] = [EXPECTED[0], EXPECTED[4], EXPECTED[5]] as [
    Classification,
    Classification,
    Classification,
  ];
  const between = [
    { ...held, failure: spent.failure },
    { ...answered, hold: held.hold },
    { ...held, answers: answered.answers },
    { ...spent, hold: held.hold },
  ];
  // A reset instant written as text or as a boolean, which the Python contract refuses as a strict number too.
  const notNumbers: unknown[] = [
    { ...held, hold: { ...held.hold, reset_at: "5" } },
    { ...held, hold: { ...held.hold, reset_at: true } },
  ];

  expect([
    EXPECTED.map((record) => validate(record)),
    between.map((record) => validate(record)),
    notNumbers.map((record) => validate(record)),
  ]).toEqual([EXPECTED.map(() => true), between.map(() => false), [false, false]]);
});
