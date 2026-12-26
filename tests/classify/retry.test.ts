// The retry policy around every call, through the fake gateway with a clock that waits for nothing,
// and through the command against a loopback whose failures carry Retry-After: 0, so no test sleeps
// but the ones that must: the abort case, which must end a 60 s sleep early, and the --backoff flag
// through the command, whose half-second sleep is the fact pinned.

import { expect, test } from "bun:test";

import OpenAI, { APIError } from "openai";

import type { Classification } from "../../scripts/classify/backend.ts";
import { classify } from "../../scripts/classify.mts";
import { policyOf } from "../../scripts/shared/cli.mts";
import { type Fetch, gatewayClient } from "../../scripts/shared/gateway.ts";
import {
  type Clock,
  DEFAULT_POLICY,
  type Hold,
  type Policy,
  withRetries,
} from "../../scripts/shared/retry.ts";
import {
  type Answered,
  CHAT,
  DECISIONS,
  EXPECTED,
  type Held as HeldRecord,
  RESPONSES,
  rejection,
  type Spent,
  TEXT_LINE,
  TEXT_REQUEST,
} from "../helpers/classify.ts";
import { run } from "../helpers/cli.ts";
import {
  answerOf,
  type Canned,
  GATEWAY_ENV,
  HOST,
  loopbackEnv,
  serve,
} from "../helpers/gateway.ts";

const SCRIPT = "scripts/classify.mts";
const ROUTE = "POST /v1/decisions";
const OK: Canned = { file: "decisions.json" };
const UNAVAILABLE: Canned = { file: "unavailable.json", status: 503 };
const RATE_LIMITED: Canned = { file: "rate-limited.json", status: 429 };
const NOW = Date.UTC(2026, 0, 3, 9, 0, 0);
// The same instant in seconds, which a hold's reset instant counts from.
const NOW_S = NOW / 1000;
const ANSWERED = EXPECTED[0] as Answered;
const CHAT_ANSWERED = EXPECTED[2] as Answered;
const SPENT = EXPECTED[4] as Spent;
const HELD = EXPECTED[5] as HeldRecord;
const ONCE: Policy = { ...DEFAULT_POLICY, retries: 0 };
const RETRIED_STATUSES = [408, 429, 500, 502, 503];
const REFUSED_STATUSES = [400, 401, 403, 404, 422];
// The gateway's 429 as the data thread saw it: delay-seconds, the same figure in its own header, and the budget class before a per-user part, which never reaches a record.
const BUDGET_HEADERS = {
  "retry-after": "2000",
  "x-ratelimit-user-retry-after": "2000",
  "x-ratelimit-exceeded": "example-budget:u-0001",
};
// The route's ask around the cap in each form it takes, a sleep up to the cap and a hold past it, whatever the status. The dates are read against NOW, 09:00:00 on Saturday 3 January 2026.
const HOLD_FORMS: readonly {
  name: string;
  status: number;
  headers: Record<string, string>;
  hold: Hold | null;
  sleeps: number[];
}[] = [
  {
    name: "delay-seconds under the cap",
    status: 429,
    headers: { "retry-after": "59" },
    hold: null,
    sleeps: [59_000],
  },
  {
    name: "delay-seconds at the cap",
    status: 429,
    headers: { "retry-after": "60" },
    hold: null,
    sleeps: [60_000],
  },
  {
    name: "delay-seconds past the cap",
    status: 429,
    headers: { "retry-after": "61" },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
  {
    name: "a 503 past the cap, held like a 429",
    status: 503,
    headers: { "retry-after": "61" },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
  {
    name: "a 403 past the cap, held where the status alone is refused",
    status: 403,
    headers: { "retry-after": "61" },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
  {
    name: "retry-after-ms past the cap, the seconds fractional",
    status: 429,
    headers: { "retry-after-ms": "60500" },
    hold: { reset_at: NOW_S + 60.5, budget: null },
    sleeps: [],
  },
  {
    name: "the IMF-fixdate under the cap",
    status: 429,
    headers: { "retry-after": new Date(NOW + 59_000).toUTCString() },
    hold: null,
    sleeps: [59_000],
  },
  {
    name: "the IMF-fixdate at the cap",
    status: 429,
    headers: { "retry-after": new Date(NOW + 60_000).toUTCString() },
    hold: null,
    sleeps: [60_000],
  },
  {
    name: "the IMF-fixdate past the cap",
    status: 429,
    headers: { "retry-after": new Date(NOW + 61_000).toUTCString() },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
  {
    name: "the RFC 850 form past the cap",
    status: 429,
    headers: { "retry-after": "Saturday, 03-Jan-26 09:01:01 GMT" },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
  {
    name: "the asctime form past the cap",
    status: 429,
    headers: { "retry-after": "Sat Jan  3 09:01:01 2026" },
    hold: { reset_at: NOW_S + 61, budget: null },
    sleeps: [],
  },
];
// The budget header's shape, three segments with the class the first two and the third a placeholder, and the forms a reader could meet, each to the class kept: everything before the last colon. Every value here is invented.
const BUDGET_FORMS = [
  { header: "example-scope:example-budget:userID", budget: "example-scope:example-budget" },
  { header: "example-budget:u-0001", budget: "example-budget" },
  { header: "example-budget", budget: "example-budget" },
  { header: " example-budget : u-0001", budget: "example-budget" },
  { header: ":u-0001", budget: null },
  { header: "", budget: null },
  { header: "a:b:", budget: "a:b" },
  { header: "::", budget: null },
  { header: ":", budget: null },
  { header: "   ", budget: null },
];
const FLAG_DEFAULTS = [
  { term: "--retries <n>", shown: "(default: 5)" },
  { term: "--backoff <seconds>", shown: "(default: 1)" },
  { term: "--backoff-cap <seconds>", shown: "(default: 60)" },
];
const WHOLE = "a whole number, zero or more";
const SECONDS = "a number of seconds, zero or more";
const USAGE_CASES = [
  { args: ["--retries", "-1"], flag: "--retries <n>", rule: WHOLE },
  { args: ["--retries", "1.5"], flag: "--retries <n>", rule: WHOLE },
  { args: ["--retries", "0x2"], flag: "--retries <n>", rule: WHOLE },
  { args: ["--retries", "1e1"], flag: "--retries <n>", rule: WHOLE },
  { args: ["--backoff", "abc"], flag: "--backoff <seconds>", rule: SECONDS },
  { args: ["--backoff", "-0"], flag: "--backoff <seconds>", rule: SECONDS },
  { args: ["--backoff-cap", "-2"], flag: "--backoff-cap <seconds>", rule: SECONDS },
  { args: ["--retries", "9".repeat(400)], flag: "--retries <n>", rule: WHOLE },
  { args: ["--backoff-cap", "9".repeat(400)], flag: "--backoff-cap <seconds>", rule: SECONDS },
];
// Each row's sleep at random 1, so a header passed over shows as the full 1 s window.
const RETRY_AFTER_FORMS: readonly {
  name: string;
  headers: Record<string, string>;
  sleep: number;
}[] = [
  { name: "delay-seconds", headers: { "retry-after": "3" }, sleep: 3000 },
  {
    name: "an HTTP-date ahead of the clock",
    headers: { "retry-after": new Date(NOW + 30_000).toUTCString() },
    sleep: 30_000,
  },
  {
    name: "a past HTTP-date, read as now",
    headers: { "retry-after": new Date(NOW - 30_000).toUTCString() },
    sleep: 0,
  },
  { name: "retry-after-ms", headers: { "retry-after-ms": "250" }, sleep: 250 },
  {
    name: "retry-after-ms over retry-after",
    headers: { "retry-after-ms": "250", "retry-after": "3" },
    sleep: 250,
  },
  { name: "an explicit 0, kept", headers: { "retry-after": "0" }, sleep: 0 },
  {
    name: "a negative delay, passed over for the window",
    headers: { "retry-after": "-5" },
    sleep: 1000,
  },
  { name: "an empty delay, passed over", headers: { "retry-after": "" }, sleep: 1000 },
  { name: "a blank delay, passed over", headers: { "retry-after": "   " }, sleep: 1000 },
  {
    name: "digits with trailing text, passed over rather than read as a year",
    headers: { "retry-after": "1junk" },
    sleep: 1000,
  },
  { name: "an exponent form, passed over", headers: { "retry-after": "1e1" }, sleep: 1000 },
  {
    name: "digits enough to read as Infinity, passed over rather than held forever",
    headers: { "retry-after": "9".repeat(400) },
    sleep: 1000,
  },
  {
    name: "digits finite as seconds but Infinity as milliseconds, passed over as well",
    headers: { "retry-after": "9".repeat(306) },
    sleep: 1000,
  },
  {
    name: "a date without its zone, passed over",
    headers: { "retry-after": "Sat, 03 Jan 2026 09:00:30" },
    sleep: 1000,
  },
  { name: "text that is no delay, passed over", headers: { "retry-after": "abc" }, sleep: 1000 },
  {
    name: "an empty retry-after-ms, passed over for Retry-After",
    headers: { "retry-after-ms": "", "retry-after": "3" },
    sleep: 3000,
  },
  {
    name: "a blank retry-after-ms, passed over for Retry-After",
    headers: { "retry-after-ms": "   ", "retry-after": "3" },
    sleep: 3000,
  },
  {
    name: "a negative retry-after-ms, passed over for Retry-After",
    headers: { "retry-after-ms": "-5", "retry-after": "3" },
    sleep: 3000,
  },
  {
    name: "an exponent retry-after-ms, passed over for Retry-After",
    headers: { "retry-after-ms": "1e1", "retry-after": "3" },
    sleep: 3000,
  },
  {
    name: "the asctime form, valid",
    headers: { "retry-after": "Sat Jan  3 09:00:30 2026" },
    sleep: 30_000,
  },
  {
    name: "the RFC 850 form, valid",
    headers: { "retry-after": "Saturday, 03-Jan-26 09:00:30 GMT" },
    sleep: 30_000,
  },
  {
    name: "an hour of sixty minutes, no date, passed over",
    headers: { "retry-after": "Sat Jan  3 08:60:30 2026" },
    sleep: 1000,
  },
  {
    name: "a 31st of February, no date, passed over",
    headers: { "retry-after": "Sat, 31 Feb 2026 09:00:30 GMT" },
    sleep: 1000,
  },
  {
    name: "a wrong weekday, no date, passed over",
    headers: { "retry-after": "Fri, 03 Jan 2026 09:00:30 GMT" },
    sleep: 1000,
  },
];
const HTTP_DATE_FORMS = [
  "Sat Jan  3 09:00:30 2026",
  "Sat, 03 Jan 2026 09:00:30 GMT",
  "Saturday, 03-Jan-26 09:00:30 GMT",
];

/** One answer of a route in a sequence: a canned reply, an error the fetch throws, or a step of the test's own. */
type Step = Canned | Error | (() => Response);

/** How one request is attempted when not the owner's policy, the decisions model and the gateway client: the policy, the random numbers in order, a client built from the fetch, the model. */
interface Attempt {
  readonly policy?: Policy;
  readonly randoms?: readonly number[];
  readonly client?: (fetch: Fetch) => OpenAI;
  readonly model?: string;
}

/** What the retries did to one request: the records, the calls made, and each sleep in ms. */
interface Attempted {
  readonly records: Classification[];
  readonly calls: number;
  readonly sleeps: number[];
}

/** A fetch answering its calls in order from `steps`, a call past the last answering 404. */
function sequence(steps: readonly Step[]): { fetch: Fetch; calls: () => number } {
  let calls = 0;
  const fetch: Fetch = async () => {
    const step = steps[calls];
    calls += 1;
    if (step === undefined) return new Response("no answer left", { status: 404 });
    if (step instanceof Error) throw step;
    if (typeof step === "function") return step();
    return answerOf(RESPONSES, step);
  };

  return { fetch, calls: () => calls };
}

/** A clock that waits for nothing: every sleep recorded, the random numbers given in order and 0.5 past the last, now fixed. */
function stoppedClock(randoms: readonly number[] = []): { clock: Clock; sleeps: number[] } {
  const sleeps: number[] = [];
  const left = [...randoms];
  const clock: Clock = {
    sleep: async (ms) => {
      sleeps.push(ms);
    },
    random: () => left.shift() ?? 0.5,
    now: () => NOW,
  };

  return { clock, sleeps };
}

/** The text request classified through `steps`, as `attempt` says. */
async function attempted(steps: readonly Step[], attempt: Attempt = {}): Promise<Attempted> {
  const route = sequence(steps);
  const { clock, sleeps } = stoppedClock(attempt.randoms);
  const client =
    attempt.client === undefined
      ? gatewayClient(GATEWAY_ENV, route.fetch)
      : attempt.client(route.fetch);
  const policy = attempt.policy ?? DEFAULT_POLICY;

  const records = await Array.fromAsync(
    classify([TEXT_REQUEST], { model: attempt.model ?? DECISIONS, client, policy, clock }),
  );

  return { records, calls: route.calls(), sleeps };
}

/** The answered record after `attempts` calls. */
function answeredAfter(attempts: number): Classification {
  return { ...ANSWERED, attempts };
}

/** The spent record after `attempts` calls, with `failure`. */
function spentAfter(attempts: number, failure: Spent["failure"]): Classification {
  return { ...SPENT, attempts, failure };
}

/** The lines of the help that belong to the flag `term`: its own and the wrapped ones under it, up to the next flag, as one string. */
function helpItem(help: string, term: string): string {
  const lines = help.split("\n");
  const start = lines.findIndex((line) => line.trimStart().startsWith(term));
  const rest = lines.slice(start + 1);
  const next = rest.findIndex((line) => /^ {2}-/.test(line));

  return [lines[start], ...rest.slice(0, next < 0 ? rest.length : next)].join(" ");
}

test("a 429 with Retry-After then a 200: one retry after the route's own delay, not the jitter, attempts 2", async () => {
  const limited = { ...RATE_LIMITED, headers: { "retry-after": "3" } };

  expect(await attempted([limited, OK], { randoms: [1] })).toEqual({
    records: [answeredAfter(2)],
    calls: 2,
    sleeps: [3000],
  });
});

test("a 429 whose Retry-After is past the cap is a hold, not a sleep or a spent request: one call, the held record with the reset instant and the budget class, the per-user part never kept, the class read from each form of the header", async () => {
  const held = { ...RATE_LIMITED, headers: BUDGET_HEADERS };

  const outcome = await attempted([held, OK]);
  const budgets = [];
  for (const { header } of BUDGET_FORMS) {
    const headers = { "retry-after": "2000", "x-ratelimit-exceeded": header };
    const { records } = await attempted([{ ...RATE_LIMITED, headers }, OK]);
    budgets.push({ header, hold: records[0]?.hold ?? null });
  }

  expect({ ...outcome, leaked: JSON.stringify(outcome.records).includes("u-0001") }).toEqual({
    records: [HELD],
    calls: 1,
    sleeps: [],
    leaked: false,
  });
  expect(budgets).toEqual(
    BUDGET_FORMS.map(({ header, budget }) => ({
      header,
      hold: { reset_at: NOW_S + 2000, budget },
    })),
  );
});

test("the hold is read from Retry-After, not from x-ratelimit-user-retry-after: with the two apart, the record carries Retry-After's reset past the cap, and Retry-After within the cap is the sleep as today", async () => {
  const apart = {
    ...RATE_LIMITED,
    headers: { "retry-after": "2000", "x-ratelimit-user-retry-after": "7" },
  };
  const within = {
    ...RATE_LIMITED,
    headers: { "retry-after": "5", "x-ratelimit-user-retry-after": "2000" },
  };

  expect([await attempted([apart, OK]), await attempted([within, OK])]).toEqual([
    {
      records: [{ ...HELD, hold: { reset_at: NOW_S + 2000, budget: null } }],
      calls: 1,
      sleeps: [],
    },
    { records: [answeredAfter(2)], calls: 2, sleeps: [5000] },
  ]);
});

test("what else is a hold: the ask in every form, a sleep up to the cap and a hold past it whatever the status, a 403 within the cap refused as today, a hold on the last allowed call over a spent record, and a hold after an ordinary attempt", async () => {
  const forms = [];
  for (const { name, status, headers } of HOLD_FORMS) {
    const canned: Canned = { ...UNAVAILABLE, status, headers };
    const outcome = await attempted([canned, OK], { randoms: [1] });
    forms.push({ name, hold: outcome.records[0]?.hold ?? null, sleeps: outcome.sleeps });
  }
  const declined = sequence([
    { file: "declined.json", status: 403, headers: { "retry-after": "5" } },
    OK,
  ]);
  const client = gatewayClient(GATEWAY_ENV, declined.fetch);
  const refused = await rejection(
    Array.fromAsync(
      classify([TEXT_REQUEST], { model: DECISIONS, client, clock: stoppedClock().clock }),
    ),
  );
  const held61 = { ...RATE_LIMITED, headers: { "retry-after": "61" } };
  const last = await attempted([held61], { policy: ONCE });
  const afterOne = await attempted([UNAVAILABLE, held61], { randoms: [1] });

  expect([forms, { ...refused, calls: declined.calls() }, last, afterOne]).toEqual([
    HOLD_FORMS.map(({ name, hold, sleeps }) => ({ name, hold, sleeps })),
    { message: `${ROUTE}: 403 The route declined.`, line: 1, calls: 1 },
    { records: [{ ...HELD, hold: { reset_at: NOW_S + 61, budget: null } }], calls: 1, sleeps: [] },
    {
      records: [{ ...HELD, hold: { reset_at: NOW_S + 61, budget: null }, attempts: 2 }],
      calls: 2,
      sleeps: [1000],
    },
  ]);
});

test("the flags' seconds become whole milliseconds once: a retry-after-ms equal to a decimal cap sleeps inside the worker, where the cap times 1000 in floating point would make it a hold", async () => {
  const policy = policyOf({ retries: 5, backoff: 0.1, backoffCap: 1.001 });
  const equal = { ...RATE_LIMITED, headers: { "retry-after-ms": "1001" } };

  expect([policy, await attempted([equal, OK], { policy })]).toEqual([
    { retries: 5, backoffMs: 100, capMs: 1001 },
    { records: [answeredAfter(2)], calls: 2, sleeps: [1001] },
  ]);
});

test("the chat route shares the policy: a 429 then a 200 through it records attempts 2 as well", async () => {
  const limited = { ...RATE_LIMITED, headers: { "retry-after": "0" } };

  expect(await attempted([limited, { file: "chat.json" }], { model: CHAT })).toEqual({
    records: [{ ...CHAT_ANSWERED, attempts: 2 }],
    calls: 2,
    sleeps: [0],
  });
});

test("a 503 with no Retry-After: the sleep after the first failed call is a random share of a 1 s window, the base itself, 0 ms at random 0 and 1000 ms at random 1", async () => {
  const bounds = [];
  for (const random of [0, 1]) {
    const { sleeps } = await attempted([UNAVAILABLE, OK], { randoms: [random] });
    bounds.push(sleeps);
  }

  expect(bounds).toEqual([[0], [1000]]);
});

test("six 503s spend the attempts: five sleeps over a window doubling from 1 s, then the record with the failure, attempts 6, no answers and no model", async () => {
  const sixFailures = Array.from({ length: 6 }, () => UNAVAILABLE);

  expect(await attempted(sixFailures, { randoms: [1, 1, 1, 1, 1] })).toEqual({
    records: [SPENT],
    calls: 6,
    sleeps: [1000, 2000, 4000, 8000, 16_000],
  });
});

test("the cap bounds the window before the random share, not the sleep after it: with no header, a 1.5 s cap and random 0.5, six 503s sleep 500 then 750 ms four times", async () => {
  const sixFailures = Array.from({ length: 6 }, () => UNAVAILABLE);
  const capped: Policy = { ...DEFAULT_POLICY, capMs: 1500 };

  expect(
    await attempted(sixFailures, { policy: capped, randoms: [0.5, 0.5, 0.5, 0.5, 0.5] }),
  ).toEqual({
    records: [SPENT],
    calls: 6,
    sleeps: [500, 750, 750, 750, 750],
  });
});

test("through the command, a request whose attempts are spent is recorded and the run goes on to the next, exit 0, nothing on stderr", async () => {
  const noWait = { ...UNAVAILABLE, headers: { "retry-after": "0" } };
  using server = serve(RESPONSES, [...Array.from({ length: 6 }, () => noWait), OK]);

  const result = await run(SCRIPT, ["--model", DECISIONS], {
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect({ ...result, calls: server.calls() }).toEqual({
    exitCode: 0,
    stdout: `${JSON.stringify(SPENT)}\n${JSON.stringify(ANSWERED)}\n`,
    stderr: "",
    calls: 7,
  });
});

test("which statuses the policy retries: 408, 429 and every 5xx once more, while a 400, 401, 403, 404 or 422 is refused at once as today, exit 1, one call", async () => {
  const declined = (status: number): Canned => ({ file: "declined.json", status });

  const retried = [];
  for (const status of RETRIED_STATUSES) {
    const { records, calls } = await attempted([declined(status), OK]);
    retried.push({ status, records, calls });
  }

  const refused = [];
  for (const status of REFUSED_STATUSES) {
    const route = sequence([declined(status), OK]);
    const client = gatewayClient(GATEWAY_ENV, route.fetch);
    const failure = await rejection(
      Array.fromAsync(
        classify([TEXT_REQUEST], { model: DECISIONS, client, clock: stoppedClock().clock }),
      ),
    );
    refused.push({ status, ...failure, calls: route.calls() });
  }

  expect([retried, refused]).toEqual([
    RETRIED_STATUSES.map((status) => ({ status, records: [answeredAfter(2)], calls: 2 })),
    REFUSED_STATUSES.map((status) => ({
      status,
      message: `${ROUTE}: ${status} The route declined.`,
      line: 1,
      calls: 1,
    })),
  ]);
});

test("a connection error and a timeout are retried like a status, then succeed at attempts 2, and spent with no retries left they name their kind and no status", async () => {
  const connection = new TypeError("fetch failed");
  const timeout = new DOMException("The operation was aborted.", "AbortError");

  expect([
    (await attempted([connection, OK])).records,
    (await attempted([timeout, OK])).records,
    (await attempted([connection], { policy: ONCE })).records,
    (await attempted([timeout], { policy: ONCE })).records,
  ]).toEqual([
    [answeredAfter(2)],
    [answeredAfter(2)],
    [spentAfter(1, { kind: "connection", status: null, message: "Connection error." })],
    [spentAfter(1, { kind: "timeout", status: null, message: "Request timed out." })],
  ]);
});

test("a CRLF in the route's message leaves no carriage return in the record: the first line alone is kept", async () => {
  const crlf: Canned = { file: "unavailable-crlf.json", status: 503 };

  expect((await attempted([crlf], { policy: ONCE })).records).toEqual([
    spentAfter(1, { kind: "status", status: 503, message: "503 Service Unavailable" }),
  ]);
});

test("a signal already aborted before the first call makes no call: an AbortError, which the worker's abort path reads as the run's end", async () => {
  const reader = new AbortController();
  reader.abort();
  let calls = 0;
  const call = async (): Promise<string> => {
    calls += 1;
    return "answered";
  };

  const outcome = await withRetries(call, DEFAULT_POLICY, stoppedClock().clock, reader.signal).then(
    (value) => ({ value }),
    (error: unknown) => ({ name: error instanceof Error ? error.name : String(error) }),
  );

  expect([outcome, calls]).toEqual([{ name: "AbortError" }, 0]);
});

test("an abort that lands on the last call throws the call's error rather than yielding a spent record", async () => {
  const reader = new AbortController();
  const down = new APIError(503, undefined, "503 down", new Headers());
  const call = async (): Promise<never> => {
    reader.abort();
    throw down;
  };

  const outcome = await withRetries(call, ONCE, stoppedClock().clock, reader.signal).then(
    (value) => ({ value }),
    (error: unknown) => ({ thrown: error === down }),
  );

  expect(outcome).toEqual({ thrown: true });
});

test("the forms of the route's own delay and the values passed over for the next header or the window, each row naming its own", async () => {
  const sleeps = [];
  for (const { name, headers } of RETRY_AFTER_FORMS) {
    const outcome = await attempted([{ ...UNAVAILABLE, headers }, OK], { randoms: [1] });
    sleeps.push({ name, sleep: outcome.sleeps[0] });
  }

  expect(sleeps).toEqual(RETRY_AFTER_FORMS.map(({ name, sleep }) => ({ name, sleep })));
});

test("the three HTTP-date forms read as UTC whatever the machine's zone: under TZ America/New_York the asctime form too, where Date.parse would read it five hours off", async () => {
  const zone = process.env.TZ;
  process.env.TZ = "America/New_York";
  try {
    const offset = new Date(NOW).getTimezoneOffset();
    const sleeps = [];
    for (const form of HTTP_DATE_FORMS) {
      const { clock, sleeps: slept } = stoppedClock();
      const down = new APIError(503, undefined, "503 down", new Headers({ "retry-after": form }));
      let calls = 0;
      const call = async (): Promise<string> => {
        calls += 1;
        if (calls === 1) throw down;
        return "answered";
      };

      await withRetries(call, DEFAULT_POLICY, clock);
      sleeps.push(slept[0]);
    }

    // The offset is the control that the zone took: five hours in January.
    expect([offset, sleeps]).toEqual([300, [30_000, 30_000, 30_000]]);
  } finally {
    if (zone === undefined) delete process.env.TZ;
    else process.env.TZ = zone;
  }
});

test("a run aborted during a sleep ends within bounded time and quietly, the 60 s the route asked for not waited out", async () => {
  const route = sequence([{ ...UNAVAILABLE, headers: { "retry-after": "60" } }, OK]);
  const client = gatewayClient(GATEWAY_ENV, route.fetch);
  const reader = new AbortController();
  const records = classify([TEXT_REQUEST], { model: DECISIONS, client, signal: reader.signal });

  const pending = records.next();
  await Bun.sleep(50);
  reader.abort();
  const ended = await Promise.race([pending, Bun.sleep(2000).then(() => "still sleeping")]);

  expect([ended, route.calls()]).toEqual([{ done: true, value: undefined }, 1]);
});

test("a default SDK client, not the gateway's, retries nothing under the policy: with no retries left a 429 is one call and attempts 1, where the SDK's own two retries would have made three", async () => {
  const limited = { ...RATE_LIMITED, headers: { "retry-after": "0" } };
  const plain = (fetch: Fetch): OpenAI =>
    new OpenAI({ apiKey: "test-token", baseURL: HOST, fetch });

  expect(await attempted([limited, OK], { policy: ONCE, client: plain })).toEqual({
    records: [spentAfter(1, { kind: "status", status: 429, message: "429 Too Many Requests" })],
    calls: 1,
    sleeps: [],
  });
});

test("--retries 0 fails on the first 429: the record carries the failure with attempts 1, exit 0", async () => {
  using server = serve(RESPONSES, [{ ...RATE_LIMITED, headers: { "retry-after": "0" } }]);

  const result = await run(SCRIPT, ["--model", DECISIONS, "--retries", "0"], {
    stdin: `${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect(result).toEqual({
    exitCode: 0,
    stdout: `${JSON.stringify(spentAfter(1, { kind: "status", status: 429, message: "429 Too Many Requests" }))}\n`,
    stderr: "",
  });
});

test("--backoff-cap 2 makes a Retry-After of 30 a hold and sleeps a Retry-After of 2, and --backoff 0.5 halves the first window: the flags reach the policy in milliseconds", async () => {
  const capped = policyOf({ retries: 5, backoff: 1, backoffCap: 2 });
  const held = await attempted([{ ...RATE_LIMITED, headers: { "retry-after": "30" } }, OK], {
    policy: capped,
  });
  const slept = await attempted([{ ...RATE_LIMITED, headers: { "retry-after": "2" } }, OK], {
    policy: capped,
  });
  const halved = await attempted([UNAVAILABLE, OK], {
    policy: policyOf({ retries: 5, backoff: 0.5, backoffCap: 60 }),
    randoms: [1],
  });

  expect([held.records, held.sleeps, slept.sleeps, halved.sleeps]).toEqual([
    [{ ...HELD, hold: { reset_at: NOW_S + 30, budget: null } }],
    [],
    [2000],
    [500],
  ]);
});

test("through the command, --backoff-cap 0.5 makes a Retry-After of 30 a held record at once, decimals taken: nothing like the 30 s slept, exit 0, and the next request answered", async () => {
  const held = {
    ...RATE_LIMITED,
    headers: { "retry-after": "30", "x-ratelimit-exceeded": "example-budget:u-0001" },
  };
  using server = serve(RESPONSES, [held, OK]);

  const started = performance.now();
  const before = Date.now() / 1000;
  const result = await run(SCRIPT, ["--model", DECISIONS, "--backoff-cap", "0.5"], {
    stdin: `${TEXT_LINE}\n${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });
  const after = Date.now() / 1000;
  const elapsed = performance.now() - started;
  const [heldLine = "", ...rest] = result.stdout.split("\n");
  const written = JSON.parse(heldLine) as HeldRecord;
  const reset = written.hold.reset_at;

  expect({ ...result, stdout: rest.join("\n"), written, calls: server.calls() }).toEqual({
    exitCode: 0,
    stdout: `${JSON.stringify(ANSWERED)}\n`,
    written: { ...HELD, hold: { reset_at: reset, budget: "example-budget" } },
    stderr: "",
    calls: 2,
  });
  expect(before + 30 <= reset && reset <= after + 30).toBe(true);
  expect(elapsed < 10_000).toBe(true);
}, 15_000);

test("through the command, --backoff 0.5 with --retries 1 is taken with its decimal and the one retry made: a 503 then a 200 is attempts 2, exit 0", async () => {
  using server = serve(RESPONSES, [UNAVAILABLE, OK]);

  const result = await run(SCRIPT, ["--model", DECISIONS, "--backoff", "0.5", "--retries", "1"], {
    stdin: `${TEXT_LINE}\n`,
    env: loopbackEnv(server),
  });

  expect(result).toEqual({
    exitCode: 0,
    stdout: `${JSON.stringify(answeredAfter(2))}\n`,
    stderr: "",
  });
}, 15_000);

test("a negative, fractional, hex, exponent, non-numeric or infinite flag value is refused as usage, exit 2, naming the flag and the rule", async () => {
  const refusals = [];
  for (const { args } of USAGE_CASES) {
    refusals.push(
      await run(SCRIPT, ["--model", DECISIONS, ...args], {
        env: { PATH: process.env.PATH, HOME: process.env.HOME, ...GATEWAY_ENV },
      }),
    );
  }

  expect(refusals).toEqual(
    USAGE_CASES.map(({ args, flag, rule }) => ({
      exitCode: 2,
      stdout: "",
      stderr: `error: option '${flag}' argument '${args[1]}' is invalid. ${rule}\nnext: rerun with --help\n`,
    })),
  );
});

test("--help names each flag beside its own default, the owner's numbers, so swapped defaults would show", async () => {
  const { stdout } = await run(SCRIPT, ["--help"]);

  expect(FLAG_DEFAULTS.map(({ term, shown }) => helpItem(stdout, term).includes(shown))).toEqual([
    true,
    true,
    true,
  ]);
});
