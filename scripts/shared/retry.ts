// The retry policy around every call the worker makes, the owner's order on the audit's speed:
// exponential backoff with full jitter, the route's own Retry-After in the sleep's place, every sleep
// and the attempts capped, a spent request recorded rather than fatal. A Retry-After past the cap is
// a budget hold, handed back for the caller to wait out as a whole, since the gateway's per-user
// budget resets at one instant for every call in flight. The hold carries that instant, read off the
// clock as the route answered, so the holds for one reset agree however late each is read. The SDK's
// own retries are off, so no second policy stacks under this one.

import { setTimeout as sleepFor } from "node:timers/promises";

import { APIConnectionError, APIConnectionTimeoutError, APIError } from "openai";

import { firstLine } from "./stream.mts";

/** The owner's order, and the defaults of the three flags: six calls per request in all, a first window of one second doubled per failed call, and no sleep over a minute, a Retry-After past it a hold. */
export const DEFAULT_POLICY: Policy = { retries: 5, backoffMs: 1_000, capMs: 60_000 };

/** The clock of a real run: a timer an abort rejects at once, Math.random, and the wall clock. */
export const REAL_CLOCK: Clock = {
  sleep: (ms, signal) => sleepFor(ms, undefined, { signal }),
  random: Math.random,
  now: Date.now,
};

/** The statuses retried beside every 5xx: the request timeout, and too many requests. */
const RETRIED_STATUSES = new Set([408, 429]);

/** RFC 9110's delay-seconds, and the retry-after-ms figure alike: digits and nothing else. */
const DIGITS = /^\d+$/;

/** The gateway's header on a 429 naming the budget exceeded, as <budget class>:<per-user part>, the class itself holding colons. */
const BUDGET_HEADER = "x-ratelimit-exceeded";

/** A budget name that is nothing: empty, or colons alone. */
const COLONS_ALONE = /^:*$/;

/** The month names of an HTTP-date, in order. */
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** The weekday names of an HTTP-date, short and long, in Date's own order from Sunday. */
const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const LONG_WEEKDAYS = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];

/** RFC 9110's three HTTP-date forms, each read into its components, in the order its fields list them. */
const DATE_FORMS: readonly DateForm[] = [
  {
    pattern: /^([A-Za-z]{3}), (\d{2}) ([A-Za-z]{3}) (\d{4}) (\d{2}):(\d{2}):(\d{2}) GMT$/,
    fields: ["weekday", "day", "month", "year", "hour", "minute", "second"],
    weekdays: WEEKDAYS,
  },
  {
    pattern: /^([A-Za-z]+), (\d{2})-([A-Za-z]{3})-(\d{2}) (\d{2}):(\d{2}):(\d{2}) GMT$/,
    fields: ["weekday", "day", "month", "year", "hour", "minute", "second"],
    weekdays: LONG_WEEKDAYS,
  },
  {
    pattern: /^([A-Za-z]{3}) ([A-Za-z]{3}) ( \d|\d{2}) (\d{2}):(\d{2}):(\d{2}) (\d{4})$/,
    fields: ["weekday", "month", "day", "hour", "minute", "second", "year"],
    weekdays: WEEKDAYS,
  },
];

/** The components of an HTTP-date as written, the weekday and the month as indexes in Date's order, a name neither list has as -1. */
interface DateParts {
  readonly weekday: number;
  readonly day: number;
  readonly month: number;
  readonly year: number;
  readonly hour: number;
  readonly minute: number;
  readonly second: number;
}

/** One HTTP-date form: its pattern, the component each group holds, and the weekday names it spells. */
interface DateForm {
  readonly pattern: RegExp;
  readonly fields: readonly (keyof DateParts)[];
  readonly weekdays: readonly string[];
}

/** How the retries go: how many after the first call, the base of the doubling, and the cap on any one sleep. */
export interface Policy {
  readonly retries: number;
  readonly backoffMs: number;
  readonly capMs: number;
}

/** What the policy takes from outside the run, injected so a test waits for nothing: the sleep, the random number in [0, 1) the jitter scales, and the wall clock an HTTP-date is read against and a hold's reset instant is read off. */
export interface Clock {
  sleep(ms: number, signal?: AbortSignal): Promise<void>;
  random(): number;
  now(): number;
}

/** Why a call failed, as the record carries it: an HTTP status the policy retries, a connection error, or a timeout, with the route's or the SDK's one-line message. */
export interface Failure {
  readonly kind: "status" | "connection" | "timeout";
  readonly status: number | null;
  readonly message: string;
}

/** A budget hold the route asked for: a Retry-After past the cap, as the instant the budget resets in seconds since the Unix epoch, and the budget class its headers name, null when they name none. */
export interface Hold {
  readonly reset_at: number;
  readonly budget: string | null;
}

/** What the attempts came to, every call counted, the held one included: the value of the call that succeeded, the last failure once the attempts were spent, or the hold the route asked for. */
export type Outcome<T> =
  | { readonly value: T; readonly attempts: number }
  | { readonly failure: Failure; readonly attempts: number }
  | { readonly hold: Hold; readonly attempts: number };

/** Which failure `error` is when the policy retries it; undefined for anything else, a 4xx that would fail every attempt alike or an abort among them. */
function retriedFailure(error: unknown): Failure | undefined {
  if (error instanceof APIConnectionTimeoutError) {
    return { kind: "timeout", status: null, message: firstLine(error.message) };
  }
  if (error instanceof APIConnectionError) {
    return { kind: "connection", status: null, message: firstLine(error.message) };
  }
  if (!(error instanceof APIError) || error.status === undefined) return undefined;
  if (error.status < 500 && !RETRIED_STATUSES.has(error.status)) return undefined;

  return { kind: "status", status: error.status, message: firstLine(error.message) };
}

/**
 * `text` as a whole number of delay units of `unitMs` each, in milliseconds. Undefined for a blank,
 * a sign, an exponent, a decimal or trailing text, which Number() would read as a figure or
 * Date.parse as a year, and for digits past any finite millisecond count.
 */
function delayMs(text: string | null, unitMs: number): number | undefined {
  if (text === null) return undefined;

  const digits = text.trim();
  if (!DIGITS.test(digits)) return undefined;

  // Digits enough to read as Infinity, at the seconds or at the milliseconds, name no delay and would make a hold no record could carry.
  const ms = Number(digits) * unitMs;
  return Number.isFinite(ms) ? ms : undefined;
}

/** The year as written, a two-digit one (the RFC 850 form) in the century the runtime's own parser gives `text`, -1 when the two disagree. */
function yearOf(written: string, text: string): number {
  if (written.length === 4) return Number(written);

  const parsed = new Date(Date.parse(text));
  const year = parsed.getUTCFullYear();
  return !Number.isNaN(parsed.getTime()) && year % 100 === Number(written) ? year : -1;
}

/** The components `text` spells in one of the three forms, undefined outside them. */
function partsOf(text: string): DateParts | undefined {
  for (const form of DATE_FORMS) {
    const match = form.pattern.exec(text);
    if (match === null) continue;

    const written = Object.fromEntries(
      form.fields.map((field, index) => [field, match[index + 1] ?? ""]),
    ) as Record<keyof DateParts, string>;
    return {
      weekday: form.weekdays.indexOf(written.weekday),
      day: Number(written.day),
      month: MONTHS.indexOf(written.month),
      year: yearOf(written.year, text),
      hour: Number(written.hour),
      minute: Number(written.minute),
      second: Number(written.second),
    };
  }

  return undefined;
}

/**
 * The instant `parts` name in UTC, as RFC 9110 reads all three forms, undefined when they name no
 * real date: Date.UTC rolls an hour of 60 minutes or a 31st of February over, so the built date is
 * read back and must agree in every component, the weekday included.
 */
function instantOf(parts: DateParts): number | undefined {
  const built = new Date(
    Date.UTC(parts.year, parts.month, parts.day, parts.hour, parts.minute, parts.second),
  );
  const readBack: DateParts = {
    weekday: built.getUTCDay(),
    day: built.getUTCDate(),
    month: built.getUTCMonth(),
    year: built.getUTCFullYear(),
    hour: built.getUTCHours(),
    minute: built.getUTCMinutes(),
    second: built.getUTCSeconds(),
  };
  const fields = Object.keys(parts) as (keyof DateParts)[];

  return fields.every((field) => parts[field] === readBack[field]) ? built.getTime() : undefined;
}

/** The instant an HTTP-date names, in ms, undefined for text outside RFC 9110's three forms or naming no real date. */
function httpDateMs(text: string): number | undefined {
  const parts = partsOf(text.trim());

  return parts === undefined ? undefined : instantOf(parts);
}

/**
 * The sleep the route asked for, in milliseconds: retry-after-ms when it is a whole number, else
 * Retry-After as whole delay-seconds or as an HTTP-date in one of RFC 9110's forms read against
 * `now`, a past date as 0 since a date is a point in time. Undefined when the response names none
 * the policy can read, a value outside those forms passed over like an absent one.
 */
function routeDelayMs(headers: Headers | undefined, now: number): number | undefined {
  const ms = delayMs(headers?.get("retry-after-ms") ?? null, 1);
  if (ms !== undefined) return ms;

  const after = headers?.get("retry-after") ?? null;
  const seconds = delayMs(after, 1000);
  if (seconds !== undefined) return seconds;
  if (after === null) return undefined;

  const date = httpDateMs(after);
  return date === undefined ? undefined : Math.max(0, date - now);
}

/** The headers of `error`, undefined for an error that is not the route's answer. */
function headersOf(error: unknown): Headers | undefined {
  return error instanceof APIError ? error.headers : undefined;
}

/**
 * The budget class the route named in x-ratelimit-exceeded: everything before its last colon with
 * the whitespace around it trimmed, a value with no colon whole; null when the header is absent or
 * the name is empty after the cut, colons alone included. What follows the last colon is the
 * per-user part, never read.
 */
function budgetOf(headers: Headers | undefined): string | null {
  const named = headers?.get(BUDGET_HEADER);
  if (named === undefined || named === null) return null;

  const cut = named.lastIndexOf(":");
  const cls = (cut < 0 ? named : named.slice(0, cut)).trim();
  return COLONS_ALONE.test(cls) ? null : cls;
}

/** The hold the route asked for when `askedMs` is past the cap: the reset instant, `now` plus the ask, in seconds since the epoch, and the budget class the headers name. Undefined within the cap, or with no ask. */
function holdOf(
  askedMs: number | undefined,
  headers: Headers | undefined,
  policy: Policy,
  now: number,
): Hold | undefined {
  if (askedMs === undefined || askedMs <= policy.capMs) return undefined;

  return { reset_at: (now + askedMs) / 1000, budget: budgetOf(headers) };
}

/** The sleep after `failed` calls: the route's own ask, `askedMs`, within the cap since a larger one is a hold, else a random share of the window, the base doubled per failed call, capped. */
function sleepAfter(
  failed: number,
  askedMs: number | undefined,
  policy: Policy,
  clock: Clock,
): number {
  if (askedMs !== undefined) return askedMs;

  const window = Math.min(policy.capMs, policy.backoffMs * 2 ** (failed - 1));
  return clock.random() * window;
}

/**
 * What follows a failed call: the hold the route asked for past the cap, whatever the status, the
 * failure once the attempts are spent, or the milliseconds to sleep before the next call.
 *
 * @throws the call's own error when the policy does not retry its status and the route asked for
 *   no hold
 */
function afterFailure<T>(
  error: unknown,
  attempt: number,
  calls: number,
  policy: Policy,
  clock: Clock,
): Outcome<T> | number {
  const headers = headersOf(error);
  const now = clock.now();
  const askedMs = routeDelayMs(headers, now);
  const hold = holdOf(askedMs, headers, policy, now);
  if (hold !== undefined) return { hold, attempts: attempt };

  const failure = retriedFailure(error);
  if (failure === undefined) throw error;
  if (attempt >= calls) return { failure, attempts: attempt };

  return sleepAfter(attempt, askedMs, policy, clock);
}

/** `clock.sleep` for `ms`, an abort meanwhile surfacing as `last`, the gateway error the caller reads an abort against, whether the clock rejects or resolves on it. */
async function slept(
  ms: number,
  clock: Clock,
  signal: AbortSignal | undefined,
  last: unknown,
): Promise<void> {
  try {
    await clock.sleep(ms, signal);
  } catch (interrupted) {
    if (!signal?.aborted) throw interrupted;
  }

  if (signal?.aborted) throw last;
}

/**
 * `call`, made again after each failure the policy retries until it succeeds or the attempts are
 * spent, one more than `policy.retries`, each sleep the route's Retry-After or the jittered
 * window, capped, through `clock`. A Retry-After past the cap is a hold, whatever the status.
 *
 * @returns the value, the last failure once spent, or the hold, each with the calls made
 * @throws the call's own error when the policy does not retry it, the last one when `signal`
 *   aborted during that call or the sleep after it, or an AbortError when `signal` was aborted
 *   before the first call, which is then never made
 */
export async function withRetries<T>(
  call: () => Promise<T>,
  policy: Policy,
  clock: Clock,
  signal?: AbortSignal,
): Promise<Outcome<T>> {
  if (signal?.aborted) throw new DOMException("The operation was aborted.", "AbortError");

  const calls = policy.retries + 1;
  for (let attempt = 1; ; attempt += 1) {
    try {
      return { value: await call(), attempts: attempt };
    } catch (error) {
      if (signal?.aborted) throw error;

      const next = afterFailure<T>(error, attempt, calls, policy, clock);
      if (typeof next !== "number") return next;

      await slept(next, clock, signal, error);
    }
  }
}
