// The client every backend's route is posted through: the Copilot API gateway named by three
// environment variables, and nothing read from an OPENAI_* variable. The routes are posted by path
// from the host's root, since the Copilot host serves chat at its root and the decision routes under
// /v1, so the client's base URL is the host alone. A backend never builds a client; a worker posts
// its body to its route through this one.

import OpenAI, { type ClientOptions } from "openai";

import {
  type Clock,
  DEFAULT_POLICY,
  type Outcome,
  type Policy,
  REAL_CLOCK,
  withRetries,
} from "./retry.ts";

/** The line that sets the three variables, named where one is missing. */
export const PROFILE_EVAL = 'eval "$(~/.copilot-env/bin/agent profile env)"';

/** The variable holding the bearer token. */
export const ENV_API_KEY = "AGY_LLM_GATEWAY_API_KEY";

/** The variable holding the gateway URL, whose scheme and authority are the host. */
export const ENV_URL = "AGY_LLM_GATEWAY_URL";

/** The variable holding the request headers, a JSON object sent as given. */
export const ENV_HEADERS = "AGY_LLM_GATEWAY_HEADERS";

/** The fetch the client calls; a test's stands in for the global one. */
export type Fetch = NonNullable<ClientOptions["fetch"]>;

/** A refusal before any request is sent: an environment variable the client cannot go without or cannot read, or a client whose base URL is not the host alone. */
export class UsageError extends Error {}

/** What a worker's call needs beyond its route and body: the client, a way to stop, and the retry policy with its clock, the owner's numbers and the real clock when absent. */
export interface Posting {
  readonly client: OpenAI;
  readonly signal?: AbortSignal;
  readonly policy?: Policy;
  readonly clock?: Clock;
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
 * request and nothing read from an OPENAI_* variable. A backend's route is posted by its path from
 * the host's root. The SDK's own retries are off: the one policy is retry.ts's, around each call.
 *
 * @param fetch - stands in for the global fetch; the tests answer through it without a network
 * @throws {UsageError} a variable is missing, AGY_LLM_GATEWAY_URL is not an http or https URL, or
 *   AGY_LLM_GATEWAY_HEADERS is not a JSON object
 */
export function gatewayClient(env: NodeJS.ProcessEnv, fetch?: Fetch): OpenAI {
  const apiKey = required(env, ENV_API_KEY);
  const host = hostOf(required(env, ENV_URL));
  const headers = headersOf(required(env, ENV_HEADERS));

  // The SDK merges OPENAI_CUSTOM_HEADERS from process.env into the default headers unless a provider or credential option is given, and this client gives neither.
  delete process.env.OPENAI_CUSTOM_HEADERS;

  // Every option the SDK would otherwise fill from an OPENAI_* variable is pinned here.
  return new OpenAI({
    apiKey,
    baseURL: host,
    defaultHeaders: headers,
    organization: null,
    project: null,
    adminAPIKey: null,
    webhookSecret: null,
    logLevel: "off",
    maxRetries: 0,
    fetch,
  });
}

/** The origin of `base` as the parser renders it, or undefined for a string that is not a URL. */
function originOf(base: string): string | undefined {
  try {
    return new URL(base).origin;
  } catch {
    return undefined;
  }
}

/** The URL the SDK would post `route` to from `client`, or undefined where it cannot build one, as for a space inside the host. */
function postedTo(client: OpenAI, route: string): string | undefined {
  try {
    return client.buildURL(route, null);
  } catch {
    return undefined;
  }
}

/** Why `base` is not the host alone, the value shown only as a bare path, since credentials, a query or a fragment may hold a token. */
function fault(base: string): string {
  let parsed: URL;
  try {
    parsed = new URL(base);
  } catch {
    return "is not a URL";
  }

  if (parsed.username !== "" || parsed.password !== "") return "carries credentials";
  if (base.includes("?")) return "carries a query";
  if (base.includes("#")) return "carries a fragment";
  if (base !== base.trim()) return "has surrounding whitespace";
  if (parsed.pathname !== "/") return `carries the path ${parsed.pathname}`;

  return "is not the host alone";
}

/**
 * The client, confirmed to post `route` from the host's root: the URL the SDK builds for the route
 * from the client's base is the origin and the route, nothing more. The SDK appends the route to the
 * base as given and parses the whole, so a spelling it normalises (the host's case, the default
 * port, an empty query) passes, and one it keeps (a path, an empty fragment, a trailing space, a
 * query it would merge into every request, credentials) does not. `gatewayClient` builds the client
 * so, and one built elsewhere is checked here before any request. A base the SDK cannot build a URL
 * from at all is refused the same way, so its own error, which quotes the base whole, never shows.
 *
 * @throws {UsageError} the route would not be posted from the host's root; the fault is named, and
 *   the value shown only when it is a bare path
 */
export function rooted(client: OpenAI, route: string): OpenAI {
  const base = client.baseURL;
  const origin = originOf(base);
  if (origin === undefined || postedTo(client, route) !== `${origin}${route}`) {
    throw new UsageError(
      `the client's base URL ${fault(base)}: the routes are posted from the host's root, as gatewayClient builds the client`,
    );
  }

  return client;
}

/**
 * `body` posted to `route` under the retry policy, the one place the three workers' calls leave:
 * maxRetries 0 on the request itself, so a client built elsewhere retries nothing under the policy,
 * the signal forwarded so an abort reaches the call in flight, and the owner's policy and the real
 * clock unless `options` bring their own.
 *
 * @returns the reply and the calls made, the last failure once the attempts were spent, or the
 *   hold the route asked for past the cap, for the worker to record and the caller to wait out
 */
export function posted(route: string, body: object, options: Posting): Promise<Outcome<unknown>> {
  return withRetries(
    () => options.client.post<unknown>(route, { body, signal: options.signal, maxRetries: 0 }),
    options.policy ?? DEFAULT_POLICY,
    options.clock ?? REAL_CLOCK,
    options.signal,
  );
}
