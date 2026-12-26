// What every test of a worker that posts to the gateway shares: the three variables as the tests
// set them, a loopback route answering its calls in order from hand-written replies, and the
// script's environment pointed at it. Nothing beyond the loopback is ever reached.

import { readFileSync } from "node:fs";
import { join } from "node:path";

import type { Env } from "./cli.ts";

/** A loopback port nothing listens on: every test answers through a fake fetch or a loopback of its own, or refuses before any request. */
export const HOST = "http://127.0.0.1:9";

/** The three variables as the tests set them, the URL carrying a path and a fragment the host sheds. */
export const GATEWAY_ENV = {
  AGY_LLM_GATEWAY_API_KEY: "test-token",
  AGY_LLM_GATEWAY_URL: `${HOST}/chat/completions#`,
  AGY_LLM_GATEWAY_HEADERS:
    '{"Openai-Intent":"test-intent","Copilot-Integration-Id":"test-integration"}',
};

/** What a route answers on one call: a file of hand-written replies, with the real route's status, content type and any other header. */
export interface Canned {
  readonly file: string;
  readonly status?: number;
  readonly contentType?: string;
  readonly headers?: Record<string, string>;
}

/** A loopback route answering its calls in order, counting them and the most in flight at once, stopped when disposed. */
export interface Loopback extends Disposable {
  readonly port: number;
  readonly calls: () => number;
  readonly peak: () => number;
}

/** The HTTP answer `canned` stands for, its body the file under `folder`. */
export function answerOf(folder: string, canned: Canned): Response {
  return new Response(readFileSync(join(folder, canned.file)), {
    status: canned.status ?? 200,
    headers: { "content-type": canned.contentType ?? "application/json", ...canned.headers },
  });
}

/** A loopback route answering its calls in order from the canned replies under `folder`, each after `delayMs`, a number or a function of the call's 1-based number; a call past the last is a 404. */
export function serve(
  folder: string,
  answers: readonly Canned[],
  delayMs: number | ((call: number) => number) = 0,
): Loopback {
  let calls = 0;
  let inFlight = 0;
  let peak = 0;
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch() {
      const canned = answers[calls];
      calls += 1;
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      try {
        await Bun.sleep(typeof delayMs === "number" ? delayMs : delayMs(calls));
      } finally {
        inFlight -= 1;
      }
      if (canned === undefined) return new Response("no canned answer", { status: 404 });
      return answerOf(folder, canned);
    },
  });

  return {
    port: server.port ?? 0,
    calls: () => calls,
    peak: () => peak,
    [Symbol.dispose]: () => server.stop(true),
  };
}

/** The script's whole environment for a run against `server`: PATH and HOME, the gateway's three variables with the URL pointed at the loopback, then `env`; nothing else of the test's own reaches it. */
export function loopbackEnv(server: Loopback, env?: Env): Env {
  return {
    PATH: process.env.PATH,
    HOME: process.env.HOME,
    ...GATEWAY_ENV,
    AGY_LLM_GATEWAY_URL: `http://127.0.0.1:${server.port}/chat/completions#`,
    ...env,
  };
}
