#!/usr/bin/env bun
// A stand-in worker over the shared runner, echoing each request's text as a record, so a test sees
// the runner refuse a line carrying a lone surrogate and pass a paired one.

import { runWorker } from "../../../scripts/shared/runner.mts";

/** The stand-in's failure, the runner's own refusal included. */
class EchoError extends Error {
  constructor(
    message: string,
    readonly line: number | null = null,
  ) {
    super(message);
  }
}

async function* echoed(
  requests: AsyncIterable<{ text: string }>,
): AsyncGenerator<{ text: string }> {
  for await (const request of requests) yield { text: request.text };
}

await runWorker("-", {
  failed: (error): error is EchoError => error instanceof EchoError,
  failure: (message, line) => new EchoError(message, line),
  fields: (error) => ({ line: error.line }),
  records: (requests: AsyncIterable<{ text: string }>) => echoed(requests),
});
