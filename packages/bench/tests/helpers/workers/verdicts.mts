#!/usr/bin/env bun

// The real worker's reading of each log the requests name, one verdict line per request, in order,
// for a Python test holding many one-record logs to one adapter: {"name": <as requested>, "turns":
// [<Turn>...]} for a log read, {"name": ..., "refused": <the worker's words>} for one the worker
// refuses, a log it cannot read included, named by the OS error's kind and never its path, as the
// worker's own failure line names it; the run goes on where the worker ends, so one process answers
// for every log. Each log goes through the worker's own recordsOf, one request at a time. A request
// is one JSON line {"name": <text>, "path": <log>}; the command line is --log-format NAME
// <requests.jsonl>, the names the contract's log_format enum. The whole run is held to the spawn
// budget of tests/helpers/budget.ts: past it the run ends as a worker times out, one FailureLine on
// stderr naming the request in hand, kind timeout, exit 1.

import { SPAWN_BUDGET_MS } from "../../../../../tests/helpers/budget.ts";
import { turnSchema } from "../../../../gateway/generated/sessions.schema.ts";
import { type LogFormat, SessionError } from "../../../../gateway/src/sessions/adapter.mts";
import { readingOf, recordsOf } from "../../../../gateway/src/sessions/records.mts";
import type { FailureLine } from "../../../../gateway/src/shared/cli.mts";
import { readLines, writeRecord } from "../../../../gateway/src/shared/stream.mts";

/** The adapters the real worker takes, as the contract's log_format enum lists them. */
const FORMATS: readonly string[] = turnSchema.properties.log_format.enum;

/** When the run began, which the budget counts from. */
const STARTED = performance.now();

const [flag, logFormat, requests] = process.argv.slice(2);
if (
  flag !== "--log-format" ||
  logFormat === undefined ||
  !FORMATS.includes(logFormat) ||
  requests === undefined
) {
  console.error(`usage: verdicts.mts --log-format ${FORMATS.join("|")} <requests.jsonl>`);
  process.exit(2);
}

const reading = readingOf(logFormat as LogFormat);
let request = 0;
for await (const { text } of readLines(requests, new AbortController().signal)) {
  request += 1;
  const elapsed = Math.round(performance.now() - STARTED);
  if (elapsed > SPAWN_BUDGET_MS) {
    const report: FailureLine = {
      error: `past the budget of ${SPAWN_BUDGET_MS} ms after ${elapsed} ms, at request ${request}`,
      path: requests,
      kind: "timeout",
      request,
    };
    console.error(JSON.stringify(report));
    process.exit(1);
  }

  const { name, path } = JSON.parse(text) as { name: string; path: string };
  const turns: unknown[] = [];
  try {
    for await (const record of recordsOf([{ path }], false, reading)) turns.push(record);
  } catch (error) {
    if (!(error instanceof SessionError)) throw error;
    await writeRecord({ name, refused: error.message });
    continue;
  }

  await writeRecord({ name, turns });
}
