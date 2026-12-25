#!/usr/bin/env bun
// A stand-in for a worker that a run must not call: the first request ends the run the way a worker
// fails, one JSON line on stderr and exit 1, so a test sees the call that should not have happened.

import { readLines } from "../../../scripts/shared/stream.mts";

for await (const { number } of readLines("-", new AbortController().signal)) {
  console.error(
    JSON.stringify({ error: "a worker was called where none may be", path: "-", line: number }),
  );
  process.exit(1);
}
