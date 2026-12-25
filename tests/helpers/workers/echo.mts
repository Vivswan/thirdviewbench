#!/usr/bin/env bun
// A worker for the runner's tests: each stdin line comes back as {"line": n, "request": <it>}. Three
// requests end the run the ways a worker can end: {"fail": true} writes the one JSON line on stderr
// (padded by "pad" characters when asked, to overflow a pipe) and exits 1, {"quit": true} exits 0
// unanswered, {"usage": true} prints a usage block and exits 2.

import { readLines } from "../../../scripts/shared/stream.mts";

let line = 0;
for await (const { text } of readLines("-", new AbortController().signal)) {
  line += 1;
  const request = JSON.parse(text) as Record<string, unknown>;
  if (request.usage === true) {
    console.error("usage: the echo worker was asked for its usage block\n  bun echo.mts");
    process.exit(2);
  }

  if (request.quit === true) process.exit(0);
  if (request.fail === true) {
    const padding = "x".repeat(typeof request.pad === "number" ? request.pad : 0);
    console.error(JSON.stringify({ error: "asked to fail", path: "-", line, padding }));
    process.exit(1);
  }

  await Bun.write(Bun.stdout, `${JSON.stringify({ line, request })}\n`);
}
