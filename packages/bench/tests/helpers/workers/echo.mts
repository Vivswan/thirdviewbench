#!/usr/bin/env bun
// A worker for the runner's tests: each stdin line comes back as {"line": n, "request": <it>}. Four
// requests end the run the ways a worker can end: {"fail": true} writes the one JSON line on stderr
// (its error padded by "pad" characters when asked, to overflow a pipe) and exits 1, {"quit": true}
// exits 0 unanswered, {"usage": true} prints a usage block and exits 2, {"cut": true} writes half
// its record's line, ending inside a two-byte character, and kills the process. {"malformed": true}
// writes a whole line holding a byte that is no UTF-8, which the runner refuses.

import type { FailureLine } from "../../../../gateway/src/shared/cli.mts";
import { readLines } from "../../../../gateway/src/shared/stream.mts";

/** The first byte of a two-byte UTF-8 character, which no strict decoder takes alone. */
const HALF_CHARACTER = new Uint8Array([0xc3]);

let line = 0;
for await (const { text } of readLines("-", new AbortController().signal)) {
  line += 1;
  const request = JSON.parse(text) as Record<string, unknown>;
  if (request.usage === true) {
    console.error("usage: the echo worker was asked for its usage block\n  bun echo.mts");
    process.exit(2);
  }

  if (request.quit === true) process.exit(0);
  if (request.cut === true) {
    await Bun.write(Bun.stdout, new Blob([`{"line": ${line}, "request": "`, HALF_CHARACTER]));
    process.kill(process.pid, "SIGKILL");
  }

  if (request.malformed === true) {
    const parts = [`{"line": ${line}, "request": "`, HALF_CHARACTER, '"}\n'];
    await Bun.write(Bun.stdout, new Blob(parts));
    continue;
  }

  if (request.fail === true) {
    const padding = "x".repeat(typeof request.pad === "number" ? request.pad : 0);
    const report: FailureLine = {
      error: `asked to fail${padding}`,
      path: "-",
      kind: "refused",
      line,
    };
    console.error(JSON.stringify(report));
    process.exit(1);
  }

  await Bun.write(Bun.stdout, `${JSON.stringify({ line, request })}\n`);
}
