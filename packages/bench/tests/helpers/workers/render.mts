#!/usr/bin/env bun
// A stand-in for packages/gateway/src/render.mts in the Python tests: no browser, the two PNG files empty and the
// record beside them, as the real worker leaves a reply's three files, the text_hash of each render
// appended to $STAND_IN_COUNTS/renders.jsonl when the folder is set. Each request is
// checked against the RenderRequest schema as the real worker checks it. The --out folder is made
// as the real worker makes it, refused as the real one refuses it (one JSON line naming no reply,
// exit 1), and the record names the two PNG paths under it as the real one would, with the page's
// height read off the text: 100 px per line, the first screen at least. The reply's text decides
// the one failure a reply can meet here:
//   [timeout]       the run ends as on a screenshot that timed out: one JSON line on stderr naming
//                   the reply's text_hash, kind timeout, exit 1
//   [timeout x<k>]  the same for the first k requests that carry this text, then answered. The
//                   count is kept under $STAND_IN_COUNTS, one file per marker and text, across
//                   processes
// --window is taken as the real worker takes it and changes nothing here: the records come in
// order whatever the window, and no reply takes time.

import { createHash } from "node:crypto";
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { renderRequestSchema, renderSchema } from "../../../../gateway/generated/render.schema.ts";
import type { FailureLine } from "../../../../gateway/src/shared/cli.mts";
import { readLines } from "../../../../gateway/src/shared/stream.mts";
import { firing } from "./counts.ts";

const WIDTH = 720;
const FIRST_SCREEN_HEIGHT = 900;
const LINE_HEIGHT = 100;
const TIMEOUT_MARKER = /\[timeout(?: x(?<count>\d+))?\]/;
const COUNTS = process.env.STAND_IN_COUNTS;

const AJV = new Ajv2020();
const validateRequest = AJV.compile<RenderRequest>(renderRequestSchema);
const validateRender = AJV.compile<Render>(renderSchema);

type RenderRequest = FromSchema<typeof renderRequestSchema>;
type Render = FromSchema<typeof renderSchema>;

function fail(error: string, line?: number): never {
  const report: FailureLine = { error, path: "-", kind: "refused", line };
  console.error(JSON.stringify(report));
  process.exit(1);
}

/** The run's end on a screenshot that timed out on the reply, worded as the real worker words Playwright's first line. */
function timeOut(textHash: string, line: number): never {
  const error = `reply ${textHash}: page.screenshot: Timeout 30000ms exceeded.`;
  const report: FailureLine = {
    error,
    path: "-",
    kind: "timeout",
    line,
    text_hash: textHash,
  };
  console.error(JSON.stringify(report));
  process.exit(1);
}

function textHashOf(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function recordOf(text: string, out: string): Render {
  const textHash = textHashOf(text);
  return {
    text_hash: textHash,
    full_page: join(out, `${textHash}-full.png`),
    first_screen: join(out, `${textHash}-first.png`),
    width: WIDTH,
    first_screen_height: FIRST_SCREEN_HEIGHT,
    page_height: Math.max(FIRST_SCREEN_HEIGHT, LINE_HEIGHT * text.split("\n").length),
    theme: "light",
    renderer: "streamdown",
    renderer_version: "0.0.0",
    browser: "chromium stand-in",
    settings_hash: "d6051828bcfb0d71b36b47bae7a08a68b33db611fe7209eda303167ed78d21fe",
  };
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: {
    out: { type: "string" },
    force: { type: "boolean", default: false },
    window: { type: "string", default: "1" },
  },
  strict: true,
});
if (values.out === undefined) fail("--out <dir> is required");
try {
  mkdirSync(values.out, { recursive: true });
} catch (error) {
  const code = error instanceof Error && "code" in error ? String(error.code) : "unknown";
  fail(`${code}: cannot write under --out`);
}

let line = 0;
for await (const { text } of readLines("-", new AbortController().signal)) {
  line += 1;
  const request: unknown = JSON.parse(text);
  if (!validateRequest(request)) {
    fail(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`, line);
  }
  if (firing(TIMEOUT_MARKER, request.text) !== undefined) timeOut(textHashOf(request.text), line);

  const record = recordOf(request.text, values.out);
  if (!validateRender(record)) fail(`line ${line}: ${AJV.errorsText(validateRender.errors)}`, line);
  writeFileSync(record.full_page, "");
  writeFileSync(record.first_screen, "");
  writeFileSync(join(values.out, `${record.text_hash}.json`), `${JSON.stringify(record)}\n`);
  if (COUNTS !== undefined) appendFileSync(join(COUNTS, "renders.jsonl"), `${record.text_hash}\n`);

  await Bun.write(Bun.stdout, `${JSON.stringify(record)}\n`);
}
