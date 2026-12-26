#!/usr/bin/env bun
// A stand-in for scripts/render.mts in the Python tests: no browser, no PNG written. Each request is
// checked against the RenderRequest schema as the real worker checks it. The --out folder is made
// as the real worker makes it, refused as the real one refuses it (one JSON line naming no reply,
// exit 1), and the record names the two PNG paths under it as the real one would, with the page's
// height read off the text: 100 px per line, the first screen at least.

import { createHash } from "node:crypto";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { renderRequestSchema, renderSchema } from "../../../generated/render.schema.ts";
import { readLines } from "../../../scripts/shared/stream.mts";

const WIDTH = 720;
const FIRST_SCREEN_HEIGHT = 900;
const LINE_HEIGHT = 100;

const AJV = new Ajv2020();
const validateRequest = AJV.compile<RenderRequest>(renderRequestSchema);
const validateRender = AJV.compile<Render>(renderSchema);

type RenderRequest = FromSchema<typeof renderRequestSchema>;
type Render = FromSchema<typeof renderSchema>;

function fail(error: string): never {
  console.error(JSON.stringify({ error, path: "-" }));
  process.exit(1);
}

function recordOf(text: string, out: string): Render {
  const textHash = createHash("sha256").update(text, "utf8").digest("hex");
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
    settings_hash: "stand-in",
  };
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: { out: { type: "string" }, force: { type: "boolean", default: false } },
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
  if (!validateRequest(request)) fail(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`);

  const record = recordOf(request.text, values.out);
  if (!validateRender(record)) fail(`line ${line}: ${AJV.errorsText(validateRender.errors)}`);

  await Bun.write(Bun.stdout, `${JSON.stringify(record)}\n`);
}
