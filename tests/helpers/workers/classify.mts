#!/usr/bin/env bun
// A stand-in for scripts/classify.mts in the Python tests: no network, the answers read off the
// state. Each request is checked against the ClassifyRequest schema as the real worker checks it,
// and the flags are the real worker's. The state's texts, joined, decide the answers:
//   [<question name>]  that yes-or-no question answers 0.9, every other one 0.1
//   [refuse]           every question is refused
//   [retried]          the answer came on the second attempt: attempts 2
//   [<status>]         a status classify retries (429, 408, 5xx) answered on every attempt: a failed
//                      record, no answers, attempts --retries + 1. Any other status is refused as the
//                      real worker refuses it: one JSON line on stderr naming the line, exit 1
//   [<status> x<k>]    the same for the first k requests that carry this text, then answered. The
//                      count is kept under $STAND_IN_COUNTS, one file per text, across processes
//   [fail]             the run ends as on a refused request: one JSON line on stderr naming the
//                      request's line, exit 1
//   [crash]            the run dies: a plain line on stderr, exit 3
//   [crash x<k>]       the same for the first k requests that carry this text, then answered
//   [usage]            the run refuses as on a bad command line: a usage line on stderr, exit 2
// A status marker is read before [fail], so one request can spend its retries while a later one of
// the same turn is refused.
// The usage is made visible: input_tokens is the state's characters plus 1000 per image,
// output_tokens the question count.

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { classificationSchema, classifyRequestSchema } from "../../../generated/classify.schema.ts";
import { readLines } from "../../../scripts/shared/stream.mts";

const YES = 0.9;
const NO = 0.1;
const IMAGE_TOKENS = 1000;
const ROUTE = "POST /v1/decisions";
const STATUS_MARKER = /\[(\d{3})(?: x(\d+))?\]/;
const CRASH_MARKER = /\[crash(?: x(\d+))?\]/;

/** The statuses the real worker retries: 429, 408 and every 5xx. */
const RETRIED_STATUSES = new Set([408, 429]);

/** The real worker's grammar for a flag's seconds, scripts/classify.mts: digits with an optional decimal part, never an exponent or a sign. */
const SECONDS = /^\d+(?:\.\d+)?$/;

const AJV = new Ajv2020({ discriminator: true });
const validateRequest = AJV.compile<ClassifyRequest>(classifyRequestSchema);
const validateClassification = AJV.compile<Classification>(classificationSchema);

type ClassifyRequest = FromSchema<typeof classifyRequestSchema>;
type Classification = FromSchema<typeof classificationSchema>;
type Question = ClassifyRequest["questions"][number];
type Answer = Classification["answers"][string];

function fail(error: string, line: number): never {
  console.error(JSON.stringify({ error, path: "-", line }));
  process.exit(1);
}

/** Whether this request is among the first `limit` to carry `text`, counted across processes in a file of its own under $STAND_IN_COUNTS. */
function amongTheFirst(text: string, limit: number): boolean {
  const folder = process.env.STAND_IN_COUNTS;
  if (folder === undefined) {
    console.error("usage: a x<k> marker needs STAND_IN_COUNTS, a folder for the counts");
    process.exit(2);
  }

  const file = join(folder, createHash("sha256").update(text, "utf8").digest("hex").slice(0, 16));
  const seen = existsSync(file) ? Number(readFileSync(file, "utf8")) : 0;
  if (seen >= limit) return false;

  writeFileSync(file, String(seen + 1));
  return true;
}

/** The status the state asks the route to answer with for this request, or undefined. */
function statusOf(text: string): number | undefined {
  const match = STATUS_MARKER.exec(text);
  if (match === null) return undefined;
  if (match[2] !== undefined && !amongTheFirst(text, Number(match[2]))) return undefined;

  return Number(match[1]);
}

/** Whether the state asks this request's run to die. */
function crashes(text: string): boolean {
  const match = CRASH_MARKER.exec(text);
  if (match === null) return false;

  return match[1] === undefined || amongTheFirst(text, Number(match[1]));
}

function answerOf(question: Question, text: string): Answer {
  if (question.type !== "predicate" || text.includes("[refuse]")) return { type: "refusal" };

  const probability = text.includes(`[${question.name}]`) ? YES : NO;
  return { type: "predicate", probability, confidence: null };
}

function retried(status: number): boolean {
  return status >= 500 || RETRIED_STATUSES.has(status);
}

function failedRecord(status: number, model: string, retries: number): Classification {
  return {
    requested_model: model,
    model: null,
    backend: "decisions",
    calibrated: true,
    input_tokens: null,
    output_tokens: null,
    attempts: retries + 1,
    failure: { kind: "status", status, message: `${ROUTE}: ${status} status code (no body)` },
    answers: {},
  };
}

function recordOf(request: ClassifyRequest, text: string, model: string): Classification {
  const images = request.images ?? [];
  return {
    requested_model: model,
    model: `${model}-stand-in`,
    backend: "decisions",
    calibrated: true,
    input_tokens: text.length + IMAGE_TOKENS * images.length,
    output_tokens: request.questions.length,
    attempts: text.includes("[retried]") ? 2 : 1,
    failure: null,
    answers: Object.fromEntries(request.questions.map((q) => [q.name, answerOf(q, text)])),
  };
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: {
    model: { type: "string" },
    retries: { type: "string", default: "5" },
    backoff: { type: "string", default: "1" },
    "backoff-cap": { type: "string", default: "60" },
  },
  strict: true,
});
const model = values.model ?? "unset";
const retries = Number(values.retries);
for (const [flag, text] of [
  ["--backoff", values.backoff],
  ["--backoff-cap", values["backoff-cap"]],
] as const) {
  if (SECONDS.test(text)) continue;

  console.error(
    `error: option '${flag} <seconds>' argument '${text}' is invalid. a number of seconds, zero or more`,
  );
  process.exit(2);
}

let line = 0;
for await (const { text } of readLines("-", new AbortController().signal)) {
  line += 1;
  const request: unknown = JSON.parse(text);
  if (!validateRequest(request))
    fail(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`, line);

  const stateText = Object.values(request.state).join("\n");
  if (stateText.includes("[usage]")) {
    console.error("usage: the stand-in was asked for its usage\n  bun classify.mts --model <id>");
    process.exit(2);
  }

  if (crashes(stateText)) {
    console.error("the stand-in crashed");
    process.exit(3);
  }

  const status = statusOf(stateText);
  if (status !== undefined && !retried(status)) {
    fail(`${ROUTE}: ${status} status code (no body)`, line);
  }
  if (status === undefined && stateText.includes("[fail]")) {
    fail(`${ROUTE}: the stand-in was asked to fail`, line);
  }

  const record =
    status === undefined
      ? recordOf(request, stateText, model)
      : failedRecord(status, model, retries);
  if (!validateClassification(record)) {
    fail(`the record fails the schema: ${AJV.errorsText(validateClassification.errors)}`, line);
  }

  await Bun.write(Bun.stdout, `${JSON.stringify(record)}\n`);
}
