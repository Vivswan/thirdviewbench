#!/usr/bin/env bun
// A stand-in for scripts/classify.mts in the Python tests: no network, the answers read off the
// state. Each request is checked against the ClassifyRequest schema as the real worker checks it.
// The state's texts, joined, decide the answers:
//   [<question name>]  that yes-or-no question answers 0.9, every other one 0.1
//   [refuse]           every question is refused
//   [fail]             the run ends as on a route error: one JSON line on stderr naming the
//                      request's line, exit 1
// The usage is made visible: input_tokens is the state's characters plus 1000 per image,
// output_tokens the question count.

import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { classificationSchema, classifyRequestSchema } from "../../../generated/classify.schema.ts";
import { readLines } from "../../../scripts/shared/stream.mts";

const YES = 0.9;
const NO = 0.1;
const IMAGE_TOKENS = 1000;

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

function answerOf(question: Question, text: string): Answer {
  if (question.type !== "predicate" || text.includes("[refuse]")) return { type: "refusal" };

  const probability = text.includes(`[${question.name}]`) ? YES : NO;
  return { type: "predicate", probability, confidence: null };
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
    attempts: 1,
    failure: null,
    answers: Object.fromEntries(request.questions.map((q) => [q.name, answerOf(q, text)])),
  };
}

const { values } = parseArgs({
  args: process.argv.slice(2),
  options: { model: { type: "string" } },
  strict: true,
});
const model = values.model ?? "unset";

let line = 0;
for await (const { text } of readLines("-", new AbortController().signal)) {
  line += 1;
  const request: unknown = JSON.parse(text);
  if (!validateRequest(request))
    fail(`line ${line}: ${AJV.errorsText(validateRequest.errors)}`, line);

  const stateText = Object.values(request.state).join("\n");
  if (stateText.includes("[fail]"))
    fail("POST /v1/decisions: the stand-in was asked to fail", line);

  const record = recordOf(request, stateText, model);
  if (!validateClassification(record)) {
    fail(`the record fails the schema: ${AJV.errorsText(validateClassification.errors)}`, line);
  }

  await Bun.write(Bun.stdout, `${JSON.stringify(record)}\n`);
}
