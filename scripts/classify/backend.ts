// What a backend of the classify script is: one route of the Copilot API, behind the request and
// record contract of src/thirdviewbench/contracts/classify.py, read here through
// generated/classify.schema.ts. A backend turns a request into the body its route takes and the
// route's reply into one answer per question; classify.mts posts the one and checks the other into
// the record, and catalog.ts beside this file says which model id reaches which backend.

import type { FromSchema } from "json-schema-to-ts";
import type { APIError } from "openai";

import type {
  classificationSchema,
  classifyRequestSchema,
} from "../../generated/classify.schema.ts";

/** One request, the shape generated/classify.schema.ts declares. */
export type ClassifyRequest = FromSchema<typeof classifyRequestSchema>;

/** One record written, the shape generated/classify.schema.ts declares. */
export type Classification = FromSchema<typeof classificationSchema>;

/** One question of a request: a choice over classes, or a yes-or-no. */
export type Question = ClassifyRequest["questions"][number];

/** A question answered with one of its classes and a probability per class. */
export type ChoiceQuestion = Extract<Question, { type: "choice" }>;

/** One answer of a record: a choice, the probability of yes, or a refusal. */
export type Answer = Classification["answers"][string];

/** The answers of a record, keyed by question name. */
export type Answers = Record<string, Answer>;

/** What a route answers, before the request's own fields complete the record. */
export interface Answered extends Pick<Classification, "input_tokens" | "output_tokens"> {
  readonly model: string;
  readonly answers: Answers;
}

/**
 * One route of the Copilot API: the body it is sent for a request, and the answers read from its
 * reply. The wire shapes are the backend's own, built and read as the SDK types them; the entry
 * posts the body and hands back the reply without reading either.
 */
export interface Backend {
  /** The `backend` the record names. */
  readonly name: Classification["backend"];

  /** The route under the gateway's host, posted to and named in an error. */
  readonly route: string;

  /** Whether the probabilities are the model's calibrated estimates, or its own words. */
  readonly calibrated: boolean;

  /** The body posted to the route for `request`, its images as PNG data URLs. */
  body(request: ClassifyRequest, model: string, images: readonly string[]): object;

  /** The reply read into one answer per question of `request`; a ClassifyError says what the reply lacks, and the entry reports any other throw as an answer outside the route's shape. */
  answers(reply: unknown, request: ClassifyRequest): Answered;

  /** The route's own reading of an error, where the message it sends misleads; undefined where the message stands. */
  explanation?(error: APIError): string | undefined;
}

/** A failure the command reports as one JSON line on stderr, naming the 1-based request it failed on when it failed on one. */
export class ClassifyError extends Error {
  constructor(
    message: string,
    readonly line: number | null = null,
  ) {
    super(message);
  }
}

/** The question's class values, in the order offered. */
export function classesOf(question: ChoiceQuestion): string[] {
  return question.choices.map((choice) => choice.value);
}

/** One probability per class of the question, each read through `listed`; a class the answer leaves out is refused. */
export function probabilitiesOf(
  question: ChoiceQuestion,
  listed: (cls: string) => number | undefined,
): Record<string, number> {
  return Object.fromEntries(
    classesOf(question).map((cls) => {
      const probability = listed(cls);
      if (probability === undefined) {
        throw new ClassifyError(
          `the answer to ${question.name} lists no probability for the class ${cls}`,
        );
      }

      return [cls, probability];
    }),
  );
}

/** One answer per question of `request`, keyed by the question's name. */
export function answersOf(
  request: ClassifyRequest,
  answerFor: (question: Question) => Answer,
): Answers {
  return Object.fromEntries(
    request.questions.map((question) => [question.name, answerFor(question)]),
  );
}
