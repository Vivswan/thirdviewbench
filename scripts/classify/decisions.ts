// POST /v1/decisions, the route of a decision model: the request's questions go as they are, the
// state as one input_json part and each image as an input_image part, and the reply holds one typed
// answer per question with the model's calibrated probabilities, or its refusal of that question.

import type { APIError, default as OpenAI } from "openai";

import {
  type Answer,
  type Answered,
  answersOf,
  type Backend,
  ClassifyError,
  type ClassifyRequest,
  probabilitiesOf,
  type Question,
} from "./backend.ts";

// Copilot's /v1/decisions reports a body outside its schema under this code, worded as invalid JSON.
const SCHEMA_FAILURE_CODE = "invalid_request_body";

function body(
  request: ClassifyRequest,
  model: string,
  images: readonly string[],
): OpenAI.DecisionCreateParams {
  const content: OpenAI.DecisionInputPart[] = [{ type: "input_json", data: request.state }];
  for (const image_url of images) content.push({ type: "input_image", image_url });

  return {
    model,
    input: [{ role: "user", content }],
    questions: request.questions,
  };
}

function answerOf(answer: OpenAI.Decision["answers"][number], question: Question): Answer {
  if (answer.type === "refusal") return { type: "refusal" };

  if (answer.type !== question.type) {
    throw new ClassifyError(
      `decisions answered ${question.name} as a ${answer.type} question, not the ${question.type} asked`,
    );
  }

  if (answer.type === "predicate") {
    return { type: "predicate", probability: answer.probability, confidence: null };
  }

  if (answer.type !== "choice" || question.type !== "choice") {
    throw new ClassifyError(`decisions answered ${question.name} as a ${answer.type} question`);
  }

  const listed = new Map(answer.probabilities.map((p) => [String(p.value), p.probability]));
  return {
    type: "choice",
    choice: String(answer.choice),
    probabilities: probabilitiesOf(question, (cls) => listed.get(cls)),
    confidence: answer.confidence,
  };
}

function answers(reply: unknown, request: ClassifyRequest): Answered {
  // The reply as the SDK types it; the SDK checks the wire no more than this cast does.
  const response = reply as OpenAI.Decision;
  const byName = new Map(response.answers.map((answer) => [answer.name, answer]));
  const answered = answersOf(request, (question) => {
    const answer = byName.get(question.name);
    if (answer === undefined) {
      throw new ClassifyError(`decisions answered no question named ${question.name}`);
    }

    return answerOf(answer, question);
  });

  return {
    model: response.model,
    answers: answered,
    input_tokens: response.usage.input_tokens,
    output_tokens: response.usage.output_tokens,
  };
}

function explanation(error: APIError): string | undefined {
  if (error.code !== SCHEMA_FAILURE_CODE) return undefined;

  return `${error.message} (the route says this of a body outside its schema, not of malformed JSON)`;
}

/** The decisions route, whose probabilities are the model's calibrated estimates. */
export const decisions: Backend = {
  name: "decisions",
  route: "/v1/decisions",
  calibrated: true,
  body,
  answers,
  explanation,
};
