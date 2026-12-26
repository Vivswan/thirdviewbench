// POST /chat/completions, the route of any model the catalog does not name: the state and the
// questions go as one prompt and each image as an image_url part, and the reply is held to a JSON
// schema of one entry per question. The probabilities are the model's own words, so a choice's
// weights are scaled to sum to one.

import type { ValidateFunction } from "ajv";
import { Ajv2020 } from "ajv/dist/2020.js";
import type OpenAI from "openai";

import {
  type Answer,
  type Answered,
  type Answers,
  answersOf,
  type Backend,
  type ChoiceQuestion,
  ClassifyError,
  type ClassifyRequest,
  classesOf,
  probabilitiesOf,
  type Question,
} from "./backend.ts";

const PREDICATE_REPLY_SCHEMA = {
  type: "object",
  properties: { probability: { type: "number", minimum: 0, maximum: 1 } },
  required: ["probability"],
  additionalProperties: false,
};

const AJV = new Ajv2020();

// Ajv keeps every schema it compiles, so one validator per reply schema is kept here.
const REPLY_VALIDATORS = new Map<string, ValidateFunction<ChatReply>>();

interface ChatChoiceReply {
  readonly choice: string;
  readonly probabilities: Record<string, number>;
}

interface ChatPredicateReply {
  readonly probability: number;
}

/** The JSON object the model is asked to reply with: one entry per question name. */
type ChatReply = Record<string, ChatChoiceReply | ChatPredicateReply>;

/** The own property `key` of the reply's object, or undefined: a name the prototype also has, `constructor` say, never reads through to it. */
function own<T>(record: Record<string, T>, key: string): T | undefined {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}

function refused(request: ClassifyRequest): Answers {
  return answersOf(request, () => ({ type: "refusal" }));
}

/** The JSON Schema of a choice question's reply: the choice one of the classes, a non-negative number for every class, nothing else. */
function choiceReplySchema(question: ChoiceQuestion): Record<string, unknown> {
  const classes = classesOf(question);
  return {
    type: "object",
    properties: {
      choice: { type: "string", enum: classes },
      probabilities: {
        type: "object",
        properties: Object.fromEntries(classes.map((cls) => [cls, { type: "number", minimum: 0 }])),
        required: classes,
        additionalProperties: false,
      },
    },
    required: ["choice", "probabilities"],
    additionalProperties: false,
  };
}

/** The JSON Schema of the reply: one entry per question name, nothing else. */
function replySchema(request: ClassifyRequest): Record<string, unknown> {
  return {
    type: "object",
    properties: Object.fromEntries(
      request.questions.map((question) => [
        question.name,
        question.type === "choice" ? choiceReplySchema(question) : PREDICATE_REPLY_SCHEMA,
      ]),
    ),
    required: request.questions.map((question) => question.name),
    additionalProperties: false,
  };
}

function questionPrompt(question: Question): string[] {
  const lines = [`Question ${question.name}: ${question.instructions}`];
  if (question.type === "predicate") {
    lines.push("Answer yes or no, as the probability of yes.");
    return lines;
  }

  lines.push("Classes:");
  for (const { value, description } of question.choices) lines.push(`- ${value}: ${description}`);
  return lines;
}

function prompt(request: ClassifyRequest): string {
  return [
    "Answer every question about the state below.",
    "",
    ...request.questions.flatMap((question) => [...questionPrompt(question), ""]),
    "State:",
    ...Object.entries(request.state).map(([name, value]) => `${name}: ${value}`),
    "",
    'Reply with a JSON object keyed by question name: a choice question takes "choice", the class, and "probabilities", a probability for every class; a yes-or-no question takes "probability", the probability of yes.',
  ].join("\n");
}

function body(
  request: ClassifyRequest,
  model: string,
  images: readonly string[],
): OpenAI.ChatCompletionCreateParamsNonStreaming {
  const content: OpenAI.ChatCompletionContentPart[] = [{ type: "text", text: prompt(request) }];
  for (const url of images) content.push({ type: "image_url", image_url: { url } });

  return {
    model,
    messages: [{ role: "user", content }],
    response_format: {
      type: "json_schema",
      json_schema: { name: "classification", strict: true, schema: replySchema(request) },
    },
  };
}

function replyValidator(request: ClassifyRequest): ValidateFunction<ChatReply> {
  const schema = replySchema(request);
  const key = JSON.stringify(schema);
  const known = REPLY_VALIDATORS.get(key);
  if (known !== undefined) return known;

  const validate = AJV.compile<ChatReply>(schema);
  REPLY_VALIDATORS.set(key, validate);
  return validate;
}

/** The reply's JSON object, refused when the text is not JSON or does not fit the schema the model was given. */
function replyOf(text: string, request: ClassifyRequest): ChatReply {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new ClassifyError(`chat replied with text that is not JSON: ${text.slice(0, 80)}`);
  }

  const validateReply = replyValidator(request);
  if (!validateReply(parsed)) {
    throw new ClassifyError(
      `chat replied outside its schema: ${AJV.errorsText(validateReply.errors)}`,
    );
  }

  return parsed;
}

/** The probabilities scaled to sum to one, since a chat model's figures are its own words. */
function normalized(probabilities: Record<string, number>): Record<string, number> {
  const total = Object.values(probabilities).reduce((sum, p) => sum + p, 0);
  if (total === 0) throw new ClassifyError("chat gave every class a probability of zero");

  return Object.fromEntries(Object.entries(probabilities).map(([cls, p]) => [cls, p / total]));
}

function answerOf(entry: ChatReply[string], question: Question): Answer {
  if (question.type === "predicate") {
    if (!("probability" in entry)) {
      throw new ClassifyError(`chat gave no probability for ${question.name}`);
    }

    return { type: "predicate", probability: entry.probability, confidence: null };
  }

  if (!("choice" in entry)) throw new ClassifyError(`chat gave no choice for ${question.name}`);

  return {
    type: "choice",
    choice: entry.choice,
    probabilities: normalized(probabilitiesOf(question, (cls) => own(entry.probabilities, cls))),
    confidence: null,
  };
}

function answers(reply: unknown, request: ClassifyRequest): Answered {
  // The reply as the SDK types it; the SDK checks the wire no more than this cast does.
  const response = reply as OpenAI.ChatCompletion;
  const usage = {
    input_tokens: response.usage?.prompt_tokens ?? null,
    output_tokens: response.usage?.completion_tokens ?? null,
  };
  const message = response.choices[0]?.message;
  if (message === undefined) throw new ClassifyError("chat answered with no choices");
  if (message.refusal) return { model: response.model, answers: refused(request), ...usage };
  if (message.content === null) throw new ClassifyError("chat answered with no text");

  const entries = replyOf(message.content, request);
  const answered = answersOf(request, (question) => {
    const entry = own(entries, question.name);
    if (entry === undefined) {
      throw new ClassifyError(`chat answered no question named ${question.name}`);
    }

    return answerOf(entry, question);
  });

  return { model: response.model, answers: answered, ...usage };
}

/** The chat route, whose probabilities are the model's own words. */
export const chat: Backend = {
  name: "chat",
  route: "/chat/completions",
  calibrated: false,
  body,
  answers,
};
