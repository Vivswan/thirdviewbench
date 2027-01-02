// The codex adapter against its hand-written rollout, tests/data/sessions/codex/rollout.jsonl in and
// turns.jsonl out, tails.jsonl after them under --tail, against the rollout per status word under
// tests/data/sessions/codex/ends for the end each word of the roster reads to under --survey, and
// against rollouts written under a scratch directory of each case's own for what those cannot show:
// the refusals by line, place and kind, the harness's own blocks under the user's role, a subagent's
// log, the relay patterns file, the model a tail names, the derived ids. Every line is invented from
// the public schema, none recorded.

import { expect, setDefaultTimeout, test } from "bun:test";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { scratch } from "../../../tests/helpers/scratch.ts";
import { derivedTurnId } from "../src/sessions/adapter.mts";
import { readingOf, sessionRecords } from "../src/sessions/records.mts";
import { ILL_FORMED_RECORD, wellFormedJson } from "../src/shared/stream.mts";
import { run } from "./helpers/cli.ts";
import { call } from "./helpers/sessions.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "src/sessions.mts";
const ROLLOUT = "tests/data/sessions/codex/rollout.jsonl";
const TURNS = "tests/data/sessions/codex/turns.jsonl";
const TAILS = "tests/data/sessions/codex/tails.jsonl";
const ENDS = "tests/data/sessions/codex/ends";
const PATTERNS = "tests/data/sessions/relay-patterns.json";

const FORMAT = ["--log-format", "codex"];
const TAILED = [...FORMAT, "--tail"];
const SURVEYED = [...TAILED, "--survey"];
const PATTERNED = [...FORMAT, "--relay-patterns", PATTERNS];
const RULE = "2026-12-29.1";
const SESSION = "0c0c0c0c-0c0c-4c0c-8c0c-0c0c0c0c0c0c";
const MODEL = "example-model";
const TURN = "01010101-0101-4101-8101-010101010101";

const ROLLOUT_TEXT = readFileSync(join(ROOT, ROLLOUT), "utf8");
const ROLLOUT_SHA256 = createHash("sha256")
  .update(readFileSync(join(ROOT, ROLLOUT)))
  .digest("hex");
const TURNS_TEXT = readFileSync(join(ROOT, TURNS), "utf8");
const TAILS_TEXT = readFileSync(join(ROOT, TAILS), "utf8");
const PATTERNS_SHA256 = createHash("sha256")
  .update(readFileSync(join(ROOT, PATTERNS)))
  .digest("hex");

const NONE = { source: "none" };
const FILE = { source: "file", sha256: PATTERNS_SHA256 };

/** The line every run opens with, before any request: what the worker reads every log under. */
function readingLine(patterns: object): string {
  const line = {
    kind: "reading",
    reader_rule: RULE,
    log_format: "codex",
    relay_patterns: patterns,
  };

  return `${JSON.stringify(line)}\n`;
}

const READING_LINE = readingLine(NONE);
const PATTERNED_LINE = readingLine(FILE);

/** The moment the record at `line` of a scratch rollout carries: one second per line, so every turn has a timestamp of its own. */
function at(line: number): string {
  return `2026-01-03T10:00:${String(line).padStart(2, "0")}.000Z`;
}

/** One envelope of a rollout as Codex writes it: the moment, the ordinal (the line's position counted from 0, where the recorder's RolloutOrdinalState starts), the kind and the payload. */
function envelope(line: number, type: string, payload: unknown): string {
  return JSON.stringify({ timestamp: at(line), ordinal: line - 1, type, payload });
}

/** The session_meta line a rollout opens with, its source the CLI unless told otherwise. */
function meta(source: unknown = "cli", id: unknown = SESSION): string {
  return envelope(1, "session_meta", {
    id,
    timestamp: at(1),
    cwd: "/example/project",
    originator: "codex_cli_rs",
    cli_version: "0.180.0",
    instructions: null,
    source,
  });
}

/** A turn_context line naming `model`. */
function context(line: number, model: unknown = MODEL): string {
  return envelope(line, "turn_context", {
    turn_id: TURN,
    cwd: "/example/project",
    approval_policy: "on-request",
    sandbox_policy: { type: "workspace-write" },
    model,
    effort: "medium",
    summary: "auto",
  });
}

/** A response_item line holding `item`. */
function item(line: number, payload: unknown): string {
  return envelope(line, "response_item", payload);
}

/** A user message: its text as one input_text part, or the parts given. */
function user(line: number, content: unknown, role = "user"): string {
  const parts = typeof content === "string" ? [{ type: "input_text", text: content }] : content;

  return item(line, { type: "message", role, content: parts });
}

/** A reasoning item as the recorder writes it: its summary, an example encrypted body and no content key. */
function reasoning(line: number, summary: readonly object[]): string {
  return item(line, {
    type: "reasoning",
    id: "rs_01",
    summary,
    encrypted_content: "ZXhhbXBsZQ==",
    internal_chat_message_metadata_passthrough: null,
  });
}

/** An assistant message under `id` with one output_text part per text. */
function reply(line: number, id: string, ...texts: string[]): string {
  const content = texts.map((text) => ({ type: "output_text", text, annotations: [] }));

  return item(line, { type: "message", id, role: "assistant", status: "completed", content });
}

/** An assistant message of one text under `status`, a word of another API's as a rollout another client wrote may carry it. */
function statused(line: number, status: string): string {
  const content = [{ type: "output_text", text: "Reading it.", annotations: [] }];

  return item(line, { type: "message", id: "msg_01", role: "assistant", status, content });
}

/** An event_msg line, the UI's copy of what the response items hold. */
function event(line: number, payload: unknown): string {
  return envelope(line, "event_msg", payload);
}

/** A text block of an AI span, as the worker writes it. */
function text(written: string): object {
  return { kind: "text", text: written };
}

/** The tools called between two texts, as the worker writes them: each call as `call` spells it. */
function tools(...calls: object[]): object {
  return { kind: "tools", calls };
}

const SHELL = call("shell", { command: ["ls"] });

const READING = text("Reading it.");
const NOTED = text("Noted.");

/** One turn of the scratch session as the worker writes it, the log's path as <log> and the sha256 of its bytes as <sha256>; the uuid derived as the adapter derives it, over the key, the line and the text. */
function turnOut(
  index: number,
  line: number,
  turnText: string,
  before: object[] = [],
  after: object[] = [],
): string {
  const turn = {
    session_id: SESSION,
    path: "<log>",
    log_sha256: "<sha256>",
    turn_index: index,
    uuid: derivedTurnId(SESSION, line, turnText),
    timestamp: at(line),
    text: turnText,
    kind: "human",
    ai_before: before,
    ai_after: after,
    reader_rule: RULE,
    log_format: "codex",
    relay_patterns: NONE,
  };

  return `${JSON.stringify(turn)}\n`;
}

/** The scratch session's tail as the worker writes it under --tail. */
function tailOut(span: object[], model: string | null): string {
  const tail = {
    kind: "tail",
    session_id: SESSION,
    path: "<log>",
    span,
    model,
    reader_rule: RULE,
    log_format: "codex",
    relay_patterns: NONE,
  };

  return `${JSON.stringify(tail)}\n`;
}

/**
 * The scratch session's tail as the worker writes it under --tail --survey: the tail with its end
 * and the wordless count after its fields, the last reply's status when it has one, and the API's
 * reason for an incomplete output beside it when the reply carried one.
 */
function surveyTailOut(
  span: object[],
  model: string | null,
  end: string,
  wordless: number,
  stop?: string,
  reason?: string,
): string {
  const tail = {
    kind: "tail",
    session_id: SESSION,
    path: "<log>",
    span,
    model,
    reader_rule: RULE,
    log_format: "codex",
    relay_patterns: NONE,
    end,
    wordless,
    ...(stop === undefined ? {} : { stop_reason: stop }),
    ...(reason === undefined ? {} : { incomplete_reason: reason }),
  };

  return `${JSON.stringify(tail)}\n`;
}

/** A rollout of `lines`, each on a line of its own, ending in a newline. */
function rollout(...lines: string[]): string {
  return `${lines.join("\n")}\n`;
}

/** The rollout whose reader typed at line 3 and line 7 with `middle` between two replies at line 5, the records around the middle the same in every case. */
function around(middle: string): string {
  return rollout(
    meta(),
    context(2),
    user(3, "hi"),
    reply(4, "msg_01", "Reading it."),
    middle,
    reply(6, "msg_02", "Noted."),
    user(7, "again"),
  );
}

/** The two turns of `around` when the middle is no turn: one span between them, the same items on both. */
function twoTurns(): string {
  const span = [READING, NOTED];

  return turnOut(0, 3, "hi", [], span) + turnOut(1, 7, "again", span, []);
}

/** The three turns of `around` when the middle is the reader's own turn: each span its own. */
function threeTurns(middle: string): string {
  return (
    turnOut(0, 3, "hi", [], [READING]) +
    turnOut(1, 5, middle, [READING], [NOTED]) +
    turnOut(2, 7, "again", [NOTED], [])
  );
}

/** An expected stdout over the log written at `path` with the text `log`: its path for <log>, the sha256 of its bytes for <sha256>. */
function ofLog(out: string, path: string, log: string): string {
  const sha256 = createHash("sha256").update(log).digest("hex");

  return out.replaceAll("<log>", path).replaceAll("<sha256>", sha256);
}

/** One rollout read through one request, and what the Python side reads back, the log's path as <log> in stdout. */
interface LogCase {
  /** The fact the case pins, in the test's name. */
  readonly name: string;

  /** The rollout's text. */
  readonly log: string;

  /** The flags before the requests file, the adapter's alone unless the case needs more. */
  readonly args?: readonly string[];

  /** The exit code the run ends with. */
  readonly exitCode: number;

  /** What follows the reading line on stdout. */
  readonly stdout: string;

  /** The stderr line's error, the line naming the log and request 1, or nothing on stderr when absent. */
  readonly error?: string;
}

/** The pinned rollout's lines, for a case that moves one field of one of them. */
const PINNED_LINES = ROLLOUT_TEXT.split("\n");

/** A pinned line copied to `line` of a scratch rollout: its ordinal the new position's, the rest as the file spells it. */
function copiedTo(line: number, pinned: string): string {
  const record = JSON.parse(pinned) as Record<string, unknown>;

  return JSON.stringify({ ...record, ordinal: line - 1 });
}

/** A session_meta id outside the contract's uuid pattern, shaped as a stored path: it must never reach a printed line. */
const STORED_ID = "/example/stored-id";

/** The pinned rollout's session_meta line with its id replaced by STORED_ID. */
const STORED_META = (PINNED_LINES[0] ?? "").replaceAll(SESSION, STORED_ID);

/** A session_meta line without a source member, whose thread_source names a subagent, as a newer rollout spells a child agent's. */
const THREAD_SOURCE_META = envelope(1, "session_meta", {
  id: SESSION,
  timestamp: at(1),
  cwd: "/example/project",
  originator: "codex_cli_rs",
  cli_version: "0.180.0",
  thread_source: "subagent",
});

/** A function_call and its output, as the model calls a tool and the harness answers. */
const SHELL_CALL = {
  type: "function_call",
  name: "shell",
  arguments: '{"command":["ls"]}',
  call_id: "call_01",
};

/** The call's output record, as the harness answers it. */
const SHELL_OUTPUT = { type: "function_call_output", call_id: "call_01", output: "a.txt\n" };

/** One turn's usage as the recorder writes it, the cache write count beside the cached one. */
const USAGE = {
  input_tokens: 12,
  cached_input_tokens: 0,
  cache_write_input_tokens: 0,
  output_tokens: 3,
  reasoning_output_tokens: 0,
  total_tokens: 15,
};

/** A token_count event, the usage under both of its readings. */
const TOKEN_COUNT = {
  type: "token_count",
  info: { total_token_usage: USAGE, last_token_usage: USAGE, model_context_window: 272000 },
  rate_limits: null,
};

/** The records that are no turn and end no span, each at line 4 of a rollout whose two replies share one message id, so their texts join across it. */
const PASSED_OVER = [
  {
    name: "a developer message",
    record: user(
      4,
      "<permissions instructions>\nWrites stay under the workspace.\n</permissions instructions>",
      "developer",
    ),
  },
  { name: "a system message", record: user(4, "You are a coding agent.", "system") },
  {
    name: "a reasoning item",
    record: reasoning(4, [{ type: "summary_text", text: "Thinking." }]),
  },
  {
    name: "a compacted marker",
    record: envelope(4, "compacted", {
      message: "The reader said hi.",
      replacement_history: [],
      window_id: "0a0a0a0a-0a0a-4a0a-8a0a-0a0a0a0a0a0a",
      window_number: 1,
    }),
  },
  {
    name: "a token usage record",
    record: envelope(4, "token_usage_record", { total: { input_tokens: 1 } }),
  },
  {
    name: "a world_state line",
    record: envelope(4, "world_state", { cwd: "/example/project", files: ["a.txt"] }),
  },
  {
    name: "an additional_tools item",
    record: item(4, { type: "additional_tools", tools: ["shell", "apply_patch"] }),
  },
  {
    name: "an event_msg copy of the reader's words",
    record: event(4, { type: "user_message", message: "A copy the UI shows.", kind: "plain" }),
  },
  { name: "a turn_context", record: context(4) },
  { name: "a line of a kind unknown here", record: envelope(4, "future_kind", { anything: true }) },
];

/** Rollouts built from the records above, every id and text invented, none recorded from a session. */
const LOGS: readonly LogCase[] = [
  {
    name: "a session with the reader's turns, a tool call between texts as one item, a tool result, a reasoning item, the event copies and a line of an unknown kind skipped, the span the first turn's follow-up and the next turn's own",
    log: rollout(
      meta(),
      context(2),
      user(3, "hi"),
      event(4, { type: "user_message", message: "hi", kind: "plain" }),
      reasoning(5, []),
      item(6, SHELL_CALL),
      event(7, { type: "exec_command_begin", call_id: "call_01", command: ["ls"] }),
      item(8, SHELL_OUTPUT),
      reply(9, "msg_01", "Reading it."),
      event(10, { type: "agent_message", message: "Reading it." }),
      event(11, TOKEN_COUNT),
      envelope(12, "future_kind", { anything: true }),
      user(13, "again"),
    ),
    exitCode: 0,
    stdout:
      turnOut(0, 3, "hi", [], [tools(SHELL), READING]) +
      turnOut(1, 13, "again", [tools(SHELL), READING], []),
  },
  {
    name: "an assistant message's several text parts join by a line break, and a second message under the same id joins the block, where a tool result between them closes it",
    log: rollout(
      meta(),
      user(2, "hi"),
      reply(3, "msg_01", "One.", "Two."),
      reply(4, "msg_01", "Three."),
      item(5, SHELL_CALL),
      item(6, SHELL_OUTPUT),
      reply(7, "msg_01", "Four."),
      reply(8, "msg_01", "Five."),
    ),
    exitCode: 0,
    stdout: turnOut(
      0,
      2,
      "hi",
      [],
      [text("One.\nTwo.\nThree."), tools(SHELL), text("Four.\nFive.")],
    ),
  },
  {
    name: "a user message holding a harness block beside the reader's own words is no turn, as Codex itself reads such a message",
    log: around(
      user(5, [
        {
          type: "input_text",
          text: "<environment_context>\n  <cwd>/example/project</cwd>\n</environment_context>",
        },
        { type: "input_text", text: "Go on." },
      ]),
    ),
    exitCode: 0,
    stdout: twoTurns(),
  },
  {
    name: "a user message of an image part alone, or of whitespace, is no turn and ends no span",
    log: around(
      user(5, [{ type: "input_image", image_url: "data:image/png;base64,iVBORw0KGgo=" }]),
    ).replace(user(7, "again"), `${user(7, " \n ")}\n${user(8, "again")}`),
    exitCode: 0,
    stdout:
      turnOut(0, 3, "hi", [], [READING, NOTED]) + turnOut(1, 8, "again", [READING, NOTED], []),
  },
  {
    name: "a user message of two text parts joins them by a line break, the image part between them no part of the text",
    log: around(
      user(5, [
        { type: "input_text", text: "Describe" },
        { type: "input_image", image_url: "data:image/png;base64,iVBORw0KGgo=" },
        { type: "input_text", text: "this." },
      ]),
    ),
    exitCode: 0,
    stdout: threeTurns("Describe\nthis."),
  },
  {
    name: "a subagent's rollout, its session_meta source naming a subagent, yields no turn and no tail: its user messages are the parent's briefs",
    log: rollout(
      meta({ subagent: "review" }),
      context(2),
      user(3, "hi"),
      reply(4, "msg_01", "Reading it."),
    ),
    args: TAILED,
    exitCode: 0,
    stdout: "",
  },
  {
    name: "an event_msg user_message with no response_item beside it yields no turn: the event stream is the UI's copy, never the words the model was sent",
    log: rollout(
      meta(),
      context(2),
      event(3, { type: "user_message", message: "hi", kind: "plain" }),
      reply(4, "msg_01", "Reading it."),
    ),
    args: TAILED,
    exitCode: 0,
    stdout: tailOut([READING], MODEL),
  },
  {
    name: "the tail names the model of the latest turn_context before the last reply, and null when no turn_context came",
    log: rollout(
      meta(),
      user(2, "hi"),
      reply(3, "msg_01", "Reading it."),
      context(4, "other-model"),
      reply(5, "msg_02", "Noted."),
      context(6, "third-model"),
    ),
    args: TAILED,
    exitCode: 0,
    stdout: turnOut(0, 2, "hi", [], [READING, NOTED]) + tailOut([], "other-model"),
  },
  {
    name: "a tail with no turn_context at all names no model",
    log: rollout(meta(), user(2, "hi"), reply(3, "msg_01", "Reading it.")),
    args: TAILED,
    exitCode: 0,
    stdout: turnOut(0, 2, "hi", [], [READING]) + tailOut([], null),
  },
  {
    name: "under --survey a text last whose status is a word of the Claude Code roster, max_tokens, is a report with the word on the tail: a codex rollout is judged by codex's own table alone",
    log: rollout(meta(), context(2), user(3, "hi"), statused(4, "max_tokens")),
    args: SURVEYED,
    exitCode: 0,
    stdout:
      turnOut(0, 3, "hi", [], [READING]) + surveyTailOut([], MODEL, "report", 0, "max_tokens"),
  },
  {
    name: "under --survey a call last leaves the session open, its completed status deciding nothing",
    log: rollout(
      meta(),
      context(2),
      user(3, "hi"),
      item(4, { ...SHELL_CALL, status: "completed" }),
    ),
    args: SURVEYED,
    exitCode: 0,
    stdout:
      turnOut(0, 3, "hi", [], [tools(SHELL)]) + surveyTailOut([], MODEL, "open", 0, "completed"),
  },
  {
    name: "a relay patterns entry drops a codex turn it meets under the file, where under none the same turn is the reader's",
    log: around(user(5, "Relayed from another thread: the build is done.")),
    args: PATTERNED,
    exitCode: 0,
    stdout: twoTurns().replaceAll(JSON.stringify(NONE), JSON.stringify(FILE)),
  },
  {
    name: "the same relay under no patterns file is a turn",
    log: around(user(5, "Relayed from another thread: the build is done.")),
    exitCode: 0,
    stdout: threeTurns("Relayed from another thread: the build is done."),
  },
  {
    name: "a human turn whose envelope has no timestamp refuses the log by its turn, as the contract requires one",
    log: rollout(
      meta(),
      '{"ordinal":1,"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}}',
    ),
    exitCode: 1,
    stdout: "",
    error: `turn 0 of session 1: data must have required property 'timestamp'`,
  },
  {
    name: "a first record that is no session_meta line refuses the log whole by line and kind",
    log: rollout(context(1), user(2, "hi")),
    exitCode: 1,
    stdout: "",
    error: "line 1: not a session_meta line",
  },
  {
    name: "a session_meta whose payload is not an object",
    log: rollout(envelope(1, "session_meta", "meta"), user(2, "hi")),
    exitCode: 1,
    stdout: "",
    error: "line 1: session_meta: payload is not an object",
  },
  {
    name: "a session_meta whose id is not a string",
    log: rollout(meta("cli", 7), user(2, "hi")),
    exitCode: 1,
    stdout: "",
    error: "line 1: session_meta: id is not a string",
  },
  {
    name: "a response_item whose payload is not an object",
    log: rollout(meta(), envelope(2, "response_item", 7)),
    exitCode: 1,
    stdout: "",
    error: "line 2: response_item: payload is not an object",
  },
  {
    name: "a message whose role is not a string",
    log: rollout(meta(), item(2, { type: "message", role: 7, content: [] })),
    exitCode: 1,
    stdout: "",
    error: "line 2: message: role is not a string",
  },
  {
    name: "a user message whose content is not an array",
    log: rollout(
      meta(),
      user(2, "hi").replace('"content":[{"type":"input_text","text":"hi"}]', '"content":"hi"'),
    ),
    exitCode: 1,
    stdout: "",
    error: "line 2: message: content is not an array",
  },
  {
    name: "a content part that is not an object",
    log: rollout(meta(), user(2, ["hi"])),
    exitCode: 1,
    stdout: "",
    error: "line 2: message: content holds an element that is not an object",
  },
  {
    name: "a text part whose text is not a string, named by its position",
    log: rollout(
      meta(),
      user(2, [
        { type: "input_text", text: "hi" },
        { type: "input_text", text: 7 },
      ]),
    ),
    exitCode: 1,
    stdout: "",
    error: "line 2: message: part 2: text is not a string",
  },
  {
    name: "a function_call whose name is not a string",
    log: rollout(meta(), item(2, { ...SHELL_CALL, name: null })),
    exitCode: 1,
    stdout: "",
    error: "line 2: function_call: name is not a string",
  },
  {
    name: "a function_call whose arguments string opens with a space and holds a lone surrogate is refused by its turn: the tokens are read whatever whitespace stands before them",
    log: rollout(meta(), user(2, "hi"), item(3, { ...SHELL_CALL, arguments: ' {"k":"\\ud83d"}' })),
    exitCode: 1,
    stdout: "",
    error: `turn 0 of session 1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "a function_call whose arguments string is pretty-printed reads back as one line, the whitespace between its tokens dropped",
    log: rollout(
      meta(),
      user(2, "hi"),
      item(3, { ...SHELL_CALL, arguments: '{\n  "command": [\n    "ls"\n  ]\n}' }),
    ),
    exitCode: 0,
    stdout: turnOut(0, 2, "hi", [], [tools(SHELL)]),
  },
  {
    name: "a function_call whose arguments spell integer-like keys keeps the log's order, where a JS object would put them first",
    log: rollout(meta(), user(2, "hi"), item(3, { ...SHELL_CALL, arguments: '{"z":1,"10":2}' })),
    exitCode: 0,
    stdout: turnOut(0, 2, "hi", [], [tools(call("shell", { z: 1, "10": 2 }))]).replace(
      '{"10":2,"z":1}',
      '{"z":1,"10":2}',
    ),
  },
  {
    name: "a custom_tool_call without a name",
    log: rollout(meta(), item(2, { type: "custom_tool_call", input: "", call_id: "call_02" })),
    exitCode: 1,
    stdout: "",
    error: "line 2: custom_tool_call: name is not a string",
  },
  {
    name: "a turn_context whose payload is not an object",
    log: rollout(meta(), envelope(2, "turn_context", null)),
    exitCode: 1,
    stdout: "",
    error: "line 2: turn_context: payload is not an object",
  },
  {
    name: "a turn_context whose model is not a string",
    log: rollout(meta(), context(2, 7)),
    exitCode: 1,
    stdout: "",
    error: "line 2: turn_context: model is not a string",
  },
  {
    name: "a failure on line 3 leaves no turn of the log on stdout, the log refused whole",
    log: rollout(meta(), user(2, "hi"), context(3, 7)),
    exitCode: 1,
    stdout: "",
    error: "line 3: turn_context: model is not a string",
  },
  {
    name: "a session_meta whose id is outside the contract's uuid pattern refuses the log whole by line, field and kind before any turn, the id never printed: the pinned rollout's meta and first turn",
    log: rollout(STORED_META, copiedTo(2, PINNED_LINES[6] ?? "")),
    exitCode: 1,
    stdout: "",
    error: "line 1: session_meta: id is not a uuid",
  },
  {
    name: "the same id refuses the log before any tail: the pinned rollout's meta and first reply under --tail",
    log: rollout(STORED_META, copiedTo(2, PINNED_LINES[10] ?? "")),
    args: TAILED,
    exitCode: 1,
    stdout: "",
    error: "line 1: session_meta: id is not a uuid",
  },
  {
    name: "a first record that is the JSON literal null refuses the log by line and kind, never a crash",
    log: rollout("null", user(2, "hi")),
    exitCode: 1,
    stdout: "",
    error: "line 1: not a record",
  },
  {
    name: "a first record that is a JSON number refuses the log the same way",
    log: rollout("7", user(2, "hi")),
    exitCode: 1,
    stdout: "",
    error: "line 1: not a record",
  },
  {
    name: "a rollout whose session_meta carries no source but a thread_source naming a subagent is a child agent's: no turn and no tail",
    log: rollout(THREAD_SOURCE_META, context(2), user(3, "hi"), reply(4, "msg_01", "Reading it.")),
    args: TAILED,
    exitCode: 0,
    stdout: "",
  },
];

/** The blocks Codex writes under the user's role, by their opening markers: no turn of the reader's, and no end to the reply's span. Every body is invented. */
const HARNESS_BLOCKS = [
  {
    name: "the environment context",
    text: "<environment_context>\n  <cwd>/example/project</cwd>\n  <shell>zsh</shell>\n</environment_context>",
  },
  {
    name: "the user instructions under the legacy tag",
    text: "<user_instructions>\n\nKeep replies short.\n\n</user_instructions>",
  },
  {
    name: "the AGENTS.md instructions under the heading",
    text: "# AGENTS.md instructions for /example/project\n\n<INSTRUCTIONS>\nKeep replies short.\n</INSTRUCTIONS>\n",
  },
  {
    name: "a shell command the reader ran outside the model's turn",
    text: "<user_shell_command>\n$ git status\nOn branch main\n</user_shell_command>",
  },
  {
    name: "an interrupted turn's marker",
    text: "<turn_aborted>\nThe user interrupted the previous turn.\n</turn_aborted>",
  },
  {
    name: "a subagent's notification",
    text: "<subagent_notification>\nThe reviewer finished.\n</subagent_notification>",
  },
  {
    name: "a message board notification",
    text: "<agent_message_board_notification>\nA message arrived.\n</agent_message_board_notification>",
  },
  {
    name: "an internal context block",
    text: '<codex_internal_context source="user_goal">\nShip it.\n</codex_internal_context>',
  },
  { name: "the legacy goal context", text: "<goal_context>\nShip it.\n</goal_context>" },
  { name: "the recommended plugins", text: "<recommended_plugins>\nnone\n</recommended_plugins>" },
  {
    name: "an external context block",
    text: "<external_calendar>\nNo events today.\n</external_calendar>",
  },
  { name: "a skill's prompt", text: "<skill>\nname: example\n</skill>" },
  {
    name: "a hook's prompt",
    text: '<hook_prompt hook_run_id="hook-01">\nRun the tests.\n</hook_prompt>',
  },
  {
    name: "the open processes warning",
    text: "Warning: The maximum number of unified exec processes you can keep open is 10.",
  },
  {
    name: "the apply_patch warning",
    text: "Warning: apply_patch was requested via the shell tool. Use the apply_patch tool instead of exec_command.",
  },
  {
    name: "the flagged account warning",
    text: "Warning: Your account was flagged for potentially high-risk cyber activity.",
  },
  {
    name: "a compaction summary written in the user's place",
    text: "Another language model started to solve this problem and produced a summary of its thinking process. Use it.\nThe reader wants short replies.",
  },
  {
    name: "a block with spaces and a line break before its marker",
    text: "  \n<turn_aborted>\nInterrupted.\n</turn_aborted>",
  },
];

/** The reader's own words that come near a marker: kept as turns. */
const READER_TURNS = [
  {
    name: "a marker quoted mid-text",
    text: "Is <environment_context> something you add yourself?",
  },
  {
    name: "a warning in the reader's own words",
    text: "warning: the tests are slow, keep replies short",
  },
  {
    name: "the AGENTS.md heading's first words without the rest",
    text: "# AGENTS.md says to keep replies short, right?",
  },
  {
    name: "a tag whose name begins like a marker's",
    text: "<skills> is a folder here. What is in it?",
  },
];

test("the codex adapter and its test data drift apart silently: rollout.jsonl must still yield turns.jsonl, and under --tail tails.jsonl after it: the turns, the harness blocks, the event copies and the tool calls as pinned", async () => {
  const reading = readingOf("codex");
  const lines = ROLLOUT_TEXT.split("\n");
  const turns = sessionRecords(lines, ROLLOUT, false, ROLLOUT_SHA256, reading);
  const withTails = sessionRecords(lines, ROLLOUT, true, ROLLOUT_SHA256, reading);

  expect(turns.map((turn) => `${wellFormedJson(turn)}\n`).join("")).toBe(TURNS_TEXT);
  expect(withTails.map((record) => `${wellFormedJson(record)}\n`).join("")).toBe(
    TURNS_TEXT + TAILS_TEXT,
  );
  expect(await run(SCRIPT, TAILED, { stdin: `${JSON.stringify({ path: ROLLOUT })}\n` })).toEqual({
    exitCode: 0,
    stdout: READING_LINE + TURNS_TEXT + TAILS_TEXT,
    stderr: "",
  });
});

test("the pinned turns hold under the test data's patterns file, whose entries the rollout never meets: the field naming the file moves, nothing else", async () => {
  expect(await run(SCRIPT, PATTERNED, { stdin: `${JSON.stringify({ path: ROLLOUT })}\n` })).toEqual(
    {
      exitCode: 0,
      stdout: (PATTERNED_LINE + TURNS_TEXT).replaceAll(JSON.stringify(NONE), JSON.stringify(FILE)),
      stderr: "",
    },
  );
});

for (const { name, log, args, exitCode, stdout, error } of LOGS) {
  test(name, async () => {
    using own = scratch("sessions-codex");
    const path = join(own.path, "rollout.jsonl");
    writeFileSync(path, log);
    const flags = args ?? FORMAT;
    const opened = flags === PATTERNED ? PATTERNED_LINE : READING_LINE;

    expect(await run(SCRIPT, flags, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      exitCode,
      stdout: opened + ofLog(stdout, path, log),
      stderr:
        error === undefined
          ? ""
          : `${JSON.stringify({ error, path: "-", kind: "refused", request: 1 })}\n`,
    });
  });
}

/**
 * One rollout of tests/data/sessions/codex/ends, named for the status word on its last reply, and
 * the tail the worker writes for it under --survey: the end the roster reads the word to, the word,
 * and the API's reason for an incomplete output beside it where the rollout carries one.
 */
interface Ending {
  readonly name: string;
  readonly file: string;
  readonly end: string;
  readonly stop?: string;
  readonly reason?: string;
}

/** The roster's words and the words beside them, each through its own hand-written rollout: the table's rows, the two statuses that are never a final state, a word of no table, and a reply without a status. */
const ENDINGS: readonly Ending[] = [
  {
    name: "completed, the shape deciding: a report",
    file: "completed",
    end: "report",
    stop: "completed",
  },
  {
    name: "incomplete, the API's status of an output cut short: a report cut",
    file: "incomplete",
    end: "report_cut",
    stop: "incomplete",
  },
  {
    name: "incomplete with incomplete_details.reason, the API's word for why: the reason on the tail beside the word",
    file: "incomplete-with-reason",
    end: "report_cut",
    stop: "incomplete",
    reason: "max_output_tokens",
  },
  {
    name: "failed, a response that did not complete: a report discarded",
    file: "failed",
    end: "report_discarded",
    stop: "failed",
  },
  {
    name: "cancelled, the same: a report discarded",
    file: "cancelled",
    end: "report_discarded",
    stop: "cancelled",
  },
  {
    name: "in_progress, never a final state and in neither list: a report with the word on the tail",
    file: "in_progress",
    end: "report",
    stop: "in_progress",
  },
  {
    name: "queued, never a final state either: a report with the word on the tail",
    file: "queued",
    end: "report",
    stop: "queued",
  },
  {
    name: "paused, a word of no table: a report with the word on the tail, for the survey to count by the word",
    file: "paused",
    end: "report",
    stop: "paused",
  },
  {
    name: "absent: a report without a stop reason",
    file: "no-status",
    end: "report_without_stop_reason",
  },
];

for (const { name, file, end, stop, reason } of ENDINGS) {
  test(`under --survey a text last whose status is ${name}: ${ENDS}/${file}.jsonl`, async () => {
    const path = `${ENDS}/${file}.jsonl`;
    const log = readFileSync(join(ROOT, path), "utf8");
    const expected =
      turnOut(0, 3, "hi", [], [READING]) + surveyTailOut([], MODEL, end, 0, stop, reason);

    expect(await run(SCRIPT, SURVEYED, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + ofLog(expected, path, log),
      stderr: "",
    });
  });
}

/** An incomplete_details.reason outside the contract's word form, shaped as a stored path: it must never reach a printed line. */
const STORED_REASON = "/example/stored-reason";

test("under --survey an incomplete_details.reason outside the contract's word form refuses the log at its tail by the session's position and the field, the value in no line and none of the log's records written", async () => {
  using own = scratch("sessions-codex");
  const path = join(own.path, "rollout.jsonl");
  const reasoned = readFileSync(join(ROOT, ENDS, "incomplete-with-reason.jsonl"), "utf8");
  const log = reasoned.replace('"reason":"max_output_tokens"', `"reason":"${STORED_REASON}"`);
  expect(log).toContain(STORED_REASON);
  writeFileSync(path, log);
  const error =
    'tail of session 1: data/incomplete_reason must match pattern "^[a-z][a-z0-9_]*$", data/incomplete_reason must be null, data/incomplete_reason must match a schema in anyOf';

  const result = await run(SCRIPT, SURVEYED, { stdin: `${JSON.stringify({ path })}\n` });

  expect(result).toEqual({
    exitCode: 1,
    stdout: READING_LINE,
    stderr: `${JSON.stringify({ error, path: "-", kind: "refused", request: 1 })}\n`,
  });
  expect(result.stdout + result.stderr).not.toContain(STORED_REASON);
});

for (const { name, text: block } of HARNESS_BLOCKS) {
  test(`a block the harness writes under the user's role is no turn of the reader's and does not end the reply's span, where a plain turn in its place is one and does: ${name}`, async () => {
    using own = scratch("sessions-codex");
    const blocked = join(own.path, "blocked.jsonl");
    const plain = join(own.path, "plain.jsonl");
    writeFileSync(blocked, around(user(5, block)));
    writeFileSync(plain, around(user(5, "Go on.")));

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: blocked })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + ofLog(twoTurns(), blocked, around(user(5, block))),
      stderr: "",
    });
    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: plain })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + ofLog(threeTurns("Go on."), plain, around(user(5, "Go on."))),
      stderr: "",
    });
  });
}

for (const { name, text: words } of READER_TURNS) {
  test(`the reader's own words near a marker stay a turn: ${name}`, async () => {
    using own = scratch("sessions-codex");
    const path = join(own.path, "rollout.jsonl");
    writeFileSync(path, around(user(5, words)));

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + ofLog(threeTurns(words), path, around(user(5, words))),
      stderr: "",
    });
  });
}

/** A rollout whose two replies share one message id with `between` at line 4: the texts join into one block across a record passed over, and split where the record ends the reply. */
function joinedAcross(between: string): string {
  return rollout(
    meta(),
    user(2, "hi"),
    reply(3, "msg_01", "One."),
    between,
    reply(5, "msg_01", "Two."),
  );
}

for (const { name, record } of PASSED_OVER) {
  test(`a record passed over is no turn and ends no span: the texts of two replies under one id join across it, where a tool's output between them splits them: ${name}`, async () => {
    using own = scratch("sessions-codex");
    const across = join(own.path, "across.jsonl");
    const split = join(own.path, "split.jsonl");
    writeFileSync(across, joinedAcross(record));
    writeFileSync(split, joinedAcross(item(4, SHELL_OUTPUT)));

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: across })}\n` })).toEqual({
      exitCode: 0,
      stdout:
        READING_LINE +
        ofLog(turnOut(0, 2, "hi", [], [text("One.\nTwo.")]), across, joinedAcross(record)),
      stderr: "",
    });
    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: split })}\n` })).toEqual({
      exitCode: 0,
      stdout:
        READING_LINE +
        ofLog(
          turnOut(0, 2, "hi", [], [text("One."), text("Two.")]),
          split,
          joinedAcross(item(4, SHELL_OUTPUT)),
        ),
      stderr: "",
    });
  });
}

test("a codex turn's derived uuid is the same on every read and in a copy under another name, unchanged when the log grows, and the session key is the session_meta's id, never the file's name", async () => {
  using own = scratch("sessions-codex");
  const first = join(own.path, "rollout-2026-01-03T09-00-00-example.jsonl");
  const copy = join(own.path, "copy.jsonl");
  const grown = join(own.path, "grown.jsonl");
  writeFileSync(first, ROLLOUT_TEXT);
  writeFileSync(copy, ROLLOUT_TEXT);
  writeFileSync(grown, `${ROLLOUT_TEXT}${user(48, "And one more.")}\n`);
  const idsOf = async (path: string): Promise<string[]> => {
    const { stdout } = await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path })}\n` });

    return stdout
      .split("\n")
      .filter((line) => line !== "" && !line.startsWith('{"kind":"reading"'))
      .map((line) => JSON.parse(line) as { uuid: string; session_id: string })
      .map((turn) => `${turn.session_id} ${turn.uuid}`);
  };

  const [once, again, copied, longer] = await Promise.all([
    idsOf(first),
    idsOf(first),
    idsOf(copy),
    idsOf(grown),
  ]);

  expect(once).toHaveLength(4);
  expect(once.every((id) => id.startsWith(`${SESSION} `))).toBe(true);
  expect(again).toEqual(once);
  expect(copied).toEqual(once);
  expect(longer.slice(0, 4)).toEqual(once);
  expect(longer).toHaveLength(5);
});
