// The codex adapter: Codex CLI's rollout files, one session per file under
// ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<uuid>.jsonl, read against the public source of
// openai/codex at rust-v0.180.0, commit cc8ab2ea5654c15673ca3095fee461c88429a0c3: the envelope and
// the kinds in codex-rs/history/src, the response items and their parts in
// codex-rs/protocol/src/models.rs, what the recorder persists in codex-rs/rollout/src/policy.rs,
// and the blocks the harness writes under the user's role in codex-rs/core/src/context/. Every
// line is an envelope {"timestamp", "type", "payload"}, the kind under type in snake_case. The
// session is the first line's session_meta id, never the file's name. The reader's words are the
// response_item messages of role user, their text parts joined, and the model's the response_item
// messages of role assistant: the response items are what the model was sent and answered with,
// where an event_msg is the UI's copy of the same words, written under some history modes and not
// others, so no event_msg yields a turn and each turn counts once. A function_call or
// custom_tool_call is a tool call by its name, a local_shell_call, web_search_call, tool_search_call
// or image_generation_call one by its type; a call's output is a tool result, which ends the open
// reply and is no turn. A reasoning item, a developer or system message, a compacted marker, a
// turn_context and a line of a kind unknown here yield no turn and end no span, so a kind Codex
// adds breaks no audit; a known kind with a malformed payload refuses the log by line, place and
// kind. The model a reply names is the latest turn_context's before it, where Codex writes it. A
// session_meta whose source or thread_source names a subagent is a child agent's log, whose user
// messages are the parent's briefs: no record of it belongs to a session, as a sidechain record
// under claude-code. The session_meta id is held to the contract's uuid form here, so an id the
// log spells otherwise refuses the log by line, field and kind and reaches no printed line.
// A rollout has no stop-reason field: a response item's status, the Responses API's status as the
// item carries it, is read as the log spells it for the session's end alone, against the roster of
// contracts/codex.py under generated/, and no word is synthesized here: completed leaves the
// reply's shape deciding; incomplete reads a closing text as cut and failed or cancelled as
// discarded, the roster's rows; in_progress, queued, any other status and no status leave the
// shape deciding, and a status goes on the tail by the word, where the survey counts one the
// roster lists under neither reading. Beside the status an item may carry incomplete_details, the
// API's reason for an incomplete output, read as a word onto the tail where the status is.
// The harness's own blocks under the user's role are Codex's contextual user fragments, in this
// table by their opening markers; a message with one such part is no turn, as Codex reads it. The
// orchestrator's strings are no table's: they come from --relay-patterns.

import { codexMarkers as MARKERS } from "../../generated/codex.schema.ts";
import {
  type Adapter,
  type Arguments,
  type Block,
  type Contradicting,
  contradictingOf,
  derivedTurnId,
  type Entry,
  isSessionId,
  type Keyed,
  type Placed,
  type Reply,
  SessionError,
  type Stop,
  stopOf,
  textOf,
  uuidText,
} from "./adapter.mts";
import { argumentsAt, writtenString } from "./arguments.mts";

/** How a block the harness writes under the user's role opens: the type markers of codex-rs/core/src/context/, the legacy tag of the user instructions, three warnings older rollouts wrote as user messages, and the compaction summary's first sentence. */
const HARNESS_OPENINGS = [
  "<environment_context>",
  "<user_instructions>",
  "# AGENTS.md instructions",
  "<user_shell_command>",
  "<turn_aborted>",
  "<subagent_notification>",
  "<agent_message_board_notification>",
  "<codex_internal_context",
  "<goal_context>",
  "<recommended_plugins>",
  "<external_",
  "<skill>",
  "<hook_prompt",
  "Warning: The maximum number of unified exec processes you can keep open is",
  "Warning: apply_patch was requested via ",
  "Warning: Your account was flagged for potentially high-risk cyber activity",
  "Another language model started to solve this problem and produced a summary of its thinking process.",
];

/** The call items named by their name field. */
const NAMED_CALLS = new Set(["function_call", "custom_tool_call"]);

/** The call items of the model's built-in tools, named by their type. */
const BUILT_IN_CALLS = new Set([
  "local_shell_call",
  "web_search_call",
  "tool_search_call",
  "image_generation_call",
]);

/** The items that carry a tool's result back. */
const CALL_OUTPUTS = new Set([
  "function_call_output",
  "custom_tool_call_output",
  "tool_search_output",
]);

/** The parts of a message that carry words. */
const TEXT_PARTS = new Set(["input_text", "output_text"]);

/** The item statuses under which a closing text is no report, each by the end it reads to, the roster's own table. */
const CONTRADICTING: Contradicting = contradictingOf(MARKERS.stop_reasons);

/** The member of a session_meta's source that names a subagent's log. */
const SUBAGENT_SOURCE = "subagent";

/** The thread_source of a session_meta that names a subagent's log, written by newer builds beside or without the source. */
const SUBAGENT_THREAD = "subagent";

/** One line of a rollout, as the recorder writes it. */
interface Envelope {
  readonly timestamp?: unknown;
  readonly type?: unknown;
  readonly payload?: unknown;
}

/** One part of a message's content. */
interface Part {
  readonly type?: unknown;
  readonly text?: unknown;
}

/** The fields of a response item the rules read. */
interface Item {
  readonly type?: unknown;
  readonly id?: unknown;
  readonly status?: unknown;
  readonly incomplete_details?: unknown;
  readonly role?: unknown;
  readonly content?: unknown;
  readonly name?: unknown;
  readonly arguments?: unknown;
  readonly input?: unknown;
}

/** The fields of a session_meta payload the rules read. */
interface Meta {
  readonly id?: unknown;
  readonly source?: unknown;
  readonly thread_source?: unknown;
}

/** The field of a turn_context payload the rules read. */
interface TurnContext {
  readonly model?: unknown;
}

/** What the adapter holds of the log in hand: the model the latest turn_context names, and whether the log is a subagent's. */
interface LogState {
  model: string | undefined;
  subagent: boolean;
}

/** The log in hand, begun anew at each log's first record: the worker reads one log at a time, so the state is the current log's alone. */
let log: LogState = { model: undefined, subagent: false };

function isObject(value: unknown): value is Readonly<Record<string, unknown>> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The payload of a line of the known kind `kind`, refused by line and kind when it is not an object. */
function payloadOf(
  envelope: Envelope,
  line: number,
  kind: string,
): Readonly<Record<string, unknown>> {
  if (!isObject(envelope.payload)) {
    throw new SessionError(`line ${line}: ${kind}: payload is not an object`);
  }

  return envelope.payload;
}

/** One part as a block: a text part a text block, any other part a block without words; a part that is no object, or a text part whose text is no string, is refused by line and position. */
function blockOf(part: unknown, index: number, line: number): Block {
  if (!isObject(part)) {
    throw new SessionError(`line ${line}: message: content holds an element that is not an object`);
  }

  const own = part as Part;
  const type = typeof own.type === "string" ? own.type : "";
  if (!TEXT_PARTS.has(type)) return { type };

  if (typeof own.text !== "string") {
    throw new SessionError(`line ${line}: message: part ${index + 1}: text is not a string`);
  }

  return { type: "text", text: own.text };
}

/** The blocks of a message's content, refused by line when the content is no array. */
function blocksOf(content: unknown, line: number): readonly Block[] {
  if (!Array.isArray(content)) {
    throw new SessionError(`line ${line}: message: content is not an array`);
  }

  const parts: readonly unknown[] = content;
  return parts.map((part, index) => blockOf(part, index, line));
}

/** Whether a text is a block the harness wrote under the user's role: trimmed, it opens with one of the markers. */
function harnessBlock(block: Block): boolean {
  if (block.type !== "text") return false;

  const trimmed = (block.text ?? "").trim();
  return HARNESS_OPENINGS.some((opening) => trimmed.startsWith(opening));
}

/** The reader's own words of a user message, or undefined when it is no turn: a harness block among its parts, as Codex itself reads such a message, or no words at all. */
function readerText(blocks: readonly Block[]): string | undefined {
  if (blocks.some(harnessBlock)) return undefined;

  const text = textOf(blocks).trim();
  return text === "" ? undefined : text;
}

/**
 * The item's status read against the roster, with incomplete_details.reason beside it where the
 * item carries that object, the API's own word for why the output is incomplete. A status or a
 * reason of no string shape reads as none; a reason outside the contract's word form is refused
 * at the tail by the field and the kind, as a status is.
 */
function stopOfItem(item: Item): Stop {
  const details = item.incomplete_details;

  return stopOf(item.status, CONTRADICTING, isObject(details) ? details.reason : undefined);
}

/** A tool call's name: a named call's name field, refused by line and kind when it is no string, or a built-in call's type. */
function callName(item: Item, line: number, type: string): string {
  if (!NAMED_CALLS.has(type)) return type;

  if (typeof item.name !== "string") {
    throw new SessionError(`line ${line}: ${type}: name is not a string`);
  }

  return item.name;
}

/**
 * A tool call's arguments: a named call's arguments, or a custom call's input, a string kept as
 * written where it spells an object, refused by line and kind when it is no string; a built-in
 * call's action, an object kept as written; null where the item carries none.
 */
function callArguments(item: Item, entry: Entry, type: string): Arguments {
  if (!NAMED_CALLS.has(type)) return argumentsAt(entry, ["payload", "action"], `${type}: action`);

  const field = type === "function_call" ? "arguments" : "input";
  const value = field === "arguments" ? item.arguments : item.input;
  if (value === undefined) return null;

  if (typeof value !== "string") {
    throw new SessionError(`line ${entry.line}: ${type}: ${field} is not a string`);
  }

  return writtenString(value, entry.line, `${type}: ${field}`);
}

/** The reply a call item makes: one tool block with its arguments, under the model the latest turn_context named, its status read as `stop`. */
function call(name: string, args: Arguments, stop: Stop): Reply {
  const block: Block = { type: "tool_use", name, arguments: args };

  return { id: undefined, model: log.model, blocks: [block], apiError: false, stop };
}

/** A message placed: a user message as the reader's, its uuid derived over the key, the line and the words as joined, its timestamp the envelope's; an assistant message as the AI's; a message of any other role, the harness's, passed over. */
function placedMessage(item: Item, entry: Entry, key: string): Placed | undefined {
  if (typeof item.role !== "string") {
    throw new SessionError(`line ${entry.line}: message: role is not a string`);
  }

  if (item.role !== "user" && item.role !== "assistant") return undefined;

  const blocks = blocksOf(item.content, entry.line);
  if (item.role === "assistant") {
    const id = typeof item.id === "string" ? item.id : undefined;
    const stop = stopOfItem(item);
    return { kind: "assistant", reply: { id, model: log.model, blocks, apiError: false, stop } };
  }

  const envelope = entry.record as Envelope;
  return {
    kind: "reader",
    turn: "human",
    uuid: derivedTurnId(key, entry.line, textOf(blocks)),
    timestamp: typeof envelope.timestamp === "string" ? envelope.timestamp : undefined,
    text: readerText(blocks),
  };
}

/** A response item placed: a call as the AI's, a call's output as a tool result, a message by its role, any other item passed over. */
function placedItem(item: Item, entry: Entry, key: string): Placed | undefined {
  const type = typeof item.type === "string" ? item.type : "";
  if (NAMED_CALLS.has(type) || BUILT_IN_CALLS.has(type)) {
    const name = callName(item, entry.line, type);
    const stop = stopOfItem(item);
    return { kind: "assistant", reply: call(name, callArguments(item, entry, type), stop) };
  }

  if (CALL_OUTPUTS.has(type)) {
    return {
      kind: "reader",
      turn: "human",
      uuid: undefined,
      timestamp: undefined,
      text: undefined,
    };
  }

  if (type !== "message") return undefined;

  return placedMessage(item, entry, key);
}

/** Whether a session_meta marks a child agent's log: a source holding a subagent member, or a thread_source naming one. */
function isSubagent(meta: Meta): boolean {
  if (meta.thread_source === SUBAGENT_THREAD) return true;

  return isObject(meta.source) && SUBAGENT_SOURCE in meta.source;
}

/** The log's key, the session_meta line's id, refused by line, field and kind when the first record is no object or no session_meta line, or its id no string or no uuid; the log in hand begins here. */
function logKey(first: string): string {
  const parsed: unknown = JSON.parse(first);
  if (!isObject(parsed)) throw new SessionError("line 1: not a record");

  const envelope = parsed as Envelope;
  if (envelope.type !== "session_meta") throw new SessionError("line 1: not a session_meta line");

  const meta = payloadOf(envelope, 1, "session_meta") as Meta;
  if (typeof meta.id !== "string") {
    throw new SessionError("line 1: session_meta: id is not a string");
  }

  const id = uuidText(meta.id);
  if (!isSessionId(id)) throw new SessionError("line 1: session_meta: id is not a uuid");

  log = { model: undefined, subagent: isSubagent(meta) };
  return id;
}

/** Every record of a log is the one session's, the session_meta's id, and none a duplicate; a subagent's log has no session. */
function keyOf(_entry: Entry, key: string): Keyed | undefined {
  return log.subagent ? undefined : { session: key, seen: undefined };
}

/** The line placed by its kind: a response_item by its item, a turn_context read for its model and passed over, every other kind passed over. */
function placed(entry: Entry, key: string): Placed | undefined {
  const envelope = entry.record as Envelope;
  if (envelope.type === "turn_context") {
    const context = payloadOf(envelope, entry.line, "turn_context") as TurnContext;
    if (typeof context.model !== "string") {
      throw new SessionError(`line ${entry.line}: turn_context: model is not a string`);
    }

    log.model = context.model;
    return undefined;
  }

  if (envelope.type !== "response_item") return undefined;

  return placedItem(payloadOf(envelope, entry.line, "response_item") as Item, entry, key);
}

/** The adapter for Codex CLI's rollout files. */
export const CODEX: Adapter = { name: "codex", logKey, keyOf, placed };
