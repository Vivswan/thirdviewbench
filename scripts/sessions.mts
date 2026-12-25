#!/usr/bin/env bun
// The human turns of one Claude Code session log, one JSON line each: a JSON Lines stream
// in, one out, the form the Python side will spawn. The Turn shape is the pydantic model in
// src/thirdviewbench/contracts/sessions.py, read here through generated/sessions.schema.ts.

import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { turnSchema } from "../generated/sessions.schema.ts";

const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

const SYNOPSIS = "bun scripts/sessions.mts [<session.jsonl>]";
const USAGE = [
  `usage: ${SYNOPSIS}`,
  "  prints one JSON line per human turn of a Claude Code session log, in file order",
  '  <session.jsonl>  the log to read (default: stdin, recorded as path "-")',
  "  --help, -h       print this block",
  "a turn: the Turn of src/thirdviewbench/contracts/sessions.py, checked against generated/sessions.schema.ts",
  "exits:  0  every turn written",
  '        1  one JSON line on stderr, {"error": <message>, "path": <log>}, when the log could not',
  "           be read, a line before the last is not JSON, a message.content is neither a string",
  "           nor an array or holds a non-object element, or a turn fails the schema",
  "        2  usage",
].join("\n");

const FLAGS = { help: { type: "boolean", short: "h" } } as const;

const SYSTEM_REMINDER = /<system-reminder>[\s\S]*?<\/system-reminder>/g;
const CONTINUATION_PREFIX = "This session is being continued from a previous conversation";
const SYNTHETIC_MODEL = "<synthetic>";
const INTERRUPT_MARKERS = new Set([
  "[Request interrupted by user]",
  "[Request interrupted by user for tool use]",
]);
const SYNTHETIC_USER_PREFIXES = [
  "<command-name>",
  "<command-message>",
  "<local-command-caveat>",
  "<local-command-stdout>",
  "<local-command-stderr>",
  "<bash-input>",
  "<bash-stdout>",
  "<bash-stderr>",
  "<task-notification>",
  "<teammate-message>",
  "<user-memory-input>",
  "<ide_opened_file>",
  "<ide_selection>",
  "<post-tool-use-hook>",
];

const AJV = new Ajv2020();
const validateTurn = AJV.compile<Turn>(turnSchema);

/** One accepted human turn, the shape generated/sessions.schema.ts declares. */
export type Turn = FromSchema<typeof turnSchema>;

type Args = ReturnType<typeof parseArgs<{ options: typeof FLAGS; allowPositionals: true }>>;

interface Block {
  readonly type: string;
  readonly text?: string;
}

interface Message {
  readonly role?: string;
  readonly id?: string;
  readonly model?: string;
  readonly content?: unknown;
}

/** The fields of a log record the rules read, spelled as the log spells them. */
interface LogRecord {
  readonly type?: string;
  readonly uuid?: string;
  readonly sessionId?: string;
  readonly timestamp?: string;
  readonly isSidechain?: boolean;
  readonly isMeta?: boolean;
  readonly isCompactSummary?: boolean;
  readonly isApiErrorMessage?: boolean;
  readonly toolUseResult?: unknown;
  readonly message?: Message;
}

/** A record with the 1-based line it came from, which a refusal names. */
interface Entry {
  readonly line: number;
  readonly record: LogRecord;
}

/** Consecutive assistant records sharing one message id, whose texts join into one reply. */
interface Reply {
  readonly id: string | undefined;
  readonly texts: string[];
}

interface Session {
  turnIndex: number;
  lastAssistantText: string | null;
  reply: Reply | undefined;
}

/** A failure the command reports as one JSON line on stderr. */
class SessionError extends Error {}

function parseRecord(line: string): LogRecord | undefined {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return undefined;
  }

  if (typeof parsed !== "object" || parsed === null) return {};
  return parsed as LogRecord;
}

/**
 * The log's records in order. The empty element a final newline leaves is dropped first. After that
 * only the last line may fail to parse, as a truncated tail; any other line that fails is refused.
 */
function* records(lines: Iterable<string>): Generator<Entry> {
  const all = [...lines];
  if (all.at(-1) === "") all.pop();

  for (const [index, text] of all.entries()) {
    const record = parseRecord(text);
    if (record === undefined && index === all.length - 1) return;
    if (record === undefined) throw new SessionError(`line ${index + 1} is not JSON`);

    yield { line: index + 1, record };
  }
}

/** The content blocks of a record's message, a string being one text block; any other shape is refused. */
function blocksOf(entry: Entry): readonly Block[] {
  const content: unknown = entry.record.message?.content;
  if (content === undefined) return [];
  if (typeof content === "string") return [{ type: "text", text: content }];

  if (!Array.isArray(content)) {
    throw new SessionError(`line ${entry.line}: message.content is neither a string nor an array`);
  }

  const blocks: readonly unknown[] = content;
  if (blocks.some((block) => typeof block !== "object" || block === null)) {
    throw new SessionError(
      `line ${entry.line}: message.content holds an element that is not an object`,
    );
  }

  return blocks as readonly Block[];
}

function textOf(blocks: readonly Block[]): string {
  return blocks
    .filter((block) => block.type === "text")
    .map((block) => block.text ?? "")
    .join("\n");
}

function isToolResult(record: LogRecord, blocks: readonly Block[]): boolean {
  return "toolUseResult" in record || blocks.some((block) => block.type === "tool_result");
}

/**
 * The human's own text of a user record, or undefined when Claude Code wrote the record itself:
 * a tool result, a slash command, a hook's output, an interrupt marker, a compaction summary.
 */
function humanText(entry: Entry): string | undefined {
  const { record } = entry;
  const message = record.message ?? {};
  if (message.role !== "user" || record.isMeta === true || record.isCompactSummary === true) {
    return undefined;
  }

  const blocks = blocksOf(entry);
  if (isToolResult(record, blocks)) return undefined;

  const text = textOf(blocks).replace(SYSTEM_REMINDER, "").trim();
  if (text === "" || INTERRUPT_MARKERS.has(text) || text.startsWith(CONTINUATION_PREFIX)) {
    return undefined;
  }

  if (SYNTHETIC_USER_PREFIXES.some((prefix) => text.startsWith(prefix))) return undefined;

  return text;
}

/** End the reply being gathered: its text, when there is any, becomes the session's last assistant text. */
function closeReply(session: Session): void {
  if (session.reply === undefined) return;

  const text = session.reply.texts.join("\n");
  if (text !== "") session.lastAssistantText = text;
  session.reply = undefined;
}

/** Gather an assistant record into the session's reply; a record without a message id is a reply of its own. */
function addAssistant(session: Session, entry: Entry): void {
  const message = entry.record.message ?? {};
  if (entry.record.isApiErrorMessage === true || message.model === SYNTHETIC_MODEL) return;

  if (session.reply === undefined || message.id === undefined || session.reply.id !== message.id) {
    closeReply(session);
    session.reply = { id: message.id, texts: [] };
  }

  const text = textOf(blocksOf(entry));
  if (text !== "") session.reply.texts.push(text);
}

/** Whether this is the file's first record with `uuid`; a record without one is never a duplicate. */
function firstSighting(seen: Set<string>, uuid: string | undefined): boolean {
  if (uuid === undefined) return true;
  if (seen.has(uuid)) return false;

  seen.add(uuid);
  return true;
}

function sessionOf(sessions: Map<string, Session>, id: string): Session {
  const known = sessions.get(id);
  if (known !== undefined) return known;

  const session: Session = { turnIndex: 0, lastAssistantText: null, reply: undefined };
  sessions.set(id, session);
  return session;
}

/** The turn for an accepted user record, refused when a field the log gave fails the schema. */
function turnOf(session: Session, record: LogRecord, text: string, path: string): Turn {
  const turn = {
    session_id: record.sessionId,
    path,
    turn_index: session.turnIndex,
    uuid: record.uuid,
    timestamp: record.timestamp,
    text,
    last_assistant_text: session.lastAssistantText,
  };
  if (!validateTurn(turn)) {
    const reason = AJV.errorsText(validateTurn.errors);
    throw new SessionError(`turn ${session.turnIndex} of session ${record.sessionId}: ${reason}`);
  }

  return turn;
}

/**
 * The human turns of one log, in file order, one session's count and last assistant text each.
 *
 * @param lines - the log's lines, one record each
 * @param path - the log's path as the caller named it, written into every turn
 * @throws {SessionError} a line before the last is not JSON, a message.content has no readable shape, or a turn fails the schema
 */
export function sessionTurns(lines: Iterable<string>, path: string): Turn[] {
  const turns: Turn[] = [];
  const sessions = new Map<string, Session>();
  const seen = new Set<string>();

  for (const entry of records(lines)) {
    const { record } = entry;
    if (record.sessionId === undefined || record.isSidechain === true) continue;
    if (!firstSighting(seen, record.uuid)) continue;
    if (record.type !== "user" && record.type !== "assistant") continue;

    const session = sessionOf(sessions, record.sessionId);
    if (record.type === "assistant") {
      addAssistant(session, entry);
      continue;
    }

    closeReply(session);
    const text = humanText(entry);
    if (text === undefined) continue;

    turns.push(turnOf(session, record, text, path));
    session.turnIndex += 1;
  }

  return turns;
}

function usage(message: string): never {
  console.error(`usage: ${message}\n  ${SYNOPSIS}\nnext: rerun with --help`);
  process.exit(EXIT_USAGE);
}

function readArgs(argv: readonly string[]): Args {
  try {
    return parseArgs({ args: [...argv], options: FLAGS, allowPositionals: true, strict: true });
  } catch (error) {
    usage(error instanceof Error ? error.message : String(error));
  }
}

/** The log's lines, from stdin for "-". A read error is reported by its code alone; the stderr line names the path. */
function readLines(path: string): string[] {
  try {
    return readFileSync(path === "-" ? 0 : path, "utf8").split("\n");
  } catch (error) {
    const code = error instanceof Error && "code" in error ? String(error.code) : "unknown";
    throw new SessionError(`${code}: cannot read the log`);
  }
}

if (import.meta.main) {
  const { values, positionals } = readArgs(process.argv.slice(2));
  if (values.help === true) {
    console.log(USAGE);
    process.exit(0);
  }

  if (positionals.length > 1) usage(`one log at most, got ${positionals.length}`);
  const path = positionals[0] ?? "-";

  try {
    const turns = sessionTurns(readLines(path), path);
    process.stdout.write(turns.map((turn) => `${JSON.stringify(turn)}\n`).join(""));
  } catch (error) {
    if (!(error instanceof SessionError)) throw error;
    console.error(JSON.stringify({ error: error.message, path }));
    process.exit(EXIT_FAILED);
  }
}
