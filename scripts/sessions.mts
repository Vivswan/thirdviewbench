#!/usr/bin/env bun
// The human turns of the Claude Code session logs the requests name, a JSON Lines stream in and one
// out, the form the Python side will spawn. The shapes are the pydantic models in
// src/thirdviewbench/contracts/sessions.py, read here through generated/sessions.schema.ts.

import { readFileSync } from "node:fs";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { sessionsRequestSchema, turnSchema } from "../generated/sessions.schema.ts";
import { command, EXIT_FAILED, type FailureLine, type HelpText } from "./shared/cli.mts";
import {
  errorCode,
  ILL_FORMED_RECORD,
  ReaderGone,
  readerDeparture,
  readLines,
  until,
  writeRecord,
} from "./shared/stream.mts";

const HELP: HelpText = {
  description:
    "prints one JSON line per human turn of each Claude Code session log the requests name, in " +
    "request order and in file order within a log, reading the requests one line at a time, so " +
    "a caller may write one and read its turns before the next",
  input: ["requests.jsonl", 'one log {"path": <log>} per line'],
  footer: {
    "Records:": {
      request: "the SessionsRequest of src/thirdviewbench/contracts/sessions.py: the log's path",
      turn: "its Turn per human turn, checked against generated/sessions.schema.ts",
    },
    "Exits:": {
      0: "every turn written, none for a log with no human turn",
      1:
        "one JSON line on stderr, the FailureLine of src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <file>, "kind": "refused", "request": ' +
        "<n or null>}, with every turn written before the failure already on stdout. For a log " +
        "that could not be read, holds a line before its last that is not JSON or a " +
        "message.content that is neither a string nor an array of objects, or yields a turn that " +
        "fails the schema or carries a lone surrogate, path is the log and request its 1-based " +
        "position. For requests that " +
        'could not be read or a line that is not a request, path is the requests file or "-" and ' +
        "request the line or null",
      2: "usage",
    },
  },
};

// The reader-turn rule's version, as the contract declares it, written into every turn.
const READER_RULE = turnSchema.properties.reader_rule.const;

// The spans stripped from a text before it is read.
const SYSTEM_REMINDER = /<system-reminder>[\s\S]*?<\/system-reminder>/g;

// How a compaction summary opens, which is no turn of the reader's.
const CONTINUATION_PREFIX = "This session is being continued from a previous conversation";

// The model name of a record Claude Code wrote itself, which is no reply.
const SYNTHETIC_MODEL = "<synthetic>";

// The whole text of a record an interrupt leaves, which is no turn of the reader's.
const INTERRUPT_MARKERS = new Set([
  "[Request interrupted by user]",
  "[Request interrupted by user for tool use]",
]);

// How a record Claude Code wrote in the user's place opens: a command, a hook's output, a memory, an editor event.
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
  "<user-memory-input>",
  "<ide_opened_file>",
  "<ide_selection>",
  "<post-tool-use-hook>",
];

// The notice an older log writes in an assistant text's place when the API failed, with no isApiErrorMessage flag: its own form, colon included, so a reply about API errors stays a reply.
const API_ERROR_PREFIX = "API Error:";

// How a record the orchestrator relayed from elsewhere opens the text, one entry per shape: no turn of the reader's, and no end to the reply's span.
const RELAY_OPENINGS: readonly RegExp[] = [
  // Another session's message, relayed with this opener before the tag that wraps it.
  /^Another Claude session sent a message:/,

  // A delegated task's result, relayed when the child ends.
  /^Delegated task node:delegated-task:/,

  // A pull-request watch's update, the number and the colon part of the notice.
  /^Update on pull request #\d+:/,

  // The opener of a side chat beside the main thread.
  /^You are in a side chat beside the main thread\./,

  // The pull-request watch's merged notice, the number, the URL and the branch the request's own.
  /^Pull request #\d+ \(\S+\) was merged into \S+ by /,

  // Another thread's agent speaking through the orchestrator.
  /^\[T3 Code: the agent in T3 thread/,

  // A scheduled task's run, opened with a star: the black star, or the star emoji with or without its variation selector, read as code points.
  /^[\u2605\u2b50]\ufe0f? Running scheduled task \(/u,

  // A teammate's message with no opener, the tag first; the name ends at the attributes or the close, so a longer tag name is another tag.
  /^<teammate-message[\s>]/,
];

// The contract's two schemas, compiled once: the request is checked before its log is read, the turn before it is written.
const AJV = new Ajv2020();
const validateRequest = AJV.compile<SessionsRequest>(sessionsRequestSchema);
const validateTurn = AJV.compile<Turn>(turnSchema);

/** One log to read, the shape generated/sessions.schema.ts declares. */
export type SessionsRequest = FromSchema<typeof sessionsRequestSchema>;

/** One accepted human turn, the shape generated/sessions.schema.ts declares. */
export type Turn = FromSchema<typeof turnSchema>;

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
  assistantTexts: string[];
  reply: Reply | undefined;
}

/** A failure the command reports as one JSON line on stderr: the file it is about, and the request's 1-based position when a request failed. */
class SessionError extends Error {
  constructor(
    message: string,
    readonly path?: string,
    readonly request?: number,
  ) {
    super(message);
  }
}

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
  if (RELAY_OPENINGS.some((opening) => opening.test(text))) return undefined;

  return text;
}

function closeReply(session: Session): void {
  if (session.reply === undefined) return;

  const text = session.reply.texts.join("\n");
  if (text !== "") session.assistantTexts.push(text);
  session.reply = undefined;
}

/** Whether the record is one the API failed on rather than a reply: flagged as such, synthetic, or an unflagged text that begins as those do. */
function isApiError(record: LogRecord, text: string): boolean {
  const message = record.message ?? {};
  return (
    record.isApiErrorMessage === true ||
    message.model === SYNTHETIC_MODEL ||
    text.startsWith(API_ERROR_PREFIX)
  );
}

/** Gather an assistant record into the session's reply; a record without a message id is a reply of its own, and one the API failed on is no reply at all. */
function addAssistant(session: Session, entry: Entry): void {
  const message = entry.record.message ?? {};
  const text = textOf(blocksOf(entry));
  if (isApiError(entry.record, text)) return;

  if (session.reply === undefined || message.id === undefined || session.reply.id !== message.id) {
    closeReply(session);
    session.reply = { id: message.id, texts: [] };
  }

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

  const session: Session = { turnIndex: 0, assistantTexts: [], reply: undefined };
  sessions.set(id, session);
  return session;
}

/** The turn for an accepted user record, refused when a field the log gave fails the schema or carries a lone surrogate. */
function turnOf(session: Session, record: LogRecord, text: string, path: string): Turn {
  const turn = {
    session_id: record.sessionId,
    path,
    turn_index: session.turnIndex,
    uuid: record.uuid,
    timestamp: record.timestamp,
    text,
    assistant_texts: session.assistantTexts,
    reader_rule: READER_RULE,
  };
  if (!validateTurn(turn)) {
    const reason = AJV.errorsText(validateTurn.errors);
    throw new SessionError(`turn ${session.turnIndex} of session ${record.sessionId}: ${reason}`);
  }

  // Named here, the session and the turn known, before the write's own guard, which would refuse the same turn naming neither. The strings are read as they are, not serialised a second time.
  const strings = [
    turn.session_id,
    turn.path,
    turn.uuid,
    turn.timestamp,
    turn.text,
    ...turn.assistant_texts,
  ];
  if (!strings.every((text) => text.isWellFormed())) {
    throw new SessionError(
      `turn ${session.turnIndex} of session ${record.sessionId}: ${ILL_FORMED_RECORD}`,
    );
  }

  return turn;
}

/**
 * The human turns of one log, in file order, each session's turns counted and its assistant texts
 * gathered apart; the texts start over at every accepted turn.
 *
 * @param lines - the log's lines, one record each
 * @param path - the log's path as the caller named it, written into every turn
 * @throws {SessionError} a line before the last is not JSON, a message.content has no readable shape, or a turn fails the schema or carries a lone surrogate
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
    // The turn keeps the gathered array, so the session starts a new one rather than emptying it.
    session.assistantTexts = [];
  }

  return turns;
}

/** The log's lines. A read error is reported by its code alone, since the stderr line names the log. */
function logLines(path: string): string[] {
  try {
    return readFileSync(path, "utf8").split("\n");
  } catch (error) {
    throw new SessionError(`${errorCode(error)}: cannot read the log`);
  }
}

/** The request as the contract has it, refused by its 1-based position otherwise, before any log is read. */
function checked(request: SessionsRequest, number: number): SessionsRequest {
  if (!validateRequest(request)) {
    const reason = AJV.errorsText(validateRequest.errors);
    throw new SessionError(`line ${number}: ${reason}`, undefined, number);
  }

  return request;
}

/** The turns of the log one request names, whole: a failure anywhere in the log yields none of its turns, and carries the log's path and the request's 1-based position. */
function turnsOfLog(request: SessionsRequest, number: number): Turn[] {
  const { path } = checked(request, number);
  try {
    return sessionTurns(logLines(path), path);
  } catch (error) {
    if (!(error instanceof SessionError)) throw error;
    throw new SessionError(error.message, path, number);
  }
}

/**
 * The human turns of each log the requests name, in request order and in file order within a log,
 * until the requests end or `signal` aborts, after which no turn follows, not even of the log in
 * hand. Each request is checked against the contract before its log is read, and each log is read
 * once its request is pulled, so a lazy source sees one log's turns before it gives the next request.
 *
 * @throws {SessionError} a request is outside the contract, or its log cannot be read or fails a rule of `sessionTurns`, with the request's 1-based position on the error and the log's path once one was named
 */
export async function* turnsOf(
  requests: Iterable<SessionsRequest> | AsyncIterable<SessionsRequest>,
  signal?: AbortSignal,
): AsyncGenerator<Turn> {
  let number = 0;
  for await (const request of until(requests, signal)) {
    number += 1;
    for (const turn of turnsOfLog(request, number)) {
      if (signal?.aborted === true) return;
      yield turn;
    }
  }
}

/** One line parsed, refused by its 1-based position when it is not JSON, with the contract checked where the log is read. */
function requestOf(text: string, number: number): SessionsRequest {
  try {
    return JSON.parse(text) as SessionsRequest;
  } catch {
    throw new SessionError(`line ${number} is not JSON`, undefined, number);
  }
}

/** The requests, one per line as the lines arrive, until the input ends or `signal` aborts. A failure of the input is refused by its code, with no request. */
async function* readRequests(path: string, signal: AbortSignal): AsyncGenerator<SessionsRequest> {
  try {
    for await (const { number, text } of readLines(path, signal)) yield requestOf(text, number);
  } catch (error) {
    if (error instanceof SessionError) throw error;
    throw new SessionError(`${errorCode(error)}: cannot read the requests`);
  }
}

/**
 * The command past its flags: each turn written as it comes, or a failure as one JSON line on stderr
 * and EXIT_FAILED. A reader that leaves early (head -n 1, a cancelled pipe) ends the run quietly:
 * exit 0, nothing on stderr, no further log read, the input released.
 */
async function main(path: string): Promise<void> {
  const reader = readerDeparture();

  // No forced exit on failure: the process ends on its own once the turns already written have drained.
  try {
    for await (const turn of turnsOf(readRequests(path, reader.signal), reader.signal)) {
      if (reader.signal.aborted) break;
      await writeRecord(turn);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      reader.abort();
      return;
    }

    if (!(error instanceof SessionError)) throw error;
    // Final for its request: a log read has no transient failure to run again.
    const report: FailureLine = {
      error: error.message,
      path: error.path ?? path,
      kind: "refused",
      request: error.request ?? null,
    };
    console.error(JSON.stringify(report));
    process.exitCode = EXIT_FAILED;
  }
}

if (import.meta.main) {
  await command(HELP).action(main).parseAsync();
}
