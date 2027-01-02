// The human turns of the session logs, the sessions worker's work, callable in process, the module
// package.json exports as "./sessions": each log read through the format adapter named, and under tail one line per session
// after its log's turns: the model of its last reply, and for a session with no reader turn, which
// yields no turn, its whole AI span. The shapes are the pydantic models in
// packages/bench/src/thirdviewbench/contracts/sessions.py, read here through
// packages/gateway/generated/sessions.schema.ts; the adapters sit beside this module.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import type { FromSchema } from "json-schema-to-ts";

import {
  readingLineSchema,
  sessionsRequestSchema,
  tailSchema,
  turnSchema,
} from "../../generated/sessions.schema.ts";
import { declaredConst } from "../shared/cli.mts";
import {
  AsWritten,
  ILL_FORMED_RECORD,
  osWords,
  readLines,
  recordLine,
  UNFRAMED_RECORD,
  UnframedRecord,
  until,
} from "../shared/stream.mts";
import {
  type Adapter,
  AJV,
  type Arguments,
  type Block,
  blankUnderContract,
  type Entry,
  type LogFormat,
  type ReaderRecord,
  type Reply,
  SessionError,
  type Stop,
  type TurnKind,
} from "./adapter.mts";
import { CLAUDE_CODE } from "./claude-code.mts";
import { CODEX } from "./codex.mts";
import { GENERIC } from "./generic.mts";
import { type Patterns, readPatterns, relayed } from "./patterns.mts";

/** The reader-turn rule's version the generated schema declares, read before any request and written into every turn and tail: a schema declaring no const ends the worker with one line, a stale value is written as declared. */
const READER_RULE = declaredConst(
  "packages/gateway/generated/sessions.schema.ts",
  "turnSchema",
  turnSchema,
  "reader_rule",
);

/** The adapters by name, the values --log-format takes, as the contract lists them. */
export const ADAPTERS: Readonly<Record<LogFormat, Adapter>> = {
  "claude-code": CLAUDE_CODE,
  generic: GENERIC,
  codex: CODEX,
};

/** Checks a request against the contract before its log is read. */
const validateRequest = AJV.compile<SessionsRequest>(sessionsRequestSchema);

/** Checks a turn against the contract before it is written. */
const validateTurn = AJV.compile<Turn>(turnSchema);

/** Checks a tail against the contract before it is written. */
const validateTail = AJV.compile<Tail>(tailSchema);

/** Checks the reading line against the contract before it is written. */
const validateReading = AJV.compile<ReadingLine>(readingLineSchema);

/** One log to read, the shape generated/sessions.schema.ts declares. */
export type SessionsRequest = FromSchema<typeof sessionsRequestSchema>;

/** One accepted human turn, the shape generated/sessions.schema.ts declares, what recordsOf yields beside a tail. */
export type Turn = FromSchema<typeof turnSchema>;

/** One session's tail, the shape generated/sessions.schema.ts declares. */
export type Tail = FromSchema<typeof tailSchema>;

/** How a session's AI work ended, the tail's end under --survey, as the contract lists the kinds. */
type End = NonNullable<Tail["end"]>;

/** The line every run opens with, the shape generated/sessions.schema.ts declares. */
export type ReadingLine = FromSchema<typeof readingLineSchema>;

/** What every log of a run is read under: the adapter and the relay patterns, which every turn and tail record. */
export interface Reading {
  readonly adapter: Adapter;
  readonly patterns: Patterns;
  readonly survey: boolean;
}

/** One item of an AI span, as the contract has it: a text block, the tools called between texts, or the marker of a reply the API failed on. */
type SpanItem = Turn["ai_before"][number];

/** One call as gathered: the name, and the arguments as the adapter resolved them, an object kept as the text the log wrote, a string, or null for none. */
interface Made {
  readonly name: string;
  readonly arguments: Arguments;
}

/** One item of an AI span as gathered: the contract's shape, an object argument kept as written until the line is made. */
type Item =
  Exclude<SpanItem, { kind: "tools" }> | { readonly kind: "tools"; readonly calls: Made[] };

/** Consecutive assistant records sharing one message id, whose texts join into one block. */
interface OpenReply {
  readonly id: string | undefined;
  readonly texts: string[];
}

/** A turn as gathered, its follow-up span filled in when the session's next turn comes, or at the log's end for the session's last turn, checked against the contract once the log is read; a refusal names its index and its session's position. */
interface Draft {
  readonly session: string;
  readonly ordinal: number;
  readonly uuid: string | undefined;
  readonly timestamp: string | null | undefined;
  readonly index: number;
  readonly kind: TurnKind;
  readonly text: string;
  readonly before: Item[];
  after: Item[];
}

/** One session's state as the log is read, and its position in the log in order of first appearance, 1-based, which a refusal names in place of its id. */
interface Session {
  readonly ordinal: number;
  turnIndex: number;
  items: Item[];
  reply: OpenReply | undefined;
  calls: Made[];
  last: Draft | undefined;
  model: string | undefined;
  stop: Stop | undefined;
  lastItem: Item | undefined;
  wordless: number;
}

function parseRecord(line: string): Readonly<Record<string, unknown>> | undefined {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return undefined;
  }

  if (typeof parsed !== "object" || parsed === null) return {};
  return parsed as Readonly<Record<string, unknown>>;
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

    yield { line: index + 1, text, record };
  }
}

/** An item onto the session's span, kept as the AI's last, which the end under --survey is read from. */
function pushItem(session: Session, item: Item): void {
  session.items.push(item);
  session.lastItem = item;
}

/** The tools called since the last text, as one item of the span, none left pending. */
function flushCalls(session: Session): void {
  if (session.calls.length === 0) return;

  pushItem(session, { kind: "tools", calls: session.calls });
  session.calls = [];
}

/** Close the open reply: its texts, joined, as the span's next block, after the tools called before it. */
function closeReply(session: Session): void {
  if (session.reply === undefined) return;

  const text = session.reply.texts.join("\n");
  session.reply = undefined;
  if (text === "") return;

  flushCalls(session);
  pushItem(session, { kind: "text", text });
}

/** The span as it ends at a turn: the open reply closed, the tools called after the last text as the last item, and the session's span begun anew. */
function spanEnd(session: Session): Item[] {
  closeReply(session);
  flushCalls(session);
  const items = session.items;
  session.items = [];

  return items;
}

/**
 * A tool call's name, or undefined when the block carries none, which is no call. A name that is
 * no string, or one blank under the contract's rule, which the schema's \S cannot tell for the
 * next-line character, is refused by the record's line and the block's position, the value never
 * named, whatever the adapter handed the block on.
 */
function nameOf(block: Block, line: number, index: number): string | undefined {
  const { name } = block;
  if (name === undefined) return undefined;

  if (typeof name !== "string") {
    throw new SessionError(`line ${line}: block ${index + 1}: a tool call's name is not a string`);
  }

  if (blankUnderContract(name)) {
    throw new SessionError(`line ${line}: block ${index + 1}: a tool call's name is blank`);
  }

  return name;
}

/** A tool call's arguments as the adapter resolved them, null when it resolved none; a member of any other shape, one an adapter passed through from the record unread, is refused by the record's line and the block's position. */
function argumentsOf(block: Block, line: number, index: number): Arguments {
  const args = block.arguments;
  if (args === undefined || args === null) return null;
  if (typeof args === "string" || args instanceof AsWritten) return args;

  throw new SessionError(
    `line ${line}: block ${index + 1}: a tool call's arguments are unresolved`,
  );
}

/**
 * Gather an assistant record, read off `line`, into the session's span: its texts between tool
 * calls join the open reply, or a new one when the message id changed or the record has none, each
 * tool call closing the block before it and kept, with the arguments the adapter resolved, among
 * the calls since the last text; a record the API failed on is no reply, a marker in its place.
 */
function addAssistant(session: Session, reply: Reply, line: number): void {
  if (reply.apiError) {
    closeReply(session);
    flushCalls(session);
    pushItem(session, { kind: "api_error" });
    session.stop = reply.stop;
    return;
  }

  let texts: string[] = [];
  let usable = false;
  const gathered = (): void => {
    const text = texts.join("\n");
    texts = [];
    if (text === "") return;

    if (session.reply === undefined || reply.id === undefined || session.reply.id !== reply.id) {
      closeReply(session);
      session.reply = { id: reply.id, texts: [] };
    }

    session.reply.texts.push(text);
    if (!blankUnderContract(text)) usable = true;
  };
  for (const [index, block] of reply.blocks.entries()) {
    if (block.type !== "tool_use") {
      if (block.type === "text") texts.push(block.text ?? "");
      continue;
    }

    gathered();
    closeReply(session);
    const name = nameOf(block, line, index);
    if (name === undefined) continue;

    session.calls.push({ name, arguments: argumentsOf(block, line, index) });
    usable = true;
  }

  gathered();
  // The model and the stop reading of the last record with a usable reply by the door's rule, non-blank text or a named tool call, the model none when that record names none.
  // A trailing record of thinking alone, an empty content array, whitespace or a nameless tool call leaves both as they stand, its span items written all the same, so the
  // record that set the span's last item is the one whose stop reason reads against it.
  if (usable) {
    session.model = reply.model;
    session.stop = reply.stop;
  }
}

/** Whether this is the file's first record with `key`; a record without one is never a duplicate. */
function firstSighting(seen: Set<string>, key: string | undefined): boolean {
  if (key === undefined) return true;
  if (seen.has(key)) return false;

  seen.add(key);
  return true;
}

function sessionOf(sessions: Map<string, Session>, id: string): Session {
  const known = sessions.get(id);
  if (known !== undefined) return known;

  const session: Session = {
    ordinal: sessions.size + 1,
    turnIndex: 0,
    items: [],
    reply: undefined,
    calls: [],
    last: undefined,
    model: undefined,
    stop: undefined,
    lastItem: undefined,
    wordless: 0,
  };
  sessions.set(id, session);
  return session;
}

/** The log's end closes no window: each session's last turn takes the AI's work after it as it stands, an open window a later copy of the log may extend. */
function flushLast(sessions: Iterable<Session>): void {
  for (const session of sessions) {
    if (session.last !== undefined) session.last.after = spanEnd(session);
  }
}

/** The turn gathered at a record of the reader's role, `reader` with its `text`: the span before it ends here, and is the session's previous turn's follow-up span too. */
function draftOf(session: Session, key: string, reader: ReaderRecord, text: string): Draft {
  const before = spanEnd(session);
  if (session.last !== undefined) session.last.after = before;

  const draft: Draft = {
    session: key,
    ordinal: session.ordinal,
    uuid: reader.uuid,
    timestamp: reader.timestamp,
    index: session.turnIndex,
    kind: reader.turn,
    text,
    before,
    after: [],
  };
  session.turnIndex += 1;
  session.last = draft;
  return draft;
}

/** Whether the record is the one JSON line the write makes of it: false for a value kept as written that spans lines or does not parse, which the token-level copy never makes, so a tripwire. */
function framed(record: unknown): boolean {
  try {
    recordLine(record);
    return true;
  } catch (error) {
    if (error instanceof UnframedRecord) return false;
    throw error;
  }
}

/** The strings a call's arguments carry: a string argument itself, an object's keys and strings as decoded, none for null. */
function argumentStringsOf(made: Made): readonly string[] {
  if (made.arguments === null) return [];
  if (typeof made.arguments === "string") return [made.arguments];

  return made.arguments.strings;
}

/** The strings a span carries, read as they are, not serialised a second time. */
function spanStrings(items: readonly Item[]): string[] {
  return items.flatMap((item) => {
    if (item.kind === "text") return [item.text];
    if (item.kind !== "tools") return [];

    return item.calls.flatMap((made) => [made.name, ...argumentStringsOf(made)]);
  });
}

/** The draft as a turn, carrying the sha256 of the log's bytes and what it was read under, refused when a field the log gave fails the schema or carries a lone surrogate. */
function turnOf(draft: Draft, path: string, sha256: string, reading: Reading): Turn {
  const turn = {
    session_id: draft.session,
    path,
    log_sha256: sha256,
    turn_index: draft.index,
    uuid: draft.uuid,
    timestamp: draft.timestamp,
    text: draft.text,
    kind: draft.kind,
    ai_before: draft.before,
    ai_after: draft.after,
    reader_rule: READER_RULE,
    log_format: reading.adapter.name,
    relay_patterns: reading.patterns.recorded,
  };
  if (!validateTurn(turn)) {
    const reason = AJV.errorsText(validateTurn.errors);
    throw new SessionError(`turn ${draft.index} of session ${draft.ordinal}: ${reason}`);
  }

  // Named here, the session and the turn known, before the write's own guard, which would refuse the same turn naming neither.
  const spans = spanStrings([...draft.before, ...draft.after]);
  const strings = [
    turn.session_id,
    turn.path,
    turn.uuid,
    turn.timestamp ?? "",
    turn.text,
    ...spans,
  ];
  if (!strings.every((text) => text.isWellFormed())) {
    throw new SessionError(`turn ${draft.index} of session ${draft.ordinal}: ${ILL_FORMED_RECORD}`);
  }

  if (!framed(turn)) {
    throw new SessionError(`turn ${draft.index} of session ${draft.ordinal}: ${UNFRAMED_RECORD}`);
  }

  return turn;
}

/**
 * How the session's AI work ended, the one rule over every adapter, read once the span is flushed:
 * a non-blank text last is a final report, which the stop reason of the last usable record can only
 * contradict, a word the roster lists as contradicting, cut, refused or discarded, making it no
 * report and a missing one a kind of its own; a call, a blank text, a reply the API failed on or
 * nothing last leaves it open.
 */
function endOf(session: Session): End {
  const last = session.lastItem;
  if (last === undefined || last.kind !== "text" || blankUnderContract(last.text)) return "open";
  if (session.stop?.kind === "contradicts") return session.stop.end;
  if (session.stop?.kind === "none") return "report_without_stop_reason";

  return "report";
}

/**
 * What the tail carries under --survey: the end, the wordless count, the last usable reply's stop
 * reason when it has one, which the survey reads against the roster for the run's facts, and the
 * harness's word for why the output is incomplete beside it when the record carried one.
 */
function surveyFields(
  session: Session,
): Pick<Tail, "end" | "wordless" | "stop_reason" | "incomplete_reason"> {
  const stop = session.stop;
  const counted = { end: endOf(session), wordless: session.wordless };
  if (stop === undefined || stop.kind === "none") return counted;
  if (stop.incompleteReason === undefined) return { ...counted, stop_reason: stop.word };

  return { ...counted, stop_reason: stop.word, incomplete_reason: stop.incompleteReason };
}

/** The session's tail at the log's end: the model of its last reply and, for a session with no turn, its whole span; a session with turns leaves its trailing work to the last turn's after-window. Refused by the session's position. */
function tailOf(id: string, session: Session, path: string, reading: Reading): Tail {
  const span = session.last === undefined ? spanEnd(session) : [];
  const tail = {
    kind: "tail" as const,
    session_id: id,
    path,
    span,
    model: session.model ?? null,
    reader_rule: READER_RULE,
    log_format: reading.adapter.name,
    relay_patterns: reading.patterns.recorded,
    ...(reading.survey ? surveyFields(session) : {}),
  };
  if (!validateTail(tail)) {
    const reason = AJV.errorsText(validateTail.errors);
    throw new SessionError(`tail of session ${session.ordinal}: ${reason}`);
  }

  const strings = [id, path, tail.model ?? "", ...spanStrings(span)];
  if (!strings.every((text) => text.isWellFormed())) {
    throw new SessionError(`tail of session ${session.ordinal}: ${ILL_FORMED_RECORD}`);
  }

  if (!framed(tail)) {
    throw new SessionError(`tail of session ${session.ordinal}: ${UNFRAMED_RECORD}`);
  }

  return tail;
}

/** The log's turns as gathered under `reading`, each session's last turn holding the AI's work to the log's end, and each session's state there; the adapter's own key of the log is derived from its first record that parses, before that record is read. */
function gathered(
  lines: readonly string[],
  reading: Reading,
): { drafts: Draft[]; sessions: Map<string, Session> } {
  const drafts: Draft[] = [];
  const sessions = new Map<string, Session>();
  const seen = new Set<string>();
  let log: string | undefined;

  for (const entry of records(lines)) {
    // The adapter's own key of the log, derived from the first record that parses, as the scan derives it.
    log ??= reading.adapter.logKey(entry.text);
    const key = reading.adapter.keyOf(entry, log);
    if (key === undefined) continue;
    if (!firstSighting(seen, key.seen)) continue;
    const placed = reading.adapter.placed(entry, log);
    if (placed === undefined) continue;

    const session = sessionOf(sessions, key.session);
    if (placed.kind === "assistant") {
      addAssistant(session, placed.reply, entry.line);
      continue;
    }

    closeReply(session);
    if (reading.survey && placed.wordless === true) session.wordless += 1;
    if (placed.text === undefined || relayed(reading.patterns, placed.text)) continue;

    drafts.push(draftOf(session, key.session, placed, placed.text));
  }

  flushLast(sessions.values());
  return { drafts, sessions };
}

/**
 * The reader turns of one log, in file order, each session's turns counted and its AI spans
 * gathered apart: a turn carries the span since the previous reader turn and, once the next comes,
 * the span up to it, the same items; a session's last turn carries the AI's work to the log's end,
 * an open window. The adapter of `reading` says which records are the session's, which are the
 * reader's and what text they yield, and its patterns drop a relay under any adapter. Under
 * `tail`, one tail per session of the log follows the turns, in order of first appearance.
 *
 * @throws {SessionError} a line before the last is not JSON, a content has no readable shape, or a record fails the schema or carries a lone surrogate
 */
export function sessionRecords(
  lines: Iterable<string>,
  path: string,
  tail: boolean,
  sha256: string,
  reading: Reading,
): (Turn | Tail)[] {
  const log = gathered([...lines], reading);
  const turns: (Turn | Tail)[] = log.drafts.map((draft) => turnOf(draft, path, sha256, reading));
  if (!tail) return turns;

  const tails = [...log.sessions].map(([id, session]) => tailOf(id, session, path, reading));
  return [...turns, ...tails];
}

/** The log's lines and the sha256 of its bytes, which every turn of the log carries. A read error is reported by the system's words for its kind alone, since the stderr line names the log by its request's position and never by its path. */
function logRead(path: string): { lines: string[]; sha256: string } {
  try {
    const bytes = readFileSync(path);

    return {
      lines: bytes.toString("utf8").split("\n"),
      sha256: createHash("sha256").update(bytes).digest("hex"),
    };
  } catch (error) {
    throw new SessionError(`cannot read the log: ${osWords(error)}`);
  }
}

/** The request as the contract has it, refused by its 1-based line in the requests file otherwise, before any log is read. */
function checked(request: SessionsRequest, number: number): SessionsRequest {
  if (!validateRequest(request)) {
    const reason = AJV.errorsText(validateRequest.errors);
    throw new SessionError(`line ${number}: ${reason}`, { line: number });
  }

  return request;
}

/**
 * The records of the log one request names, whole: a failure anywhere in the log yields none of
 * them, and carries the request's 1-based position alone, never the log's path, which a listing may
 * have stored; the position names the log to a caller holding the requests.
 */
function recordsOfLog(
  request: SessionsRequest,
  number: number,
  tail: boolean,
  reading: Reading,
): (Turn | Tail)[] {
  const { path } = checked(request, number);
  try {
    const { lines, sha256 } = logRead(path);

    return sessionRecords(lines, path, tail, sha256, reading);
  } catch (error) {
    if (!(error instanceof SessionError)) throw error;
    throw new SessionError(error.message, { request: number });
  }
}

/**
 * The human turns of each log the requests name, in request order and in file order within a log,
 * the log's sessions' tails after them under `tail`, until the requests end or `signal` aborts,
 * after which no record follows, not even of the log in hand. Each request is checked against the
 * contract before its log is read, and each log is read once its request is pulled, so a lazy
 * source sees one log's records before it gives the next request.
 *
 * @throws {SessionError} a request is outside the contract, or its log cannot be read or fails a rule of `sessionRecords`, with the request's 1-based position on the error, the one name the stderr line gives the log, never its path
 */
export async function* recordsOf(
  requests: Iterable<SessionsRequest> | AsyncIterable<SessionsRequest>,
  tail: boolean,
  reading: Reading,
  signal?: AbortSignal,
): AsyncGenerator<Turn | Tail> {
  let number = 0;
  for await (const request of until(requests, signal)) {
    number += 1;
    for (const record of recordsOfLog(request, number, tail, reading)) {
      if (signal?.aborted === true) return;
      yield record;
    }
  }
}

/** One line parsed, refused by its 1-based line in the requests file when it is not JSON, with the contract checked where the log is read. */
function requestOf(text: string, number: number): SessionsRequest {
  try {
    return JSON.parse(text) as SessionsRequest;
  } catch {
    throw new SessionError(`line ${number} is not JSON`, { line: number });
  }
}

/** The requests, one per line as the lines arrive, until the input ends or `signal` aborts. A failure of the input is refused by the system's words for its kind, with no request. */
export async function* readRequests(
  path: string,
  signal: AbortSignal,
): AsyncGenerator<SessionsRequest> {
  try {
    for await (const { number, text } of readLines(path, signal)) yield requestOf(text, number);
  } catch (error) {
    if (error instanceof SessionError) throw error;
    throw new SessionError(`cannot read the requests: ${osWords(error)}`);
  }
}

/**
 * What a run reads every log under: the adapter --log-format names, and the relay patterns file
 * when one was given, read whole before any request.
 *
 * @throws {SessionError} the patterns file cannot be read or is outside its contract, the error naming the file
 */
export function readingOf(logFormat: LogFormat, relayPatterns?: string, survey = false): Reading {
  return { adapter: ADAPTERS[logFormat], patterns: readPatterns(relayPatterns), survey };
}

/** The line a run opens with: what it reads every log under, so a caller holding another reading refuses before any record. */
export function readingLineOf(reading: Reading): ReadingLine {
  const line = {
    kind: "reading" as const,
    reader_rule: READER_RULE,
    log_format: reading.adapter.name,
    relay_patterns: reading.patterns.recorded,
  };
  if (!validateReading(line)) {
    const reason = AJV.errorsText(validateReading.errors);
    throw new SessionError(`the reading line: ${reason}`);
  }

  return line;
}
