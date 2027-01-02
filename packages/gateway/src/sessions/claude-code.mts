// The claude-code adapter: Claude Code's own session logs, with every marker that harness writes
// in the reader's place in this one table. The session is the record's sessionId, the identity the
// record's own, a sidechain record no part of the session, and a record the harness wrote under the
// user's role no turn: a tool result, a slash command, a hook's output, an interrupt, a compaction
// summary, a relay from another Claude session, a teammate's tagged message. The sessionId, uuid
// and parentUuid a record of any type carries are held to the contract's uuid grammar where every
// record enters, so an id outside it refuses the log by line and field and reaches no printed line,
// an assistant record's as a user record's. The scan's table in
// packages/bench/src/thirdviewbench/data/scan/logs.py and pairs.py differs on purpose: it keeps the sidechain
// records and the compaction summary in hits.tsv and drops the summary at the pairs stage, so the
// reader sees every turn the keywords hit. The orchestrator's strings are no table's: they come
// from --relay-patterns.

import { claudeCodeMarkers as MARKERS } from "../../generated/claude_code.schema.ts";
import {
  type Adapter,
  type Block,
  type Contradicting,
  contradictingOf,
  type Entry,
  isSessionId,
  type Keyed,
  type Placed,
  SessionError,
  stopOf,
  textOf,
  uuidText,
} from "./adapter.mts";
import { withArguments } from "./arguments.mts";

/** The text as a regular expression matching itself, for an opener the roster spells as plain text. */
function escaped(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** The identity fields a record of any type carries, each held to the contract's uuid grammar where the record has it, and whether a null stands for none: the root record's parentUuid is null, where a null sessionId or uuid is no id. */
const IDENTITY_FIELDS: readonly { readonly field: string; readonly nullable: boolean }[] = [
  { field: "sessionId", nullable: false },
  { field: "uuid", nullable: false },
  { field: "parentUuid", nullable: true },
];

/** The characters as the inside of a character class, the four the class itself reads escaped. */
function classOf(characters: string): string {
  return characters.replace(/[\\\]^-]/g, "\\$&");
}

/** Where a stripped span begins: the tag a reminder opens with, the roster's. */
const REMINDER_OPEN: string = MARKERS.reminder_open;

/** Where it ends: the first closing tag after the opening. */
const REMINDER_CLOSE: string = MARKERS.reminder_close;

/** How a compaction summary opens, which is no turn of the reader's. */
const CONTINUATION_PREFIX: string = MARKERS.continuation_prefix;

/** The model name of a record Claude Code wrote itself, which is no reply. */
const SYNTHETIC_MODEL: string = MARKERS.synthetic_model;

/** The whole text of a record an interrupt leaves, which is no turn of the reader's. */
const INTERRUPT_MARKERS: ReadonlySet<string> = new Set(MARKERS.interrupt_markers);

/** How a record Claude Code wrote in the user's place opens: a command, a hook's output, a memory, an editor event. */
const SYNTHETIC_USER_PREFIXES: readonly string[] = MARKERS.synthetic_user_prefixes;

/** The notice an older log writes in an assistant text's place when the API failed, with no flag: its own form, colon included, so a reply about API errors stays a reply. */
const API_ERROR_PREFIX: string = MARKERS.api_error_prefix;

/** The key of the flag on an assistant record the API failed on, the roster's. */
const API_ERROR_FLAG = MARKERS.api_error_flag;

/** The stop reasons under which a closing text is no report, each by the end it reads to, the roster's own table. */
const CONTRADICTING: Contradicting = contradictingOf(MARKERS.stop_reasons);

/** The boundary a relayed tag's name ends at, the roster's whitespace set as a class: the ECMAScript set trim() strips. */
const BOUNDARY = classOf(MARKERS.whitespace);

/** How a relayed record opens, one expression per roster entry: a plain opener, or a tag whose name ends at the boundary or its close, so a longer tag name is another tag. */
const HARNESS_OPENINGS: readonly RegExp[] = [
  ...MARKERS.harness_openings.map((opening) => new RegExp(`^${escaped(opening)}`)),
  ...MARKERS.harness_tags.map((tag) => new RegExp(`^<${escaped(tag)}[${BOUNDARY}>]`)),
];

interface Message {
  readonly role?: string;
  readonly id?: string;
  readonly model?: string;
  readonly content?: unknown;
  readonly stop_reason?: string | null;
}

/** Where a queued command came from, as the log spells it: a peer is another session or agent, not the reader. */
interface Origin {
  readonly kind?: string;
}

/** The payload of an attachment record, as the log spells it: a queued command carries what the reader typed while the assistant was still working, or what the harness queued in the reader's place. */
interface Attachment {
  readonly type?: string;
  readonly commandMode?: string;
  readonly prompt?: unknown;
  readonly isMeta?: boolean;
  readonly origin?: Origin;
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
  readonly [API_ERROR_FLAG]?: boolean;
  readonly toolUseResult?: unknown;
  readonly message?: Message;
  readonly attachment?: Attachment;
}

/** A content block as the log holds it, a tool_result block's content among its fields. */
interface ResultBlock extends Block {
  readonly content?: unknown;
}

/** The content blocks of `content`, the field named `field` of the record on `line`, a string being one text block; any other shape is refused. */
function blocksOfContent(content: unknown, line: number, field: string): readonly Block[] {
  if (content === undefined) return [];
  if (typeof content === "string") return [{ type: "text", text: content }];

  if (!Array.isArray(content)) {
    throw new SessionError(`line ${line}: ${field} is neither a string nor an array`);
  }

  const blocks: readonly unknown[] = content;
  if (blocks.some((block) => typeof block !== "object" || block === null)) {
    throw new SessionError(`line ${line}: ${field} holds an element that is not an object`);
  }

  return blocks as readonly Block[];
}

/** The content blocks of a record's message. */
function blocksOf(record: LogRecord, line: number): readonly Block[] {
  return blocksOfContent(record.message?.content, line, "message.content");
}

/** The text with every system-reminder span cut, each from its opening tag to the first closing tag after it, an opening with no closing kept. One pass over the text, so many openings cost no more than the length. */
export function withoutReminders(text: string): string {
  let kept = "";
  let from = 0;

  for (;;) {
    const open = text.indexOf(REMINDER_OPEN, from);
    if (open === -1) break;

    const close = text.indexOf(REMINDER_CLOSE, open + REMINDER_OPEN.length);
    if (close === -1) break;

    kept += text.slice(from, open);
    from = close + REMINDER_CLOSE.length;
  }

  return kept + text.slice(from);
}

function isToolResult(record: LogRecord, blocks: readonly Block[]): boolean {
  return "toolUseResult" in record || blocks.some((block) => block.type === "tool_result");
}

/** The text of a tool_result block's content: the string itself, or the texts of its text blocks joined, nothing for another shape. */
function contentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";

  const parts: readonly unknown[] = content;
  return textOf(parts.filter((part) => typeof part === "object" && part !== null) as Block[]);
}

/** The text of a tool result record: each tool_result block's content, and any text block beside it, joined by line breaks and trimmed; the harness's own words, never cut as the reader's are. */
function resultText(blocks: readonly Block[]): string {
  const texts = blocks.flatMap((block) => {
    if (block.type === "text") return [block.text ?? ""];
    if (block.type !== "tool_result") return [];

    return [contentText((block as ResultBlock).content)];
  });

  return texts.join("\n").trim();
}

/** The reader's own words in `blocks`, or undefined when they are no turn: nothing, an interrupt marker, a compaction summary, a record Claude Code wrote in the reader's place, a relay of the harness's. */
function readerText(blocks: readonly Block[]): string | undefined {
  const text = withoutReminders(textOf(blocks)).trim();
  if (text === "" || INTERRUPT_MARKERS.has(text) || text.startsWith(CONTINUATION_PREFIX)) {
    return undefined;
  }

  if (SYNTHETIC_USER_PREFIXES.some((prefix) => text.startsWith(prefix))) return undefined;
  if (HARNESS_OPENINGS.some((opening) => opening.test(text))) return undefined;

  return text;
}

/** Whether the harness marks the record as its own, no turn of the reader's whichever kind of record carries the reader's words; isSidechain, a subagent's, is keyOf's for every record. */
function isHarnessOwn(record: LogRecord): boolean {
  return record.isMeta === true || record.isCompactSummary === true;
}

/**
 * A user record placed: a tool result the harness logged under the user role as a turn of that
 * kind, with the result's text; the human's own words as a human turn; a record Claude Code wrote
 * itself, a slash command, a hook's output, an interrupt marker, a compaction summary, no turn.
 */
function placedUser(record: LogRecord, entry: Entry): Placed {
  const identity = {
    kind: "reader" as const,
    uuid: uuidText(record.uuid),
    timestamp: record.timestamp,
  };
  const message = record.message ?? {};
  if (message.role !== "user" || isHarnessOwn(record)) {
    return { ...identity, turn: "human", text: undefined };
  }

  const blocks = blocksOf(record, entry.line);
  if (isToolResult(record, blocks)) {
    return { ...identity, turn: "tool_result", text: resultText(blocks) };
  }

  const text = readerText(blocks);
  // Wordless by the blocks already read: no parse beyond main's, so a run without --survey writes and exits as main does.
  return {
    ...identity,
    turn: "human",
    text,
    wordless: text === undefined && textOf(blocks).trim() === "",
  };
}

/**
 * Whether the record is a prompt the reader typed while the assistant was still working, queued and
 * logged as an attachment: a notification the harness queued, a prompt on a record the harness
 * marks as its own or whose payload it marks as meta, and one from a peer, another session or
 * agent, are none.
 */
function isQueuedPrompt(record: LogRecord): boolean {
  const attachment = record.attachment;

  return (
    record.type === MARKERS.attachment_type &&
    !isHarnessOwn(record) &&
    attachment?.type === MARKERS.queued_command &&
    attachment.commandMode === MARKERS.prompt_mode &&
    attachment.isMeta !== true &&
    attachment.origin?.kind !== MARKERS.peer_origin
  );
}

/** The reader's text of a queued prompt, read as a user message's content is, or undefined when its text is no turn. */
function queuedText(record: LogRecord, line: number): string | undefined {
  const prompt = record.attachment?.prompt;

  return readerText(blocksOfContent(prompt, line, "attachment.prompt"));
}

/** Whether the record is one the API failed on rather than a reply: flagged as such, synthetic, or an unflagged text that begins as those do. */
function isApiError(record: LogRecord, text: string): boolean {
  const message = record.message ?? {};
  return (
    record[API_ERROR_FLAG] === true ||
    message.model === SYNTHETIC_MODEL ||
    text.startsWith(API_ERROR_PREFIX)
  );
}

/** A Claude Code log has no key of its own: the session is each record's sessionId. */
function logKey(): string {
  return "";
}

/** Every identity field the record carries held to the contract's uuid grammar, a spelling RFC 4122 allows read as the contract's text first; one outside it refuses the log by the record's line and the field, the value in no line. */
function checkedIdentity(record: Readonly<Record<string, unknown>>, line: number): void {
  for (const { field, nullable } of IDENTITY_FIELDS) {
    const value = record[field];
    if (value === undefined || (nullable && value === null)) continue;

    if (typeof value !== "string") {
      throw new SessionError(`line ${line}: ${field} is not a string`);
    }

    if (!isSessionId(uuidText(value))) {
      throw new SessionError(`line ${line}: ${field} is not a uuid`);
    }
  }
}

/** The record's session, its sessionId, and its uuid as the first-sighting key, once its identity fields pass the grammar; a record without a session id, or a sidechain record, a subagent's, belongs to none. */
function keyOf(entry: Entry): Keyed | undefined {
  checkedIdentity(entry.record, entry.line);

  const own = entry.record as LogRecord;
  if (own.sessionId === undefined || own.isSidechain === true) return undefined;

  return { session: uuidText(own.sessionId), seen: uuidText(own.uuid) };
}

/**
 * The record placed: an assistant record as the AI's, its tool calls' arguments resolved from the
 * line, a user record as the reader's or a tool's result, a queued prompt as the reader's with the
 * text the harness table leaves, any other record passed over.
 */
function placed(entry: Entry): Placed | undefined {
  const record = entry.record as LogRecord;
  if (record.type === "assistant") {
    const message = record.message ?? {};
    const blocks = blocksOf(record, entry.line);

    return {
      kind: "assistant",
      reply: {
        id: message.id,
        model: message.model,
        blocks: withArguments(blocks, entry, ["message", "content"]),
        apiError: isApiError(record, textOf(blocks)),
        stop: stopOf(message.stop_reason, CONTRADICTING),
      },
    };
  }

  if (isQueuedPrompt(record)) {
    return {
      kind: "reader",
      turn: "human",
      uuid: uuidText(record.uuid),
      timestamp: record.timestamp,
      text: queuedText(record, entry.line),
    };
  }

  return record.type === "user" ? placedUser(record, entry) : undefined;
}

/** The adapter for Claude Code's own logs. */
export const CLAUDE_CODE: Adapter = { name: "claude-code", logKey, keyOf, placed };
