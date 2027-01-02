// The generic adapter: a role-and-message JSONL, one record a line. A row's
// kind is its type, else its role when the type is absent or null, and user and assistant alone
// count; its words sit under any of four spellings, the message as an object, the message as text,
// the content on the row, or the text on the row; the content is a string or a list of blocks or
// strings, a text block without text no text; rows come in file order, and assistant rows sharing
// a message id join into one reply. A row carries no session id, uuid or timestamp of its own: the
// session key is a uuid5 over the log's first record, the file's name a label alone, the turn's
// uuid a uuid5 over that key, the line and the text, and the timestamp the row's when it has one.
// Two logs whose first records are byte-identical derive one key: within one walk the second with
// other content is refused by position, never merged, and a stored copy whose content derives
// another key than its index names meets no session, as the scan's reader and the walk hold it.
// The key is derived from the first record that parses, every record of a log passing this
// adapter's reading or the log refused whole; the scan, which refuses a row and keeps the rest,
// keys on the first row its own contract passes. A tool call closes the reply open before it,
// in the row or an earlier row sharing the id, and the text after it opens a reply the next row
// sharing the id joins; a tool block without a name is refused by its position.
// No structural relay rule: a text wrapped in a tag of the reader's own is a turn, and
// --relay-patterns alone drops a relay. A row carries no stop reason, so a reply's end is its
// shape alone and the reason reads as absent. The scan's generic reader in
// packages/bench/src/thirdviewbench/data/scan reads every one of these rules the same way.

import {
  type Adapter,
  type Block,
  derivedTurnId,
  type Entry,
  type Keyed,
  type Placed,
  SessionError,
  textOf,
  uuid5,
} from "./adapter.mts";
import { withArguments } from "./arguments.mts";

/** The two kinds of row the adapter reads. */
const KINDS = new Set(["user", "assistant"]);

/** A row's message when it is an object, as the log spells it. */
interface Message {
  readonly id?: string;
  readonly model?: string;
  readonly content?: unknown;
}

/** The fields of a row the adapter reads, under the four spellings of the words. */
interface Row {
  readonly type?: unknown;
  readonly role?: unknown;
  readonly id?: unknown;
  readonly model?: unknown;
  readonly timestamp?: unknown;
  readonly message?: unknown;
  readonly content?: unknown;
  readonly text?: unknown;
}

/** A value as the id split replies join by: a string, or none, a null id being an absent id, as the scan reads it. */
function idOf(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

/** The row's kind: its type, else its role when the type is absent or null, when either is one of the two read. */
function kindOf(row: Row): "user" | "assistant" | undefined {
  const kind = row.type ?? row.role;
  if (typeof kind !== "string" || !KINDS.has(kind)) return undefined;

  return kind as "user" | "assistant";
}

/** Whether a block carries words the adapter reads: a text block whose text is a string, or any block of another type. */
function hasWords(block: Block): boolean {
  return block.type !== "text" || typeof block.text === "string";
}

/**
 * The blocks of `content`, the field `field` of the row of `entry`: a string one text block, a
 * list's strings text blocks and its objects blocks, a tool block's input its arguments as the log
 * wrote it, a text block without text left out, nothing for none; any other shape is refused.
 */
function blocksOfContent(content: unknown, entry: Entry, field: string): readonly Block[] {
  const { line } = entry;
  if (content === undefined || content === null) return [];
  if (typeof content === "string") return [{ type: "text", text: content }];

  if (!Array.isArray(content)) {
    throw new SessionError(`line ${line}: ${field} is neither a string nor an array`);
  }

  const blocks: readonly unknown[] = content;
  if (
    blocks.some(
      (block) => (typeof block !== "object" || block === null) && typeof block !== "string",
    )
  ) {
    throw new SessionError(
      `line ${line}: ${field} holds an element that is neither an object nor a string`,
    );
  }

  const read = blocks.map(
    (block) => (typeof block === "string" ? { type: "text", text: block } : block) as Block,
  );
  const unnamed = read.findIndex(
    (block) => block.type === "tool_use" && typeof block.name !== "string",
  );
  if (unnamed !== -1) {
    throw new SessionError(`line ${line}: block ${unnamed + 1}: a tool block without a name`);
  }

  return withArguments(read, entry, field.split(".")).filter(hasWords);
}

/** The row's words from the first of the four spellings it carries: the blocks, and the id its replies join by; no blocks for a row without words. */
function wordsOf(row: Row, entry: Entry): { blocks: readonly Block[]; id: string | undefined } {
  const { line } = entry;
  if ("message" in row) {
    const message = row.message;
    if (typeof message === "string") {
      return { blocks: [{ type: "text", text: message }], id: undefined };
    }
    if (message === null || message === undefined) return { blocks: [], id: undefined };
    if (typeof message !== "object" || Array.isArray(message)) {
      throw new SessionError(`line ${line}: message is neither a string nor an object`);
    }

    const own = message as Message;
    return { blocks: blocksOfContent(own.content, entry, "message.content"), id: idOf(own.id) };
  }

  if ("content" in row)
    return { blocks: blocksOfContent(row.content, entry, "content"), id: idOf(row.id) };
  if (typeof row.text === "string")
    return { blocks: [{ type: "text", text: row.text }], id: undefined };

  return { blocks: [], id: undefined };
}

/** The log's session key: a uuid5 over the text of its first record that parses, every record passing this adapter or the log refused, as generic_session_key in packages/bench/src/thirdviewbench/contracts/sessions.py derives it. */
function logKey(first: string): string {
  return uuid5(first);
}

/** The model a reply names, under the spelling its words take: the message's when the message is an object, else the row's own, beside content or text on the row. */
function modelOf(row: Row): string | undefined {
  const message = row.message;
  const named =
    typeof message === "object" && message !== null ? (message as Message).model : row.model;

  return typeof named === "string" ? named : undefined;
}

/** Every row of a log is the one session's, the log's derived key, and none is a duplicate, since a row carries no uuid. */
function keyOf(_entry: Entry, key: string): Keyed | undefined {
  return { session: key, seen: undefined };
}

/**
 * The row placed: an assistant row as the AI's, never one the API failed on; a user row as the
 * reader's, its uuid derived over the session key, the line and the words as joined, its timestamp
 * the row's string when it has one, its text the words trimmed, or none for a row without words.
 */
function placed(entry: Entry, key: string): Placed | undefined {
  const row = entry.record as Row;
  const kind = kindOf(row);
  if (kind === undefined) return undefined;

  const { blocks, id } = wordsOf(row, entry);
  if (kind === "assistant") {
    const reply = {
      id,
      model: modelOf(row),
      blocks,
      apiError: false,
      stop: { kind: "none" as const },
    };
    return { kind, reply };
  }

  const joined = textOf(blocks);
  const text = joined.trim();

  return {
    kind: "reader",
    turn: "human",
    uuid: derivedTurnId(key, entry.line, joined),
    timestamp: typeof row.timestamp === "string" ? row.timestamp : null,
    text: text === "" ? undefined : text,
  };
}

/** The adapter for a generic role-and-message JSONL. */
export const GENERIC: Adapter = { name: "generic", logKey, keyOf, placed };
