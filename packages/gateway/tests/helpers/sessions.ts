// What the sessions script's test modules share: one session's id, the reader rule and the reading
// the records carry, and the records as the worker writes them, the reading line, a turn, a text
// block, the tools called between two texts and one call of them, so the modules spell an expected
// line one way.

/** The contract's ReaderRule literal, packages/bench/src/thirdviewbench/contracts/sessions.py's. */
export const RULE = "2026-12-29.1";

/** The one session the hand-built logs belong to. */
export const SESSION_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";

/** The relay patterns a run under no --relay-patterns file records. */
export const NONE = { source: "none" };

/** The line every run opens with, before any request: what the worker reads every log under. */
export function readingLine(patterns: object = NONE, logFormat = "claude-code"): string {
  const line = {
    kind: "reading",
    reader_rule: RULE,
    log_format: logFormat,
    relay_patterns: patterns,
  };

  return `${JSON.stringify(line)}\n`;
}

/** One tool call as the worker writes it: the name and the tool_use block's input as the log holds it, null when the block carries none. */
export function call(name: string, args: unknown = null): object {
  return { name, arguments: args };
}

/** A text block of an AI span, as the worker writes it. */
export function text(written: string): object {
  return { kind: "text", text: written };
}

/** The tools called between two texts, as the worker writes them: each call as `call` spells it. */
export function tools(...calls: object[]): object {
  return { kind: "tools", calls };
}

/** A turn of SESSION_ID as the modules spell one: its place, identity, kind, text and spans. */
interface TurnSpelled {
  readonly index: number;
  readonly uuid: string;
  readonly timestamp: string;
  readonly text: string;
  readonly kind: string;
  readonly before: object[];
  readonly after: object[];
}

/** The turn as the worker writes it under the claude-code adapter and no patterns file, the log's path as <log> and the sha256 of its bytes as <sha256>. */
function turnLine(turn: TurnSpelled): string {
  const record = {
    session_id: SESSION_ID,
    path: "<log>",
    log_sha256: "<sha256>",
    turn_index: turn.index,
    uuid: turn.uuid,
    timestamp: turn.timestamp,
    text: turn.text,
    kind: turn.kind,
    ai_before: turn.before,
    ai_after: turn.after,
    reader_rule: RULE,
    log_format: "claude-code",
    relay_patterns: NONE,
  };

  return `${JSON.stringify(record)}\n`;
}

/** One turn record of the reader's own words, as the worker writes it. */
export function turnOut(
  index: number,
  uuid: string,
  timestamp: string,
  text: string,
  before: object[] = [],
  after: object[] = [],
): string {
  return turnLine({ index, uuid, timestamp, text, kind: "human", before, after });
}

/** One turn record of a tool's result the harness logged under the user role, as the worker writes it. */
export function resultOut(
  index: number,
  uuid: string,
  timestamp: string,
  text: string,
  before: object[] = [],
  after: object[] = [],
): string {
  return turnLine({ index, uuid, timestamp, text, kind: "tool_result", before, after });
}
