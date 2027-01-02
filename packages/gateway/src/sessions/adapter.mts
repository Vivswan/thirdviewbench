// What a format adapter is to the sessions worker: the record shapes every adapter hands on, the
// placing of one record under a session key as the reader's or the AI's, the ids derived for a
// record that carries none, and the failure the worker reports as one JSON line. The three
// adapters, claude-code.mts, generic.mts and codex.mts, differ in what a record is and which records
// are the reader's; the gathering of turns and spans in sessions.mts is one and the same over any.

import { createHash } from "node:crypto";

import { Ajv2020 } from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import type { FromSchema } from "json-schema-to-ts";

import { type stopTableSchema, turnSchema } from "../../generated/sessions.schema.ts";
import type { AsWritten } from "../shared/stream.mts";
import type { Turn } from "./records.mts";

/** The namespace of a derived session key and turn uuid, the bytes of GENERIC_NAMESPACE in packages/bench/src/thirdviewbench/contracts/sessions.py, so the scan derives the same ids. */
const NAMESPACE = Buffer.from("3b4d7f2e9c1a4e8b8d6f5a2c1e0b9f47", "hex");

/** The prefix RFC 4122 puts before a uuid in a URN, which the worker takes off at its boundary. */
const URN_PREFIX = "urn:uuid:";

/** Ajv as the worker holds a record to the contract: the discriminator keyword for its unions, and the formats beside each form's pattern, uuid from ajv-formats and date-time defined below. */
export const AJV = addFormats(new Ajv2020({ discriminator: true }), {
  mode: "full",
  formats: ["date", "uuid"],
});

/** Whether a text is a day of the calendar: ajv-formats' date in full mode, integer year, month and day under the leap rule. */
const isDate = AJV.compile<string>({ type: "string", format: "date" });

/**
 * The contract's date-time as the worker reads it: the schema's pattern carries the grammar, and the
 * calendar is read on the date part alone, so no fraction is ever a number. ajv-formats' own date-time
 * reads the seconds as a float and rounds fifteen nines past 59, a stamp the contract admits.
 */
AJV.addFormat("date-time", {
  type: "string",
  validate: (text: string) => isDate(text.slice(0, text.indexOf("T"))),
});

/** Whether a text is an id in the contract's HarnessSessionId form, the one grammar of a session id, a turn uuid and a parent uuid alike: an id outside it is refused before it could become the key a refusal names. */
export const isSessionId = AJV.compile<string>(turnSchema.properties.session_id);

/** A uuid's text as the contract spells one, lowercase and without the URN prefix: the worker's one normalization, so a spelling RFC 4122 allows reads as the same id; a non-string passes through for the contract to refuse. */
export function uuidText<Text extends string | undefined>(value: Text): Text {
  if (typeof value !== "string") return value;

  const lower = value.toLowerCase();
  return (lower.startsWith(URN_PREFIX) ? lower.slice(URN_PREFIX.length) : lower) as Text;
}

/** The adapters' names, the values of --log-format, as the contract lists them. */
export type LogFormat = Turn["log_format"];

/** What a turn under the user role is, as the contract lists it: the reader's own words, or a tool's result the harness logged there. */
export type TurnKind = Turn["kind"];

/** A tool call's arguments as an adapter resolves them from the record's own shape: an object input kept as the text the log wrote, a string input as given, null where the record carries none. */
export type Arguments = AsWritten | string | null;

/**
 * One adapter's stop table, the shape generated/sessions.schema.ts declares: its harness's words
 * under which a closing text is no report, each with the end it reads to, and the words that leave
 * the shape deciding. Each adapter reads its own, emitted from its roster under generated/.
 */
export type StopTable = FromSchema<typeof stopTableSchema>;

/** The ends a stop reason reads a closing text into, each no report: the contract's ContradictingEnd, as a table's entries declare it. */
type ContradictingEnd = StopTable["contradicting_stop_reasons"][string]["end"];

/**
 * A reply's stop reason as an adapter reads it for the session's end: none, a reason the record
 * leaves null, empty, absent or of no string shape; contradicts, a word under which a closing
 * text is no report, with the end it reads to; shape, any other word, the shape deciding. The
 * word rides to the tail, where the survey reads it against the roster for the run's facts, and
 * beside it the harness's own word for why the output is incomplete where its format writes one,
 * codex's incomplete_details.reason, undefined where the record carries none.
 */
export type Stop =
  | { readonly kind: "none" }
  | {
      readonly kind: "contradicts";
      readonly word: string;
      readonly end: ContradictingEnd;
      readonly incompleteReason: string | undefined;
    }
  | {
      readonly kind: "shape";
      readonly word: string;
      readonly incompleteReason: string | undefined;
    };

/** A format's contradicting stop words, each by the end it reads a closing text into. */
export type Contradicting = ReadonlyMap<string, ContradictingEnd>;

/** Whitespace as the Python contract reads it, str.isspace, which the door judges a reply by: JavaScript's \s lacks U+001C to U+001F and U+0085 and holds U+FEFF, so a text is blank here exactly when the door says so. */
const CONTRACT_SPACES = new Set([
  ...[0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680],
  ...Array.from({ length: 11 }, (_, index) => 0x2000 + index),
  ...[0x2028, 0x2029, 0x202f, 0x205f, 0x3000],
]);

/** A content block as any adapter reads one: its type, a text block's text, a tool call's name as the record holds it and its arguments where the adapter resolves them. */
export interface Block {
  readonly type: string;
  readonly text?: string;
  readonly name?: unknown;
  readonly arguments?: Arguments;
}

/** A record parsed from one line of a log, with the 1-based line, which a refusal names, and the line's text, which the adapter's key of the log is derived from when the record is the first. */
export interface Entry {
  readonly line: number;
  readonly text: string;
  readonly record: Readonly<Record<string, unknown>>;
}

/** The session a record belongs to and the key the first-sighting rule reads: a record seen under its key before is skipped, and a record with no key is never a duplicate. */
export interface Keyed {
  readonly session: string;
  readonly seen: string | undefined;
}

/**
 * The AI's message of an assistant record as an adapter hands it on: the id split replies share, the
 * model, its blocks with the arguments resolved, whether the API failed on it rather than answered,
 * and its stop reason's reading, none for a format that records no stop reason.
 */
export interface Reply {
  readonly id: string | undefined;
  readonly model: string | undefined;
  readonly blocks: readonly Block[];
  readonly apiError: boolean;
  readonly stop: Stop;
}

/**
 * The reader's record as an adapter hands it on: the identity the turn carries, what the turn is
 * under the user role, and the text the adapter's own rules yield, or undefined when the record is
 * no turn by those rules, a relay of the harness's or a record with no words; and whether it is a
 * record of the user's with no words and no tool result, which --survey counts.
 */
export interface ReaderRecord {
  readonly kind: "reader";
  readonly turn: TurnKind;
  readonly uuid: string | undefined;
  readonly timestamp: string | null | undefined;
  readonly text: string | undefined;
  readonly wordless?: boolean;
}

/** The AI's record as an adapter hands it on. */
interface AssistantRecord {
  readonly kind: "assistant";
  readonly reply: Reply;
}

/** A record placed by an adapter: the reader's or the AI's. */
export type Placed = ReaderRecord | AssistantRecord;

/** One format adapter: how a log's records are read under --log-format's value. */
export interface Adapter {
  readonly name: LogFormat;

  /** The log's own key, derived once from the text of its first record that parses, a record the adapter cannot read refusing the log whole: the generic adapter's session key, nothing under claude-code, whose session is each record's own. */
  logKey(first: string): string;

  /**
   * The record's session key and first-sighting key, or undefined for a record outside every
   * session: `key` is logKey's. Every record passes here first, so an identity field the format
   * reads off the record is held to the contract's grammar here, refused by the entry's line and
   * the field.
   */
  keyOf(entry: Entry, key: string): Keyed | undefined;

  /** The record placed as the reader's or the AI's, or undefined for a record of another kind, which the worker passes over; `key` as in keyOf. */
  placed(entry: Entry, key: string): Placed | undefined;
}

/** What a failure is about beyond its words: a file, the 1-based request whose log failed, or the 1-based line of the requests file that is no request; the log itself is never named. */
export interface About {
  readonly path?: string;
  readonly request?: number;
  readonly line?: number;
}

/** A failure the command reports as one JSON line on stderr: its words, and what it is about. */
export class SessionError extends Error {
  readonly path: string | undefined;
  readonly request: number | undefined;
  readonly line: number | undefined;

  constructor(message: string, about: About = {}) {
    super(message);
    this.path = about.path;
    this.request = about.request;
    this.line = about.line;
  }
}

/** The text blocks' texts, joined by line breaks. */
export function textOf(blocks: readonly Block[]): string {
  return blocks
    .filter((block) => block.type === "text")
    .map((block) => block.text ?? "")
    .join("\n");
}

/**
 * The contradicting words of a format's stop table, each by the end it reads a closing text into:
 * what stopOf reads a reply's stop reason against. A shape-deciding word and a word in neither list
 * read alike here, shape, the survey telling them apart by the word on the tail.
 */
export function contradictingOf(
  table: Pick<StopTable, "contradicting_stop_reasons">,
): Contradicting {
  return new Map(
    Object.entries(table.contradicting_stop_reasons).map(([word, { end }]) => [word, end]),
  );
}

/**
 * The reading of a stop reason `word` against the format's contradicting words: none for a value
 * that is no non-empty string, shape for a word that contradicts nothing. `reason`, the harness's
 * word for why the output is incomplete, rides beside the word when it is a non-empty string.
 */
export function stopOf(word: unknown, contradicting: Contradicting, reason?: unknown): Stop {
  if (typeof word !== "string" || word === "") return { kind: "none" };

  const incompleteReason = typeof reason === "string" && reason !== "" ? reason : undefined;
  const end = contradicting.get(word);
  if (end === undefined) return { kind: "shape", word, incompleteReason };

  return { kind: "contradicts", word, end, incompleteReason };
}

/** Whether the text is blank by the Python contract's rule, every code point one of its whitespace. */
export function blankUnderContract(text: string): boolean {
  for (const character of text) {
    if (!CONTRACT_SPACES.has(character.codePointAt(0) ?? -1)) return false;
  }

  return true;
}

/** A uuid5 under NAMESPACE over `name`, as Python's uuid5 derives one, so both readers derive the same ids. */
export function uuid5(name: string): string {
  const digest = createHash("sha1").update(NAMESPACE).update(name, "utf8").digest();

  // The version and variant bits of a uuid5, as every uuid5 carries them.
  digest[6] = ((digest[6] ?? 0) & 0x0f) | 0x50;
  digest[8] = ((digest[8] ?? 0) & 0x3f) | 0x80;
  const hex = digest.subarray(0, 16).toString("hex");

  return [
    hex.slice(0, 8),
    hex.slice(8, 12),
    hex.slice(12, 16),
    hex.slice(16, 20),
    hex.slice(20, 32),
  ].join("-");
}

/** The uuid of a reader's record that carries none of its own: a uuid5 over the session key, the record's line and its text as joined, each on a line of its own, as generic_turn_id in packages/bench/src/thirdviewbench/contracts/sessions.py derives it. */
export function derivedTurnId(key: string, line: number, text: string): string {
  return uuid5(`${key}\n${line}\n${text}`);
}
