// A tool call's arguments as the log wrote them, cut from the log line itself: JSON.parse rounds a
// number past 2^53 and puts an object's integer-like keys first, and either would change the
// arguments and the session id, which are the log's own. Every adapter resolves its calls'
// arguments here, from the line and the steps to the input in the record, so the worker sees one
// shape: an object as its text, a string as given, null for none. An object's text is a token-level
// copy of the span: every string, number and literal token byte for byte, the whitespace between
// tokens dropped, so key order, digits and escapes stay as written and the record stays one line;
// the strings for the lone-surrogate check are read off those tokens, the overwritten member of a
// repeated key included, and a repeated key is refused at the source, since the scrub refuses merged
// keys later.

import { AsWritten } from "../shared/stream.mts";
import {
  type Arguments,
  type Block,
  blankUnderContract,
  type Entry,
  SessionError,
} from "./adapter.mts";

/** JSON's whitespace, which a log line may hold between its tokens. */
const JSON_SPACE = new Set([" ", "\t", "\n", "\r"]);

/** What ends a number or a literal on a log line: a separator, a closing bracket, or whitespace. */
const JSON_DELIMITERS = new Set([",", "]", "}", ...JSON_SPACE]);

/** The one-character tokens of JSON's structure. */
const STRUCTURE = new Set(["{", "}", "[", "]", ":", ","]);

/** One step into a record's JSON: a member by name, or an element by position. */
export type Step = string | number;

/** Where a value's text sits on a log line: its first offset, and the offset past its last. */
type Span = readonly [start: number, end: number];

/** One token of a value's text: a bracket, a colon or a comma, or a string, number or literal, each as written. */
interface Token {
  readonly kind: "{" | "}" | "[" | "]" | ":" | "," | "string" | "scalar";
  readonly text: string;
}

/** What a read of a value's tokens yields: its compact text, every string it holds decoded, keys and values alike, and whether an object holds a key twice. */
interface Read {
  text: string;
  strings: string[];
  repeated: boolean;
}

/** The offset of the first character at or after `at` that is no JSON whitespace. */
function pastSpace(text: string, at: number): number {
  let i = at;
  while (JSON_SPACE.has(text.charAt(i))) i += 1;

  return i;
}

/** The offset past the string opening at `at`: an escaped character is skipped whole, so an escaped quote closes nothing. */
function stringEnd(text: string, at: number): number {
  let i = at + 1;
  while (i < text.length && text.charAt(i) !== '"') i += text.charAt(i) === "\\" ? 2 : 1;

  return i + 1;
}

/** The offset past the number or literal opening at `at`: the next delimiter, or the text's end. */
function scalarEnd(text: string, at: number): number {
  let i = at;
  while (i < text.length && !JSON_DELIMITERS.has(text.charAt(i))) i += 1;

  return i;
}

/** The offset past the object or array opening at `at`: past its matching bracket, the strings inside skipped whole. */
function containerEnd(text: string, at: number): number {
  let depth = 0;
  let i = at;
  while (i < text.length) {
    const character = text.charAt(i);
    if (character === '"') {
      i = stringEnd(text, i);
      continue;
    }

    if (character === "{" || character === "[") depth += 1;
    if (character === "}" || character === "]") depth -= 1;
    i += 1;
    if (depth === 0) break;
  }

  return i;
}

/** The offset past the value opening at `at`, which JSON.parse took whole already, so only where it ends is read. */
function valueEnd(text: string, at: number): number {
  const first = text.charAt(at);
  if (first === '"') return stringEnd(text, at);
  if (first === "{" || first === "[") return containerEnd(text, at);

  return scalarEnd(text, at);
}

/** The members of the object opening at `at`, in order: each name decoded, and its value's span. */
function* members(text: string, at: number): Generator<[name: string, span: Span]> {
  let i = pastSpace(text, at + 1);
  while (i < text.length && text.charAt(i) !== "}") {
    const nameEnd = stringEnd(text, i);
    const name = JSON.parse(text.slice(i, nameEnd)) as string;
    const start = pastSpace(text, pastSpace(text, nameEnd) + 1);
    const end = valueEnd(text, start);
    yield [name, [start, end]];

    i = pastSpace(text, end);
    if (text.charAt(i) === ",") i = pastSpace(text, i + 1);
  }
}

/** The elements of the array opening at `at`, in order, each by its span. */
function* elements(text: string, at: number): Generator<Span> {
  let i = pastSpace(text, at + 1);
  while (i < text.length && text.charAt(i) !== "]") {
    const end = valueEnd(text, i);
    yield [i, end];

    i = pastSpace(text, end);
    if (text.charAt(i) === ",") i = pastSpace(text, i + 1);
  }
}

/** The span of the member `key` of the object opening at `at`, the last of that name as JSON.parse keeps it, or undefined when the object has none. */
function memberSpan(text: string, at: number, key: string): Span | undefined {
  let found: Span | undefined;
  for (const [name, span] of members(text, at)) {
    if (name === key) found = span;
  }

  return found;
}

/** The span of the element at `index` of the array opening at `at`, or undefined when the array is shorter. */
function elementSpan(text: string, at: number, index: number): Span | undefined {
  let position = 0;
  for (const span of elements(text, at)) {
    if (position === index) return span;
    position += 1;
  }

  return undefined;
}

/** The span of the value under `steps` on the log line `text`, or undefined when the record holds none there. */
function spanOf(text: string, steps: readonly Step[]): Span | undefined {
  const at = pastSpace(text, 0);
  let span: Span | undefined = [at, valueEnd(text, at)];
  for (const step of steps) {
    span =
      typeof step === "number" ? elementSpan(text, span[0], step) : memberSpan(text, span[0], step);
    if (span === undefined) return undefined;
  }

  return span;
}

/** The tokens of the JSON text between `start` and `end`, each as written, the whitespace between them dropped; the text parsed already, so only each token's bounds are read. */
function* tokens(text: string, start: number, end: number): Generator<Token> {
  let i = pastSpace(text, start);
  while (i < end) {
    const character = text.charAt(i);
    if (STRUCTURE.has(character)) {
      yield { kind: character as Token["kind"], text: character };
      i += 1;
    } else if (character === '"') {
      const stop = stringEnd(text, i);
      yield { kind: "string", text: text.slice(i, stop) };
      i = stop;
    } else {
      const stop = scalarEnd(text, i);
      yield { kind: "scalar", text: text.slice(i, stop) };
      i = stop;
    }

    i = pastSpace(text, i);
  }
}

/** Read the value opening at `at` of `list` into `found`: its tokens joined, its strings decoded, each object's keys counted; the index past it. */
function readValue(list: readonly Token[], at: number, found: Read): number {
  const token = list[at];
  if (token === undefined) return at;

  found.text += token.text;
  if (token.kind === "string") found.strings.push(JSON.parse(token.text) as string);
  if (token.kind === "[") return readElements(list, at + 1, found);
  if (token.kind === "{") return readMembers(list, at + 1, found);

  return at + 1;
}

/** Read the elements of the array whose opening bracket sits before `at`; the index past its closing bracket. */
function readElements(list: readonly Token[], at: number, found: Read): number {
  let i = at;
  while (list[i] !== undefined && list[i]?.kind !== "]") {
    i = readValue(list, i, found);
    if (list[i]?.kind === ",") {
      found.text += ",";
      i += 1;
    }
  }

  found.text += "]";
  return i + 1;
}

/** Read the members of the object whose opening brace sits before `at`, a name seen twice noted; the index past its closing brace. */
function readMembers(list: readonly Token[], at: number, found: Read): number {
  const names = new Set<string>();
  let i = at;
  while (list[i] !== undefined && list[i]?.kind !== "}") {
    const key = list[i];
    if (key === undefined) break;

    const name = JSON.parse(key.text) as string;
    if (names.has(name)) found.repeated = true;
    names.add(name);
    found.strings.push(name);
    found.text += `${key.text}:`;
    // Past the name and its colon to the value.
    i = readValue(list, i + 2, found);
    if (list[i]?.kind === ",") {
      found.text += ",";
      i += 1;
    }
  }

  found.text += "}";
  return i + 1;
}

/**
 * The text of an object between `start` and `end` as a call's arguments, kept as written token by
 * token, with every string it holds for the check by its turn; an object holding a key twice, at
 * any depth, is refused at `place` on `line`.
 */
function writtenObject(
  text: string,
  start: number,
  end: number,
  line: number,
  place: string,
): AsWritten {
  const found: Read = { text: "", strings: [], repeated: false };
  readValue([...tokens(text, start, end)], 0, found);
  if (found.repeated) throw new SessionError(`line ${line}: ${place} holds a key twice`);

  return new AsWritten(found.text, found.strings);
}

/** A string a call item carries as its arguments: the text of an object kept as written when it spells one, whatever whitespace stands around or between its tokens, else the string as given. */
export function writtenString(value: string, line: number, place: string): Arguments {
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    return value;
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return value;
  return writtenObject(value, 0, value.length, line, place);
}

/**
 * The call's arguments from the value under `steps` on the record's line: an object as written, a
 * string as given, null when the record holds none there. Any other shape is refused at `place`,
 * the value never named: the contract takes an object or a string, and a null in the log is no
 * absence.
 */
export function argumentsAt(entry: Entry, steps: readonly Step[], place: string): Arguments {
  const span = spanOf(entry.text, steps);
  if (span === undefined) return null;

  const [start, end] = span;
  const first = entry.text.charAt(start);
  if (first === '"') return JSON.parse(entry.text.slice(start, end)) as string;
  if (first === "{") return writtenObject(entry.text, start, end, entry.line, place);

  throw new SessionError(`line ${entry.line}: ${place} is neither an object nor a string`);
}

/**
 * The blocks with each tool_use block's arguments resolved from the record's line, the block at
 * `index` under the members `path` carrying its input under `input`. A block whose name is no
 * string or blank is left as it is: the worker refuses or passes such a block over by its name,
 * which comes first, so its input is never read. A block that carries an arguments member of its
 * own, which no adapter resolved, is refused by line and position before anything is written there.
 */
export function withArguments(
  blocks: readonly Block[],
  entry: Entry,
  path: readonly string[],
): readonly Block[] {
  return blocks.map((block, index) => {
    if (block.type !== "tool_use") return block;
    if (typeof block.name !== "string" || blankUnderContract(block.name)) return block;

    if (block.arguments !== undefined) {
      throw new SessionError(
        `line ${entry.line}: block ${index + 1}: a tool call carries arguments the adapter did not resolve`,
      );
    }

    const place = `${path.join(".")}[${index}].input`;
    return { ...block, arguments: argumentsAt(entry, [...path, index, "input"], place) };
  });
}
