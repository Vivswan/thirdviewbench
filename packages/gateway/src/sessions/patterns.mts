// The relay patterns file --relay-patterns names: a JSON list of literal texts a relayed turn opens
// with or holds, read whole and checked against generated/sessions.schema.ts before any request, so
// a bad entry ends the worker on one line naming the file and the entry's position, never its text.
// A turn an entry matches is a relay, no turn of the reader's, under any adapter; the match is
// case-insensitive on the trimmed whole text, which is where the worker sees a turn. The file is
// recorded on every turn by its sha256, and a run under none records that fact as none.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import { Ajv2020 } from "ajv/dist/2020.js";
import type { FromSchema } from "json-schema-to-ts";

import { relayPatternsSchema } from "../../generated/sessions.schema.ts";
import { osWords } from "../shared/stream.mts";
import { SessionError } from "./adapter.mts";
import type { Turn } from "./records.mts";

/** The file as the contract declares it: a list of entries. */
type PatternsFile = FromSchema<typeof relayPatternsSchema>;

/** One entry, lowered once for the match. */
interface Entry {
  readonly match: "starts" | "contains";
  readonly text: string;
}

/** The patterns a run reads under: what every turn records of them, and the entries to match. */
export interface Patterns {
  readonly recorded: Turn["relay_patterns"];
  readonly entries: readonly Entry[];
}

/** No patterns file: nothing matches, and every turn records none. */
const NO_PATTERNS: Patterns = { recorded: { source: "none" }, entries: [] };

/** Checks the file against the contract before any request. */
const validatePatterns = new Ajv2020().compile<PatternsFile>(relayPatternsSchema);

/** The file's entries lowered, an entry repeating an earlier one's match and text refused by its position, as the contract refuses it, the error naming the file at `path`. */
function lowered(file: PatternsFile, path: string): Entry[] {
  const seen = new Set<string>();
  const entries: Entry[] = [];
  for (const [index, entry] of file.entries()) {
    const text = entry.text.toLowerCase();
    const key = `${entry.match}\n${text}`;
    if (seen.has(key)) {
      throw new SessionError(
        `the relay patterns: ${index}: the same match and text as an earlier entry`,
        { path },
      );
    }

    seen.add(key);
    entries.push({ match: entry.match, text });
  }

  return entries;
}

/** The file at `path` read, hashed and checked, or NO_PATTERNS for none; a file that cannot be read, is no JSON or is outside the contract is refused naming the file and the position, never an entry's text. */
export function readPatterns(path: string | undefined): Patterns {
  if (path === undefined) return NO_PATTERNS;

  let bytes: Buffer;
  try {
    bytes = readFileSync(path);
  } catch (error) {
    throw new SessionError(`cannot read the relay patterns: ${osWords(error)}`, { path });
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(bytes.toString("utf8"));
  } catch {
    throw new SessionError("the relay patterns are not JSON", { path });
  }

  if (!validatePatterns(parsed)) {
    throw new SessionError(`the relay patterns: ${ajvWords(validatePatterns.errors)}`, { path });
  }

  return {
    recorded: { source: "file", sha256: createHash("sha256").update(bytes).digest("hex") },
    entries: lowered(parsed, path),
  };
}

/** Ajv's first error by its position and its own fixed words: the instance path and the message, never the data. */
function ajvWords(errors: typeof validatePatterns.errors): string {
  const first = errors?.[0];
  if (first === undefined) return "outside the contract";

  const place =
    first.instancePath === "" ? "the list" : first.instancePath.slice(1).replaceAll("/", ".");
  return `${place}: ${first.message ?? "outside the contract"}`;
}

/** Whether a pattern meets the trimmed text, lowered: at its start, or anywhere in it. */
export function relayed(patterns: Patterns, text: string): boolean {
  const low = text.toLowerCase();

  return patterns.entries.some((entry) =>
    entry.match === "starts" ? low.startsWith(entry.text) : low.includes(entry.text),
  );
}
