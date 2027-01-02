// The failure markers the stand-ins read off a request's text, and the x<k> markers' counts across
// the processes of one test: whether a request is among the first k to carry a marker in a text,
// kept under $STAND_IN_COUNTS, one file per marker and text, so a stand-in the audit runs again sees
// what its earlier runs saw, and a reply carrying two markers spends one counter per marker.

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

/** Whether this request is among the first `limit` to carry `marker` in `text`, counted across processes in a file of its own under $STAND_IN_COUNTS. */
function amongTheFirst(marker: string, text: string, limit: number): boolean {
  const folder = process.env.STAND_IN_COUNTS;
  if (folder === undefined) {
    console.error("usage: a x<k> marker needs STAND_IN_COUNTS, a folder for the counts");
    process.exit(2);
  }

  const key = createHash("sha256").update(`${marker}\n${text}`, "utf8").digest("hex");
  const file = join(folder, key.slice(0, 16));
  const seen = existsSync(file) ? Number(readFileSync(file, "utf8")) : 0;
  if (seen >= limit) return false;

  writeFileSync(file, String(seen + 1));
  return true;
}

/**
 * The marker's match when it fires for this request, else undefined: a bare marker fires every
 * time, one with a count only for the first k requests carrying it.
 *
 * @param marker - the expression, its optional `count` group holding k
 */
export function firing(marker: RegExp, text: string): RegExpExecArray | undefined {
  const match = marker.exec(text);
  if (match === null) return undefined;

  const count = match.groups?.count;
  if (count === undefined || amongTheFirst(match[0], text, Number(count))) return match;

  return undefined;
}
