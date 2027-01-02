// The census over the workers' error words, in the guarantee's words: every line that describes a
// reader's log is a member of a closed set of fixed words, a figure, or a position, so no byte of a
// log line, no stored model identifier and no resolved path reaches a report, stderr or a refusal.
// The scan closes the gap no type sees: an argument that would carry a log line's text into an
// error's message, a refusal or a stderr write. It is structural: each flagged call is read from its
// opening parenthesis across lines to its closing one, every argument position judged, a template
// literal by its placeholders and bare code by the names it is rooted in. Ajv's rendering of a
// request against its own contract, validateRequest.errors, stays: a request is the Python caller's
// own input, read before any network call, so it carries no reply.

import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";

/** The gateway member's root. */
const ROOT = join(import.meta.dir, "..");

/** The workers' folder, scanned whole. */
const SCRIPTS = join(ROOT, "src");

/** The calls whose arguments are an error's message, a refusal or a stderr write, each matched at its name and read from its opening parenthesis. */
const CALLEES =
  /\bnew\s+[A-Za-z]*Error\s*\(|\bconsole\.error\s*\(|\bprocess\.stderr\.write\s*\(|\brefuse\s*\(/g;

/** The object-literal fields whose value is judged as an argument is, a failure's words, a read's shape fault or a failure line's error: the key after a brace or a comma, so a type annotation or a declaration is not one. */
const FIELDS = /(?<=[{,]\s*)\b(?:message|shape|error):\s*/g;

/** What no placeholder or bare argument may be rooted in: a reply's body, headers or content, Ajv's rendering of a reply or a record, a thrown error's first line. */
const REPLY_DERIVED =
  /errorsText\((?!validateRequest\.errors)|\.message\b|\bfirstLine(?:Of)?\(|\bdetail\b|\bresponse\b|\bbody\b|\bheaders?\b|\breply\b|\bcontent\b/;

/** The index just past the string or template literal opened by `quote` at `start`, escapes skipped. */
function quotedEnd(source: string, start: number, quote: string): number {
  for (let index = start + 1; index < source.length; index += 1) {
    const char = source[index];
    if (char === "\\") index += 1;
    else if (char === quote) return index + 1;
  }

  return source.length;
}

/** How one character moves the reader: the depth after it, and whether it ends an argument at depth zero, a comma or a closer, or a line's end for a field. */
function stepped(
  char: string,
  depth: number,
  field: boolean,
): { depth: number; ends: boolean; closes: boolean } {
  const closes = ")]}".includes(char);
  const opens = "([{".includes(char);
  const ends = depth === 0 && (char === "," || closes || (field && char === "\n"));

  return { depth: depth + (opens ? 1 : 0) - (closes && depth > 0 ? 1 : 0), ends, closes };
}

/** The argument expressions of a call or a field value starting at `start`, read across lines: split at top-level commas, ended by the closing parenthesis, brace or bracket of the enclosing one, or for a field by the line's end. */
export function argumentsOf(source: string, start: number, field = false): string[] {
  const found: string[] = [];
  let depth = 0;
  let from = start;
  let index = start;
  while (index < source.length) {
    const char = source[index] ?? "";
    if (char === '"' || char === "'" || char === "`") {
      index = quotedEnd(source, index, char);
      continue;
    }
    const step = stepped(char, depth, field);
    depth = step.depth;
    if (step.ends) {
      found.push(source.slice(from, index));
      from = index + 1;
      if (step.closes || field) break;
    }
    index += 1;
  }

  return found.map((argument) => argument.trim()).filter((argument) => argument !== "");
}

/** Why `argument` is outside the rule, or undefined: a template placeholder or bare code rooted in a reply-derived name, an error's `.message` narrowed to a class just before excepted. */
function faultOf(argument: string, guarded: boolean): string | undefined {
  const placeholders = [...argument.matchAll(/\$\{([^}]*)\}/g)].map((hole) => hole[1] ?? "");
  const derived = placeholders.filter((expression) => REPLY_DERIVED.test(expression));
  if (derived.length > 0) return `interpolates ${derived.join(", ")}`;

  const bare = argument.replace(/`(?:[^`\\]|\\.)*`|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'/g, '""');
  if (guarded && /^\w+\.message$/.test(bare)) return undefined;
  if (REPLY_DERIVED.test(bare)) return `passes ${bare}`;

  return undefined;
}

/** Whether the lines just before `index`, three at most, narrow an error to a class by an instanceof or the worker's own type guard, so its `.message` is a house error's fixed words. */
function narrowed(source: string, index: number): boolean {
  const before = source.slice(0, index).split("\n").slice(-4).join("\n");

  return /\binstanceof\b|\.failed\(/.test(before);
}

/** Each argument of a flagged call or field of `source` outside the rule, by the module's path and the call's 1-based line. */
export function leaks(source: string, module: string): string[] {
  const found: string[] = [];
  for (const pattern of [CALLEES, FIELDS]) {
    for (const match of source.matchAll(pattern)) {
      const start = match.index + match[0].length;
      const line = source.slice(0, match.index).split("\n").length;
      const guarded = narrowed(source, match.index);
      const judged = argumentsOf(source, start, pattern === FIELDS);
      for (const argument of judged) {
        const fault = faultOf(argument, guarded);
        if (fault !== undefined) found.push(`${module}:${line}: ${fault}`);
      }
    }
  }

  return found;
}

/**
 * Every module under src/ that meets a reader's log: every module under shared/, which the
 * workers share, and the sessions worker with its adapters under sessions/, whose input is the
 * reader's own words.
 */
function scannedModules(): string[] {
  const found: string[] = [];
  for (const entry of readdirSync(SCRIPTS, { withFileTypes: true, recursive: true })) {
    if (!entry.isFile() || !/\.m?ts$/.test(entry.name)) continue;
    const path = join(entry.parentPath, entry.name);
    const under = relative(SCRIPTS, path);
    const shared = ["shared/", "sessions/"].some((folder) => under.startsWith(folder));
    if (shared || under === "sessions.mts") found.push(path);
  }

  return found.sort();
}

/** The worker `module`'s source with `planted` appended, and the 1-based line the planted text starts on. */
function planted(planted: string, module = "sessions.mts"): { source: string; line: number } {
  const own = readFileSync(join(SCRIPTS, module), "utf8");

  return { source: `${own}\n${planted}\n`, line: own.split("\n").length + 1 };
}

test("no error message, failure words, refusal or stderr write of a module that meets a log interpolates or passes the reply's body, headers, content, Ajv's rendering or an error's first line", () => {
  const modules = scannedModules().map((path) => relative(ROOT, path));

  expect(modules).toContain("src/sessions.mts");
  expect(modules).toContain("src/sessions/records.mts");
  expect(modules).toContain("src/sessions/claude-code.mts");
  expect(
    modules.flatMap((module) => leaks(readFileSync(join(ROOT, module), "utf8"), module)),
  ).toEqual([]);
});

test("a planted interpolation of a log line's content into the sessions worker's refusal is found by its module and the call's line", () => {
  const { source, line } = planted(
    `throw new SessionError(\`line \${entry.line}: \${firstLine(entry.record.content)}\`);`,
    "sessions.mts",
  );

  expect(leaks(source, "src/sessions.mts")).toEqual([
    `src/sessions.mts:${line}: interpolates firstLine(entry.record.content)`,
  ]);
});

test("a planted interpolation of a parse error's first line, in a constructor spread over lines with the literal far from the parenthesis, is found by its module and the call's line", () => {
  const { source, line } = planted(
    `throw new SessionError(\n${" ".repeat(60)}// a comment holding the window open\n${" ".repeat(60)}\`the log answered outside its shape: \${firstLine(detail)}\`,\n  line,\n);`,
  );

  expect(leaks(source, "src/sessions.mts")).toEqual([
    `src/sessions.mts:${line}: interpolates firstLine(detail)`,
  ]);
});

test("a planted template literal as the second argument of refuse() and a planted bare reply.content under console.error are each found", () => {
  const second = planted(
    [
      "refuse(program, `option $",
      "{flag} refused: $",
      '{reply.content}`, "rerun with --help");',
    ].join(""),
  );
  const bare = planted("console.error(reply.content);");

  expect([
    leaks(second.source, "src/sessions.mts"),
    leaks(bare.source, "src/sessions.mts"),
  ]).toEqual([
    [`src/sessions.mts:${second.line}: interpolates reply.content`],
    [`src/sessions.mts:${bare.line}: passes reply.content`],
  ]);
});
