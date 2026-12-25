// The sessions script against its hand-written fixture pair, session.jsonl in and turns.jsonl out,
// read the way the Python side will read it: the bytes of stdout, the exit code, one stderr line.

import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { sessionTurns } from "../scripts/sessions.mts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/sessions.mts";
const SESSION = "tests/fixtures/sessions/session.jsonl";
const TURNS = "tests/fixtures/sessions/turns.jsonl";
const MISSING = "tests/fixtures/sessions/missing.jsonl";

const SESSION_TEXT = readFileSync(join(ROOT, SESSION), "utf8");
const TURNS_TEXT = readFileSync(join(ROOT, TURNS), "utf8");

const HUMAN_TURN =
  '{"type":"user","sessionId":"s1","uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","message":{"role":"user","content":"hi"}}';
const HUMAN_TURN_OUT =
  '{"session_id":"s1","path":"-","turn_index":0,"uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","text":"hi","last_assistant_text":null}\n';

const RUNS: readonly Case[] = [
  {
    name: "a truncated last line is skipped",
    args: [],
    stdin: `${HUMAN_TURN}\n{"broken\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT,
    stderr: "",
  },
  {
    name: "a log ending in two newlines",
    args: [],
    stdin: `${HUMAN_TURN}\n\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT,
    stderr: "",
  },
  {
    name: "a log that is not there",
    args: [MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the log","path":"${MISSING}"}\n`,
  },
  {
    name: "a first line that is not JSON",
    args: [],
    stdin: '{"type":"user"\n{"type":"summary"}\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1 is not JSON","path":"-"}\n',
  },
  {
    name: "a blank line before the last",
    args: [],
    stdin: "{}\n\n{}\n",
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 2 is not JSON","path":"-"}\n',
  },
  {
    name: "a human turn whose record has no timestamp",
    args: [],
    stdin:
      '{"type":"user","sessionId":"s1","uuid":"u1","message":{"role":"user","content":"hi"}}\n',
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"turn 0 of session s1: data must have required property 'timestamp'","path":"-"}\n`,
  },
  {
    name: "a message.content that is a number",
    args: [],
    stdin:
      '{"type":"user","sessionId":"s1","uuid":"u1","timestamp":"t","message":{"role":"user","content":42}}\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1: message.content is neither a string nor an array","path":"-"}\n',
  },
];

interface Run {
  readonly exitCode: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

/** One run of the script and the whole of what the Python side will read back from it. */
interface Case extends Run {
  readonly name: string;
  readonly args: readonly string[];
  readonly stdin?: string;
}

function run(args: readonly string[], stdin?: string): Run {
  const child = Bun.spawnSync(["bun", SCRIPT, ...args], {
    cwd: ROOT,
    stdin: stdin === undefined ? "ignore" : Buffer.from(stdin),
    stdout: "pipe",
    stderr: "pipe",
  });

  return {
    exitCode: child.exitCode,
    stdout: child.stdout.toString(),
    stderr: child.stderr.toString(),
  };
}

/** The expected lines with their path field set to `path`: the stdin run records "-" there. */
function withPath(jsonl: string, path: string): string {
  return jsonl
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => {
      const record: Record<string, unknown> = JSON.parse(line);
      return `${JSON.stringify({ ...record, path })}\n`;
    })
    .join("");
}

test("the parser and the fixture pair drift apart silently: session.jsonl must still yield every record of turns.jsonl", () => {
  const turns = sessionTurns(SESSION_TEXT.split("\n"), SESSION);

  expect(turns.map((turn) => `${JSON.stringify(turn)}\n`).join("")).toBe(TURNS_TEXT);
});

test("the Python side reads the bytes: the file run and the stdin run print turns.jsonl exactly and exit 0", () => {
  expect(run([SESSION])).toEqual({ exitCode: 0, stdout: TURNS_TEXT, stderr: "" });
  expect(run([], SESSION_TEXT)).toEqual({
    exitCode: 0,
    stdout: withPath(TURNS_TEXT, "-"),
    stderr: "",
  });
});

for (const { name, args, stdin, ...expected } of RUNS) {
  test(`the line rules and the stderr contract the Python side reads: ${name}`, () => {
    expect(run(args, stdin)).toEqual(expected);
  });
}
