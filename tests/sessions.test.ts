// The sessions script against its two hand-written test data files, session.jsonl in and
// turns.jsonl out, read the way the Python side will read it: the bytes of stdout, the exit code,
// one stderr line.

import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { sessionTurns } from "../scripts/sessions.mts";
import { type Case, run } from "./helpers/cli.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/sessions.mts";
const SESSION = "tests/data/sessions/session.jsonl";
const TURNS = "tests/data/sessions/turns.jsonl";
const MISSING = "tests/data/sessions/missing.jsonl";

const SESSION_TEXT = readFileSync(join(ROOT, SESSION), "utf8");
const TURNS_TEXT = readFileSync(join(ROOT, TURNS), "utf8");

const HUMAN_TURN =
  '{"type":"user","sessionId":"s1","uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","message":{"role":"user","content":"hi"}}';
const HUMAN_TURN_OUT =
  '{"session_id":"s1","path":"-","turn_index":0,"uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","text":"hi","assistant_texts":[]}\n';
const SEVERAL_REPLIES = [
  HUMAN_TURN,
  '{"type":"assistant","sessionId":"s1","uuid":"a1","message":{"id":"m1","role":"assistant","content":[{"type":"text","text":"Reading it."}]}}',
  '{"type":"assistant","sessionId":"s1","uuid":"a2","message":{"id":"m2","role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{}}]}}',
  '{"type":"user","sessionId":"s1","uuid":"u2","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"four"}]}}',
  '{"type":"assistant","sessionId":"s1","uuid":"a3","message":{"id":"m3","role":"assistant","content":[{"type":"thinking","thinking":"Four."},{"type":"text","text":"The answer is four."}]}}',
  '{"type":"user","sessionId":"s1","uuid":"u3","message":{"role":"user","content":"<task-notification>the child is done</task-notification>"}}',
  '{"type":"assistant","sessionId":"s1","uuid":"a4","message":{"id":"m4","role":"assistant","content":[{"type":"text","text":"Noted."}]}}',
  '{"type":"user","sessionId":"s1","uuid":"u4","timestamp":"2026-01-02T10:00:08.000Z","message":{"role":"user","content":"four?"}}',
  '{"type":"assistant","sessionId":"s1","uuid":"a5","message":{"id":"m5","role":"assistant","content":[{"type":"text","text":"Yes."}]}}',
  '{"type":"user","sessionId":"s1","uuid":"u5","timestamp":"2026-01-02T10:00:10.000Z","message":{"role":"user","content":"ok"}}',
  "",
].join("\n");
const SEVERAL_REPLIES_OUT = [
  HUMAN_TURN_OUT,
  '{"session_id":"s1","path":"-","turn_index":1,"uuid":"u4","timestamp":"2026-01-02T10:00:08.000Z","text":"four?","assistant_texts":["Reading it.","The answer is four.","Noted."]}\n',
  '{"session_id":"s1","path":"-","turn_index":2,"uuid":"u5","timestamp":"2026-01-02T10:00:10.000Z","text":"ok","assistant_texts":["Yes."]}\n',
].join("");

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
    name: "every reply since the previous turn, oldest first, a tool call, a thinking block and a relayed notification among them skipped, and the next turn starting over",
    args: [],
    stdin: SEVERAL_REPLIES,
    exitCode: 0,
    stdout: SEVERAL_REPLIES_OUT,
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

test("the parser and its test data drift apart silently: session.jsonl must still yield every record of turns.jsonl", () => {
  const turns = sessionTurns(SESSION_TEXT.split("\n"), SESSION);

  expect(turns.map((turn) => `${JSON.stringify(turn)}\n`).join("")).toBe(TURNS_TEXT);
});

test("the Python side reads the bytes: the file run and the stdin run print turns.jsonl exactly and exit 0", async () => {
  expect(await run(SCRIPT, [SESSION])).toEqual({ exitCode: 0, stdout: TURNS_TEXT, stderr: "" });
  expect(await run(SCRIPT, [], { stdin: SESSION_TEXT })).toEqual({
    exitCode: 0,
    stdout: withPath(TURNS_TEXT, "-"),
    stderr: "",
  });
});

for (const { name, args, stdin, ...expected } of RUNS) {
  test(`the line rules and the stderr contract the Python side reads: ${name}`, async () => {
    expect(await run(SCRIPT, args, { stdin })).toEqual(expected);
  });
}
