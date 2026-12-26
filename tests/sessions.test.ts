// The sessions script against its hand-written test data, requests.jsonl naming session.jsonl in
// and turns.jsonl out, and against logs written under a scratch directory of each case's own for
// what the pair cannot show, read the way the Python side will read it: the bytes of stdout, the
// exit code, one stderr line.

import { expect, test } from "bun:test";
import { mkdtempDisposableSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { type SessionsRequest, sessionTurns, turnsOf } from "../scripts/sessions.mts";
import { ILL_FORMED_RECORD } from "../scripts/shared/stream.mts";
import { type Case, type Run, readUntil, run, spawn, textOf } from "./helpers/cli.ts";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/sessions.mts";
const SESSION = "tests/data/sessions/session.jsonl";
const REQUESTS = "tests/data/sessions/requests.jsonl";
const TURNS = "tests/data/sessions/turns.jsonl";
const MISSING = "tests/data/sessions/missing.jsonl";
const SCRATCH_PREFIX = join(tmpdir(), "thirdviewbench-sessions-test-");

const SESSION_TEXT = readFileSync(join(ROOT, SESSION), "utf8");
const REQUESTS_TEXT = readFileSync(join(ROOT, REQUESTS), "utf8");
const TURNS_TEXT = readFileSync(join(ROOT, TURNS), "utf8");
const MISSING_REQUEST = `${JSON.stringify({ path: MISSING })}\n`;
const QUIET_LOG = '{"type":"summary","summary":"nothing happened"}\n';

// Enough requests that the run blocks on a full pipe before head has left, however fast it runs.
const MANY = 300;

const HUMAN_TURN =
  '{"type":"user","sessionId":"s1","uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","message":{"role":"user","content":"hi"}}';
const HUMAN_TURN_OUT =
  '{"session_id":"s1","path":"<log>","turn_index":0,"uuid":"u1","timestamp":"2026-01-02T10:00:00.000Z","text":"hi","assistant_texts":[]}\n';
const LONE_REPLY =
  '{"type":"assistant","sessionId":"s1","uuid":"a1","message":{"id":"m1","role":"assistant","content":[{"type":"text","text":"half \\ud83d"}]}}';
const SECOND_TURN =
  '{"type":"user","sessionId":"s1","uuid":"u2","timestamp":"2026-01-02T10:00:08.000Z","message":{"role":"user","content":"again"}}';

// A valid turn 0, then a reply carrying a lone surrogate gathered into turn 1: nothing of the log may be written.
const LONE_SECOND_TURN_LOG = `${HUMAN_TURN}\n${LONE_REPLY}\n${SECOND_TURN}\n`;

// The offset just inside HUMAN_TURN's content text, where bytes are spliced in below.
const CONTENT_END = HUMAN_TURN.indexOf('"content":"hi"') + '"content":"hi'.length;

// The human turn with the bytes of a lone surrogate, ED A0 BD, inside its text, which no JS string literal can spell.
const RAW_SURROGATE_LOG = Buffer.concat([
  Buffer.from(`${HUMAN_TURN.slice(0, CONTENT_END)} `),
  Buffer.from([0xed, 0xa0, 0xbd]),
  Buffer.from(`${HUMAN_TURN.slice(CONTENT_END)}\n`),
]);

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
  '{"session_id":"s1","path":"<log>","turn_index":1,"uuid":"u4","timestamp":"2026-01-02T10:00:08.000Z","text":"four?","assistant_texts":["Reading it.","The answer is four.","Noted."]}\n',
  '{"session_id":"s1","path":"<log>","turn_index":2,"uuid":"u5","timestamp":"2026-01-02T10:00:10.000Z","text":"ok","assistant_texts":["Yes."]}\n',
].join("");

/** One log read through one request, and what the Python side reads back, the log's path as <log> in stdout. */
interface LogCase extends Omit<Run, "stderr"> {
  /** The fact the case pins, in the test's name. */
  readonly name: string;

  /** The log's content, bytes where the text would not survive a JS string, as raw surrogate bytes would not. */
  readonly log: string | Uint8Array;

  /** The stderr line's error, the line naming the log and request 1, or nothing on stderr when absent. */
  readonly error?: string;
}

/** One request outside the contract, handed to turnsOf directly, and the refusal due before any log is read. */
interface ContractCase {
  readonly name: string;
  readonly request: unknown;
  readonly error: string;
}

const LOGS: readonly LogCase[] = [
  {
    name: "a truncated last line is skipped",
    log: `${HUMAN_TURN}\n{"broken\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT,
  },
  {
    name: "a log ending in two newlines",
    log: `${HUMAN_TURN}\n\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT,
  },
  {
    name: "every reply since the previous turn, oldest first, a tool call, a thinking block and a relayed notification among them skipped, and the next turn starting over",
    log: SEVERAL_REPLIES,
    exitCode: 0,
    stdout: SEVERAL_REPLIES_OUT,
  },
  {
    name: "a log with no human turn writes nothing and exits 0",
    log: QUIET_LOG,
    exitCode: 0,
    stdout: "",
  },
  {
    name: "a first line that is not JSON",
    log: '{"type":"user"\n{"type":"summary"}\n',
    exitCode: 1,
    stdout: "",
    error: "line 1 is not JSON",
  },
  {
    name: "a blank line before the last",
    log: "{}\n\n{}\n",
    exitCode: 1,
    stdout: "",
    error: "line 2 is not JSON",
  },
  {
    name: "a human turn whose record has no timestamp",
    log: '{"type":"user","sessionId":"s1","uuid":"u1","message":{"role":"user","content":"hi"}}\n',
    exitCode: 1,
    stdout: "",
    error: "turn 0 of session s1: data must have required property 'timestamp'",
  },
  {
    name: "a message.content that is a number",
    log: '{"type":"user","sessionId":"s1","uuid":"u1","timestamp":"t","message":{"role":"user","content":42}}\n',
    exitCode: 1,
    stdout: "",
    error: "line 1: message.content is neither a string nor an array",
  },
  {
    name: "a human turn whose text carries a lone surrogate, spelt as a JSON escape in the log, refuses the log by its turn, since the record would carry an escape a strict JSON reader refuses",
    log: `${HUMAN_TURN.replace('"content":"hi"', '"content":"half \\ud83d"')}\n`,
    exitCode: 1,
    stdout: "",
    error: `turn 0 of session s1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "an assistant reply carrying a lone surrogate refuses the log by the turn that gathers it, turn 1 here, the valid turn 0 before it not written either",
    log: LONE_SECOND_TURN_LOG,
    exitCode: 1,
    stdout: "",
    error: `turn 1 of session s1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "a lone surrogate in a key of the log reaches no record, since a turn is built from named fields, so the log is accepted",
    log: `${HUMAN_TURN.replace('"type":"user",', '"type":"user","\\ud83d":true,')}\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT,
  },
  {
    name: "a surrogate pair spelt as two escapes, an emoji, is written as the character itself",
    log: `${HUMAN_TURN.replace('"content":"hi"', '"content":"hi \\ud83d\\ude00"')}\n`,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT.replace('"text":"hi"', '"text":"hi \u{1F600}"'),
  },
  {
    name: "raw surrogate bytes in a text decode to replacement characters on the read, so the log is accepted with them",
    log: RAW_SURROGATE_LOG,
    exitCode: 0,
    stdout: HUMAN_TURN_OUT.replace('"text":"hi"', '"text":"hi \ufffd\ufffd\ufffd"'),
  },
];

const RUNS: readonly Case[] = [
  {
    name: "a requests file that is not there",
    args: [MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the requests","path":"${MISSING}","kind":"refused","request":null}\n`,
  },
  {
    name: "a request line that is not JSON",
    args: [],
    stdin: '{"path"\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1 is not JSON","path":"-","kind":"refused","request":1}\n',
  },
  {
    name: "a request without a path",
    args: [],
    stdin: "{}\n",
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data must have required property 'path'","path":"-","kind":"refused","request":1}\n`,
  },
  {
    name: "a log that is not there, named with its request",
    args: [],
    stdin: MISSING_REQUEST,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"ENOENT: cannot read the log","path":"${MISSING}","kind":"refused","request":1}\n`,
  },
  {
    name: "a log that is not there on request 2 leaves request 1's turns on stdout",
    args: [],
    stdin: REQUESTS_TEXT + MISSING_REQUEST,
    exitCode: 1,
    stdout: TURNS_TEXT,
    stderr: `{"error":"ENOENT: cannot read the log","path":"${MISSING}","kind":"refused","request":2}\n`,
  },
];

const CONTRACT: readonly ContractCase[] = [
  {
    name: "a numeric path, which readFileSync would take for a descriptor",
    request: { path: 5 },
    error: "line 1: data/path must be string",
  },
  {
    name: "a property beyond the contract on a log that is not there, which a read before the check would refuse as ENOENT",
    request: { path: join(ROOT, MISSING), extra: true },
    error: "line 1: data must NOT have additional properties",
  },
];

test("the parser and its test data drift apart silently: session.jsonl must still yield every record of turns.jsonl", () => {
  const turns = sessionTurns(SESSION_TEXT.split("\n"), SESSION);

  expect(turns.map((turn) => `${JSON.stringify(turn)}\n`).join("")).toBe(TURNS_TEXT);
});

test('the Python side reads the bytes: requests.jsonl names session.jsonl, and the file run, the stdin run and the "-" run print turns.jsonl exactly and exit 0', async () => {
  const whole = { exitCode: 0, stdout: TURNS_TEXT, stderr: "" };

  expect(REQUESTS_TEXT).toBe(`${JSON.stringify({ path: SESSION })}\n`);
  expect(await run(SCRIPT, [REQUESTS])).toEqual(whole);
  expect(await run(SCRIPT, [], { stdin: REQUESTS_TEXT })).toEqual(whole);
  expect(await run(SCRIPT, ["-"], { stdin: REQUESTS_TEXT })).toEqual(whole);
});

for (const { name, log, error, ...expected } of LOGS) {
  test(`the line rules and the stderr contract the Python side reads: ${name}`, async () => {
    using scratch = mkdtempDisposableSync(SCRATCH_PREFIX);
    const path = join(scratch.path, "log.jsonl");
    writeFileSync(path, log);
    const stderr =
      error === undefined
        ? ""
        : `${JSON.stringify({ error, path, kind: "refused", request: 1 })}\n`;

    expect(await run(SCRIPT, [], { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      ...expected,
      stdout: expected.stdout.replaceAll("<log>", path),
      stderr,
    });
  });
}

for (const { name, args, stdin, ...expected } of RUNS) {
  test(`the requests and the stderr contract the Python side reads: ${name}`, async () => {
    expect(await run(SCRIPT, args, { stdin })).toEqual(expected);
  });
}

test("two logs swapped would pass a quiet log between two alike silently: session.jsonl, a log with no human turn, then another log write the first's turns, nothing, then the other's, in that order", async () => {
  using scratch = mkdtempDisposableSync(SCRATCH_PREFIX);
  const quiet = join(scratch.path, "quiet.jsonl");
  const other = join(scratch.path, "other.jsonl");
  writeFileSync(quiet, QUIET_LOG);
  writeFileSync(other, SEVERAL_REPLIES);
  const requests = [SESSION, quiet, other].map((path) => `${JSON.stringify({ path })}\n`).join("");

  expect(await run(SCRIPT, [], { stdin: requests })).toEqual({
    exitCode: 0,
    stdout: TURNS_TEXT + SEVERAL_REPLIES_OUT.replaceAll("<log>", other),
    stderr: "",
  });
});

test("a log refused on its second turn after an accepted log: request 1's turns stay on stdout, nothing of request 2's follows, and the stderr line names request 2 and turn 1", async () => {
  using scratch = mkdtempDisposableSync(SCRATCH_PREFIX);
  const later = join(scratch.path, "later.jsonl");
  writeFileSync(later, LONE_SECOND_TURN_LOG);
  const requests = [SESSION, later].map((path) => `${JSON.stringify({ path })}\n`).join("");
  const error = `turn 1 of session s1: ${ILL_FORMED_RECORD}`;

  expect(await run(SCRIPT, [], { stdin: requests })).toEqual({
    exitCode: 1,
    stdout: TURNS_TEXT,
    stderr: `${JSON.stringify({ error, path: later, kind: "refused", request: 2 })}\n`,
  });
});

for (const { name, request, error } of CONTRACT) {
  test(`a request outside the contract reaches the log read silently: turnsOf refuses ${name} before any log is read, naming request 1`, async () => {
    const turns = Array.fromAsync(turnsOf([request as SessionsRequest]));

    await expect(turns).rejects.toMatchObject({ message: error, path: undefined, request: 1 });
  });
}

test("an abort between two turns of one log keeps the log's turns coming silently: after the first of session.jsonl's turns and an abort, the next ask is done", async () => {
  const departure = new AbortController();
  const turns = turnsOf([{ path: join(ROOT, SESSION) }], departure.signal);

  expect((await turns.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([turns.next(), Bun.sleep(1_000).then(() => "hung")]);

  expect(second).toEqual({ value: undefined, done: true });
});

test("a run that gathered every turn until the input ends would pass the batch runs silently: one request on a stdin held open gets its turns back before the input ends, which then closes the run at 0", async () => {
  const child = spawn(SCRIPT, []);
  child.stdin.write(REQUESTS_TEXT);
  child.stdin.flush();
  const reader = child.stdout.getReader();

  const first = await Promise.race([
    readUntil(reader, (text) => text.length >= TURNS_TEXT.length),
    Bun.sleep(4_000).then(() => "still waiting"),
  ]);
  child.stdin.end();
  const outcome = await Promise.race([child.exited, Bun.sleep(4_000).then(() => "still running")]);
  if (outcome === "still running") child.kill();

  expect([first, outcome, await textOf(child.stderr)]).toEqual([TURNS_TEXT, 0, ""]);
}, 10_000);

test("a reader that leaves early crashes the run silently: head -n 1 on a real pipe over many requests gets the first turn, exit 0, nothing on stderr", async () => {
  const result = await run(SCRIPT, [], {
    stdin: REQUESTS_TEXT.repeat(MANY),
    pipe: "head -n 1",
  });

  expect(result).toEqual({ exitCode: 0, stdout: `${TURNS_TEXT.split("\n")[0]}\n`, stderr: "" });
}, 10_000);
