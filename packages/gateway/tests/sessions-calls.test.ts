// The sessions script's tool calls and the user records that are the reader's turns, against logs
// written under a scratch directory of each case's own, read the way the Python side will read it:
// the bytes of stdout, the exit code, one stderr line. The span rules and the requests are
// tests/sessions.test.ts's; here, what a call carries and which user records are turns.

import { expect, setDefaultTimeout, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { scratch } from "../../../tests/helpers/scratch.ts";
import { ILL_FORMED_RECORD } from "../src/shared/stream.mts";
import { run } from "./helpers/cli.ts";
import {
  call,
  readingLine,
  resultOut,
  SESSION_ID,
  text,
  tools,
  turnOut,
} from "./helpers/sessions.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const SCRIPT = "src/sessions.mts";
const FORMAT = ["--log-format", "claude-code"];
const READING_LINE = readingLine();
const FIRST_AT = "2026-01-02T10:00:00.000Z";
const MIDDLE_AT = "2026-01-02T10:00:04.000Z";
const SECOND_AT = "2026-01-02T10:00:08.000Z";
const FIRST_UUID = "00000001-0000-4000-8000-000000000000";
const MIDDLE_UUID = "00000002-0000-4000-8000-000000000000";
const SECOND_UUID = "00000003-0000-4000-8000-000000000000";
const CALLING_UUID = "000000a1-0000-4000-8000-000000000000";
const DONE_UUID = "000000a2-0000-4000-8000-000000000000";

const OBJECT_INPUT = {
  command: "ls -la",
  paths: ["b.txt", "a.txt"],
  count: 2,
  all: true,
  note: null,
  nested: { where: "k = 1, 2" },
};

const INPUT_SHAPE = "line 2: message.content[0].input is neither an object nor a string";

/** A user record of the session: the reader's words as a string, or content blocks. */
function user(uuid: string, timestamp: string, content: unknown): string {
  return JSON.stringify({
    type: "user",
    sessionId: SESSION_ID,
    uuid,
    timestamp,
    message: { role: "user", content },
  });
}

/** An assistant record of one message holding `blocks`. */
function assistant(uuid: string, blocks: object[]): string {
  return JSON.stringify({
    type: "assistant",
    sessionId: SESSION_ID,
    uuid,
    message: { id: `m-${uuid}`, role: "assistant", model: "example-model", content: blocks },
  });
}

/** A tool_use block naming `name`, with `input` when given, as Claude Code logs a call. */
function toolUse(name: string, input?: unknown): object {
  return { type: "tool_use", id: "t1", name, ...(input === undefined ? {} : { input }) };
}

const RESULT = user(MIDDLE_UUID, MIDDLE_AT, [
  { type: "tool_result", tool_use_id: "t1", content: "a.txt" },
]);
const DONE = assistant(DONE_UUID, [{ type: "text", text: "Done." }]);

/** A log of two reader turns around the reply `called`, then after `middle`, the tool's result by default, the answer. */
function callingLine(called: string, middle = RESULT): string {
  return [
    user(FIRST_UUID, FIRST_AT, "hi"),
    called,
    middle,
    DONE,
    user(SECOND_UUID, SECOND_AT, "again"),
    "",
  ].join("\n");
}

/** A log of two reader turns around one reply that called tools with `blocks` and, after `middle`, the tool's result by default, answered. */
function calling(blocks: object[], middle = RESULT): string {
  return callingLine(assistant(CALLING_UUID, blocks), middle);
}

/** The reply calling Bash with `input`, the input's JSON text spliced in as the log wrote it, past what JSON.stringify of a JS value can spell. */
function calledWith(input: string): string {
  return (
    `{"type":"assistant","sessionId":"${SESSION_ID}","uuid":"${CALLING_UUID}","message":{"id":"m-a1",` +
    `"role":"assistant","model":"example-model","content":[{"type":"tool_use","id":"t1",` +
    `"name":"Bash","input":${input}}]}}`
  );
}

/** The three turns around `calls`: the reader's, the tool's result with the calls before it and the reply after, and the reader's again; each span is the turn before's follow-up, the same items. */
function around(calls: object[]): string {
  const called = tools(...calls);

  return (
    turnOut(0, FIRST_UUID, FIRST_AT, "hi", [], [called]) +
    resultOut(1, MIDDLE_UUID, MIDDLE_AT, "a.txt", [called], [text("Done.")]) +
    turnOut(2, SECOND_UUID, SECOND_AT, "again", [text("Done.")], [])
  );
}

/** The sha256 of a log's bytes, as the worker writes it on every turn of the log. */
function sha256Of(log: string): string {
  return new Bun.CryptoHasher("sha256").update(log).digest("hex");
}

/** An expected stdout over the log written at `path` with the text `log`: its path for <log>, the sha256 of its bytes for <sha256>. */
function ofLog(out: string, path: string, log: string): string {
  return out.replaceAll("<log>", path).replaceAll("<sha256>", sha256Of(log));
}

/** One log read through one request, and what the Python side reads back. */
interface LogCase {
  /** The fact the case pins, in the test's name. */
  readonly name: string;

  /** The reply's blocks, the tool calls among them. */
  readonly blocks: object[];

  /** The one call's input as the log's own JSON text, spliced into the reply in place of `blocks`, for a text no JS value spells. */
  readonly written?: string;

  /** The calls as the worker writes them, in order, when the log is accepted. */
  readonly calls?: object[];

  /** The stderr line's error when the log is refused, named with the log and request 1. */
  readonly error?: string;
}

const CALLS: readonly LogCase[] = [
  {
    name: "an object input is the call's arguments as the log holds it: the keys in the log's order, a list, a number, a truth, a null and a nested object as they are, a value with a comma-space and an equals sign whole",
    blocks: [toolUse("Bash", OBJECT_INPUT)],
    calls: [call("Bash", OBJECT_INPUT)],
  },
  {
    name: "a string input is the call's arguments as given",
    blocks: [toolUse("Bash", "git status")],
    calls: [call("Bash", "git status")],
  },
  {
    name: "a block with no input is a call with no arguments, null",
    blocks: [toolUse("Bash")],
    calls: [call("Bash")],
  },
  {
    name: "an empty object input is an empty object, not none",
    blocks: [toolUse("Bash", {})],
    calls: [call("Bash", {})],
  },
  {
    name: "two calls of one message are one item holding both, in the order made, each with its own arguments",
    blocks: [
      toolUse("Read", { file_path: "a.py" }),
      toolUse("Edit", { file_path: "a.py", old_string: "x", new_string: "y" }),
    ],
    calls: [
      call("Read", { file_path: "a.py" }),
      call("Edit", { file_path: "a.py", old_string: "x", new_string: "y" }),
    ],
  },
  {
    name: "an input that is a number is refused at its line and block, the value not in the line",
    blocks: [toolUse("Bash", 42)],
    error: INPUT_SHAPE,
  },
  {
    name: "an input that is a list is refused alike",
    blocks: [toolUse("Bash", ["ls"])],
    error: INPUT_SHAPE,
  },
  {
    name: "an input that is null is refused alike: none is the field's absence, not its null",
    blocks: [toolUse("Bash", null)],
    error: INPUT_SHAPE,
  },
  {
    name: "a blank tool name is refused at its line and block, as the contract's own blank rule reads it, the value not in the line",
    blocks: [toolUse(" ", {})],
    error: "line 2: block 1: a tool call's name is blank",
  },
  {
    name: "a tool name of the next-line character, blank under the contract's rule though not under a JS regex, is refused alike, where the Python side once refused the turn and the run aborted",
    blocks: [toolUse("\u0085", {})],
    error: "line 2: block 1: a tool call's name is blank",
  },
  {
    name: "a tool name that is null is refused at its line and block, where the worker once died on it",
    blocks: [{ type: "tool_use", id: "t1", name: null, input: {} }],
    error: "line 2: block 1: a tool call's name is not a string",
  },
  {
    name: "a tool name that is a number is refused alike",
    blocks: [{ type: "tool_use", id: "t1", name: 7, input: {} }],
    error: "line 2: block 1: a tool call's name is not a string",
  },
  {
    name: "a tool_use block carrying an arguments member of its own, an object, is refused before anything is resolved: no adapter wrote it, so no worker reads it",
    blocks: [{ type: "tool_use", id: "t1", name: "Bash", arguments: { command: "ls" } }],
    error: "line 2: block 1: a tool call carries arguments the adapter did not resolve",
  },
  {
    name: "a tool_use block carrying an arguments string of its own beside an input is refused alike",
    blocks: [{ type: "tool_use", id: "t1", name: "Bash", arguments: "ls", input: {} }],
    error: "line 2: block 1: a tool call carries arguments the adapter did not resolve",
  },
  {
    name: "an input holding a key twice is refused at its line and block, at the source, where the scrub would refuse the merged keys later",
    blocks: [],
    written: '{"k":"a","k":"b"}',
    error: "line 2: message.content[0].input holds a key twice",
  },
  {
    name: "a lone surrogate in an overwritten member of a repeated key is refused with the repeat, never written raw past the check",
    blocks: [],
    written: '{"k":"\\ud83d","k":"ok"}',
    error: "line 2: message.content[0].input holds a key twice",
  },
  {
    name: "a lone surrogate in an argument value refuses the log by the turn whose span holds it",
    blocks: [toolUse("Bash", { command: "half \ud83d" })],
    error: `turn 0 of session 1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "a lone surrogate in an argument key refuses the log alike, the keys walked as the values are",
    blocks: [toolUse("Bash", { "\ud83d": "x" })],
    error: `turn 0 of session 1: ${ILL_FORMED_RECORD}`,
  },
];

for (const { name, blocks, written, calls, error } of CALLS) {
  test(`what a call carries, read back by the Python side: ${name}`, async () => {
    using own = scratch("sessions-calls");
    const path = join(own.path, "log.jsonl");
    const log = written === undefined ? calling(blocks) : callingLine(calledWith(written));
    writeFileSync(path, log);
    const stdout = calls === undefined ? "" : ofLog(around(calls), path, log);
    // The refusal names the request's position and the requests file as given, never the log's path, which a listing may have stored.
    const stderr =
      error === undefined
        ? ""
        : `${JSON.stringify({ error, path: "-", kind: "refused", request: 1 })}\n`;

    const result = await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path })}\n` });

    expect(result).toEqual({
      exitCode: error === undefined ? 0 : 1,
      stdout: READING_LINE + stdout,
      stderr,
    });
    expect(result.stderr).not.toContain(own.path);
  });
}

// The place of an input's text in an expected line, filled with the text the log wrote.
const WRITTEN = "<as written>";

// The inputs a JS value cannot spell back as the log wrote them, each its own JSON text.
const AS_WRITTEN: readonly { name: string; input: string; written?: string }[] = [
  {
    name: "a number past 2^53 keeps every digit, where a JS number rounds it to its even neighbour",
    input: '{"id":9007199254740993}',
  },
  {
    name: "the even neighbour keeps its own digits too, so the two inputs stay two",
    input: '{"id":9007199254740992}',
  },
  {
    name: "an object's integer-like keys keep the log's order, where a JS object puts them first in numeric order",
    input: '{"z":1,"10":2,"2":3,"a":4}',
  },
  {
    name: "the same under nesting: an integer-like key inside a list inside an object",
    input: '{"a":{"10":[1,{"2":true}],"1":null},"b":"x"}',
  },
  {
    name: "the whitespace between the input's tokens is dropped, the text one compact line, where a string's own spaces stay",
    input: '{"command": "ls  -la",\t"paths": [ 1 , 2 ]}',
    written: '{"command":"ls  -la","paths":[1,2]}',
  },
  {
    name: "an integer of 2^60 keeps every digit",
    input: '{"id":1152921504606846976}',
  },
  {
    name: "a nested object with spaces inside a string keeps them: the string is one token, kept verbatim",
    input: '{"a":{"text":"k = 1,  2"},"b":[1,2]}',
  },
];

for (const { name, input, written } of AS_WRITTEN) {
  test(`an input is the log's own JSON text, so the Python side reads what the log holds: ${name}`, async () => {
    using own = scratch("sessions-calls");
    const path = join(own.path, "log.jsonl");
    const log = callingLine(calledWith(input));
    writeFileSync(path, log);

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      exitCode: 0,
      stdout:
        READING_LINE +
        ofLog(around([call("Bash", WRITTEN)]), path, log).replaceAll(
          `"${WRITTEN}"`,
          written ?? input,
        ),
      stderr: "",
    });
  });
}

test("a tool result under the user role is a turn of the tool_result kind with the result's text, where a plain turn in its place is a human turn: each cuts the span, and the two logs' three turns differ in the middle one alone", async () => {
  using own = scratch("sessions-calls");
  const resulted = join(own.path, "resulted.jsonl");
  const plain = join(own.path, "plain.jsonl");
  const blocks = [toolUse("Bash", { command: "ls" })];
  const resultedLog = calling(blocks);
  const plainLog = calling(blocks, user(MIDDLE_UUID, MIDDLE_AT, "words"));
  writeFileSync(resulted, resultedLog);
  writeFileSync(plain, plainLog);
  const called = tools(call("Bash", { command: "ls" }));

  expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: resulted })}\n` })).toEqual({
    exitCode: 0,
    stdout: READING_LINE + ofLog(around([call("Bash", { command: "ls" })]), resulted, resultedLog),
    stderr: "",
  });
  expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: plain })}\n` })).toEqual({
    exitCode: 0,
    stdout:
      READING_LINE +
      ofLog(
        turnOut(0, FIRST_UUID, FIRST_AT, "hi", [], [called]) +
          turnOut(1, MIDDLE_UUID, MIDDLE_AT, "words", [called], [text("Done.")]) +
          turnOut(2, SECOND_UUID, SECOND_AT, "again", [text("Done.")], []),
        plain,
        plainLog,
      ),
    stderr: "",
  });
});
