// The sessions script against its hand-written test data, a request naming session.jsonl in and
// turns.jsonl out under the claude-code adapter, generic.jsonl in and generic-turns.jsonl out
// under the generic one, and against logs written under a scratch directory of each case's own for
// what the pairs cannot show, read the way the Python side will read it: the bytes of stdout, the
// exit code, one stderr line.

import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { type Scratch, scratch } from "../../../tests/helpers/scratch.ts";
import { withoutReminders } from "../src/sessions/claude-code.mts";
import {
  readingOf,
  recordsOf,
  type SessionsRequest,
  sessionRecords,
} from "../src/sessions/records.mts";
import { ILL_FORMED_RECORD, wellFormedJson } from "../src/shared/stream.mts";
import { type Case, type Run, readUntil, run, spawn, textOf } from "./helpers/cli.ts";
import {
  call,
  NONE,
  RULE,
  readingLine,
  resultOut,
  text,
  tools,
  turnOut,
} from "./helpers/sessions.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "src/sessions.mts";
const SESSION = "tests/data/sessions/session.jsonl";
const TURNS = "tests/data/sessions/turns.jsonl";
const TAILS = "tests/data/sessions/tails.jsonl";
const MISSING = "tests/data/sessions/missing.jsonl";
const PATTERNS = "tests/data/sessions/relay-patterns.json";
const GENERIC = "tests/data/sessions/generic.jsonl";
const GENERIC_TURNS = "tests/data/sessions/generic-turns.jsonl";
const GENERIC_TAILS = "tests/data/sessions/generic-tails.jsonl";

// The flags the harness marks a record with, read before its blocks: isMeta and isCompactSummary mark the harness's own record, isSidechain a subagent's.
const HARNESS_FLAGS = ["isMeta", "isCompactSummary", "isSidechain"] as const;

const FORMAT = ["--log-format", "claude-code"];
const PATTERNED = [...FORMAT, "--relay-patterns", PATTERNS];
const CLAUDE_CODE = readingOf("claude-code");
const WITH_PATTERNS = readingOf("claude-code", join(import.meta.dir, "..", PATTERNS));

const SESSION_TEXT = readFileSync(join(ROOT, SESSION), "utf8");
const SESSION_SHA256 = createHash("sha256")
  .update(readFileSync(join(ROOT, SESSION)))
  .digest("hex");
const REQUESTS_TEXT = `${JSON.stringify({ path: SESSION })}\n`;
const TURNS_TEXT = readFileSync(join(ROOT, TURNS), "utf8");
const TAILS_TEXT = readFileSync(join(ROOT, TAILS), "utf8");
const GENERIC_TEXT = readFileSync(join(ROOT, GENERIC), "utf8");
const GENERIC_SHA256 = createHash("sha256")
  .update(readFileSync(join(ROOT, GENERIC)))
  .digest("hex");
const GENERIC_TURNS_TEXT = readFileSync(join(ROOT, GENERIC_TURNS), "utf8");
const GENERIC_TAILS_TEXT = readFileSync(join(ROOT, GENERIC_TAILS), "utf8");
const PATTERNS_SHA256 = createHash("sha256")
  .update(readFileSync(join(ROOT, PATTERNS)))
  .digest("hex");

const NONE_TEXT = JSON.stringify(NONE);
const FILE = { source: "file", sha256: PATTERNS_SHA256 };

// The file runs' requests file, written in beforeAll under a scratch folder of this module's own: the example under tests/data carries the contract's absolute example path, which no run here could open.
let requestsFolder: Scratch | undefined;
let REQUESTS = "";

beforeAll(() => {
  requestsFolder = scratch("sessions-requests");
  REQUESTS = join(requestsFolder.path, "requests.jsonl");
  writeFileSync(REQUESTS, REQUESTS_TEXT);
});

afterAll(() => {
  requestsFolder?.remove();
});

/** An expected output written for a run under no patterns file, as the same run under the test data's file writes it: the one field moved. */
function patterned(out: string): string {
  return out.replaceAll(NONE_TEXT, JSON.stringify(FILE));
}
const MISSING_REQUEST = `${JSON.stringify({ path: MISSING })}\n`;
const FOLDER_REQUEST = `${JSON.stringify({ path: dirname(SESSION) })}\n`;
const QUIET_LOG = '{"type":"summary","summary":"nothing happened"}\n';
const MANY = 300;

const REMINDER_CASES: readonly (readonly [string, string, string])[] = [
  ["a span goes whole", "keep <system-reminder>\nnoise\n</system-reminder> this", "keep  this"],
  [
    "two spans go, the text between stays",
    "a<system-reminder>x</system-reminder>b<system-reminder>y</system-reminder>c",
    "abc",
  ],
  [
    "a span runs to the first closing after its opening",
    "a<system-reminder>x<system-reminder>y</system-reminder>b",
    "ab",
  ],
  ["an opening with no closing stays", "a<system-reminder>x", "a<system-reminder>x"],
  ["a closing alone stays", "a</system-reminder>b", "a</system-reminder>b"],
  ["text without a tag is itself", "plain words", "plain words"],
];

const READING_LINE = readingLine(NONE);
const PATTERNED_LINE = readingLine(FILE);
const GENERIC_LINE = readingLine(NONE, "generic");
const FIRST_AT = "2026-01-02T10:00:00.000Z";
const MIDDLE_AT = "2026-01-02T10:00:04.000Z";
const SECOND_AT = "2026-01-02T10:00:08.000Z";

const HUMAN_TURN =
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000001-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:00.000Z","message":{"role":"user","content":"hi"}}';
const LONE_REPLY =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a1-0000-4000-8000-000000000000","message":{"id":"m1","role":"assistant","content":[{"type":"text","text":"half \\ud83d"}]}}';
const SECOND_TURN =
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000002-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:08.000Z","message":{"role":"user","content":"again"}}';
const REPLY =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a0-0000-4000-8000-000000000000","message":{"id":"m0","role":"assistant","content":[{"type":"text","text":"Reading it."}]}}';
const SECOND_REPLY =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a8-0000-4000-8000-000000000000","message":{"id":"m8","role":"assistant","content":[{"type":"text","text":"Noted."}]}}';
/** A tool result the harness logged under the user role, `more` the record's own further fields, a flag among them. */
function toolResult(more: Record<string, unknown> = {}): string {
  return JSON.stringify({
    type: "user",
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    uuid: "00000002-0000-4000-8000-000000000000",
    timestamp: "2026-01-02T10:00:03.000Z",
    message: {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: "t1", content: "four" }],
    },
    ...more,
  });
}
const TOOL_RESULT = toolResult();
const FLAGGED_PLAIN =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a6-0000-4000-8000-000000000000","isApiErrorMessage":true' +
  ',"message":{"id":"m6","role":"assistant","model":"example-model","content":[{"type":"text","text":"The request failed."}]}}';
const SYNTHETIC_PLAIN =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a7-0000-4000-8000-000000000000","message":{"id":"m7","role":"assistant","model":"<synthetic>","content":[{"type":"text","text":"Retrying."}]}}';
const ABOUT_API_ERRORS =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a5-0000-4000-8000-000000000000"' +
  ',"message":{"id":"m5","role":"assistant","model":"example-model","content":[{"type":"text","text":"API Errors are usually transient."}]}}';
const UNFLAGGED_API_ERROR =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a9-0000-4000-8000-000000000000","message":{"id":"m9","role":"assistant","model":"example-model","content":[{"type":"text","text":"API Error: 529 overloaded"}]}}';

const NAMED_REPLY =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a12-0000-4000-8000-000000000000","message":{"id":"m12","role":"assistant","model":"example-model","content":[{"type":"text","text":"Noted."}]}}';
const THINKING_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a10-0000-4000-8000-000000000000","message":{"id":"m10","role":"assistant","model":"other-model","content":[{"type":"thinking","thinking":"Weighing it."}]}}';
const EMPTY_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a11-0000-4000-8000-000000000000","message":{"id":"m11","role":"assistant","model":"other-model","content":[]}}';

const NEWLINE_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a13-0000-4000-8000-000000000000","message":{"id":"m13","role":"assistant","model":"other-model","content":[{"type":"text","text":"\\n"}]}}';
const SPACES_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a14-0000-4000-8000-000000000000","message":{"id":"m14","role":"assistant","model":"other-model","content":[{"type":"text","text":"   "}]}}';
const NEL_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a15-0000-4000-8000-000000000000","message":{"id":"m15","role":"assistant","model":"other-model","content":[{"type":"text","text":"\\u0085"}]}}';
const UNNAMED_TOOL_OTHER =
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000a16-0000-4000-8000-000000000000","message":{"id":"m16","role":"assistant","model":"other-model","content":[{"type":"tool_use","id":"t16","input":{}}]}}';

const RELAY_BETWEEN =
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000008-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:06.000Z",' +
  '"message":{"role":"user","content":"Another Claude session sent a message:\\n<teammate-message teammate_id=\\"planner\\">The plan is approved.</teammate-message>"}}';
const HOOK_ATTACHMENT =
  '{"type":"attachment","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000b1-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:03.000Z","isSidechain":false' +
  ',"attachment":{"type":"hook_success","hookName":"PostToolUse","hookEvent":"PostToolUse","content":"hook ok"}}';

const LONE_SECOND_TURN_LOG = `${HUMAN_TURN}\n${LONE_REPLY}\n${SECOND_TURN}\n`;
const CONTENT_END = HUMAN_TURN.indexOf('"content":"hi"') + '"content":"hi'.length;
const RAW_SURROGATE_LOG = Buffer.concat([
  Buffer.from(`${HUMAN_TURN.slice(0, CONTENT_END)} `),

  // A lone surrogate's bytes, which no UTF-8 encoding of a JS string yields.
  Buffer.from([0xed, 0xa0, 0xbd]),
  Buffer.from(`${HUMAN_TURN.slice(CONTENT_END)}\n`),
]);

const API_ERROR = { kind: "api_error" };

// What Ajv says of a tail whose stop word is outside the contract's form: the pattern and the null branch of the field's anyOf, never the value.
const STOP_FORM_REASON =
  'data/stop_reason must match pattern "^[a-z][a-z0-9_]*$", data/stop_reason must be null, data/stop_reason must match a schema in anyOf';
const READING = text("Reading it.");
const NOTED = text("Noted.");

const HUMAN_TURN_OUT = turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi");

/** The two turns around one span: the first's follow-up span is the second's span before, the same items. */
function twoTurns(span: object[]): string {
  return (
    turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], span) +
    turnOut(1, "00000002-0000-4000-8000-000000000000", SECOND_AT, "again", span, [])
  );
}

/**
 * A queued-command attachment, as Claude Code logs a message the reader types while the assistant
 * works: `prompt` a string or content blocks, `mode` the reader's own prompt unless told otherwise,
 * `more` the payload's further fields, `record` the record's own.
 */
function queued(
  uuid: string,
  timestamp: string,
  prompt: unknown,
  mode = "prompt",
  more: Record<string, unknown> = {},
  record: Record<string, unknown> = {},
): string {
  const attachment = { type: "queued_command", commandMode: mode, prompt, timestamp, ...more };

  return JSON.stringify({
    type: "attachment",
    uuid,
    timestamp,
    parentUuid: "000000a0-0000-4000-8000-000000000000",
    isSidechain: false,
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    attachment,
    userType: "external",
    cwd: "/example/project",
    version: "0.0.0",
    gitBranch: "main",
    slug: "example-slug",
    ...record,
  });
}

/** A log whose reader queued `prompt` between the two replies, as a turn of its own or not. */
function queuedBetween(
  prompt: unknown,
  mode?: string,
  more?: Record<string, unknown>,
  record?: Record<string, unknown>,
): string {
  return `${HUMAN_TURN}\n${REPLY}\n${queued("00000001-0000-4000-8000-0000000000aa", MIDDLE_AT, prompt, mode, more, record)}\n${SECOND_REPLY}\n${SECOND_TURN}\n`;
}

/** The three turns of a log whose middle turn is the reader's own, by `uuid`: each span its own. */
function threeTurns(uuid: string, middle: string): string {
  return (
    turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [READING]) +
    turnOut(1, uuid, MIDDLE_AT, middle, [READING], [NOTED]) +
    turnOut(2, "00000002-0000-4000-8000-000000000000", SECOND_AT, "again", [NOTED], [])
  );
}

const SEVERAL_REPLIES = [
  HUMAN_TURN,
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a1-0000-4000-8000-000000000000","message":{"id":"m1","role":"assistant","content":[{"type":"text","text":"Reading it."}]}}',
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a2-0000-4000-8000-000000000000","message":{"id":"m2","role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Read","input":{}}]}}',
  TOOL_RESULT,
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a3-0000-4000-8000-000000000000"' +
    ',"message":{"id":"m3","role":"assistant","content":[{"type":"thinking","thinking":"Four."},{"type":"text","text":"The answer is four."}]}}',
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000003-0000-4000-8000-000000000000","message":{"role":"user","content":"<task-notification>the child is done</task-notification>"}}',
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a4-0000-4000-8000-000000000000","message":{"id":"m4","role":"assistant","content":[{"type":"text","text":"Noted."}]}}',
  UNFLAGGED_API_ERROR,
  RELAY_BETWEEN,
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000004-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:08.000Z","message":{"role":"user","content":"four?"}}',
  '{"type":"assistant","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"000000a5-0000-4000-8000-000000000000","message":{"id":"m5","role":"assistant","content":[{"type":"text","text":"Yes."}]}}',
  '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000005-0000-4000-8000-000000000000","timestamp":"2026-01-02T10:00:10.000Z","message":{"role":"user","content":"ok"}}',
  "",
].join("\n");

const BEFORE_RESULT = [READING, tools(call("Read", {}))];
const AFTER_RESULT = [text("The answer is four."), NOTED, API_ERROR];
const SEVERAL_REPLIES_OUT = [
  turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], BEFORE_RESULT),
  resultOut(
    1,
    "00000002-0000-4000-8000-000000000000",
    "2026-01-02T10:00:03.000Z",
    "four",
    BEFORE_RESULT,
    AFTER_RESULT,
  ),
  turnOut(
    2,
    "00000004-0000-4000-8000-000000000000",
    "2026-01-02T10:00:08.000Z",
    "four?",
    AFTER_RESULT,
    [text("Yes.")],
  ),
  turnOut(
    3,
    "00000005-0000-4000-8000-000000000000",
    "2026-01-02T10:00:10.000Z",
    "ok",
    [text("Yes.")],
    [],
  ),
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

/** One request outside the contract, handed to recordsOf directly, and the refusal due before any log is read. */
interface ContractCase {
  readonly name: string;
  readonly request: unknown;
  readonly error: string;
}

/** Logs built from the records above, every id and text invented, none recorded from a session. */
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
    name: "every reply since the previous turn in order, a tool call between two as one item, an API error as a marker, a tool result a turn of its own kind, a thinking block, a notification and a relay skipped, each span the turn before's follow-up",
    log: SEVERAL_REPLIES,
    exitCode: 0,
    stdout: SEVERAL_REPLIES_OUT,
  },
  {
    name: "a prompt the reader queued while the assistant worked, logged as an attachment, is a turn at its position: the span before it ends there and the reply after it is its follow-up",
    log: queuedBetween("Shorter."),
    exitCode: 0,
    stdout: threeTurns("00000001-0000-4000-8000-0000000000aa", "Shorter."),
  },
  {
    name: "a queued prompt shaped as content blocks yields its text, the image block beside it no part of it",
    log: queuedBetween([
      { type: "text", text: "Shorter." },
      { type: "image", source: { type: "base64", media_type: "image/png", data: "iVBORw0KGgo=" } },
    ]),
    exitCode: 0,
    stdout: threeTurns("00000001-0000-4000-8000-0000000000aa", "Shorter."),
  },
  {
    name: "a notification the harness queued is no turn and ends no span",
    log: queuedBetween(
      "<task-notification>the child is done</task-notification>",
      "task-notification",
    ),
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  },
  {
    name: "a queued prompt opening with a relay marker is no turn and ends no span",
    log: queuedBetween(
      'Another Claude session sent a message:\n<teammate-message teammate_id="planner">Approved.</teammate-message>',
    ),
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  },
  {
    name: "a queued prompt the harness marks as meta is no turn and ends no span",
    log: queuedBetween("Shorter.", "prompt", { isMeta: true }),
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  },
  ...HARNESS_FLAGS.map((flag) => ({
    name: `a queued prompt whose record, not its payload, the harness marks ${flag} is no turn and ends no span: a record the harness marks as its own is no turn of the reader's, whichever kind of record carries the reader's words`,
    log: queuedBetween("Shorter.", "prompt", {}, { [flag]: true }),
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  })),
  ...HARNESS_FLAGS.map((flag) => ({
    name: `a tool result on a user record the harness marks ${flag} is no turn and ends no span, the flag read before the blocks, where the unflagged result among several replies is a turn of its own kind`,
    log: `${HUMAN_TURN}\n${REPLY}\n${toolResult({ uuid: "00000002-0000-4000-8000-0000000000bb", [flag]: true })}\n${SECOND_REPLY}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  })),
  {
    name: "an assistant record the harness marks isMeta still yields its reply: the early return on the flags is the user message record's alone",
    log: `${HUMAN_TURN}\n${REPLY.replace('"type":"assistant",', '"type":"assistant","isMeta":true,')}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING]),
  },
  {
    name: "a session's last turn carries the AI's work after it to the log's end, an open window, where a log ending at the turn carries none",
    log: `${HUMAN_TURN}\n${REPLY}\n`,
    exitCode: 0,
    stdout: turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [READING]),
  },
  {
    name: "a queued prompt from a peer, another session or agent, is no turn and ends no span",
    log: queuedBetween("Shorter.", "prompt", { origin: { kind: "peer" } }),
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
  },
  {
    name: "a log whose only user records are relays and a tool result yields the result's turn alone, of its own kind, the control that the span rules and the turn rules agree",
    log: [
      REPLY,
      RELAY_BETWEEN,
      TOOL_RESULT,
      SECOND_REPLY,
      queued("00000001-0000-4000-8000-0000000000aa", MIDDLE_AT, "Shorter.", "prompt", {
        isMeta: true,
      }),
      "",
    ].join("\n"),
    exitCode: 0,
    stdout: resultOut(
      0,
      "00000002-0000-4000-8000-000000000000",
      "2026-01-02T10:00:03.000Z",
      "four",
      [READING],
      [NOTED],
    ),
  },
  {
    name: "a hook's attachment between two replies is no turn and ends no span, as every attachment but a queued prompt",
    log: `${HUMAN_TURN}\n${REPLY}\n${HOOK_ATTACHMENT}\n${SECOND_REPLY}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING, NOTED]),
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
    log: '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000001-0000-4000-8000-000000000000","message":{"role":"user","content":"hi"}}\n',
    exitCode: 1,
    stdout: "",
    error: "turn 0 of session 1: data must have required property 'timestamp'",
  },
  {
    name: "a message.content that is a number",
    log: '{"type":"user","sessionId":"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa","uuid":"00000001-0000-4000-8000-000000000000","timestamp":"t","message":{"role":"user","content":42}}\n',
    exitCode: 1,
    stdout: "",
    error: "line 1: message.content is neither a string nor an array",
  },
  {
    name: "a queued prompt that is a number",
    log: `${HUMAN_TURN}\n${queued("00000001-0000-4000-8000-0000000000aa", MIDDLE_AT, 42)}\n`,
    exitCode: 1,
    stdout: "",
    error: "line 2: attachment.prompt is neither a string nor an array",
  },
  {
    name: "a human turn whose text carries a lone surrogate, spelt as a JSON escape in the log, refuses the log by its turn, since the record would carry an escape a strict JSON reader refuses",
    log: `${HUMAN_TURN.replace('"content":"hi"', '"content":"half \\ud83d"')}\n`,
    exitCode: 1,
    stdout: "",
    error: `turn 0 of session 1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "an assistant reply carrying a lone surrogate refuses the log by the first turn whose span holds it, turn 0 here through its follow-up span, the valid turn not written either",
    log: LONE_SECOND_TURN_LOG,
    exitCode: 1,
    stdout: "",
    error: `turn 0 of session 1: ${ILL_FORMED_RECORD}`,
  },
  {
    name: "an assistant text opening with the API error notice, API Error and a colon, with no flag and a real model, is no reply: a marker sits in its place after the reply before it",
    log: `${HUMAN_TURN}\n${REPLY}\n${UNFLAGGED_API_ERROR}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING, API_ERROR]),
  },
  {
    name: "an assistant record flagged isApiErrorMessage is no reply whatever its text says",
    log: `${HUMAN_TURN}\n${REPLY}\n${FLAGGED_PLAIN}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING, API_ERROR]),
  },
  {
    name: "an assistant record of the synthetic model is no reply whatever its text says",
    log: `${HUMAN_TURN}\n${REPLY}\n${SYNTHETIC_PLAIN}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([READING, API_ERROR]),
  },
  {
    name: "a reply about API errors, with no colon after the words, stays a reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n`,
    exitCode: 0,
    stdout: twoTurns([text("API Errors are usually transient.")]),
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

/** Runs refused before any log is read, or after one log's turns. The stderr line is what the Python side reads as FailureLine (packages/bench/src/thirdviewbench/contracts/failure_line.py). */
const RUNS: readonly Case[] = [
  {
    name: "a requests file that is not there",
    args: [MISSING],
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"cannot read the requests: No such file or directory","path":"${MISSING}","kind":"refused","request":null}\n`,
  },
  {
    name: "a request line that is not JSON",
    args: [],
    stdin: '{"path"\n',
    exitCode: 1,
    stdout: "",
    stderr: '{"error":"line 1 is not JSON","path":"-","kind":"refused","request":null,"line":1}\n',
  },
  {
    name: "a request without a path",
    args: [],
    stdin: "{}\n",
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"line 1: data must have required property 'path'","path":"-","kind":"refused","request":null,"line":1}\n`,
  },
  {
    name: "a log that is not there, named with its request",
    args: [],
    stdin: MISSING_REQUEST,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"cannot read the log: No such file or directory","path":"-","kind":"refused","request":1}\n`,
  },
  {
    name: "a log that is a folder, refused by the system's words for its kind, never the code's name",
    args: [],
    stdin: FOLDER_REQUEST,
    exitCode: 1,
    stdout: "",
    stderr: `{"error":"cannot read the log: Is a directory","path":"-","kind":"refused","request":1}\n`,
  },
  {
    name: "a log that is not there on request 2 leaves request 1's turns on stdout",
    args: [],
    stdin: REQUESTS_TEXT + MISSING_REQUEST,
    exitCode: 1,
    stdout: TURNS_TEXT,
    stderr: `{"error":"cannot read the log: No such file or directory","path":"-","kind":"refused","request":2}\n`,
  },
];

/** Requests the schema refuses, handed to recordsOf directly so the thrown error's own fields are pinned: no path, request 1. */
const CONTRACT: readonly ContractCase[] = [
  {
    name: "a numeric path, which readFileSync would take for a descriptor",
    request: { path: 5 },
    error: "line 1: data/path must be string",
  },
  {
    name: "a property beyond the contract on a log that is not there, which a read before the check would refuse as missing",
    request: { path: join(ROOT, MISSING), extra: true },
    error: "line 1: data must NOT have additional properties",
  },
];

/** The Claude Code harness's own relays, the claude-code adapter's table: dropped under no patterns file. Every entry is hand-written and its text invented. */
const HARNESS_RELAYS = [
  {
    name: "a teammate relay carrying an idle notification",
    text: 'Another Claude session sent a message:\n<teammate-message teammate_id="planner">{"type":"idle_notification","idleReason":"available"}</teammate-message>',
  },
  {
    name: "a teammate relay carrying a report",
    text: 'Another Claude session sent a message:\n<teammate-message teammate_id="builder">The example batch is written and gated.</teammate-message>',
  },
  {
    name: "a teammate relay's opener with no tag after it",
    text: "Another Claude session sent a message:\nThe planner says the plan is approved.",
  },
  {
    name: "a teammate's message with no opener, its tag first",
    text: '<teammate-message teammate_id="planner">The plan is approved.</teammate-message>',
  },
  {
    name: "a teammate's message with no opener and a bare tag without attributes",
    text: "<teammate-message>The plan is approved.</teammate-message>",
  },
];

/** Relays the test data's patterns file names, relay-patterns.json: dropped under the file, kept as the reader's turns under no file. Every text is invented, none an orchestrator's own. */
const PATTERN_RELAYS = [
  {
    name: "a starts entry at the turn's start",
    text: "Relayed from another thread: the build is done.",
  },
  {
    name: "a starts entry in another case, over a line break",
    text: "RELAYED FROM ANOTHER THREAD:\nThe plan is approved.",
  },
  {
    name: "a starts entry whose text ends in a symbol, the number after it the turn's own",
    text: "Watcher update on request #12: the checks passed.",
  },
  {
    name: "a starts entry over a summary carrying the reader's earlier words",
    text: "Handoff summary:\nThe reader asked for shorter replies, then for a table.",
  },
  {
    name: "a contains entry in the middle of the turn",
    text: "The nightly check ran (relayed by the orchestrator) and passed.",
  },
];

/** The reader's own words that come near a relay's: kept as turns under the test data's patterns file. */
const READER_TURNS = [
  {
    name: "a starts entry's text in the middle of the turn, not at its start",
    text: "Was that relayed from another thread: or typed here?",
  },
  {
    name: "a starts entry's words without its last character",
    text: "Watcher update on request 12 please, is it green?",
  },
  {
    name: "a starts entry's words with a comma where its colon is",
    text: "Relayed from another thread, I think. Which one?",
  },
  {
    name: "a contains entry's words without its parentheses",
    text: "Was the nightly check relayed by the orchestrator? Show me.",
  },
  {
    name: "a question opening with a tag whose name begins like the teammate tag's",
    text: "<teammate-message-list> is in the log. Can you explain it?",
  },
  {
    name: "a sentence quoting the teammate tag mid-text",
    text: 'The log shows <teammate-message teammate_id="x"> after the summary. Is that expected?',
  },
  {
    name: "a fenced block quoting a teammate message",
    text: 'Here is the record:\n```\n<teammate-message teammate_id="x">hi</teammate-message>\n```\nWhat is it?',
  },
];

/** A user record carrying `text`, between the first human turn and the second, as a relay or notice sits. */
function between(text: string): string {
  const record = JSON.stringify({
    type: "user",
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    uuid: "00000009-0000-4000-8000-000000000000",
    timestamp: MIDDLE_AT,
    message: { role: "user", content: text },
  });

  return `${HUMAN_TURN}\n${REPLY}\n${record}\n${SECOND_REPLY}\n${SECOND_TURN}\n`;
}

/** The sha256 of a log's bytes, as the worker writes it on every turn of the log. */
function sha256Of(log: string | Uint8Array): string {
  return createHash("sha256").update(log).digest("hex");
}

/** An expected stdout over the log written at `path` with the text `log`: its path for <log>, the sha256 of its bytes for <sha256>. */
function ofLog(out: string, path: string, log: string | Uint8Array): string {
  return out.replaceAll("<log>", path).replaceAll("<sha256>", sha256Of(log));
}

/** What one request over the log at `path`, written with the text `log`, must print: three turns around the reader's own turn in the middle, each span its own, or two with the spans joined when the middle is no turn. */
function threeOrTwo(path: string, log: string, middle: string | undefined): string {
  const out =
    middle === undefined
      ? twoTurns([READING, NOTED])
      : threeTurns("00000009-0000-4000-8000-000000000000", middle);

  return ofLog(out, path, log);
}

/** One session's tail as the worker writes it under --tail, the log's path as <log>. */
function tailOut(id: string, span: object[], model: string | null): string {
  const tail = {
    kind: "tail",
    session_id: id,
    path: "<log>",
    span,
    model,
    reader_rule: RULE,
    log_format: "claude-code",
    relay_patterns: NONE,
  };

  return `${JSON.stringify(tail)}\n`;
}

/** One log under --tail, and what the Python side reads back, the log's path as <log> in stdout. */
interface TailCase {
  readonly name: string;
  readonly log: string;
  readonly stdout: string;
}

// The shapes a model identifier takes in a log's reply records: plain, dated, provider-qualified, revisioned and bracketed.
const MODEL_SHAPES = [
  "gpt-4o",
  "example-model-2026-12-01",
  "vendor/example-model-2026-12-01",
  "example-model@rev1",
  "example-opus-4-6[1m]",
] as const;

/** One reply naming `model`, with one text. */
function replyNaming(model: string): string {
  return JSON.stringify({
    type: "assistant",
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    uuid: "00000a20-0000-4000-8000-000000000000",
    message: { id: "m20", role: "assistant", model, content: [{ type: "text", text: "Done." }] },
  });
}

const TAIL_LOGS: readonly TailCase[] = [
  ...MODEL_SHAPES.map((model) => ({
    name: `a last reply naming a model of the shape ${model} gives the tail that model, whole`,
    log: `${replyNaming(model)}\n`,
    stdout: tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [text("Done.")], model),
  })),
  {
    name: "a session with turns gets a tail naming the model of its last reply and no span, its trailing work the last turn's after-window",
    log: `${HUMAN_TURN}\n${REPLY}\n${SECOND_TURN}\n${ABOUT_API_ERRORS}\n`,
    stdout:
      turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [READING]) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [READING],
        [text("API Errors are usually transient.")],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a session with replies and no accepted turn has its whole span as its tail, where without the flag it writes nothing",
    log: `${REPLY}\n${RELAY_BETWEEN}\n${SECOND_REPLY}\n`,
    stdout: tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [READING, NOTED], null),
  },
  {
    name: "a reply the API failed on names no model though its record does: after a reply naming none the session has none",
    log: `${HUMAN_TURN}\n${REPLY}\n${UNFLAGGED_API_ERROR}\n`,
    stdout:
      turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [READING, API_ERROR]) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], null),
  },
  {
    name: "a trailing thinking-only record from another model leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${THINKING_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a trailing record with an empty content array from another model leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${EMPTY_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a trailing text of a newline from another model stays in the span and leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${NEWLINE_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED, text("\n")],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a trailing text of spaces from another model stays in the span and leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${SPACES_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED, text("   ")],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a trailing text of the next-line character from another model, blank under the contract's rule, leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${NEL_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED, text("\u0085")],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a trailing tool call with no name from another model leaves the model to the last reply",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${NAMED_REPLY}\n${UNNAMED_TOOL_OTHER}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "example-model"),
  },
  {
    name: "a last reply naming no model leaves the session's model null, never the earlier reply's",
    log: `${HUMAN_TURN}\n${ABOUT_API_ERRORS}\n${SECOND_TURN}\n${SECOND_REPLY}\n`,
    stdout:
      turnOut(
        0,
        "00000001-0000-4000-8000-000000000000",
        FIRST_AT,
        "hi",
        [],
        [text("API Errors are usually transient.")],
      ) +
      turnOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        SECOND_AT,
        "again",
        [text("API Errors are usually transient.")],
        [NOTED],
      ) +
      tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], null),
  },
];

test("the parser and its test data drift apart silently: session.jsonl must still yield every record of turns.jsonl, and under --tail tails.jsonl after them", () => {
  const turns = sessionRecords(
    SESSION_TEXT.split("\n"),
    SESSION,
    false,
    SESSION_SHA256,
    CLAUDE_CODE,
  );
  const withTails = sessionRecords(
    SESSION_TEXT.split("\n"),
    SESSION,
    true,
    SESSION_SHA256,
    CLAUDE_CODE,
  );

  expect(turns.map((turn) => `${wellFormedJson(turn)}\n`).join("")).toBe(TURNS_TEXT);
  expect(withTails.map((record) => `${wellFormedJson(record)}\n`).join("")).toBe(
    TURNS_TEXT + TAILS_TEXT,
  );
});

test("the generic adapter and its test data drift apart silently: generic.jsonl must still yield generic-turns.jsonl, and under --tail generic-tails.jsonl after it: the four spellings, the split reply and the skipped rows as pinned", async () => {
  const reading = readingOf("generic");
  const turns = sessionRecords(GENERIC_TEXT.split("\n"), GENERIC, false, GENERIC_SHA256, reading);
  const withTails = sessionRecords(
    GENERIC_TEXT.split("\n"),
    GENERIC,
    true,
    GENERIC_SHA256,
    reading,
  );

  expect(turns.map((turn) => `${wellFormedJson(turn)}\n`).join("")).toBe(GENERIC_TURNS_TEXT);
  expect(withTails.map((record) => `${wellFormedJson(record)}\n`).join("")).toBe(
    GENERIC_TURNS_TEXT + GENERIC_TAILS_TEXT,
  );
  expect(
    await run(SCRIPT, ["--log-format", "generic", "--tail"], {
      stdin: `${JSON.stringify({ path: GENERIC })}\n`,
    }),
  ).toEqual({
    exitCode: 0,
    stdout: GENERIC_LINE + GENERIC_TURNS_TEXT + GENERIC_TAILS_TEXT,
    stderr: "",
  });
});

test("a generic turn's derived uuid and session key are the same on every read, in a copy under another folder and in a copy renamed by its hash as the store names one, unchanged when the log grows, and another when the first record differs", async () => {
  using own = scratch("sessions");
  const first = join(own.path, "one", "notes.jsonl");
  const copy = join(own.path, "two", "notes.jsonl");
  const grown = join(own.path, "three", "notes.jsonl");
  const renamed = join(own.path, "one", `${GENERIC_SHA256}.jsonl`);
  const other = join(own.path, "one", "other.jsonl");
  for (const path of [first, copy, grown, renamed, other]) {
    mkdirSync(dirname(path), { recursive: true });
  }
  writeFileSync(first, GENERIC_TEXT);
  writeFileSync(copy, GENERIC_TEXT);
  writeFileSync(grown, `${GENERIC_TEXT}{"role":"user","text":"And one more."}\n`);
  writeFileSync(renamed, GENERIC_TEXT);
  writeFileSync(
    other,
    GENERIC_TEXT.replace("Keep every reply under ten words.", "Keep every reply short."),
  );
  const idsOf = async (path: string): Promise<string[]> => {
    const { stdout } = await run(SCRIPT, ["--log-format", "generic"], {
      stdin: `${JSON.stringify({ path })}\n`,
    });

    return stdout
      .split("\n")
      .filter((line) => line !== "" && !line.startsWith('{"kind":"reading"'))
      .map((line) => JSON.parse(line) as { uuid: string; session_id: string })
      .map((turn) => `${turn.session_id} ${turn.uuid}`);
  };

  const [once, again, copied, longer, byHash, opened] = await Promise.all([
    idsOf(first),
    idsOf(first),
    idsOf(copy),
    idsOf(grown),
    idsOf(renamed),
    idsOf(other),
  ]);

  expect(once).toHaveLength(3);
  expect(again).toEqual(once);
  expect(copied).toEqual(once);
  expect(byHash).toEqual(once);
  expect(longer.slice(0, 3)).toEqual(once);
  expect(longer).toHaveLength(4);
  expect(opened.slice(1)).not.toEqual(once.slice(1));
  expect(new Set([...once, ...opened]).size).toBe(6);
});

test("a generic row wrapped in a tag of the reader's own is a turn, and a row carrying one of the Claude Code harness's own tags is one too: the generic adapter has no table and no tag rule", async () => {
  using own = scratch("sessions");
  const path = join(own.path, "notes.jsonl");
  const wrapped = "<user_query>Shorter still.</user_query>";
  const harness = "<command-name>/help</command-name>";
  writeFileSync(
    path,
    [
      '{"role":"user","content":"hi"}',
      `{"role":"user","content":${JSON.stringify(wrapped)}}`,
      `{"role":"user","content":${JSON.stringify(harness)}}`,
      "",
    ].join("\n"),
  );

  const generic = await run(SCRIPT, ["--log-format", "generic"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });
  const texts = generic.stdout
    .split("\n")
    .filter((line) => line !== "" && !line.startsWith('{"kind":"reading"'))
    .map((line) => (JSON.parse(line) as { text: string }).text);

  expect([generic.exitCode, generic.stderr]).toEqual([0, ""]);
  expect(texts).toEqual(["hi", wrapped, harness]);
});

/** A --relay-patterns file outside its contract, and the line the worker ends on before any request, naming the file and the position, never an entry's text. */
const BAD_PATTERNS: readonly { name: string; file: string; error: string }[] = [
  {
    name: "a third match word",
    file: '[{"match": "begins", "text": "Relayed from another thread:"}]',
    error: "the relay patterns: 0.match: must be equal to one of the allowed values",
  },
  {
    name: "an empty text",
    file: '[{"match": "starts", "text": ""}]',
    error: "the relay patterns: 0.text: must NOT have fewer than 1 characters",
  },
  {
    name: "a duplicate entry, case apart",
    file: '[{"match": "starts", "text": "Handoff:"}, {"match": "starts", "text": "HANDOFF:"}]',
    error: "the relay patterns: 1: the same match and text as an earlier entry",
  },
  {
    name: "a mapping where the list should be",
    file: '{"match": "starts", "text": "Handoff:"}',
    error: "the relay patterns: the list: must be array",
  },
  {
    name: "a key beyond the entry's two",
    file: '[{"match": "starts", "text": "Handoff:", "regex": true}]',
    error: "the relay patterns: 0: must NOT have additional properties",
  },
  {
    name: "no JSON at all",
    file: "starts: Handoff:",
    error: "the relay patterns are not JSON",
  },
];

for (const { name, file, error } of BAD_PATTERNS) {
  test(`a patterns file outside its contract ends the worker before any request, naming the file and the position and nothing of its text: ${name}`, async () => {
    using own = scratch("sessions");
    const patterns = join(own.path, "patterns.json");
    writeFileSync(patterns, file);

    expect(await run(SCRIPT, [...FORMAT, "--relay-patterns", patterns, REQUESTS])).toEqual({
      exitCode: 1,
      stdout: "",
      stderr: `${JSON.stringify({ error, path: patterns, kind: "refused", request: null })}\n`,
    });
  });
}

test("a patterns file that is not there ends the worker before any request by its code, and an empty list is a file matching nothing, recorded by its hash", async () => {
  using own = scratch("sessions");
  const missing = join(own.path, "missing.json");
  const empty = join(own.path, "empty.json");
  writeFileSync(empty, "[]\n");
  const sha256 = createHash("sha256").update("[]\n").digest("hex");

  expect(await run(SCRIPT, [...FORMAT, "--relay-patterns", missing, REQUESTS])).toEqual({
    exitCode: 1,
    stdout: "",
    stderr: `${JSON.stringify({ error: "cannot read the relay patterns: No such file or directory", path: missing, kind: "refused", request: null })}\n`,
  });
  expect(await run(SCRIPT, [...FORMAT, "--relay-patterns", empty, REQUESTS])).toEqual({
    exitCode: 0,
    stdout: (readingLine({ source: "file", sha256 }) + TURNS_TEXT).replaceAll(
      JSON.stringify(NONE),
      JSON.stringify({ source: "file", sha256 }),
    ),
    stderr: "",
  });
});

test("a run without --log-format, or under a name that is no adapter, is a usage error at exit 2 naming the flag, the value not shown", async () => {
  const absent = await run(SCRIPT, [REQUESTS]);
  const cursor = await run(SCRIPT, ["--log-format", "cursor", REQUESTS]);

  expect([absent.exitCode, absent.stdout]).toEqual([2, ""]);
  expect(absent.stderr).toContain("required option '--log-format <name>' not specified");
  expect([cursor.exitCode, cursor.stdout]).toEqual([2, ""]);
  expect(cursor.stderr).toContain(
    "option '--log-format <name>' argument is invalid: Allowed choices are claude-code, generic, codex.",
  );
  expect(cursor.stderr).not.toContain("cursor");
});

/** The human turn with its uuid in upper case and its sessionId as an upper-case URN: the same two ids, spelled as RFC 4122 allows and the contract does not. */
const SPELLED_TURN = HUMAN_TURN.replace(
  "00000001-0000-4000-8000-000000000000",
  "0000000A-0000-4000-8000-00000000000B",
).replaceAll(
  "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
  "urn:uuid:AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA",
);

test("an upper-case or URN-spelled id in a log is written in the contract's lowercase text, the worker's one normalization, so the record reads under the contract and the scan's key", async () => {
  using own = scratch("sessions");
  const log = join(own.path, "spelled.jsonl");
  writeFileSync(log, `${SPELLED_TURN}\n`);

  const spelled = await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: log })}\n` });
  const lines = spelled.stdout.trimEnd().split("\n");
  const written = JSON.parse(lines[1] ?? "{}") as { session_id?: string; uuid?: string };

  expect([spelled.exitCode, spelled.stderr, lines.length]).toEqual([0, "", 2]);
  expect([written.session_id, written.uuid]).toEqual([
    "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    "0000000a-0000-4000-8000-00000000000b",
  ]);
});

/** A planted id shaped as a stored path, outside the contract's uuid grammar: no refusal may carry it. */
const PLANTED_ID = "/example/stored-id";

/** The identity fields a record of any kind carries, each held to the one grammar. */
const IDENTITY_FIELDS = ["sessionId", "uuid", "parentUuid"] as const;

/** The value planted under an identity field, and the kind the refusal names it by. */
const PLANTED_VALUES: readonly (readonly [unknown, string])[] = [
  [PLANTED_ID, "is not a uuid"],
  [7, "is not a string"],
];

/** The body of a record of each kind that carries an identity: the reader's words, a reply, a hook's output, a notice of the harness's. */
const BODIES: Readonly<Record<string, object>> = {
  user: { message: { role: "user", content: "again" } },
  assistant: {
    message: { id: "m2", role: "assistant", content: [{ type: "text", text: "Noted." }] },
  },
  attachment: {
    attachment: { type: "hook_success", hookName: "PostToolUse", content: "hook ok" },
  },
  system: { subtype: "example", content: "example notice", level: "info" },
};

/** A record of `type` under the session's sound identity, its parent null as the root's is, with `planted` laid over its fields. */
function identified(type: string, planted: Record<string, unknown>): string {
  return JSON.stringify({
    type,
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    uuid: "00000002-0000-4000-8000-000000000000",
    parentUuid: null,
    timestamp: SECOND_AT,
    ...BODIES[type],
    ...planted,
  });
}

for (const type of Object.keys(BODIES)) {
  for (const field of IDENTITY_FIELDS) {
    for (const [value, kind] of PLANTED_VALUES) {
      test(`a ${type} record whose ${field} ${kind} refuses the log by line and field, the value in no line: one grammar over every record kind`, async () => {
        using own = scratch("sessions");
        const log = join(own.path, "planted.jsonl");
        writeFileSync(log, `${HUMAN_TURN}\n${identified(type, { [field]: value })}\n`);

        expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: log })}\n` })).toEqual({
          exitCode: 1,
          stdout: READING_LINE,
          stderr: `${JSON.stringify({ error: `line 2: ${field} ${kind}`, path: "-", kind: "refused", request: 1 })}\n`,
        });
      });
    }
  }
}

test("the sound identity of every record kind passes: a null parent, a reply under an upper-case uuid and a URN session id joins the turn's session, a notice without a uuid is passed over", async () => {
  using own = scratch("sessions");
  const log = join(own.path, "sound.jsonl");
  const text = [
    HUMAN_TURN,
    identified("assistant", {
      sessionId: "urn:uuid:AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA",
      uuid: "0000000A-0000-4000-8000-00000000000B",
      parentUuid: "00000001-0000-4000-8000-000000000000",
    }),
    identified("attachment", { uuid: "00000003-0000-4000-8000-000000000000" }),
    identified("system", { uuid: undefined }),
    identified("user", { uuid: "00000004-0000-4000-8000-000000000000" }),
    "",
  ].join("\n");
  writeFileSync(log, text);

  expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: log })}\n` })).toEqual({
    exitCode: 0,
    stdout:
      READING_LINE +
      ofLog(
        turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [NOTED]) +
          turnOut(1, "00000004-0000-4000-8000-000000000000", SECOND_AT, "again", [NOTED], []),
        log,
        text,
      ),
    stderr: "",
  });
});

test("the Python side reads the tails too: --tail prints turns.jsonl then tails.jsonl exactly and exits 0", async () => {
  expect(await run(SCRIPT, [...FORMAT, "--tail", REQUESTS])).toEqual({
    exitCode: 0,
    stdout: READING_LINE + TURNS_TEXT + TAILS_TEXT,
    stderr: "",
  });
});

for (const { name, log, stdout } of TAIL_LOGS) {
  test(`a tail the turns alone would lose silently: ${name}`, async () => {
    using own = scratch("sessions");
    const path = join(own.path, "log.jsonl");
    writeFileSync(path, log);
    const request = `${JSON.stringify({ path })}\n`;

    expect(await run(SCRIPT, [...FORMAT, "--tail"], { stdin: request })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + ofLog(stdout, path, log),
      stderr: "",
    });
    expect((await run(SCRIPT, FORMAT, { stdin: request })).stdout).toBe(
      READING_LINE +
        ofLog(
          stdout
            .split("\n")
            .filter((line) => line !== "" && !line.startsWith('{"kind":"tail"'))
            .map((line) => `${line}\n`)
            .join(""),
          path,
          log,
        ),
    );
  });
}

test('the Python side reads the bytes: one request naming session.jsonl, as the file run, the stdin run and the "-" run, prints turns.jsonl exactly and exits 0', async () => {
  const whole = { exitCode: 0, stdout: READING_LINE + TURNS_TEXT, stderr: "" };

  expect(await run(SCRIPT, [...FORMAT, REQUESTS])).toEqual(whole);
  expect(await run(SCRIPT, FORMAT, { stdin: REQUESTS_TEXT })).toEqual(whole);
  expect(await run(SCRIPT, [...FORMAT, "-"], { stdin: REQUESTS_TEXT })).toEqual(whole);
});

test("the pinned outputs hold under the test data's patterns file, whose entries session.jsonl never meets: turns.jsonl and tails.jsonl come back byte for byte but for the field naming the file", async () => {
  const withTails = sessionRecords(
    SESSION_TEXT.split("\n"),
    SESSION,
    true,
    SESSION_SHA256,
    WITH_PATTERNS,
  );

  expect(withTails.map((record) => `${wellFormedJson(record)}\n`).join("")).toBe(
    patterned(TURNS_TEXT + TAILS_TEXT),
  );
  expect(await run(SCRIPT, [...PATTERNED, "--tail", REQUESTS])).toEqual({
    exitCode: 0,
    stdout: PATTERNED_LINE + patterned(TURNS_TEXT + TAILS_TEXT),
    stderr: "",
  });
});

for (const { name, text } of HARNESS_RELAYS) {
  test(`a relay of the harness's own is no turn of the reader's under no patterns file and does not end the reply's span, where a plain turn in its place is one and does: ${name}`, async () => {
    using own = scratch("sessions");
    const relayed = join(own.path, "relayed.jsonl");
    const plain = join(own.path, "plain.jsonl");
    writeFileSync(relayed, between(text));
    writeFileSync(plain, between("Go on."));

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: relayed })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + threeOrTwo(relayed, between(text), undefined),
      stderr: "",
    });
    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path: plain })}\n` })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + threeOrTwo(plain, between("Go on."), "Go on."),
      stderr: "",
    });
  });
}

for (const { name, text } of PATTERN_RELAYS) {
  test(`a relay the patterns file names is no turn under the file and does not end the reply's span, and under no file the same record is the reader's turn: ${name}`, async () => {
    using own = scratch("sessions");
    const path = join(own.path, "relayed.jsonl");
    writeFileSync(path, between(text));
    const request = `${JSON.stringify({ path })}\n`;

    expect(await run(SCRIPT, PATTERNED, { stdin: request })).toEqual({
      exitCode: 0,
      stdout: PATTERNED_LINE + patterned(threeOrTwo(path, between(text), undefined)),
      stderr: "",
    });
    expect(await run(SCRIPT, FORMAT, { stdin: request })).toEqual({
      exitCode: 0,
      stdout: READING_LINE + threeOrTwo(path, between(text), text),
      stderr: "",
    });
  });
}

for (const { name, text } of READER_TURNS) {
  test(`the reader's own words are a turn under the patterns file though they come near a relay's: ${name}`, async () => {
    using own = scratch("sessions");
    const path = join(own.path, "log.jsonl");
    writeFileSync(path, between(text));

    expect(await run(SCRIPT, PATTERNED, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      exitCode: 0,
      stdout: PATTERNED_LINE + patterned(threeOrTwo(path, between(text), text)),
      stderr: "",
    });
  });
}

for (const { name, log, error, ...expected } of LOGS) {
  test(`the line rules and the stderr contract the Python side reads: ${name}`, async () => {
    using own = scratch("sessions");
    const path = join(own.path, "log.jsonl");
    writeFileSync(path, log);
    const stderr =
      error === undefined
        ? ""
        : `${JSON.stringify({ error, path: "-", kind: "refused", request: 1 })}\n`;

    expect(await run(SCRIPT, FORMAT, { stdin: `${JSON.stringify({ path })}\n` })).toEqual({
      ...expected,
      stdout: READING_LINE + ofLog(expected.stdout, path, log),
      stderr,
    });
  });
}

for (const { name, args, stdin, ...expected } of RUNS) {
  test(`the requests and the stderr contract the Python side reads: ${name}`, async () => {
    expect(await run(SCRIPT, [...FORMAT, ...args], { stdin })).toEqual({
      ...expected,
      stdout: READING_LINE + expected.stdout,
    });
  });
}

test("two logs swapped would pass a quiet log between two alike silently: session.jsonl, a log with no human turn, then another log write the first's turns, nothing, then the other's, in that order", async () => {
  using own = scratch("sessions");
  const quiet = join(own.path, "quiet.jsonl");
  const other = join(own.path, "other.jsonl");
  writeFileSync(quiet, QUIET_LOG);
  writeFileSync(other, SEVERAL_REPLIES);
  const requests = [SESSION, quiet, other].map((path) => `${JSON.stringify({ path })}\n`).join("");

  expect(await run(SCRIPT, FORMAT, { stdin: requests })).toEqual({
    exitCode: 0,
    stdout: READING_LINE + TURNS_TEXT + ofLog(SEVERAL_REPLIES_OUT, other, SEVERAL_REPLIES),
    stderr: "",
  });
});

test("a log refused on its first turn's follow-up span after an accepted log: request 1's turns stay on stdout, nothing of request 2's follows, and the stderr line names request 2 and turn 0", async () => {
  using own = scratch("sessions");
  const later = join(own.path, "later.jsonl");
  writeFileSync(later, LONE_SECOND_TURN_LOG);
  const requests = [SESSION, later].map((path) => `${JSON.stringify({ path })}\n`).join("");
  const error = `turn 0 of session 1: ${ILL_FORMED_RECORD}`;

  expect(await run(SCRIPT, FORMAT, { stdin: requests })).toEqual({
    exitCode: 1,
    stdout: READING_LINE + TURNS_TEXT,
    stderr: `${JSON.stringify({ error, path: "-", kind: "refused", request: 2 })}\n`,
  });
});

for (const { name, request, error } of CONTRACT) {
  test(`a request outside the contract reaches the log read silently: recordsOf refuses ${name} before any log is read, naming request 1`, async () => {
    const turns = Array.fromAsync(recordsOf([request as SessionsRequest], false, CLAUDE_CODE));

    await expect(turns).rejects.toMatchObject({
      message: error,
      path: undefined,
      request: undefined,
      line: 1,
    });
  });
}

test("an abort between two turns of one log keeps the log's turns coming silently: after the first of session.jsonl's turns and an abort, the next ask is done", async () => {
  const departure = new AbortController();
  const turns = recordsOf([{ path: join(ROOT, SESSION) }], false, CLAUDE_CODE, departure.signal);

  expect((await turns.next()).done).toBe(false);
  departure.abort();
  const second = await Promise.race([turns.next(), Bun.sleep(1_000).then(() => "hung")]);

  expect(second).toEqual({ value: undefined, done: true });
});

test("a run that gathered every turn until the input ends would pass the batch runs silently: one request on a stdin held open gets its turns back before the input ends, which then closes the run at 0", async () => {
  const child = spawn(SCRIPT, FORMAT);
  child.stdin.write(REQUESTS_TEXT);
  child.stdin.flush();
  const reader = child.stdout.getReader();

  const first = await readUntil(
    reader,
    (text) => text.length >= (READING_LINE + TURNS_TEXT).length,
  );
  child.stdin.end();
  const exitCode = await child.exited;

  expect([first, exitCode, await textOf(child.stderr)]).toEqual([READING_LINE + TURNS_TEXT, 0, ""]);
});

test("a reader that leaves early crashes the run silently: head -n 2 on a real pipe over many requests gets the reading line and the first turn, exit 0, nothing on stderr", async () => {
  const result = await run(SCRIPT, FORMAT, {
    // Enough requests that the run still has turns to write after head has left.
    stdin: REQUESTS_TEXT.repeat(MANY),
    pipe: "head -n 2",
  });

  expect(result).toEqual({
    exitCode: 0,
    stdout: `${READING_LINE}${TURNS_TEXT.split("\n")[0]}\n`,
    stderr: "",
  });
});

// The one line the worker ends on when its schema declares no reader rule const, before any request.
const BEHIND_LINE = {
  error:
    "turnSchema declares no reader_rule const: packages/gateway/generated/ is behind packages/bench/src/thirdviewbench/contracts, run bun run bootstrap",
  path: "packages/gateway/generated/sessions.schema.ts",
  kind: "refused",
};

test("a generated schema from before the turn gained its reader rule ends the worker at startup with one line naming the module and the field, where the schema as generated starts it", async () => {
  const preload = "tests/helpers/behind-schema.ts";
  const served = (kind: string | undefined) =>
    run(SCRIPT, ["--help"], { preload, env: { ...process.env, BEHIND_SCHEMA: kind } });

  const [asGenerated, noProperty, noConst] = await Promise.all([
    served(undefined),
    served("property"),
    served("const"),
  ]);

  expect([asGenerated.exitCode, asGenerated.stderr]).toEqual([0, ""]);
  expect(asGenerated.stdout.startsWith("Usage: sessions")).toBe(true);
  for (const behind of [noProperty, noConst]) {
    expect([behind.exitCode, behind.stdout, JSON.parse(behind.stderr)]).toEqual([
      1,
      "",
      BEHIND_LINE,
    ]);
  }
});

test.each(REMINDER_CASES)("withoutReminders cuts as the regex did: %s", (_name, text, expected) => {
  expect(withoutReminders(text)).toBe(expected);
});

test(
  "withoutReminders takes many unclosed openings in one pass, where the regex rescanned",
  () => {
    const openings = "<system-reminder>".repeat(50_000);
    expect(withoutReminders(`a${openings}b</system-reminder>c`)).toBe("ac");
    expect(withoutReminders(`a${openings}b`)).toBe(`a${openings}b`);
  },
  { timeout: 5_000 },
);

test("every run opens with its reading line, before any request: the rule, the adapter and the patterns it reads under, under no file and under the pinned one, and nothing before a usage error", async () => {
  const bare = await run(SCRIPT, FORMAT, { stdin: "" });
  const underFile = await run(SCRIPT, PATTERNED, { stdin: "" });
  const generic = await run(SCRIPT, ["--log-format", "generic"], { stdin: "" });
  const usage = await run(SCRIPT, [REQUESTS]);

  expect([bare.stdout, underFile.stdout, generic.stdout]).toEqual([
    READING_LINE,
    PATTERNED_LINE,
    GENERIC_LINE,
  ]);
  expect([bare.exitCode, underFile.exitCode, generic.exitCode, usage.exitCode]).toEqual([
    0, 0, 0, 2,
  ]);
  expect(usage.stdout).toBe("");
});

/** One session's tail as the worker writes it under --tail --survey: the tail with its end and the wordless count after its fields, and the last usable reply's stop word when it has one. */
function surveyTailOut(
  id: string,
  model: string | null,
  end: string,
  wordless: number,
  stop?: string,
): string {
  const tail = {
    kind: "tail",
    session_id: id,
    path: "<log>",
    span: [],
    model,
    reader_rule: RULE,
    log_format: "claude-code",
    relay_patterns: NONE,
    end,
    wordless,
    ...(stop === undefined ? {} : { stop_reason: stop }),
  };

  return `${JSON.stringify(tail)}\n`;
}

/** The one session's text final under `stop`: the reader's turn, then one assistant record of the text "Done." closing on that stop reason. */
function finalUnder(stop: string): string {
  const final = record("000000a2-0000-4000-8000-000000000000", MIDDLE_AT, {
    type: "assistant",
    message: {
      id: "m2",
      role: "assistant",
      model: "model-a",
      content: [{ type: "text", text: "Done." }],
      stop_reason: stop,
    },
  });

  return [HUMAN_TURN, final, ""].join("\n");
}

/** The stop reasons a text final closes on beyond end_turn, each read against the roster: the name, the word, and the end the tail reads; the word itself goes on the tail in every case. */
const STOP_CASES: readonly [string, string, string][] = [
  [
    "refusal, the roster's refused word, is a report refused and no end",
    "refusal",
    "report_refused",
  ],
  ["pause_turn, a word the roster lists as the shape's own, is a report", "pause_turn", "report"],
  [
    "a word the roster lists under no kind is a report, the word on the tail for the survey to count",
    "new_word",
    "report",
  ],
  [
    "model_context_window_exceeded, the context window's cut, is a report cut",
    "model_context_window_exceeded",
    "report_cut",
  ],
  ["server_timeout, the server's cut, is a report cut", "server_timeout", "report_cut"],
  [
    "schema_enforcement_failed, the output discarded, is a report discarded",
    "schema_enforcement_failed",
    "report_discarded",
  ],
];

/** A record of the one session with its identity, `fields` the record's own. */
function record(uuid: string, timestamp: string, fields: object): string {
  return JSON.stringify({
    sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    uuid,
    timestamp,
    ...fields,
  });
}

test("under --survey the tail carries the end and the wordless count, and every other byte and the exit code stand as without the flag: a text under end_turn last is a report", async () => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  const log = [
    HUMAN_TURN,
    record("000000a1-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "assistant",
      message: {
        id: "m1",
        role: "assistant",
        model: "model-a",
        content: [{ type: "tool_use", id: "t1", name: "Read", input: { path: "a" } }],
        stop_reason: "tool_use",
      },
    }),
    record("00000002-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "user",
      message: {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "t1", content: "four" }],
      },
    }),
    record("000000a2-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "assistant",
      message: {
        id: "m2",
        role: "assistant",
        model: "model-a",
        content: [{ type: "text", text: "The answer is four." }],
        stop_reason: "end_turn",
      },
    }),
    record("00000003-0000-4000-8000-000000000000", SECOND_AT, {
      type: "user",
      message: { role: "user", content: "" },
    }),
    "",
  ].join("\n");
  writeFileSync(path, log);
  const request = `${JSON.stringify({ path })}\n`;

  const surveyed = await run(SCRIPT, [...FORMAT, "--tail", "--survey"], { stdin: request });
  const plain = await run(SCRIPT, [...FORMAT, "--tail"], { stdin: request });

  const read = tools(call("Read", { path: "a" }));
  const answer = text("The answer is four.");
  const turns =
    turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [read]) +
    resultOut(1, "00000002-0000-4000-8000-000000000000", MIDDLE_AT, "four", [read], [answer]);
  expect(plain).toEqual({
    exitCode: 0,
    stdout: ofLog(
      READING_LINE + turns + tailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", [], "model-a"),
      path,
      log,
    ),
    stderr: "",
  });
  expect(surveyed).toEqual({
    exitCode: 0,
    stdout: ofLog(
      READING_LINE +
        turns +
        surveyTailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "model-a", "report", 1, "end_turn"),
      path,
      log,
    ),
    stderr: "",
  });
});

test.each(STOP_CASES)("under --survey a text final under %s", async (_name, stop, end) => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  const log = finalUnder(stop);
  writeFileSync(path, log);

  const surveyed = await run(SCRIPT, [...FORMAT, "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });

  const turn = turnOut(
    0,
    "00000001-0000-4000-8000-000000000000",
    FIRST_AT,
    "hi",
    [],
    [text("Done.")],
  );
  expect(surveyed).toEqual({
    exitCode: 0,
    stdout: ofLog(
      READING_LINE +
        turn +
        surveyTailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "model-a", end, 0, stop),
      path,
      log,
    ),
    stderr: "",
  });
});

/** An assistant record of the one session: `content` its blocks closing on `stop`, `more` the record's own further fields. */
function assistantRecord(
  uuid: string,
  id: string,
  content: object[],
  stop: string | null,
  more: object = {},
): string {
  return record(uuid, MIDDLE_AT, {
    type: "assistant",
    message: { id, role: "assistant", model: "model-a", content, stop_reason: stop },
    ...more,
  });
}

/** The one session's log: the reader's turn, then the records given. */
function sessionOf(...records: string[]): string {
  return [HUMAN_TURN, ...records, ""].join("\n");
}

/** The reader's one turn with `span` as the AI's work after it. */
function hiThen(span: object[]): string {
  return turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], span);
}

const SESSION_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const DONE_FINAL = assistantRecord(
  "000000a2-0000-4000-8000-000000000000",
  "m2",
  [{ type: "text", text: "Done." }],
  "end_turn",
);
const THINKING_ONLY = [{ type: "thinking", thinking: "private" }];
const READ_CALL = { type: "tool_use", id: "t1", name: "Read", input: {} };

/** The tail's end under --survey where the last records are no usable reply or no report: the name, the log, the turns the Python side reads, and the tail. */
const END_CASES: readonly [string, string, string, string][] = [
  [
    "a trailing thinking-only record under a null stop reason leaves the report and its end_turn standing",
    sessionOf(
      DONE_FINAL,
      assistantRecord("000000a3-0000-4000-8000-000000000000", "m3", THINKING_ONLY, null),
    ),
    hiThen([text("Done.")]),
    surveyTailOut(SESSION_ID, "model-a", "report", 0, "end_turn"),
  ],
  [
    "a trailing thinking-only record under max_tokens leaves the report and its end_turn standing: the stop word read is the record's that wrote the report",
    sessionOf(
      DONE_FINAL,
      assistantRecord("000000a3-0000-4000-8000-000000000000", "m3", THINKING_ONLY, "max_tokens"),
    ),
    hiThen([text("Done.")]),
    surveyTailOut(SESSION_ID, "model-a", "report", 0, "end_turn"),
  ],
  [
    "a trailing empty text under a null stop reason leaves the report and its end_turn standing",
    sessionOf(
      DONE_FINAL,
      assistantRecord(
        "000000a3-0000-4000-8000-000000000000",
        "m3",
        [{ type: "text", text: "" }],
        null,
      ),
    ),
    hiThen([text("Done.")]),
    surveyTailOut(SESSION_ID, "model-a", "report", 0, "end_turn"),
  ],
  [
    "a blank text final under end_turn is no report: the run is open, no stop word read and no model",
    sessionOf(
      assistantRecord(
        "000000a2-0000-4000-8000-000000000000",
        "m2",
        [{ type: "text", text: " \t " }],
        "end_turn",
      ),
    ),
    hiThen([text(" \t ")]),
    surveyTailOut(SESSION_ID, null, "open", 0),
  ],
  [
    "a text followed by a tool call in one record under end_turn is no report: the run is open with the word read",
    sessionOf(
      assistantRecord(
        "000000a2-0000-4000-8000-000000000000",
        "m2",
        [{ type: "text", text: "Listing." }, READ_CALL],
        "end_turn",
      ),
    ),
    hiThen([text("Listing."), tools(call("Read", {}))]),
    surveyTailOut(SESSION_ID, "model-a", "open", 0, "end_turn"),
  ],
  [
    "a trailing reply the API failed on is no report: the run is open after its tool result",
    sessionOf(
      assistantRecord("000000a1-0000-4000-8000-000000000000", "m1", [READ_CALL], "tool_use"),
      record("00000002-0000-4000-8000-000000000000", MIDDLE_AT, {
        type: "user",
        message: {
          role: "user",
          content: [{ type: "tool_result", tool_use_id: "t1", content: "four" }],
        },
      }),
      assistantRecord(
        "000000a2-0000-4000-8000-000000000000",
        "m2",
        [{ type: "text", text: "Done." }],
        "end_turn",
        { isApiErrorMessage: true },
      ),
    ),
    hiThen([tools(call("Read", {}))]) +
      resultOut(
        1,
        "00000002-0000-4000-8000-000000000000",
        MIDDLE_AT,
        "four",
        [tools(call("Read", {}))],
        [API_ERROR],
      ),
    surveyTailOut(SESSION_ID, "model-a", "open", 0, "end_turn"),
  ],
  [
    "an empty stop word on a text final reads as none: a report without a stop reason, no word on the tail",
    sessionOf(
      assistantRecord(
        "000000a2-0000-4000-8000-000000000000",
        "m2",
        [{ type: "text", text: "Done." }],
        "",
      ),
    ),
    hiThen([text("Done.")]),
    surveyTailOut(SESSION_ID, "model-a", "report_without_stop_reason", 0),
  ],
];

test.each(END_CASES)("under --survey %s", async (_name, log, turns, tail) => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  writeFileSync(path, log);

  const surveyed = await run(SCRIPT, [...FORMAT, "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });

  expect(surveyed).toEqual({
    exitCode: 0,
    stdout: ofLog(READING_LINE + turns + tail, path, log),
    stderr: "",
  });
});

test("under --survey the stop reading is the last usable reply's: the tail carries the final's end_turn, not the new_word of the call before it, and the final is a plain report", async () => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  const log = [
    HUMAN_TURN,
    record("000000a1-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "assistant",
      message: {
        id: "m1",
        role: "assistant",
        model: "model-a",
        content: [{ type: "tool_use", id: "t1", name: "Read", input: { path: "a" } }],
        stop_reason: "new_word",
      },
    }),
    record("00000002-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "user",
      message: {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "t1", content: "four" }],
      },
    }),
    record("000000a2-0000-4000-8000-000000000000", MIDDLE_AT, {
      type: "assistant",
      message: {
        id: "m2",
        role: "assistant",
        model: "model-a",
        content: [{ type: "text", text: "Done." }],
        stop_reason: "end_turn",
      },
    }),
    "",
  ].join("\n");
  writeFileSync(path, log);

  const surveyed = await run(SCRIPT, [...FORMAT, "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });

  const read = tools(call("Read", { path: "a" }));
  const turns =
    turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi", [], [read]) +
    resultOut(
      1,
      "00000002-0000-4000-8000-000000000000",
      MIDDLE_AT,
      "four",
      [read],
      [text("Done.")],
    );
  expect(surveyed).toEqual({
    exitCode: 0,
    stdout: ofLog(
      READING_LINE +
        turns +
        surveyTailOut("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "model-a", "report", 0, "end_turn"),
      path,
      log,
    ),
    stderr: "",
  });
});

test("under --survey a stop reason outside the contract's word form refuses the log at its tail by the session's position, the value in no line and none of the log's records written", async () => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  const log = finalUnder("Not a word");
  writeFileSync(path, log);

  const surveyed = await run(SCRIPT, [...FORMAT, "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });

  expect([surveyed.exitCode, surveyed.stdout]).toEqual([1, READING_LINE]);
  expect(JSON.parse(surveyed.stderr)).toEqual({
    error: `tail of session 1: ${STOP_FORM_REASON}`,
    path: "-",
    kind: "refused",
    request: 1,
  });
  expect(surveyed.stderr).not.toContain("Not a word");
});

test("under --survey a generic tail's end is the last reply's shape with the stop reason absent, the format recording none: the pinned log's closing text is a report without a stop reason", async () => {
  const surveyed = await run(SCRIPT, ["--log-format", "generic", "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path: GENERIC })}\n`,
  });

  const [pinned] = GENERIC_TAILS_TEXT.split("\n");
  const tail = { ...JSON.parse(pinned ?? ""), end: "report_without_stop_reason", wordless: 0 };
  expect(surveyed).toEqual({
    exitCode: 0,
    stdout: `${GENERIC_LINE + GENERIC_TURNS_TEXT + JSON.stringify(tail)}\n`,
    stderr: "",
  });
});

test("under --survey a generic row carrying a stop_reason field, on the row and under its message, writes no stop word: the format declares none, so its table is empty and the tail's end is the shape's alone", async () => {
  using own = scratch("sessions");
  const path = join(own.path, "log.jsonl");
  const log = [
    JSON.stringify({ type: "user", message: { role: "user", content: "hi" } }),
    JSON.stringify({
      type: "assistant",
      message: { role: "assistant", content: "Done.", stop_reason: "completed" },
      stop_reason: "max_tokens",
    }),
    "",
  ].join("\n");
  writeFileSync(path, log);

  const surveyed = await run(SCRIPT, ["--log-format", "generic", "--tail", "--survey"], {
    stdin: `${JSON.stringify({ path })}\n`,
  });

  const lines: Record<string, unknown>[] = surveyed.stdout
    .trimEnd()
    .split("\n")
    .map((line) => JSON.parse(line));
  const tail = lines.at(-1) ?? {};
  expect([surveyed.exitCode, surveyed.stderr, lines.length]).toEqual([0, "", 3]);
  expect([tail.kind, tail.end, tail.wordless, "stop_reason" in tail]).toEqual([
    "tail",
    "report_without_stop_reason",
    0,
    false,
  ]);
});

/** The three shapes the survey's reading must not refuse where main does not: a tool result with a null content, and a meta row and a compaction summary with a null message content. */
const UNTOUCHED_SHAPES: readonly { readonly name: string; readonly fields: object }[] = [
  {
    name: "a tool result with a null content",
    fields: {
      type: "user",
      message: {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "t1", content: null }],
      },
    },
  },
  {
    name: "a meta row with a null message content",
    fields: { type: "user", isMeta: true, message: { role: "user", content: null } },
  },
  {
    name: "a compaction summary with a null message content",
    fields: { type: "user", isCompactSummary: true, message: { role: "user", content: null } },
  },
];

for (const { name, fields } of UNTOUCHED_SHAPES) {
  test(`without --survey nothing beyond main's parse runs, and with it the same records come: ${name}`, async () => {
    using own = scratch("sessions");
    const path = join(own.path, "log.jsonl");
    const log = `${HUMAN_TURN}\n${record("00000002-0000-4000-8000-000000000000", MIDDLE_AT, fields)}\n`;
    writeFileSync(path, log);
    const request = `${JSON.stringify({ path })}\n`;

    const plain = await run(SCRIPT, FORMAT, { stdin: request });
    const surveyed = await run(SCRIPT, [...FORMAT, "--survey"], { stdin: request });

    expect(plain.exitCode).toBe(0);
    expect(plain.stderr).toBe("");
    expect(surveyed).toEqual(plain);
    const opening = ofLog(
      READING_LINE + turnOut(0, "00000001-0000-4000-8000-000000000000", FIRST_AT, "hi"),
      path,
      log,
    );
    expect(plain.stdout.startsWith(opening)).toBe(true);
  });
}
