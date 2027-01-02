#!/usr/bin/env bun
// The sessions worker's entry, the form the Python side spawns: the flags, the requests from a file
// or stdin, the reading line then one JSON line per turn and tail out, a failure as one JSON line on
// stderr. The reading is ./sessions/records.mts, the module package.json exports as "./sessions".

import { Option } from "commander";

import { type LogFormat, SessionError } from "./sessions/adapter.mts";
import {
  ADAPTERS,
  readingLineOf,
  readingOf,
  readRequests,
  recordsOf,
} from "./sessions/records.mts";
import { command, EXIT_FAILED, type FailureLine, type HelpText } from "./shared/cli.mts";
import { ReaderGone, readerDeparture, writeRecord } from "./shared/stream.mts";

/** The help's text: the gateway's tests/cli.test.ts pins the help built from it. */
const HELP: HelpText = {
  description:
    "prints one JSON line per turn under the user role of each session log the requests name, " +
    "the reader's own words or a tool's result the harness logged there, told apart by kind, " +
    "read through the adapter --log-format names, in request order and in file order within a " +
    "log, reading the requests one line at a time, so a caller may write one and read its turns " +
    "before the next. Under --tail, one more line per session of the log after its turns, in " +
    "order of first appearance: the model of the session's last reply, and the AI's whole span " +
    "of a session with no turn, which yields no turn to carry it",
  input: ["requests.jsonl", 'one log {"path": <log>} per line'],
  footer: {
    "Records:": {
      request:
        "the SessionsRequest of packages/bench/src/thirdviewbench/contracts/sessions.py: the log's path",
      reading:
        "its ReadingLine first, before any request: the rule, the adapter and the patterns the " +
        "run reads under, kind reading",
      turn: "its Turn per turn, checked against packages/gateway/generated/sessions.schema.ts",
      tail:
        "under --tail, its Tail per session after the log's turns, kind tail, checked against " +
        "the same module",
      patterns:
        "--relay-patterns is its RelayPatternsFile: a JSON list, one entry " +
        '{"match": "starts" | "contains", "text": "..."} per line, literal texts matched ' +
        "case-insensitively on a turn's trimmed whole text, never a regex; a turn an entry " +
        "matches is a relay, no turn of the reader's",
    },
    "Exits:": {
      0: "the reading line, then every turn, none for a log with no turn; under --tail the tails too",
      1:
        "one JSON line on stderr, the FailureLine of packages/bench/src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <file>, "kind": "refused", "request": ' +
        "<n or null>}, with every turn written before the failure already on stdout. For a log " +
        "that could not be read, holds a line before its last that is not JSON or a " +
        "content that is neither a string nor an array, or yields a turn that " +
        'fails the schema or carries a lone surrogate, path is the requests file or "-" and ' +
        "request the log's 1-based position among the requests, never the log's own path, which " +
        "a listing may have stored; a turn or a tail refused is named by the turn's index and " +
        "the session's position in the log, in order of first appearance, never by a value the " +
        'log holds. For a line that is not a request, path is the requests file or "-", line ' +
        "its 1-based line there and request null; for requests that could not be read, path is " +
        'the requests file or "-" and request null. Before any request, for a --relay-patterns file that cannot ' +
        "be read or is outside its contract, path is that file and there is no request; for a " +
        "packages/gateway/generated/sessions.schema.ts that declares no reader_rule const, path is that module " +
        "and there is no request",
      2: "usage",
    },
  },
};

/** The flags, as commander hands them to `main`. */
interface Flags {
  readonly logFormat: LogFormat;
  readonly relayPatterns?: string;
  readonly tail: boolean;
  readonly survey: boolean;
}

/**
 * The command past its flags: each record written as it comes, or a failure as one JSON line on
 * stderr and EXIT_FAILED. A reader that leaves early (head -n 1, a cancelled pipe) ends the run
 * quietly: exit 0, nothing on stderr, no further log read, the input released.
 */
async function main(path: string, flags: Flags): Promise<void> {
  const reader = readerDeparture();

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const reading = readingOf(flags.logFormat, flags.relayPatterns, flags.survey);
    await writeRecord(readingLineOf(reading));
    const requests = readRequests(path, reader.signal);
    for await (const record of recordsOf(requests, flags.tail, reading, reader.signal)) {
      if (reader.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      reader.abort();
      return;
    }

    if (!(error instanceof SessionError)) throw error;
    // Final for its request: a log read has no transient failure to run again.
    const report: FailureLine = {
      error: error.message,
      path: error.path ?? path,
      kind: "refused",
      request: error.request ?? null,
      ...(error.line === undefined ? {} : { line: error.line }),
    };
    console.error(JSON.stringify(report));
    process.exitCode = EXIT_FAILED;
  }
}

if (import.meta.main) {
  await command(HELP)
    .addOption(
      new Option(
        "--log-format <name>",
        "the format adapter every log is read through, required and never sniffed: claude-code, " +
          "Claude Code's own logs, every marker of that harness in the adapter's table; generic, " +
          "a role-and-message JSONL, the kind by type else role, user and assistant alone, the " +
          "words under message, content or text, the session key a uuid5 over the log's first " +
          "record, a turn's uuid derived over that key, the line and the text, replies joined by " +
          "message id; codex, Codex CLI's rollout files, the session the session_meta line's id, " +
          "the reader's words the user message items less the harness's own blocks, the model's " +
          "the assistant message items, every call item a tool call, a call's output a tool " +
          "result, an event_msg copy, a reasoning item and a line of an unknown kind no turn",
      )
        .choices(Object.keys(ADAPTERS))
        .makeOptionMandatory(),
    )
    .option(
      "--relay-patterns <file>",
      "a JSON list of literal texts a relayed turn opens with or holds, matched " +
        "case-insensitively on a turn's trimmed whole text: a turn an entry matches is a relay, " +
        "no turn of the reader's, under any adapter; recorded on every turn by its sha256 " +
        "(default: none, the adapter's structural rules alone, recorded as none)",
    )
    .option(
      "--tail",
      "after each log's turns, one tail per session of it: the model of its last reply, and the " +
        "AI's whole span of a session with no reader turn",
    )
    .option(
      "--survey",
      "on each tail, how the session's AI work ended, by its last reply's shape and stop reason, " +
        "that reply's stop reason by the word when it has one, " +
        "and how many user records carried no words; every other byte and every exit code as " +
        "without it",
    )
    .action(main)
    .parseAsync();
}
