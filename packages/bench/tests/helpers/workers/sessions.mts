#!/usr/bin/env bun
// A stand-in for packages/gateway/src/sessions.mts in the Python tests: the real worker's parser over each log the
// requests name, with the failures a log can meet here read off the log's text:
//   [unreadable]      the log is refused as the real worker refuses one it cannot read: one JSON line
//                     on stderr naming the log and its request, kind refused, exit 1
//   [dies]            the run dies before the log's first turn: a plain line on stderr, exit 3
//   [dies after <n>]  the same once n of its turns are written
//   [cut]             the run is killed inside the log's first turn: half its line on stdout, ending
//                     inside a two-byte character, nothing on stderr, SIGKILL
//   [usage]           the run refuses as on a bad command line: a usage line on stderr, exit 2
//   [own failure]     the run fails outside any request: a failure line naming the requests file
//                     and no request, exit 1
//   [bad request]     the run refuses the request as not one: a failure line naming the requests
//                     file and the request's number, exit 1
//   [dies x<k>], [dies after <n> x<k>], [cut x<k>]
//                     the same for the first k runs that reach the log, then its turns. The count is
//                     kept under $STAND_IN_COUNTS, one file per marker and log, across processes
//   [reading after]   the run's reading line comes after the log's turns, not first
//   [other format]    the run's reading line names another adapter than the command's flag
//   [mark <n>] [after <n>]
//                     the log's read marked under $STAND_IN_COUNTS/<n> with this worker's pid, nothing
//                     written for the log until that file appears, which is then taken, so a test holds
//                     a read in flight, releases it, reads the worker's process, and the next read of
//                     the log waits for a release of its own
//   SIGTERM           the stop convention's end at once: the worker's pid under
//                     $STAND_IN_COUNTS/sessions-terminated, exit 143, so a test tells a worker the
//                     command ended from one that died otherwise
// --tail and --survey are read as the real worker reads them: one tail per session after a log's
// turns, its end under --survey, so the drafting pipeline's census sees its sessions through this one too.
// A marker sits on a line of its own, {"stand-in": "<markers>"}, with no sessionId, which the parser
// skips, so a served log's turns are the log's own. A turn's text is the classify and render
// stand-ins' to read, so a marker there is not one here. Each log read is appended by its path to
// $STAND_IN_COUNTS/logs.jsonl when the folder is set, so a test can pin which logs were read.

import { createHash } from "node:crypto";
import {
  appendFileSync,
  existsSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import type { LogFormat } from "../../../../gateway/src/sessions/adapter.mts";
import {
  readingLineOf,
  readingOf,
  sessionRecords,
} from "../../../../gateway/src/sessions/records.mts";
import type { FailureLine } from "../../../../gateway/src/shared/cli.mts";
import { readLines, wellFormedJson, writeRecord } from "../../../../gateway/src/shared/stream.mts";
import { firing } from "./counts.ts";

/** A dies marker, with the turns written before the death and the runs it fires for. */
const DIES_MARKER = /\[dies(?: after (?<after>\d+))?(?: x(?<count>\d+))?\]/;

/** A cut marker, with the runs it fires for. */
const CUT_MARKER = /\[cut(?: x(?<count>\d+))?\]/;

/** A mark marker: the log's read marked under the name with this worker's pid. */
const MARK_MARKER = /\[mark (?<name>[a-z-]+)\]/;

/** An after marker: nothing written for the log until the named file appears. */
const AFTER_MARKER = /\[after (?<name>[a-z-]+)\]/;

// Far above the seconds a test takes to see a mark and act; a test that never releases waits this long before the log is served anyway.
const ARRIVAL_BOUND_MS = 60_000;
const ARRIVAL_POLL_MS = 10;

/** The marker line itself, which the parser skips for its missing sessionId. */
const MARKER_LINE = /^\{"stand-in": "(?<markers>[^"]*)"\}$/;

/** The adapters the real worker takes, in the order its choices list them. */
const FORMATS: readonly LogFormat[] = ["claude-code", "generic", "codex"];

/** Where a cut run's output stops: inside the turn's JSON, past nothing a reader could take whole. */
const CUT_AT = 24;

/** The first byte of a two-byte UTF-8 character, which no strict UTF-8 decoder takes alone. */
const HALF_CHARACTER = new Uint8Array([0xc3]);

/** The folder the markers' counts and the logs read are kept under, across processes, when a test sets it. */
const COUNTS = process.env.STAND_IN_COUNTS;

/** One JSON line on stderr and exit 1, as the real worker refuses. */
function refuse(report: FailureLine): never {
  console.error(JSON.stringify(report));
  process.exit(1);
}

function die(): never {
  console.error("the stand-in died");
  process.exit(3);
}

/** Wait for the release at `path`, up to the bound, and take it. */
async function arrived(path: string): Promise<void> {
  const deadline = Date.now() + ARRIVAL_BOUND_MS;
  while (!existsSync(path) && Date.now() < deadline) await Bun.sleep(ARRIVAL_POLL_MS);
  if (existsSync(path)) unlinkSync(path);
}

/** This worker's pid written to the mark whole: the bytes land in a part file of the mark's own, renamed into place, so a reader polling for the mark never sees it before its pid. */
function markWhole(path: string): void {
  const part = `${path}.${process.pid}.part`;
  writeFileSync(part, String(process.pid));
  renameSync(part, path);
}

process.on("SIGTERM", () => {
  if (COUNTS !== undefined) markWhole(join(COUNTS, "sessions-terminated"));
  process.exit(143);
});

/** The log's marker lines joined after its path, so a count under $STAND_IN_COUNTS is this log's own. */
function markersOf(path: string, log: string): string {
  const markers = [path];
  for (const line of log.split("\n")) {
    const found = MARKER_LINE.exec(line)?.groups?.markers;
    if (found !== undefined) markers.push(found);
  }

  return markers.join("\n");
}

/** The command line as the real worker takes it: --log-format NAME, --relay-patterns FILE when given, --tail and --survey when given, then the requests file. */
function parsed(argv: readonly string[]): {
  requests: string;
  tail: boolean;
  reading: ReturnType<typeof readingOf>;
  other: ReturnType<typeof readingOf>;
} {
  let logFormat: string | undefined;
  let relayPatterns: string | undefined;
  let tail = false;
  let survey = false;
  let requests = "-";
  const tokens = [...argv];
  while (tokens.length > 0) {
    const token = tokens.shift() ?? "";
    if (token === "--log-format") logFormat = tokens.shift();
    else if (token === "--relay-patterns") relayPatterns = tokens.shift();
    else if (token === "--tail") tail = true;
    else if (token === "--survey") survey = true;
    else requests = token;
  }
  if (!FORMATS.includes(logFormat as LogFormat)) {
    console.error(
      "usage: the stand-in takes --log-format claude-code, generic or codex before the requests file",
    );
    process.exit(2);
  }

  const other = FORMATS.find((name) => name !== logFormat) ?? "generic";
  return {
    requests,
    tail,
    reading: readingOf(logFormat as LogFormat, relayPatterns, survey),
    other: readingOf(other, relayPatterns, survey),
  };
}

const { requests, tail, reading, other } = parsed(process.argv.slice(2));
let readingWritten = false;
/** The run's reading line, once: the command's reading, or the other adapter's under [other format]. */
async function writeReading(markers: string): Promise<void> {
  if (readingWritten) return;

  readingWritten = true;
  await writeRecord(readingLineOf(markers.includes("[other format]") ? other : reading));
}

let request = 0;
for await (const { text } of readLines(requests, new AbortController().signal)) {
  request += 1;
  const { path } = JSON.parse(text) as { path: string };
  if (COUNTS !== undefined) appendFileSync(join(COUNTS, "logs.jsonl"), `${path}\n`);
  const bytes = readFileSync(path);
  const log = bytes.toString("utf8");
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const markers = markersOf(path, log);
  const mark = MARK_MARKER.exec(markers);
  if (mark?.groups?.name !== undefined && COUNTS !== undefined)
    markWhole(join(COUNTS, mark.groups.name));
  const after = AFTER_MARKER.exec(markers);
  if (after?.groups?.name !== undefined && COUNTS !== undefined)
    await arrived(join(COUNTS, after.groups.name));
  if (!markers.includes("[reading after]")) await writeReading(markers);
  if (markers.includes("[usage]")) {
    console.error(
      "usage: the stand-in was asked for its usage\n  bun sessions.mts --log-format <name> [<requests.jsonl>]",
    );
    process.exit(2);
  }

  if (markers.includes("[own failure]")) {
    const error = "the stand-in cannot read the requests";
    refuse({ error, path: requests, kind: "refused", request: null });
  }

  if (markers.includes("[bad request]")) {
    refuse({
      error: `line ${request} is not a request`,
      path: requests,
      kind: "refused",
      request: null,
      line: request,
    });
  }

  if (markers.includes("[unreadable]")) {
    refuse({ error: "the stand-in cannot read the log", path: requests, kind: "refused", request });
  }

  const dies = firing(DIES_MARKER, markers);
  const diesAt = dies === undefined ? Number.POSITIVE_INFINITY : Number(dies.groups?.after ?? 0);
  const cut = firing(CUT_MARKER, markers) !== undefined;
  const turns = sessionRecords(log.split("\n"), path, tail, sha256, reading);
  for (const [index, turn] of turns.entries()) {
    if (index === diesAt) die();

    if (index === 0 && cut) {
      await Bun.write(
        Bun.stdout,
        new Blob([(wellFormedJson(turn) ?? "").slice(0, CUT_AT), HALF_CHARACTER]),
      );
      process.kill(process.pid, "SIGKILL");
    }

    await writeRecord(turn);
  }

  await writeReading(markers);
  if (diesAt === turns.length) die();
}

await writeReading("");
