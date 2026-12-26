#!/usr/bin/env bun
// A stand-in for scripts/sessions.mts in the Python tests: the real worker's parser over each log the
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
// A marker sits on a line of its own, {"stand-in": "<markers>"}, with no sessionId, which the parser
// skips, so a served log's turns are the log's own. A turn's text is the classify and render
// stand-ins' to read, so a marker there is not one here.

import { readFileSync } from "node:fs";

import { sessionTurns } from "../../../scripts/sessions.mts";
import type { FailureLine } from "../../../scripts/shared/cli.mts";
import { readLines, writeRecord } from "../../../scripts/shared/stream.mts";
import { firing } from "./counts.ts";

const DIES_MARKER = /\[dies(?: after (?<after>\d+))?(?: x(?<count>\d+))?\]/;
const CUT_MARKER = /\[cut(?: x(?<count>\d+))?\]/;
const MARKER_LINE = /^\{"stand-in": "(?<markers>[^"]*)"\}$/;

/** How much of the first turn's line goes out before the kill: inside the JSON, past nothing a reader could take whole. */
const CUT_AT = 24;

/** The first byte of a two-byte UTF-8 character, written after the cut, which no strict decoder takes alone. */
const HALF_CHARACTER = new Uint8Array([0xc3]);

/** One JSON line on stderr and exit 1, as the real worker refuses. */
function refuse(report: FailureLine): never {
  console.error(JSON.stringify(report));
  process.exit(1);
}

function die(): never {
  console.error("the stand-in died");
  process.exit(3);
}

/** The log's marker lines joined after its path, so a count under $STAND_IN_COUNTS is this log's own. */
function markersOf(path: string, log: string): string {
  const markers = [path];
  for (const line of log.split("\n")) {
    const found = MARKER_LINE.exec(line)?.groups?.markers;
    if (found !== undefined) markers.push(found);
  }

  return markers.join("\n");
}

const [requests = "-"] = process.argv.slice(2);
let request = 0;
for await (const { text } of readLines(requests, new AbortController().signal)) {
  request += 1;
  const { path } = JSON.parse(text) as { path: string };
  const log = readFileSync(path, "utf8");
  const markers = markersOf(path, log);
  if (markers.includes("[usage]")) {
    console.error(
      "usage: the stand-in was asked for its usage\n  bun sessions.mts [<requests.jsonl>]",
    );
    process.exit(2);
  }

  if (markers.includes("[own failure]")) {
    const error = "the stand-in cannot read the requests";
    refuse({ error, path: requests, kind: "refused", request: null });
  }

  if (markers.includes("[bad request]")) {
    refuse({ error: `line ${request} is not a request`, path: requests, kind: "refused", request });
  }

  if (markers.includes("[unreadable]")) {
    refuse({ error: "the stand-in cannot read the log", path, kind: "refused", request });
  }

  const dies = firing(DIES_MARKER, markers);
  const after = dies === undefined ? Number.POSITIVE_INFINITY : Number(dies.groups?.after ?? 0);
  const cut = firing(CUT_MARKER, markers) !== undefined;
  const turns = sessionTurns(log.split("\n"), path);
  for (const [index, turn] of turns.entries()) {
    if (index === after) die();

    if (index === 0 && cut) {
      await Bun.write(
        Bun.stdout,
        new Blob([JSON.stringify(turn).slice(0, CUT_AT), HALF_CHARACTER]),
      );
      process.kill(process.pid, "SIGKILL");
    }

    await writeRecord(turn);
  }

  if (after === turns.length) die();
}
