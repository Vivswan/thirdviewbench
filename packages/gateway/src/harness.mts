#!/usr/bin/env bun
// The harness worker's entry, the form the Python side spawns: the flags, the requests from a file
// or stdin, one JSON line per derived request out, a failure as one JSON line on stderr. The work is
// ./harness/request.mts, the module package.json exports as "./harness".

import { contextsOf, defaultRoots, HarnessError, readRequests } from "./harness/request.mts";
import { command, EXIT_FAILED, type FailureLine, type HelpText } from "./shared/cli.mts";
import { ReaderGone, readerDeparture, writeRecord } from "./shared/stream.mts";

const ROOTS = defaultRoots();

const HELP: HelpText = {
  description:
    "derives, through verbatim's library, the request the named harness would send at the next " +
    "turn for each cell the requests name, one at a time in request order, and prints each as one " +
    "JSON line; the derive runs no harness binary, and a harness's first request fetches its " +
    "verified version into the cache and builds its profile under the model string once, which " +
    "runs the harness in verbatim's sandbox against a recorder; a request is read only once the " +
    "one before it is answered, so a caller may write one and read its record before the next",
  input: ["requests.jsonl", 'one cell {"atif": <file>, "harness": <name>, ...} per line'],
  footer: {
    "Records:": {
      request:
        "the HarnessRequest of packages/bench/src/thirdviewbench/contracts/harness.py: the cut " +
        "trajectory as an ATIF file, the harness, the model under test, the turn, the history " +
        "and the files laid in the workspace or the user home before the derive",
      context:
        "its HarnessContext per request, checked against packages/gateway/generated/harness.schema.ts: " +
        "the harness and its version, verbatim's version, the profile's hash and exactness, the " +
        "system blocks, tools, messages and params as verbatim renders them, the map lines and " +
        "the dropped fields",
    },
    "Exits:": {
      0: "every request answered",
      1:
        "one JSON line on stderr, the FailureLine of packages/bench/src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "refused", "request": ' +
        '<n or null>, "line"?: <n>}, when the requests cannot be read or a line is no request ' +
        "(line its number, no request), or a request's derive failed or its answer is outside the " +
        "contract (request its 1-based position); the error names the failure's place and kind, " +
        "an OS failure by the system's words for its errno and a refusal of verbatim's by its " +
        "class, never a path or a word of the trajectory, and the records printed before it stand",
      2: "usage",
    },
  },
};

/** The flags, as commander hands them to `main`. */
interface Flags {
  readonly root: string;
  readonly cache: string;
}

/** The command past its flags: each record written as it comes, or a failure as one JSON line on stderr and EXIT_FAILED. */
async function main(path: string, flags: Flags): Promise<void> {
  const departure = readerDeparture();
  const roots = { root: flags.root, cache: flags.cache };

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    for await (const record of contextsOf(readRequests(path, departure.signal), roots)) {
      if (departure.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      departure.abort();
      return;
    }

    if (!(error instanceof HarnessError)) throw error;
    const report: FailureLine = {
      error: error.message,
      path,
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
    .option(
      "--root <dir>",
      "the folder the workspace and the user home are laid under, as workspace/ and home/, so the " +
        "working directory the harness prints is the same in every run; the worker removes what " +
        "it laid and nothing else, each request's files once answered and the folders it made " +
        "once the run is done, and content already under the folder stays (default: " +
        "thirdviewbench-harness under the OS temp dir)",
      ROOTS.root,
    )
    .option(
      "--cache <dir>",
      "the folder verbatim's cache tree sits under, its profiles and fetched binaries keyed by the " +
        "verified version, 1.1 to 1.4 GB once the four harnesses are fetched (two readings on " +
        "2027-01-02), the one network use " +
        "(default: thirdviewbench/harness under XDG_CACHE_HOME, else ~/.cache)",
      ROOTS.cache,
    )
    .action(main)
    .parseAsync();
}
