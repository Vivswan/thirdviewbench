#!/usr/bin/env bun
// The render worker's entry, the form the Python side spawns: the flags, the requests from a file or
// stdin, one JSON line per rendered reply out, a failure as one JSON line on stderr. The rendering is
// ./render/replies.mts, the module package.json exports as "./render".

import { failureLine, RenderError, readRequests, renderReplies } from "./render/replies.mts";
import {
  command,
  EXIT_FAILED,
  type HelpText,
  type WindowFlag,
  withWindowOption,
} from "./shared/cli.mts";
import { ReaderGone, readerDeparture, writeRecord } from "./shared/stream.mts";

const HELP: HelpText = {
  description:
    "renders each reply to two PNG files under --out and prints its JSON line as soon as rendered " +
    "or found there, in input order, up to --window replies at once, each in a browser context of " +
    "its own; a request is read only while a slot is free, so a caller may write one and read its " +
    "record before the next",
  input: ["requests.jsonl", 'one reply {"text": <markdown>} per line'],
  footer: {
    "Records:": {
      reply:
        "the Render of packages/bench/src/thirdviewbench/contracts/render.py, checked against " +
        "packages/gateway/generated/render.schema.ts",
    },
    "Exits:": {
      0: "every reply rendered, or found under --out",
      1:
        "one JSON line on stderr, the FailureLine of packages/bench/src/thirdviewbench/contracts/" +
        'failure_line.py: {"error": <message>, "path": <requests>, "kind": "timeout" | "refused", ' +
        '"line"?: <n>, "text_hash"?: <hash>}, when the requests could not be read, a line is not a ' +
        "RenderRequest, the page failed to build or load, --out or the build directory could not " +
        "be made, or a reply failed to render, overflowed the page's width, or failed the schema; " +
        "text_hash names the reply when one did, kind is timeout when a browser step or the " +
        "page's settle deadline ran out on that reply, which a run again may get past, and refused " +
        "otherwise, and the records printed before it stand",
      2: "usage",
    },
  },
};

/** The flags, as commander hands them to `main`. */
interface Flags extends WindowFlag {
  readonly out: string;
  readonly force?: boolean;
}

/** The command past its flags: each record written as it comes, or a failure as one JSON line on stderr and EXIT_FAILED. */
async function main(path: string, flags: Flags): Promise<void> {
  // The reader's departure aborts the run: no further reply starts, the input closes, nothing more is written.
  const departure = readerDeparture();

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const options = {
      out: flags.out,
      force: flags.force,
      window: flags.window,
      signal: departure.signal,
    };
    for await (const record of renderReplies(readRequests(path, departure.signal), options)) {
      if (departure.signal.aborted) break;
      await writeRecord(record);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      departure.abort();
    } else if (error instanceof RenderError) {
      console.error(failureLine(error, path));
      process.exitCode = EXIT_FAILED;
      // The replies still in flight beside the failed one end now, and the input is released.
      departure.abort();
    } else {
      throw error;
    }
  }
}

if (import.meta.main) {
  await withWindowOption(
    command(HELP)
      .requiredOption(
        "--out <dir>",
        "where the PNG files go: <text_hash>-full.png and <text_hash>-first.png, beside the reply's " +
          "record <text_hash>.json; a reply already there is not rendered again",
      )
      .option("--force", "render every reply again"),
  )
    .action(main)
    .parseAsync();
}
