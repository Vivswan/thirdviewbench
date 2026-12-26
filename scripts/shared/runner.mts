// The run of a worker's command, which classify, draft and embed share: the requests parsed line by line as
// they arrive, each record written before the next line is read, a reader that leaves ending the
// run quietly, and a failure of the worker's own as one JSON line on stderr at EXIT_FAILED. The
// worker brings its failure class, the fields its stderr line carries, and its records.

import type { Command } from "commander";
import type OpenAI from "openai";

import { EXIT_FAILED, type FailureLine, refuse } from "./cli.mts";
import { gatewayClient, PROFILE_EVAL, UsageError } from "./gateway.ts";
import {
  errorCode,
  ReaderGone,
  readerDeparture,
  readLines,
  wellFormedJson,
  writeLine,
} from "./stream.mts";

/** The failure of a record about to be written with a lone surrogate in it, which no worker may emit, since the Python side refuses the escape it is written as. */
const ILL_FORMED_RECORD = "the record carries an ill-formed string, a lone surrogate";

/** What the runner needs of a worker: its own failure told apart and made for an input fault, the fields of its stderr line beyond error and path, and its records. */
export interface Worker<Request, Written, Failure extends Error> {
  /** Whether `error` is the worker's own failure, reported on stderr; anything else is rethrown. */
  readonly failed: (error: unknown) => error is Failure;

  /** The worker's failure for a line that is not JSON or an input that cannot be read, `line` the 1-based line when there is one. */
  readonly failure: (message: string, line: number | null) => Failure;

  /** The stderr line's fields naming the request: the line, and whatever else the worker names. */
  readonly fields: (failure: Failure) => Omit<FailureLine, "error" | "path" | "kind">;

  /** The records for the requests, in order, until `signal` aborts. */
  readonly records: (
    requests: AsyncIterable<Request>,
    signal: AbortSignal,
  ) => AsyncIterable<Written>;
}

/** One line parsed, refused by its line when it is not JSON; the contract is checked where the request is handled. */
function requestOf<Request, Failure extends Error>(
  text: string,
  line: number,
  worker: Worker<Request, unknown, Failure>,
): Request {
  try {
    return JSON.parse(text) as Request;
  } catch {
    throw worker.failure(`line ${line} is not JSON`, line);
  }
}

/** The requests, one per line, each parsed as it arrives, so a record goes out before the next line is written; a failure of the input is refused by its code, with no line. */
async function* readRequests<Request, Failure extends Error>(
  path: string,
  signal: AbortSignal,
  worker: Worker<Request, unknown, Failure>,
): AsyncGenerator<Request> {
  try {
    for await (const { number, text } of readLines(path, signal)) {
      yield requestOf(text, number, worker);
    }
  } catch (error) {
    if (worker.failed(error)) throw error;
    throw worker.failure(`${errorCode(error)}: cannot read the requests`, null);
  }
}

/** The gateway client, or the refusal naming the eval line that sets what is missing. */
export function gatewayClientOrRefusal(program: Command, env: NodeJS.ProcessEnv): OpenAI {
  try {
    return gatewayClient(env);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    refuse(program, error.message, `run ${PROFILE_EVAL}, then rerun`);
  }
}

/**
 * Run `worker` over the requests at `path`, "-" for stdin: each record written as it comes, or a
 * failure as one JSON line on stderr and EXIT_FAILED. A reader that leaves early (head -n 1, a
 * cancelled pipe) ends the run quietly: exit 0, nothing on stderr, no further request handled, the
 * input released.
 */
export async function runWorker<Request, Written, Failure extends Error>(
  path: string,
  worker: Worker<Request, Written, Failure>,
): Promise<void> {
  const reader = readerDeparture();

  // No forced exit on failure: the process ends on its own once the records already written have drained.
  try {
    const requests = readRequests(path, reader.signal, worker);
    let written = 0;
    for await (const record of worker.records(requests, reader.signal)) {
      if (reader.signal.aborted) break;

      // One record per request in order, so the count names the request's line.
      written += 1;
      const line = wellFormedJson(record);
      if (line === undefined) throw worker.failure(ILL_FORMED_RECORD, written);
      await writeLine(line);
    }
  } catch (error) {
    if (error instanceof ReaderGone) {
      reader.abort();
      return;
    }

    if (!worker.failed(error)) throw error;
    // Final for its request: a route timeout is retried inside the call and lands in the record, never here.
    const line: FailureLine = {
      error: error.message,
      path,
      kind: "refused",
      ...worker.fields(error),
    };
    console.error(JSON.stringify(line));
    process.exitCode = EXIT_FAILED;
  }
}
