// The run of a worker's command, which classify, draft and embed share: the requests parsed line by line as
// they arrive, up to a window of them handled at once with their records written in request order and
// none once the run is aborted, a reader that leaves ending the run quietly, and a failure of the
// worker's own as one JSON line on stderr at EXIT_FAILED. The worker brings its failure class, the
// fields its stderr line carries, and its records. The window itself is here too, for every worker,
// render included.

import type { Command } from "commander";
import type OpenAI from "openai";

import { EXIT_FAILED, type FailureLine, refuse } from "./cli.mts";
import { gatewayClient, PROFILE_EVAL, UsageError } from "./gateway.ts";
import {
  errorCode,
  IllFormedRecord,
  ReaderGone,
  readerDeparture,
  readLines,
  writeRecord,
} from "./stream.mts";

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

/** Which settled first: the earliest handle in flight, the pull of the next item, or the signal's abort. */
type Settled = "head" | "pulled" | "aborted";

/** A promise of the signal's abort, settled at once when it has aborted already, and the release of the listener it put on the signal. */
function abortOf(signal: AbortSignal): { settled: Promise<Settled>; release: () => void } {
  if (signal.aborted) return { settled: Promise.resolve("aborted"), release: () => undefined };

  let release = (): void => undefined;
  const settled = new Promise<Settled>((resolve) => {
    const onAbort = (): void => resolve("aborted");
    signal.addEventListener("abort", onAbort, { once: true });
    release = (): void => signal.removeEventListener("abort", onAbort);
  });

  return { settled, release };
}

/** The handles in flight, at most the window's size, and the one pull of the next item outstanding, so whichever settles first is taken first; nothing more once the signal aborts. */
class Window<Item, Result> {
  readonly inFlight: Promise<Result | undefined>[] = [];
  pull: Promise<IteratorResult<Item>> | undefined;
  exhausted = false;
  done = false;
  line = 0;

  constructor(
    readonly iterator: AsyncIterator<Item>,
    readonly handle: (item: Item, line: number) => Promise<Result | undefined>,
    readonly size: number,
    readonly signal?: AbortSignal,
  ) {}

  /** Whether the run was aborted, after which nothing is pulled, started or taken. */
  get aborted(): boolean {
    return this.signal?.aborted === true;
  }

  /** Whether a result is still to come: the run not aborted, and an item in flight or more to pull. */
  get open(): boolean {
    return !this.aborted && (!this.exhausted || this.inFlight.length > 0);
  }

  /** Start the next pull while a slot is free, the source has more, and no pull is outstanding; a next() that throws instead of rejecting is taken as a rejection, so it is delivered in its turn. */
  pulling(): void {
    if (this.exhausted || this.pull !== undefined || this.inFlight.length >= this.size) return;

    try {
      this.pull = this.iterator.next();
    } catch (error) {
      this.pull = Promise.reject(error);
    }
  }

  /** Wait for whichever settles first, the earliest handle, the pull or the signal's abort, without taking any; the abort's listener is released once the race ends, so a long run leaves none behind. */
  async settled(): Promise<Settled> {
    const racing: Promise<Settled>[] = [];
    const head = this.inFlight[0];
    if (head !== undefined)
      racing.push(
        head.then(
          () => "head",
          () => "head",
        ),
      );
    if (this.pull !== undefined)
      racing.push(
        this.pull.then(
          () => "pulled",
          () => "pulled",
        ),
      );
    if (this.signal === undefined) return Promise.race(racing);

    const abort = abortOf(this.signal);
    try {
      return await Promise.race([...racing, abort.settled]);
    } finally {
      abort.release();
    }
  }

  /** Put `promise` in flight, its rejection kept for its turn rather than reported unhandled. */
  flown(promise: Promise<Result | undefined>): void {
    promise.catch(() => undefined);
    this.inFlight.push(promise);
  }

  /** Take the settled pull: the next item into flight under its line, the source's end as exhausted, or the source's failure as a rejection in that item's turn; an item pulled as the run aborted is never started. */
  async taken(): Promise<void> {
    if (this.pull === undefined) return;

    const pulled = this.pull;
    this.pull = undefined;
    try {
      const next = await pulled;
      if (next.done === true) this.done = true;
      if (next.done === true || this.aborted) {
        this.exhausted = true;
        return;
      }

      this.line += 1;
      this.flown(this.handle(next.value, this.line));
    } catch (error) {
      this.exhausted = true;
      this.flown(Promise.reject(error));
    }
  }

  /** The next result in the items' order, pulling and starting along the way, or undefined once the run is over: the source spent and nothing in flight, or the run aborted, when the head is left untaken, a rejection included. */
  async next(): Promise<Result | undefined> {
    while (this.open) {
      this.pulling();
      if ((await this.settled()) === "pulled") {
        await this.taken();
        continue;
      }

      if (this.aborted) return undefined;

      return await this.inFlight.shift();
    }

    return undefined;
  }

  /** The source's own return on an early exit, as for await has it: never once the source reported done, awaited otherwise, unless a pull is still pending, behind which it would queue, so then it is only started. */
  async closed(): Promise<void> {
    if (this.done) return;

    if (this.pull === undefined) await this.iterator.return?.();
    else void Promise.resolve(this.iterator.return?.()).catch(() => undefined);
  }
}

/**
 * `handle` over each item of `source`, up to `window` at once, the results yielded in the items'
 * order: a result as soon as the earliest handle settles, an item pulled only while a slot is free
 * and one pull at a time, a handle's rejection thrown in its turn after every result before it, and
 * the source's own failure on a pull thrown in that item's turn too. An undefined result, a handle
 * that saw the run abort, ends the run, as does `signal` aborting: nothing more is pulled or started.
 *
 * @param handle - the item's handler, given the item's 1-based line
 * @throws {RangeError} `window` is not a whole number of one or more, before any pull
 */
export async function* windowed<Item, Result>(
  source: AsyncIterable<Item>,
  handle: (item: Item, line: number) => Promise<Result | undefined>,
  window: number,
  signal?: AbortSignal,
): AsyncGenerator<Result> {
  if (!Number.isInteger(window) || window < 1) {
    throw new RangeError(`a window is a whole number of requests, one or more, not ${window}`);
  }

  const flight = new Window(source[Symbol.asyncIterator](), handle, window, signal);

  try {
    while (flight.open) {
      const result = await flight.next();
      // A result settled as the run aborted stays unwritten: the records before the abort are the run's whole output.
      if (result === undefined || flight.aborted) return;

      yield result;
    }
  } finally {
    await flight.closed();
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

      // One record per request in order, so the count names the request's line, the write's own refusal of an ill-formed record included.
      written += 1;
      try {
        await writeRecord(record);
      } catch (error) {
        if (error instanceof IllFormedRecord) throw worker.failure(error.message, written);
        throw error;
      }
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
    // The requests still in flight beside the failed one end now: their records would never be written.
    reader.abort();
  }
}
