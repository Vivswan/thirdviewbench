// The window the workers share, render's today: up to a window of items handled at once with their
// results yielded in the items' order, a handle's rejection thrown in its turn, and nothing more
// pulled or started once the run is aborted.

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
  /** The results awaiting delivery, in the items' order, a failed pull's rejection among them. */
  readonly inFlight: Promise<Result | undefined>[] = [];

  /** The one pull of the next item outstanding, or undefined between pulls. */
  pull: Promise<IteratorResult<Item>> | undefined;

  /** Whether nothing more is pulled: the source ended or failed, or the run aborted at a pull. */
  exhausted = false;

  /** Whether the source itself reported done, after which its return is never called. */
  done = false;

  /** How many items have been started, the last one's line. */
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
