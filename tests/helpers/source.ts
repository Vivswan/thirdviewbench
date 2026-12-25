// A source that reports how it was driven, for the pins on what a consumer does to its input on the
// way out: its pulls counted, and where its own return stands.

/** Where the source's own return stands: never called, called and still running, or run to its end. */
type ReturnState = "uncalled" | "pending" | "completed";

/** What the source saw. */
export interface Counting<T> {
  /** The items, one per pull. */
  readonly source: AsyncIterable<T>;

  /** How many times the consumer pulled. */
  pulls: number;

  /** Where the source's own return stands. */
  returnState: ReturnState;
}

/**
 * `item` once, then a second pull that either never settles or ends the source. The source's own
 * return finishes after a pause, so one started but not awaited shows as pending.
 */
export function counting<T>(item: T, then: "stall" | "end"): Counting<T> {
  const state: Counting<T> = {
    pulls: 0,
    returnState: "uncalled",
    source: {
      [Symbol.asyncIterator]: () => ({
        next: (): Promise<IteratorResult<T>> => {
          state.pulls += 1;
          if (state.pulls === 1) return Promise.resolve({ value: item, done: false });
          if (then === "end") return Promise.resolve({ value: undefined, done: true });
          return new Promise(() => {});
        },
        return: async (): Promise<IteratorResult<T>> => {
          state.returnState = "pending";
          await Bun.sleep(50);
          state.returnState = "completed";
          return { value: undefined, done: true };
        },
      }),
    },
  };
  return state;
}
