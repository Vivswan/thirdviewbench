// The page's contract with the script: main.tsx installs render on the page's global object, and
// render.mts calls it from inside Playwright callbacks. Neither declares a global, so a consumer's
// own Window stays its own and the script typechecks without the DOM library.

/** How `render` ended: every block settled, or the count still rendering at the settle deadline, which the script reads as a timeout, a deadline like the screenshot's. */
export type Rendered =
  | { readonly settled: true }
  | { readonly settled: false; readonly pending: number };

/** The page's global object once main.tsx has installed `render` on it. */
export type RenderWindow = typeof globalThis & {
  /** Mount `text` as the reply, wait for every block to settle within the deadline, scroll to the top, and say how it ended. */
  render(text: string): Promise<Rendered>;
};
