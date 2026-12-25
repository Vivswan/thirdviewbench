// The page's contract with the script: main.tsx installs render on the page's global object, and
// render.mts calls it from inside Playwright callbacks. Neither declares a global, so a consumer's
// own Window stays its own and the script typechecks without the DOM library.

/** The page's global object once main.tsx has installed `render` on it. */
export type RenderWindow = typeof globalThis & {
  /** Mount `text` as the reply and resolve once every block has settled, scrolled to the top. */
  render(text: string): Promise<void>;
};
