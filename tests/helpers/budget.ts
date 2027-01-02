// The time budget of a test that spawns a process, for Bun's own per-test timeout: a module whose
// tests spawn sets its budget as the file's default with setDefaultTimeout, SPAWN_BUDGET_MS for
// scripts and RENDER_BUDGET_MS for the render script's browsers, and no test names a figure of its
// own. A test past its budget fails with the kind and the elapsed time, its children killed by
// Bun, where one that only waits for a loaded machine's core does not. Each budget is a measured
// idle cost times a measured slowdown: a spawn under the slot governor's load stalls for seconds
// whatever the test's own cost, so the factor is read off the smallest case, and the render
// script's cases, seconds long with cores free, keep the figure they have run under.

/** The longest a test that spawns scripts takes with cores free: packages/gateway/tests/sessions.test.ts's four runs for the reading line, 0.77 s at load 19 of 32 cores (2026-12-31). */
const SPAWN_IDLE_MS = 770;

/** The longest a test of the render script takes with cores free: packages/gateway/tests/render.test.ts's cache case, four runs each launching a browser, 15 s at load 16 of 32 cores (2026-12-31). */
const RENDER_IDLE_MS = 15_000;

/** The slowdown at load 35, the most seen: at load 26 (2026-12-30) a 0.14 s case of tests/data-tiers.test.ts took 6.7 s and a 0.41 s case of packages/gateway/tests/cli.test.ts 6.8 s, 48 times the smaller; linear in the load, 65. */
const LOAD_FACTOR = 65;

/** The render script's slowdown: 8 keeps the 120 s its heaviest cases have run under with no red seen, and leaves the renders 84 s after a 9 s stall on each of the cache case's four spawns, over five times their idle cost. */
const RENDER_FACTOR = 8;

/** The budget of a test that spawns scripts, bun, git or uv, in milliseconds. */
export const SPAWN_BUDGET_MS = SPAWN_IDLE_MS * LOAD_FACTOR;

/** The budget of a test of the render script, each run launching a browser, in milliseconds. */
export const RENDER_BUDGET_MS = RENDER_IDLE_MS * RENDER_FACTOR;

/** The longest a test of the harness script takes with cores free: packages/gateway/tests/harness.test.ts's first run, which builds the example harness's profile in verbatim's sandbox, 19.3 s at load 16 of 32 cores (2027-01-02). */
const HARNESS_IDLE_MS = 19_300;

/** The budget of a test of the harness script, each first run building a profile in a sandbox, in milliseconds: the render script's factor, since both are seconds long with cores free. */
export const HARNESS_BUDGET_MS = HARNESS_IDLE_MS * RENDER_FACTOR;
