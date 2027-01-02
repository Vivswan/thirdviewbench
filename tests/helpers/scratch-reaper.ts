// Removes a test run's scratch root once the run's process is gone, however it went: bun test ends a
// --bail run with no hook of the preload's, and a killed run runs nothing. The scratch helper starts
// this with the run's pid and the root, unreferenced so it never holds the run open, and stops it
// when the root is removed in the run itself; it polls the pid and leaves once the root is removed.

import { alive, pidOf, removeTree } from "./scratch-common.ts";

const pid = pidOf(process.argv[2] ?? "");
const root = process.argv[3];
if (pid === undefined || root === undefined) {
  console.error("usage: scratch-reaper.ts <pid> <root>");
  process.exit(2);
}

while (alive(pid)) await Bun.sleep(200);
removeTree(root);
