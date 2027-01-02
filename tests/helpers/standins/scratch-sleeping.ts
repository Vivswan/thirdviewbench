// A stand-in run by tests/scratch.test.ts as its own bun test process with a temp dir of its own: it
// leaves a marker straight under the run's root and then sleeps, so the control can end the run
// with a signal while the root is in use and see whether it is gone afterwards.

import { test } from "bun:test";
import { writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("sleeps with a marker under the root", async () => {
  writeFileSync(join(tmpdir(), "worker-left"), "");
  await Bun.sleep(30_000);
}, 60_000);
