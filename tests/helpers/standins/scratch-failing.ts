// A stand-in run by tests/scratch.test.ts as its own bun test process with a temp dir of its own: it
// leaves a marker straight under the run's root, as a spawned script would through TMPDIR, and one
// of its tests fails, so the control sees whether the root is gone once the run ends.

import { expect, test } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("the marker is under the root, which is the temp dir now", () => {
  const marker = join(tmpdir(), "worker-left");
  writeFileSync(marker, "");

  expect(existsSync(marker)).toBe(true);
});

test("fails, so the run ends with a failure", () => {
  expect(1).toBe(2);
});
