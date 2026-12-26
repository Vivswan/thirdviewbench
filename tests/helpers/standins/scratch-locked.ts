// A stand-in run by tests/scratch.test.ts as its own bun test process: it leaves a folder no one may
// read straight under the run's root, as a test killed right after a chmod(0) would, and passes.

import { expect, test } from "bun:test";
import { chmodSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

test("leaves a locked folder under the root", () => {
  const locked = join(tmpdir(), "locked");
  mkdirSync(locked);
  writeFileSync(join(locked, "inside"), "");
  chmodSync(locked, 0);

  expect(locked.startsWith(tmpdir())).toBe(true);
});
