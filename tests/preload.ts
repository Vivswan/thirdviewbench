// Loaded by bun test before any test file, named in bunfig.toml: the run's scratch root is made
// here before the first test, and removed after the last test of the run. Both calls are spelled
// out, so neither hangs on an import a transpiler might drop.

import { afterAll } from "bun:test";

import { prepareScratchRoot, removeScratchRoot } from "./helpers/scratch.ts";

prepareScratchRoot();
afterAll(removeScratchRoot);
