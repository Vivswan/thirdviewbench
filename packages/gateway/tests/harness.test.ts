// The harness script against verbatim's built-in example harness, which needs no binary: the rule
// laid as the workspace's AGENTS.md lands in the derived request, every step of the cut trajectory is
// in the map, the profile reads exact, two runs give one byte-identical record, a request outside its
// contract is refused by its line before anything is laid, a derive verbatim refuses names the request
// and never a path of the scratch roots, a root that is no folder keeps the run's own refusal in the
// system's words, content already under the root is the caller's and stays whatever the run meets, a
// caller's file at a placement path refuses the lay with its bytes untouched, a stopped worker removes
// what it laid, a file at a read path the request lays nothing at refuses the derive untouched, and
// the roots hold nothing of the worker's once the run is done. The first run builds the example's
// profile in verbatim's sandbox, about 20 s; the rest read it from the module's scratch cache.

import { expect, setDefaultTimeout, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { HARNESS_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { scratch } from "../../../tests/helpers/scratch.ts";
import type { HarnessContext } from "../src/harness/request.mts";
import { run, spawn, textOf } from "./helpers/cli.ts";

setDefaultTimeout(HARNESS_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "src/harness.mts";
const ATIF = join(ROOT, "tests", "data", "harness", "run.atif.jsonl");
const RULE = "one item per line, no prose";
const TURN = "Now the tests folder.";

/** The exact prerelease package.json pins, which every record names as verbatim's version. */
const PINNED = (
  JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")) as {
    dependencies: Record<string, string>;
  }
).dependencies["@vivswan/verbatim"] as string;

/** The module's scratch: one cache for every run, so the profile builds once, and one root. */
const folder = scratch("harness-worker");
const CACHE = join(folder.path, "cache");
const WORKSPACE_ROOT = join(folder.path, "root");
const FLAGS = ["--cache", CACHE, "--root", WORKSPACE_ROOT];

/** One request over the hand-written trajectory, the rule laid as AGENTS.md unless `files` says otherwise, no read path named absent unless `absent` says so. */
function request(
  files: object[] = [{ home: "workspace", path: "AGENTS.md", content: `${RULE}\n` }],
  atif = ATIF,
  absent: object[] = [],
): string {
  return `${JSON.stringify({ atif, harness: "example", model: "example-model", turn: TURN, history: "continuous", files, absent })}\n`;
}

/** The requests file under the scratch folder, written with `text`. */
function requestsFile(name: string, text: string): string {
  const path = join(folder.path, name);
  writeFileSync(path, text);

  return path;
}

/** Every text the record carries: the system blocks and the messages' text parts. */
function textsOf(record: HarnessContext): string[] {
  return [
    ...record.system.map((block) => block.text),
    ...record.messages.flatMap((message) =>
      message.parts.flatMap((part) => (part.type === "text" ? [part.text] : [])),
    ),
  ];
}

test("the example harness derives the cell: the laid rule in the request, every step in the map, the profile exact, nothing dropped", async () => {
  const started = Date.now();
  const first = await run(SCRIPT, [...FLAGS, requestsFile("one.jsonl", request())]);
  const elapsed = Date.now() - started;

  expect([first.exitCode, first.stderr]).toEqual([0, ""]);
  const lines = first.stdout.split("\n").filter((line) => line !== "");
  expect(lines).toHaveLength(1);
  const record = JSON.parse(lines[0] as string) as HarnessContext;
  expect(record.harness).toEqual({ name: "example", version: "1.0.0" });
  expect(record.verbatim).toBe(PINNED);
  expect(record.profile.exact).toBe(true);
  expect(record.profile.sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(textsOf(record).some((text) => text.includes(RULE))).toBe(true);
  expect(record.messages.at(-1)).toEqual({
    role: "user",
    parts: [{ type: "text", text: TURN }],
    origin: { from: "turn" },
  });
  const steps = record.messages.flatMap((message) =>
    "step" in message.origin ? [message.origin.step] : [],
  );
  expect(new Set(steps)).toEqual(new Set([1, 2, 3, 4]));
  expect(record.map_lines.at(-1)).toBe("messages[5]  the turn");
  expect(record.dropped).toEqual([]);
  expect(record.tools.map((tool) => (tool.type === "function" ? tool.name : tool.type))).toEqual([
    "read_file",
  ]);
  // The measured duration of the first run, the profile build included, for the budget's idle figure.
  console.log(`harness worker first run: ${elapsed} ms`);

  const again = await run(SCRIPT, [...FLAGS, requestsFile("one.jsonl", request())]);

  expect([again.exitCode, again.stderr]).toEqual([0, ""]);
  expect(again.stdout).toBe(first.stdout);
});

test("a request whose file climbs out of its home is refused by its line before anything is laid", async () => {
  const text = request([{ home: "user", path: "../outside.md", content: "x" }]);
  const refused = await run(SCRIPT, [...FLAGS, requestsFile("climb.jsonl", text)]);

  expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
  const line = JSON.parse(refused.stderr) as Record<string, unknown>;
  expect(line).toMatchObject({ kind: "refused", line: 1, request: null });
  expect(line.error).toBe("line 1 is no HarnessRequest: /files/0/path pattern");
  expect(existsSync(join(WORKSPACE_ROOT, "home", "outside.md"))).toBe(false);
});

test("a derive verbatim refuses names the request by its position and no path of the roots", async () => {
  const missing = join(folder.path, "absent.atif.jsonl");
  const text = request(undefined, missing);
  const refused = await run(SCRIPT, [...FLAGS, requestsFile("absent.jsonl", text)]);

  expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
  const line = JSON.parse(refused.stderr) as Record<string, unknown>;
  expect(line).toMatchObject({ kind: "refused", request: 1 });
  const words = line.error as string;
  expect(words).toMatch(/^the derive failed/);
  for (const path of [missing, CACHE, WORKSPACE_ROOT, folder.path, "absent"])
    expect(words).not.toContain(path);
});

test("a requests file that cannot be read is refused by the system's words with no request", async () => {
  const refused = await run(SCRIPT, [...FLAGS, join(folder.path, "no-such-requests.jsonl")]);

  expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
  const line = JSON.parse(refused.stderr) as Record<string, unknown>;
  expect(line).toMatchObject({ kind: "refused", request: null });
  expect(line.error).toBe("cannot read the requests: No such file or directory");
  expect(line.error as string).not.toContain(folder.path);
});

test("content already under the root is the caller's: it survives an empty requests file, a line that is no JSON, a climbing path and a derive, and only what the worker laid goes", async () => {
  const root = join(folder.path, "owned");
  for (const home of ["workspace", "home"]) {
    mkdirSync(join(root, home), { recursive: true });
    writeFileSync(join(root, home, "keep.md"), "the caller's own");
  }
  writeFileSync(join(root, "other.txt"), "the caller's own");
  const flags = ["--cache", CACHE, "--root", root];
  const owned = (): string =>
    ["", "workspace", "home"]
      .map((home) => readdirSync(join(root, home)).sort().join(","))
      .join("|");
  const before = owned();
  expect(before).toBe("home,other.txt,workspace|keep.md|keep.md");

  const empty = await run(SCRIPT, [...flags, requestsFile("empty.jsonl", "")]);
  expect([empty.exitCode, empty.stdout, empty.stderr, owned()]).toEqual([0, "", "", before]);
  const broken = await run(SCRIPT, [...flags, requestsFile("broken.jsonl", "{\n")]);
  expect([broken.exitCode, owned()]).toEqual([1, before]);
  const climbing = request([{ home: "user", path: "../outside.md", content: "x" }]);
  const climb = await run(SCRIPT, [...flags, requestsFile("climb-owned.jsonl", climbing)]);
  expect([climb.exitCode, owned()]).toEqual([1, before]);
  const derived = await run(SCRIPT, [...flags, requestsFile("owned.jsonl", request())]);
  expect([derived.exitCode, derived.stderr, owned()]).toEqual([0, "", before]);
  expect(readFileSync(join(root, "workspace", "keep.md"), "utf8")).toBe("the caller's own");
});

test("a caller's file at the placement path is never overwritten: the lay is refused by place and kind and the bytes survive, on a derive and on a failed one alike", async () => {
  const root = join(folder.path, "occupied");
  mkdirSync(join(root, "workspace"), { recursive: true });
  const occupied = join(root, "workspace", "AGENTS.md");
  writeFileSync(occupied, "the caller's own rule\n");
  const flags = ["--cache", CACHE, "--root", root];

  for (const [name, text] of [
    ["occupied.jsonl", request()],
    ["occupied-failing.jsonl", request(undefined, join(folder.path, "absent.atif.jsonl"))],
  ] as const) {
    const refused = await run(SCRIPT, [...flags, requestsFile(name, text)]);

    expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
    const line = JSON.parse(refused.stderr) as Record<string, unknown>;
    expect(line).toMatchObject({ kind: "refused", request: 1 });
    expect(line.error).toBe("cannot lay the placement: File exists");
    expect(line.error as string).not.toContain(root);
    expect(readFileSync(occupied, "utf8")).toBe("the caller's own rule\n");
    expect(readdirSync(root)).toEqual(["workspace"]);
  }
});

test("a stopped worker leaves nothing it laid: SIGTERM mid-derive removes the placement, the retry then derives clean", async () => {
  const root = join(folder.path, "stopped");
  // A cold cache, so the first derive builds the example's profile and the stop lands mid-derive, after the lay.
  const cold = join(folder.path, "cold-cache");
  const requests = requestsFile("stopped.jsonl", request());
  const laidPath = join(root, "workspace", "AGENTS.md");
  const child = spawn(SCRIPT, ["--cache", cold, "--root", root, requests]);
  const output = Promise.all([textOf(child.stdout), textOf(child.stderr)]);
  const started = Date.now();
  while (!existsSync(laidPath) && Date.now() - started < 60_000) await Bun.sleep(10);

  expect(existsSync(laidPath)).toBe(true);
  child.kill("SIGTERM");
  await child.exited;
  const [stdout] = await output;
  expect([child.signalCode, stdout]).toEqual(["SIGTERM", ""]);
  expect(existsSync(laidPath)).toBe(false);
  expect(existsSync(root)).toBe(false);

  const again = await run(SCRIPT, ["--cache", cold, "--root", root, requests]);
  expect([again.exitCode, again.stderr]).toEqual([0, ""]);
  expect(existsSync(root)).toBe(false);
});

test("a file left at a read path the request lays nothing at refuses the derive by root and kind, the file untouched", async () => {
  const root = join(folder.path, "stale");
  mkdirSync(join(root, "workspace"), { recursive: true });
  const stale = join(root, "workspace", "AGENTS.md");
  writeFileSync(stale, "a rule a stopped run left\n");
  const baseline = request([], undefined, [{ home: "workspace", path: "AGENTS.md" }]);
  const refused = await run(SCRIPT, [
    ...FLAGS.slice(0, 2),
    "--root",
    root,
    requestsFile("stale.jsonl", baseline),
  ]);

  expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
  const line = JSON.parse(refused.stderr) as Record<string, unknown>;
  expect(line).toMatchObject({ kind: "refused", request: 1 });
  expect(line.error).toBe("the workspace holds a file at a read path this request lays nothing at");
  expect(line.error as string).not.toContain(root);
  expect(readFileSync(stale, "utf8")).toBe("a rule a stopped run left\n");
  expect(readdirSync(join(root, "workspace"))).toEqual(["AGENTS.md"]);
});

test("the worker removes the two folders it made by name and leaves the root's own content", async () => {
  mkdirSync(WORKSPACE_ROOT, { recursive: true });
  writeFileSync(join(WORKSPACE_ROOT, "other.txt"), "the caller's own");
  const done = await run(SCRIPT, [...FLAGS, requestsFile("again.jsonl", request())]);

  expect(done.exitCode).toBe(0);
  expect(readdirSync(WORKSPACE_ROOT)).toEqual(["other.txt"]);
  rmSync(join(WORKSPACE_ROOT, "other.txt"));
  const emptied = await run(SCRIPT, [...FLAGS, requestsFile("again.jsonl", request())]);

  expect(emptied.exitCode).toBe(0);
  // The root was the caller's: it stays, empty; the two folders the worker made are gone.
  expect(readdirSync(WORKSPACE_ROOT)).toEqual([]);
  expect(readdirSync(join(CACHE, "verbatim")).sort()).toEqual(["binaries", "profiles"]);
});

test("a root that is no folder is refused by the system's words for its kind, the run's own refusal kept over the cleanup's", async () => {
  const file = join(folder.path, "root-file");
  writeFileSync(file, "the caller's own");
  const refused = await run(SCRIPT, [
    "--cache",
    CACHE,
    "--root",
    file,
    requestsFile("file-root.jsonl", request()),
  ]);

  expect([refused.exitCode, refused.stdout]).toEqual([1, ""]);
  const line = JSON.parse(refused.stderr) as Record<string, unknown>;
  expect(line).toMatchObject({ kind: "refused", request: 1 });
  expect(line.error).toBe("cannot make the workspace and the user home: Not a directory");
  expect(line.error as string).not.toContain(folder.path);
  expect(readFileSync(file, "utf8")).toBe("the caller's own");
});
