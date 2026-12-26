// The package as a TypeScript consumer gets it: the tarball bun packs from this tree, installed in
// bun's isolated layout into a scratch package, with one import of each export typechecked there
// under this repository's tsconfig and under Bun's default one, and the test data's reply
// rendered through the installed render export. A run-time import of a devDependency, a
// declaration outside an export's import graph, a global the package leaks into the consumer, or a
// page built from under node_modules/.bun/ fails here and nowhere else before a consumer meets it.

import { expect, test } from "bun:test";
import {
  existsSync,
  mkdtempDisposableSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const REQUESTS = "tests/data/render/requests.jsonl";
const EXPECTED = "tests/data/render/render.jsonl";
const CONSUMER = [
  'import { type Classification, classify } from "thirdviewbench/classify";',
  'import { type Draft, draft } from "thirdviewbench/draft";',
  'import { type Embedding, embed } from "thirdviewbench/embed";',
  'import { type Render, renderReplies } from "thirdviewbench/render";',
  'import { sessionTurns, type Turn } from "thirdviewbench/sessions";',
  "",
  "// The consumer's own Window.render, of another shape: the package must not have declared one.",
  "declare global {",
  "  interface Window {",
  "    render(count: number): void;",
  "  }",
  "}",
  "",
  "export const entries = [sessionTurns, classify, draft, embed, renderReplies];",
  "export type Records = [Turn, Classification, Draft, Embedding, Render];",
  "",
].join("\n");
const TYPE_PACKAGES = ["@types/bun", "typescript"];

/** The compiler options a tsconfig carries. */
interface Tsconfig {
  readonly compilerOptions: Readonly<Record<string, unknown>>;
}

/** The exit code and the whole of what `command` printed, run from `cwd`. */
function run(command: readonly string[], cwd: string): { exit: number | null; output: string } {
  const child = Bun.spawnSync([...command], { cwd, stdout: "pipe", stderr: "pipe" });

  return { exit: child.exitCode, output: child.stdout.toString() + child.stderr.toString() };
}

/** The version of `name` installed here, so the scratch package typechecks with the same one. */
function installedVersion(name: string): string {
  const packageJson = readFileSync(join(ROOT, "node_modules", name, "package.json"), "utf8");

  return (JSON.parse(packageJson) as { version: string }).version;
}

/** The first JSON line of `text`, the record a script printed. */
function firstRecord<T>(text: string): T {
  return JSON.parse(text.split("\n")[0] ?? "") as T;
}

test("an isolated install typechecks each export under both tsconfigs and renders", () => {
  using tree = mkdtempDisposableSync(join(tmpdir(), "thirdviewbench-consumer-"));
  const packed = run(["bun", "pm", "pack", "--destination", tree.path], ROOT);
  expect(packed.exit, packed.output).toBe(0);

  const [tarball] = readdirSync(tree.path).filter((name) => name.endsWith(".tgz"));
  const packageJson = {
    name: "consumer",
    private: true,
    type: "module",
    dependencies: { thirdviewbench: `file:${tarball}` },
    devDependencies: Object.fromEntries(
      TYPE_PACKAGES.map((name) => [name, installedVersion(name)]),
    ),
  };
  writeFileSync(join(tree.path, "package.json"), JSON.stringify(packageJson));
  writeFileSync(join(tree.path, "consumer.ts"), CONSUMER);

  const installed = run(["bun", "install", "--linker=isolated"], tree.path);
  expect(installed.exit, installed.output).toBe(0);
  expect(existsSync(join(tree.path, "node_modules", ".bun"))).toBe(true);

  // The compiler options `bun init` writes differ from this repository's in `lib` alone.
  const repository = Bun.JSONC.parse(readFileSync(join(ROOT, "tsconfig.json"), "utf8")) as Tsconfig;
  const tsconfigs = {
    "this repository's": { compilerOptions: repository.compilerOptions },
    "bun's default": { compilerOptions: { ...repository.compilerOptions, lib: ["ESNext"] } },
  };
  for (const [name, config] of Object.entries(tsconfigs)) {
    writeFileSync(join(tree.path, "tsconfig.json"), JSON.stringify(config));
    const checked = run(["bun", "check"], tree.path);
    expect(checked.exit, `under ${name} tsconfig:\n${checked.output}`).toBe(0);
  }

  const render = "node_modules/thirdviewbench/scripts/render.mts";
  const rendered = run(
    ["bun", render, "--out", join(tree.path, "out"), join(ROOT, REQUESTS)],
    tree.path,
  );
  expect(rendered.exit, rendered.output).toBe(0);

  const expected = firstRecord<{ page_height: number }>(readFileSync(join(ROOT, EXPECTED), "utf8"));
  expect(firstRecord<{ page_height: number }>(rendered.output).page_height).toBe(
    expected.page_height,
  );
}, 300_000);
