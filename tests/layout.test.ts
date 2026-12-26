// The walk reads git ls-files, so an ignored folder never shows and needs no exemption of its own.
// The root's own folder count is left unpinned by design.

import { expect, test } from "bun:test";
import { join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const CODE_ROOTS = new Set(["scripts", "src", "tests"]);
const DATA_ROOTS = new Set(["data", "tests/data"]);
const MOST_SUBFOLDERS = 8;

/** Every tracked path of the checkout at `root`. */
function trackedPaths(root: string): string[] {
  const listed = Bun.spawnSync(["git", "ls-files", "-z"], {
    cwd: root,
    stdout: "pipe",
    stderr: "pipe",
  });
  if (listed.exitCode !== 0) throw new Error(listed.stderr.toString());

  return listed.stdout
    .toString()
    .split("\0")
    .filter((path) => path !== "");
}

/** The code folders among `paths` holding more than eight sub-folders, each with its count. */
function crowded(paths: readonly string[]): Record<string, number> {
  const children = new Map<string, Set<string>>();
  for (const path of paths) {
    const folders = path.split("/").slice(0, -1);
    if (!CODE_ROOTS.has(folders[0] ?? "")) continue;

    for (let depth = 1; depth < folders.length; depth += 1) {
      const child = folders.slice(0, depth + 1).join("/");
      if ((folders[depth] ?? "").startsWith(".") || DATA_ROOTS.has(child)) break;

      const parent = folders.slice(0, depth).join("/");
      const siblings = children.get(parent) ?? new Set<string>();
      siblings.add(child);
      children.set(parent, siblings);
    }
  }

  const over = [...children].filter(([, siblings]) => siblings.size > MOST_SUBFOLDERS);

  return Object.fromEntries(over.map(([folder, siblings]) => [folder, siblings.size]));
}

/** `count` files, one per sub-folder of `folder`. */
function under(folder: string, count: number): string[] {
  return Array.from({ length: count }, (_, index) => `${folder}/part${index}/file.ts`);
}

test("the control: nine sub-folders are reported with the folder and the count, eight are not, and a dot-folder, a data root and a folder outside the code roots count for nothing", () => {
  const paths = [
    ...under("src/wide", 9),
    ...under("tests", 8),
    ...under("tests/data", 20),
    ...under("tests/.cache", 20),
    ...under("data/public", 20),
    ...under("scripts/narrow/deep", 9),
  ];

  expect(crowded(paths)).toEqual({ "src/wide": 9, "scripts/narrow/deep": 9 });
});

test("a code folder past eight sub-folders would grow silently: none under scripts/, src/ or tests/ holds more than eight tracked ones", () => {
  const paths = trackedPaths(ROOT);

  expect(paths).toContain("tests/layout.test.ts");
  expect(crowded(paths)).toEqual({});
});
