// The walk reads git ls-files, so an ignored folder never shows and needs no exemption of its own.

import { expect, setDefaultTimeout, test } from "bun:test";
import { join } from "node:path";

import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

// The checkout, the parent of tests/.
const ROOT = join(import.meta.dir, "..");

// The two lists the package declares in one place, read through the interpreter so this pin and the reader cannot drift.
const LISTS = [
  "uv",
  "run",
  "python",
  "-c",
  "import json; from thirdviewbench.code import CODE_PATHS, NOT_CODE; print(json.dumps([list(CODE_PATHS), list(NOT_CODE)]))",
];

/** The code-path list and the not-code list, as thirdviewbench.code declares them. */
type Lists = { readonly code: readonly string[]; readonly notCode: readonly string[] };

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

/** The two lists as the package declares them, read in the checkout at `root`. */
function declaredLists(root: string): Lists {
  const asked = Bun.spawnSync(LISTS, { cwd: root, stdout: "pipe", stderr: "pipe" });
  if (asked.exitCode !== 0) throw new Error(asked.stderr.toString());

  const [code, notCode] = JSON.parse(asked.stdout.toString()) as [string[], string[]];

  return { code, notCode };
}

/** Whether `path` is one of `entries` or sits under one. */
function under(path: string, entries: readonly string[]): boolean {
  return entries.some((entry) => path === entry || path.startsWith(`${entry}/`));
}

/** The shortest prefix of `path` no entry of either list sits under: its top-level entry, or, where a listed entry sits deeper under it, the level at which `path` leaves the lists. */
function unlistedAt(path: string, lists: Lists): string {
  const entries = [...lists.code, ...lists.notCode];
  const parts = path.split("/");
  for (let depth = 1; depth < parts.length; depth += 1) {
    const prefix = parts.slice(0, depth).join("/");
    if (!entries.some((entry) => entry.startsWith(`${prefix}/`))) return prefix;
  }

  return path;
}

/** The tracked paths the two lists leave unclassified, each by the prefix at which it leaves the lists. */
function unlisted(paths: readonly string[], lists: Lists): string[] {
  const found = new Set<string>();
  for (const path of paths) {
    if (under(path, lists.code) || under(path, lists.notCode)) continue;

    found.add(unlistedAt(path, lists));
  }

  return [...found];
}

/** The entries of either list that no tracked path holds. */
function untracked(paths: readonly string[], lists: Lists): string[] {
  return [...lists.code, ...lists.notCode]
    .filter((entry) => !paths.some((path) => path === entry || path.startsWith(`${entry}/`)))
    .map((entry) => `${entry} (listed, not tracked)`);
}

/** The entries both lists claim: named as no code while a code path equals one, sits under it or holds it. */
function inBoth(lists: Lists): string[] {
  return lists.notCode
    .filter((top) =>
      lists.code.some(
        (entry) => entry === top || entry.startsWith(`${top}/`) || top.startsWith(`${entry}/`),
      ),
    )
    .map((top) => `${top} (in both lists)`);
}

/** What the two lists leave unclassified among `paths`: a tracked path under neither, an entry no tracked path holds, and an entry both lists claim, sorted. */
function unclassified(paths: readonly string[], lists: Lists): string[] {
  const found = new Set([...unlisted(paths, lists), ...untracked(paths, lists), ...inBoth(lists)]);

  return [...found].sort();
}

const PLANTED_LISTS: Lists = {
  code: ["packages/bench/src/package", "packages/gateway/src", "scripts", "package.json"],
  notCode: ["README.md", "packages/bench/tests", "tests", "profiles"],
};

test("the control: a new top-level folder, a new folder beside the package under the member's src, a new folder under a member, a listed entry nothing holds and an entry in both lists are each reported, and a classified tree is not", () => {
  const classified = [
    "packages/bench/src/package/module.py",
    "packages/bench/tests/test_module.py",
    "packages/gateway/src/worker.mts",
    "scripts/bootstrap.mts",
    "package.json",
    "README.md",
    "tests/layout.test.ts",
    "profiles/public/base.yaml",
  ];

  expect(unclassified(classified, PLANTED_LISTS)).toEqual([]);
  expect(
    unclassified(
      [
        ...classified,
        "vendor/lib.py",
        "packages/bench/src/other/module.py",
        "packages/site/index.html",
      ],
      PLANTED_LISTS,
    ),
  ).toEqual(["packages/bench/src/other", "packages/site", "vendor"]);
  expect(unclassified(classified.slice(1), PLANTED_LISTS)).toEqual([
    "packages/bench/src/package (listed, not tracked)",
  ]);
  expect(
    unclassified(classified, {
      code: [...PLANTED_LISTS.code, "tests"],
      notCode: PLANTED_LISTS.notCode,
    }),
  ).toEqual(["tests (in both lists)"]);
});

test("a new top-level entry, a new folder beside the package or a new folder under a member would run unpinned by the code id: every tracked path is under a code path or under an entry named as no code, and each list names what is there", () => {
  const paths = trackedPaths(ROOT);
  const lists = declaredLists(ROOT);

  expect(lists.code).toContain("packages/bench/src/thirdviewbench");
  expect(unclassified(paths, lists)).toEqual([]);
});
