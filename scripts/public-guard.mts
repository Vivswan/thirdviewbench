#!/usr/bin/env bun
// The public tree's guard against a private thing pushed by accident, by shape and by text: it
// names what the public tree may hold and the forms of text it may not carry, never a private
// thing itself. The pre-push hook runs it over every ref a push publishes and CI over the range a
// run judges, so a push that bypassed the hook is red there.
//
// It reads commits, never the work tree or the index: with --tip, every commit from the one pushed
// back to --known, what the remote holds, or with nothing known every commit no remote-tracking
// ref reaches, the tip always among them; with no --tip, HEAD alone. In each commit's tree it reads
// the paths, registry.py and the public names, the one list beside the registry, which the tests
// read too. registry.py goes through Python's own parser, shape.py beside it under the interpreter
// uv finds, so BLOCKS's keys and every import come as Python sees them or the commit refuses. The
// private profile tiers are the two outside this repository, profiles/private/ and profiles/personal/,
// the pre-commit hook refusing store/ and work/ whole; the bench's tests/data/ is no tier, its hand-written
// profiles under profiles/ folders of their own; a
// folder under the sources package that is neither formats/ nor a declared pillar is private by
// shape until declared. Every URL of every remote, fetch and push, is one repository's. A finding
// names a commit, a place and a kind, never a file's content or a URL, and whatever the guard
// cannot read refuses the same way. Bun's built-ins alone, as a hook runs in a clone that may not
// have had its bun install yet.
//
// Each commit's text is read too, its added lines and its message, for a form that names a
// repository outside this one (OUTSIDE_FORMS, the one list below): a reason a file sits elsewhere,
// or what sits there, stops at the push when it matches a listed form. A paraphrase beyond the
// forms, a deliberate evasion and a line already on main are the written rule's, not this guard's,
// and a form that fires on a tier word, a CI cost note or the upload's destination is the form's
// bug, never a reason for an exemption. This file is the forms' home and the one path their
// reading leaves out; a merge commit's own diff is empty under git's default, so its message alone
// is read there, its parents read as commits of their own.

import { join } from "node:path";

const USAGE = "usage: public-guard.mts [--tip <commit> [--known <commit>]]";
const ROOT = join(import.meta.dir, "..");
const SOURCES = "packages/bench/src/thirdviewbench/data/survey/sources";
const REGISTRY = `${SOURCES}/registry.py`;
const NAMES = `${SOURCES}/public-adapters.txt`;
const SHAPE = join(ROOT, SOURCES, "shape.py");
const PACKAGE = "thirdviewbench.data.survey.sources";
const FORMATS = "formats";
const PRIVATE_TIERS = ["profiles/personal/", "profiles/private/"];
const PROFILES = "profiles/public/";
const TEST_DATA = "packages/bench/tests/data/";
const PROFILE = /(?:^|\/)profiles\/.*\.ya?ml$/i;
const ZEROS = /^0+$/;
const TIER_KIND = "tracked under a private tier";
const IMPORT_KIND = "imports an adapter outside the public names";
const MODULE_KIND = "an adapter module outside the public names";
const FOLDER_KIND = "in a folder the registry declares no pillar for";
const FOLDER_IMPORT_KIND = "imports from a folder the registry declares no pillar for";
const PROFILE_KIND = "a profile file outside profiles/public/";
const REMOTE_KIND = "points at a second repository";
const TEXT_KIND = "names a repository outside this one";
const FORMS_HOME = "scripts/public-guard.mts";
const PLANTING = [".gitignore", "tests/", "packages/bench/tests/", "packages/gateway/tests/"];
/** The forms of text that name a repository outside this one, each by what it says; the tier words, a CI cost note in the abstract and the upload's destination match none by construction. */
export const OUTSIDE_FORMS: readonly OutsideForm[] = [
  {
    says: "another repository named by its place",
    pattern:
      /\b(?:the|our|its|this)\s+(?:private|sibling)\s+(?!hub\s+dataset\b)(?:[\w'-]+\s+){0,3}?(?:repository|repositories)/i,
  },
  {
    says: "another tree, checkout, clone, fork or source set",
    pattern:
      /\b(?:private|sibling)\s+(?:[\w'-]+\s+){0,3}?(?:tree|checkout|clone|fork)s?\b|\bprivate\s+sources?\b/i,
  },
  {
    says: "a second or other one named as such",
    pattern:
      /\b(?:the|our|its)\s+(?:second|other)\s+(?:repository|repositories|tree|checkout|clone|fork)/i,
  },
  {
    says: "another repository named outright",
    pattern: /\bthirdviewbench-(?:private|personal)\b/i,
  },
  { says: "what another tree imports", pattern: /\bimport\s+closure\b/i },
  {
    says: "a file placed in the private one",
    pattern:
      /\b(?:lives|sits|kept|keeps|moved|moves|ships|copied|stays|stored|held)\s+(?:in|to|under|from|into)\s+(?:the\s+)?private\b/i,
  },
  { says: "a record file elsewhere", pattern: /\bfile\s+of\s+record\b/i },
  { says: "an ownership claim", pattern: /proprietar/i },
  {
    says: "a derivation from personal data",
    pattern: /\bderived\s+from\s+(?:personal|a\s+reader|the\s+owner)\b/i,
  },
  { says: "the owner as the source", pattern: /\bthe\s+owner(?:'s\s+own|\s+(?:keeps|holds))\b/i },
  {
    says: "a prompts file named by path",
    pattern: /\bprompts\/(?:continue|audit)\.ya?ml\b|\bprompts\/originals\b/i,
  },
  {
    says: "a private profiles tier's folder",
    pattern: /\bprofiles\/(?:private|personal)\//i,
    exempt: PLANTING,
  },
];
const READER = "registry reader";
const NO_SHAPE = `${READER}: printed no shape`;
let interpreter: string | undefined;

/** What a command gave: its stdout, or why not, by place and kind. */
type Answer = { readonly stdout: string } | { readonly failure: string };

/** One import of the registry: the module it names and the line of the name. */
interface Import {
  readonly module: string;
  readonly line: number;
}

/** The registry as shape.py reads it: its pillars and imports, or the refusal by line and kind. */
type Shape =
  | { readonly pillars: readonly string[]; readonly imports: readonly Import[] }
  | { readonly refused: { readonly line: number | null; readonly kind: string } };

/** One form of text that names a repository outside this one: what it says, the pattern that reads it, and the places that spell it by design, which its reading leaves out. */
interface OutsideForm {
  readonly says: string;
  readonly pattern: RegExp;
  readonly exempt?: readonly string[];
}

/** One line a commit added: the path, the line's number in the commit's file, and its text. */
interface Added {
  readonly path: string;
  readonly line: number;
  readonly text: string;
}

/** What a run judges: the commit pushed and what the remote holds, neither for HEAD alone. */
interface Range {
  tip?: string;
  known?: string;
}

/** A read the guard could not make, which refuses as a finding does: nothing passes unjudged. */
class Unreadable extends Error {}

/** The adapter module names `text` lists, one per line, blank lines and # comments dropped. */
export function publicNames(text: string): string[] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line !== "" && !line.startsWith("#"));
}

/** `argv` run from `cwd` with `stdin` as its input, both outputs kept; undefined when it could not be launched. */
function spawned(
  argv: readonly string[],
  cwd: string | undefined,
  stdin: string,
): Bun.SyncSubprocess<"pipe", "pipe"> | undefined {
  try {
    return Bun.spawnSync([...argv], {
      cwd,
      stdin: Buffer.from(stdin),
      stdout: "pipe",
      stderr: "pipe",
    });
  } catch {
    return undefined;
  }
}

/** Run `argv` from `cwd` with `stdin` as its input: its stdout, or why not in the guard's words, `place` and the kind, that it could not start or how it ended; never its stderr, which may name a resolved path. */
function command(
  place: string,
  argv: readonly string[],
  cwd: string | undefined,
  stdin = "",
): Answer {
  const child = spawned(argv, cwd, stdin);
  if (child === undefined) return { failure: `${place}: could not start` };
  if (child.exitCode === 0) return { stdout: child.stdout.toString() };
  if (child.exitCode === null) return { failure: `${place}: ended by a signal` };

  return { failure: `${place}: exited ${child.exitCode}` };
}

/** Run git with `args`, from `cwd` when given; the place is git's sub-command, the first argument that is no `--flag`. */
function git(args: readonly string[], cwd?: string): Answer {
  const name = args.find((arg) => !arg.startsWith("--")) ?? "";

  return command(`git ${name}`, ["git", ...args], cwd);
}

/** The text of `answer`, or the failure thrown as Unreadable. */
function answered(answer: Answer): string {
  if ("failure" in answer) throw new Unreadable(answer.failure);

  return answer.stdout;
}

/** The interpreter uv finds from the guard's own root, the checkout's pinned one, asked once a run. */
function python(): string {
  interpreter ??= answered(command("uv python find", ["uv", "python", "find"], ROOT)).trim();

  return interpreter;
}

/** `registry`, a registry.py's text, as shape.py reads it. */
function shapeOf(registry: string): Shape {
  const printed = answered(command(READER, [python(), "-I", SHAPE], ROOT, registry));
  try {
    return JSON.parse(printed) as Shape;
  } catch {
    throw new Unreadable(NO_SHAPE);
  }
}

/** `path` under the sources package as its first folder and the rest below it; undefined for a path elsewhere or at the package's own root. */
function underSources(
  path: string,
): { readonly folder: string; readonly rest: string } | undefined {
  if (!path.startsWith(`${SOURCES}/`)) return undefined;

  const [folder = "", ...rest] = path.slice(SOURCES.length + 1).split("/");

  return rest.length === 0 ? undefined : { folder, rest: rest.join("/") };
}

/** The finding on `path` by the pillars and the names: a file in an undeclared folder, or an adapter outside the names; none for formats/, a pillar's own __init__ or a public adapter. */
function folderFinding(
  path: string,
  pillars: ReadonlySet<string>,
  names: ReadonlySet<string>,
): string | undefined {
  const placed = underSources(path);
  if (placed === undefined || placed.folder === FORMATS) return undefined;
  if (!pillars.has(placed.folder)) return `${path}: ${FOLDER_KIND}`;
  if (!placed.rest.endsWith(".py") || placed.rest === "__init__.py") return undefined;

  const module = placed.rest.slice(0, -".py".length);

  return names.has(module) ? undefined : `${path}: ${MODULE_KIND}`;
}

/** The finding on the import `entry` by the commit's files, the pillars and the names; none for a module outside the package, a shared module of its root, formats/, a pillar's own package or a public adapter. */
function importFinding(
  entry: Import,
  files: ReadonlySet<string>,
  pillars: ReadonlySet<string>,
  names: ReadonlySet<string>,
): string | undefined {
  if (!entry.module.startsWith(`${PACKAGE}.`)) return undefined;

  const [folder = "", name] = entry.module.slice(PACKAGE.length + 1).split(".");
  if (name === undefined || folder === FORMATS || files.has(`${SOURCES}/${folder}.py`)) {
    return undefined;
  }
  if (!pillars.has(folder)) return `${REGISTRY}:${entry.line}: ${FOLDER_IMPORT_KIND}`;

  return names.has(name) ? undefined : `${REGISTRY}:${entry.line}: ${IMPORT_KIND}`;
}

/** The findings on `paths` alone: a file under a private tier, a profile file astray. */
function pathFindings(paths: readonly string[]): string[] {
  const findings: string[] = [];
  for (const path of paths) {
    if (PRIVATE_TIERS.some((tier) => path.startsWith(tier))) findings.push(`${path}: ${TIER_KIND}`);
    if (PROFILE.test(path) && !path.startsWith(PROFILES) && !path.startsWith(TEST_DATA)) {
      findings.push(`${path}: ${PROFILE_KIND}`);
    }
  }

  return findings;
}

/** The findings by the registry's `shape` and the `names`: the registry refused as the parser read it, else each file of `paths` and each import outside what the registry declares and the names allow. */
function adapterFindings(
  paths: readonly string[],
  shape: Shape,
  names: ReadonlySet<string>,
): string[] {
  if ("refused" in shape) {
    const at = shape.refused.line === null ? "" : `:${shape.refused.line}`;
    return [`${REGISTRY}${at}: ${shape.refused.kind}`];
  }

  const files = new Set(paths);
  const pillars = new Set(shape.pillars);
  const onFiles = paths.map((path) => folderFinding(path, pillars, names));
  const onImports = shape.imports.map((entry) => importFinding(entry, files, pillars, names));

  return [...onFiles, ...onImports].filter((finding) => finding !== undefined);
}

/** Whether `text`, a line or a message at `path` (the message under no path), names a repository outside this one: the forms' home is never read, and a form's exempt places, a file exactly and a folder by prefix, leave that form alone. */
export function namesOutside(text: string, path: string | undefined): boolean {
  if (path === FORMS_HOME) return false;

  return OUTSIDE_FORMS.some((form) => {
    const spelledByDesign = form.exempt?.some(
      (place) =>
        path !== undefined && (place.endsWith("/") ? path.startsWith(place) : path === place),
    );

    return !spelledByDesign && form.pattern.test(text);
  });
}

/** The lines `commit` added, by path and line: git's NUL listing less the deleted paths (no added lines there, and a pathspec reaches descendants), each file's hunks from its own patch under literal pathspecs; in a hunk every `+` line is content. */
function addedLines(top: string, commit: string): Added[] {
  const listing = [
    "--literal-pathspecs",
    "diff-tree",
    "-r",
    "--root",
    "--no-commit-id",
    "--no-renames",
  ];
  const paths = answered(git([...listing, "--diff-filter=d", "--name-only", "-z", commit], top))
    .split("\0")
    .filter((path) => path !== "");
  const added: Added[] = [];
  for (const path of paths) {
    const patch = answered(git([...listing, "-p", "-U0", commit, "--", path], top));
    let line = 0;
    let inHunk = false;
    for (const raw of patch.split("\n")) {
      if (raw.startsWith("diff --git ")) {
        inHunk = false;
      } else if (raw.startsWith("@@ ")) {
        line = Number(/\+(\d+)/.exec(raw)?.[1] ?? "0");
        inHunk = true;
      } else if (inHunk && raw.startsWith("+")) {
        added.push({ path, line, text: raw.slice(1) });
        line += 1;
      }
    }
  }

  return added;
}

/** The findings of the text forms over `commit`: each added line that names a repository outside this one, by path and line, and its message once. */
function textFindings(top: string, commit: string): string[] {
  const findings = addedLines(top, commit)
    .filter((added) => namesOutside(added.text, added.path))
    .map((added) => `${added.path}:${added.line}: ${TEXT_KIND}`);
  const message = answered(git(["log", "-1", "--format=%B", commit], top));
  if (namesOutside(message, undefined)) findings.push(`message: ${TEXT_KIND}`);

  return findings;
}

/** `findings` each placed at `commit` by its first twelve. */
function placed(commit: string, findings: readonly string[]): string[] {
  return findings.map((finding) => `${commit.slice(0, 12)}: ${finding}`);
}

/** The findings in `commit`'s tree and text, each by the commit, the place and the kind; a blob, a patch or a message git cannot give, or a registry the parser refuses, refuses the same way. */
function judged(top: string, commit: string): string[] {
  const paths = answered(git(["ls-tree", "-r", "--name-only", "-z", commit], top))
    .split("\0")
    .filter((path) => path !== "");
  const findings = pathFindings(paths);
  const names = new Set(
    publicNames(answered(git(["cat-file", "blob", `${commit}:${NAMES}`], top))),
  );
  const shape = shapeOf(answered(git(["cat-file", "blob", `${commit}:${REGISTRY}`], top)));

  return placed(commit, [
    ...findings,
    ...adapterFindings(paths, shape, names),
    ...textFindings(top, commit),
  ]);
}

/** `judged` of `commit`, a read it could not make refused at the commit too, so a failed git read or a reader that cannot run names the commit, the place and the kind. */
function commitFindings(top: string, commit: string): string[] {
  try {
    return judged(top, commit);
  } catch (error) {
    if (!(error instanceof Unreadable)) throw error;

    throw new Unreadable(`${commit.slice(0, 12)}: ${error.message}`);
  }
}

/** The commits a push of `tip` publishes: those back to `known`, or with nothing known every one no remote-tracking ref reaches; the tip itself always among them. */
function published(top: string, tip: string, known: string | undefined): string[] {
  const head = answered(git(["rev-parse", "--verify", `${tip}^{commit}`], top)).trim();
  const nothingKnown = known === undefined || known === "" || ZEROS.test(known);
  const bound = nothingKnown ? ["--not", "--remotes"] : [`^${known}`];
  const listed = answered(git(["rev-list", head, ...bound], top))
    .split("\n")
    .filter((commit) => commit !== "");

  return listed.includes(head) ? listed : [head, ...listed];
}

/** The remotes with a URL, fetch or push, other than the first remote's first, by name alone: a second repository among the remotes. */
function remoteFindings(top: string): string[] {
  const names = answered(git(["remote"], top))
    .split("\n")
    .filter((name) => name !== "");
  const findings: string[] = [];
  let first: string | undefined;
  for (const name of names) {
    const fetched = answered(git(["remote", "get-url", "--all", name], top));
    const pushed = answered(git(["remote", "get-url", "--push", "--all", name], top));
    const urls = [...fetched.split("\n"), ...pushed.split("\n")].filter((url) => url !== "");
    first ??= urls[0];
    if (urls.some((url) => url !== first)) findings.push(`remote ${name}: ${REMOTE_KIND}`);
  }

  return findings;
}

/** The run's --tip and --known as given, or undefined for a line the usage does not allow. */
function parsed(args: readonly string[]): Range | undefined {
  const given: Range = {};
  for (let index = 0; index < args.length; index += 2) {
    const flag = args[index];
    const value = args[index + 1];
    if (value === undefined) return undefined;
    if (flag === "--tip" && given.tip === undefined) given.tip = value;
    else if (flag === "--known" && given.known === undefined) given.known = value;
    else return undefined;
  }

  return given.known !== undefined && given.tip === undefined ? undefined : given;
}

/** The exit code, 0 clean, 1 refused or a read failed, 2 usage, with the lines on stderr. */
function main(args: readonly string[]): number {
  const range = parsed(args);
  if (range === undefined) {
    console.error(USAGE);
    return 2;
  }

  try {
    // git ends the path with one newline. A blank at the end of the folder's own name is part of the path.
    const top = answered(git(["rev-parse", "--show-toplevel"])).replace(/\n$/, "");
    const commits =
      range.tip === undefined
        ? [answered(git(["rev-parse", "--verify", "HEAD^{commit}"], top)).trim()]
        : published(top, range.tip, range.known);

    const findings = [
      ...commits.flatMap((commit) => commitFindings(top, commit)),
      ...remoteFindings(top),
    ];
    if (findings.length === 0) return 0;

    console.error(findings.join("\n"));
    return 1;
  } catch (error) {
    if (!(error instanceof Unreadable)) throw error;

    console.error(error.message);
    return 1;
  }
}

if (import.meta.main) process.exit(main(process.argv.slice(2)));
