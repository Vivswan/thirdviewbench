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
// Each commit's text is read too, its added lines and its message, for three kinds of form
// (OUTSIDE_FORMS, the one list below): a repository outside this one named, a path this tree does
// not hold named, and a reason a file sits elsewhere or what sits there. The text is read as
// tokens, one tokenization for every form: words (an identifier's parts among them, so a test's
// name carries a form as a sentence does), paths with their components (a path's words stand where
// the path stands, so a name inside a URL, a slug or a checkout path is met as in prose and a form
// runs from prose into a path), marks, and the break of a blank line, which no form crosses. A form
// is a sequence of steps over tokens whose slots for a
// determiner or a modifier may be empty, so no spelling of a determiner decides a match, and every
// slot takes the one gap bound, GAP, the audit's longest; every form fails closed, refusing by
// default and passing only on a reading it lists (the nouns the tier word describes, the companion
// source's own words after `sibling`, the indefinite article, which describes a kind and no place
// as the platform's cost notes do, a bare plural of other ones, the store's qualified tier path,
// and the public tree's own neutral wordings a gap meets, each named at its list; the pair reading
// at the token level: two tier words with at most one joining token between them, a joiner a word
// or a mark of the one list JOINERS in whatever spacing the tokenizer renders, in either order,
// whatever follows). A path form
// reads the complete path named, from its first component (a parent's `..` or a leading `/` included), and asks the
// commit's tree for exactly it, so a prompts file the commit tracks passes and one it lacks refuses;
// the one exception is an adapter module named by one of the package's listed spellings, asked for
// under the package. A
// finding names the commit, the place (a path and its line, or the message and its
// line) and the kind. A paraphrase beyond the forms, a deliberate evasion and a line already on
// main are the written rule's, not this guard's, and a form that fires on a tier word, a CI cost
// note or the upload's destination is the form's bug, never a reason for an exemption. This file
// is the forms' home and the one path their reading leaves out; a merge commit's own diff is empty
// under git's default, so its message alone is read there, its parents read as commits of their own.

import { join } from "node:path";

const USAGE = "usage: public-guard.mts [--tip <commit> [--known <commit>]]";
const ROOT = join(import.meta.dir, "..");
const SOURCES = "packages/bench/src/thirdviewbench/data/survey/sources";
const REGISTRY = `${SOURCES}/registry.py`;
const NAMES = `${SOURCES}/public-adapters.txt`;
const SHAPE = join(ROOT, SOURCES, "shape.py");
const PACKAGE = "thirdviewbench.data.survey.sources";
const FORMATS = "formats";
const TIER_NAMES = ["public", "personal", "private"];
const PRIVATE_TIER_NAMES = TIER_NAMES.filter((tier) => tier !== "public");
const PRIVATE_TIERS = PRIVATE_TIER_NAMES.map((tier) => `profiles/${tier}/`);
/** The indefinite article, which describes a kind and no place. */
const ARTICLE = ["a", "an"];
/** The one bound of every modifier or determiner slot: the audit's longest, a place within four words of its word. */
export const GAP = 3;
/** The nouns a repository goes by. */
const REPO_NOUNS = ["repository", "repositories", "repo", "repos"];
/** The nouns a tree goes by. */
const TREE_NOUNS = ["tree", "trees", "checkout", "checkouts", "clone", "clones", "fork", "forks"];
/** The nouns a place goes by, a repository's or a tree's. */
const PLACES = [...REPO_NOUNS, ...TREE_NOUNS];
/** The singular among them: one place named, where a bare plural describes a kind. */
const ONE_PLACE = PLACES.filter((noun) => !noun.endsWith("s"));
/** The plural among them. */
const SOME_PLACES = PLACES.filter((noun) => noun.endsWith("s"));
/** The prepositions a placement takes. */
const INTO = ["in", "to", "under", "from", "into"];
/** The verbs that place a file, each in every inflection; not host, a network noun as often as a verb. */
const PLACING = (
  "live lives lived living sit sits sat sitting keep keeps kept keeping move moves moved moving " +
  "ship ships shipped shipping copy copies copied copying stay stays stayed staying " +
  "store stores stored storing hold holds held holding push pushes pushed pushing " +
  "commit commits committed committing place places placed placing " +
  "house houses housed housing reside resides resided residing track tracks tracked tracking " +
  "land lands landed landing save saves saved saving put puts putting go goes going went gone"
).split(" ");
/** The nouns the tier word describes without placing a file, the tier, the hub, a name, Python's and the network's private things: a placement passes on these alone. */
const DESCRIBED = (
  "tier tiers hub name names module modules home registry registries release key keys host hosts " +
  "attribute attributes method methods member members field fields function functions " +
  "variable variables class classes mode network channel"
).split(" ");
/** The companion source's own words after `sibling`, the house's vocabulary for a dataset's sibling record: a sibling form passes on these alone. */
const COMPANION = "form forms opener openers read reads part parts hosted record records".split(
  " ",
);
/** The registry's pillars: after the tier word they describe a tier's sources (a private coding source), no tree's. */
const PILLARS = ["assistant", "chat", "coding", "data", "research"];
/** What else the tier word describes before a source or an adapter: the scrub's private list (build/draft/input.py) and the tier word before `for` (build/queues.py); a source form passes on these, the pillars and DESCRIBED alone. */
const TIER_SOURCE = [...DESCRIBED, ...PILLARS, "list", "for"];
/** What a second or other one describes that is no place: an entry (code.py's every other entry) and a file (the second file's tree entry); the form passes on these alone. */
const SEQUENCED = ["entry", "entries", "file", "files"];
/** What follows both or either when no places are paired: a verb (both see one tree, build/folder/listing.py) and a preposition (both over that repository, the companion tests); the pair form passes on these alone. */
const PAIR_ON = ["see", "over"];
/** What follows an owner who keeps nothing: a copula (`owner is query`, build/draft/pipeline.py's comparison of two names); the keeper form passes on these alone. */
const OWNER_IS = ["is", "are", "was", "were"];
/** The spellings a public page names the sources package by, relative to the repository, the member, the package, the survey or the folder itself: an adapter module under one is asked for under the package. */
const PACKAGE_SPELLINGS = [
  SOURCES,
  "src/thirdviewbench/data/survey/sources",
  "thirdviewbench/data/survey/sources",
  "data/survey/sources",
  "survey/sources",
  "sources",
];
/** The tokens that join two tier words into a pair, the one list: the conjunction words and the marks (a spaced slash renders as the mark; a compact one as a path whose words stand adjacent). */
export const JOINERS = { words: ["and", "or"], marks: ["/"] };
/** The pair reading at the token level: two tier words with at most one joining token between them, a word or a mark of JOINERS in any spacing the tokenizer renders, in either order, whatever follows. Here the other tier word after the placement's. */
const PAIR_AFTER: readonly (readonly Step[])[] = [
  [{ words: JOINERS.words }, { words: TIER_NAMES }],
  [{ marks: JOINERS.marks }, { words: TIER_NAMES }],
  [{ words: TIER_NAMES }],
];
/** The same pair, the other tier word before the placement's. */
const PAIR_BEFORE: readonly (readonly Step[])[] = [
  [{ words: TIER_NAMES }, { words: JOINERS.words }],
  [{ words: TIER_NAMES }, { marks: JOINERS.marks }],
  [{ words: TIER_NAMES }],
];
/** Where a placement's tier word may stand: not as the second of a pair. */
const NOT_PAIRED: Step = { notEnding: PAIR_BEFORE };
/** What may follow a placement's tier word: anything but a noun it describes or the first of a pair. */
const NOT_DESCRIBED: Step = { unless: [[{ words: DESCRIBED }], ...PAIR_AFTER] };
/** The tokenizer's readings, each sticky at the place it is asked from: a blank line, a path of components (a dot may lead or sit inside a component, never end one; `.` and `..` are components; a leading / is the path's), a word with its possessive. */
/** A line end, a carriage return before it part of it: a CRLF file and a message kept verbatim are ordinary input. */
const LINE_END = /\r?\n/y;
/** A blank line: two line ends with spaces or tabs alone between them. */
const BLANK = /\r?\n[ \t]*\r?\n/y;
const PATH = /\/?(?:(?:\.{1,2}|\.?[\w-]+(?:\.[\w-]+)*)\/)+(?:\.?[\w-]+(?:\.[\w-]+)*)?/y;
const WORD = /[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*'?/y;
/** The words inside a path's components, read after the path so a name written in one is met. */
const INSIDE = /[A-Za-z0-9]+/g;
/** A Python module's name, the shape an adapter's pillar and stem take. */
const IDENTIFIER = /^[a-z_][a-z0-9_]*$/;
/** The characters between tokens: whitespace and an identifier's separators. */
const BETWEEN = " \t\r\f\v_-";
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
const NAME_KIND = "names a repository outside this one";
const PATH_KIND = "names a path this tree does not hold";
const REASON_KIND = "says why a file sits outside this one, or what does";
const FORMS_HOME = "scripts/public-guard.mts";
/** The places that spell a planted path by design, which the path forms' reading leaves out: a file exactly, a folder by its prefix. */
const PLANTING = [
  // The ignore rules keep the two private tiers out of the index by name.
  ".gitignore",
  // The root gates plant tier folders and prompt files in scratch repositories.
  "tests/",
  // The bench's tests lay tiers out and name a companion's or a sources tree's files by path.
  "packages/bench/tests/",
  // The gateway's tests read the same layouts.
  "packages/gateway/tests/",
];
/** The forms of text the guard reads, grouped by kind and each by what it says; a path form matches the path alone, which the tree is then asked for. The tier words, a CI cost note and the upload's destination match none by construction. */
export const OUTSIDE_FORMS: readonly OutsideForm[] = [
  {
    kind: NAME_KIND,
    says: "a repository named as private, not one an indefinite article describes",
    steps: [
      { behind: "no article" },
      { words: ["private"] },
      { unless: [[{ words: ["hub"] }, { words: ["dataset"] }]] },
      { gap: GAP },
      { words: REPO_NOUNS },
    ],
  },
  {
    kind: NAME_KIND,
    says: "another tree, checkout, clone, fork, source or adapter set",
    steps: [{ words: ["private"] }, { gap: GAP }, { words: TREE_NOUNS }],
  },
  {
    kind: NAME_KIND,
    says: "another tree, checkout, clone, fork, source or adapter set",
    steps: [
      { words: ["private"] },
      { unless: [[{ words: TIER_SOURCE }]] },
      { gap: GAP },
      { words: ["source", "sources", "adapter", "adapters"] },
    ],
  },
  {
    kind: NAME_KIND,
    says: "a sibling named as a place, beyond the companion's own words",
    steps: [
      { words: ["sibling"] },
      { unless: [[{ words: COMPANION }]] },
      { gap: GAP },
      { words: PLACES },
    ],
  },
  {
    kind: NAME_KIND,
    says: "a second or other one named as the one, not a kind or a bare plural",
    steps: [
      { behind: "no article" },
      { words: ["second", "other"] },
      { unless: [[{ words: SEQUENCED }]] },
      { gap: GAP },
      { words: ONE_PLACE },
    ],
  },
  {
    kind: NAME_KIND,
    says: "a second or other one named as the one, not a kind or a bare plural",
    steps: [
      { behind: "a word, no article" },
      { words: ["second", "other"] },
      { unless: [[{ words: SEQUENCED }]] },
      { gap: GAP },
      { words: SOME_PLACES },
    ],
  },
  {
    kind: NAME_KIND,
    says: "two repositories named as a pair",
    steps: [
      { words: ["both", "either"] },
      { unless: [[{ words: PAIR_ON }]] },
      { gap: GAP },
      { words: PLACES },
    ],
  },
  {
    kind: NAME_KIND,
    says: "another repository named outright",
    steps: [{ phrase: [["thirdviewbench"], PRIVATE_TIER_NAMES] }],
  },
  {
    kind: PATH_KIND,
    says: "a prompts file or folder named by path",
    steps: [{ path: promptsPath }],
    exempt: PLANTING,
  },
  {
    kind: PATH_KIND,
    says: "a private profiles tier's folder",
    steps: [{ path: profilesPath }],
    exempt: PLANTING,
  },
  {
    kind: PATH_KIND,
    says: "a private data tier's folder named standalone, not the store's",
    steps: [{ path: dataPath }],
    exempt: PLANTING,
  },
  {
    kind: PATH_KIND,
    says: "an adapter module named by path",
    steps: [{ path: adapterPath }],
    exempt: PLANTING,
  },
  {
    kind: REASON_KIND,
    says: "what another tree imports",
    steps: [{ phrase: [["import"], ["closure"]] }],
  },
  {
    kind: REASON_KIND,
    says: "a placement in the private one, or in private",
    steps: [
      { words: PLACING },
      { gap: GAP },
      { words: INTO },
      { gap: GAP },
      NOT_PAIRED,
      { words: ["private"] },
      NOT_DESCRIBED,
    ],
  },
  {
    kind: REASON_KIND,
    says: "a record file elsewhere",
    steps: [{ phrase: [["file"], ["of"], ["record"]] }],
  },
  { kind: REASON_KIND, says: "an ownership claim", steps: [{ prefix: "proprietar" }] },
  {
    kind: REASON_KIND,
    says: "a derivation from personal data",
    steps: [
      { words: ["derived"] },
      { gap: GAP },
      { words: ["from"] },
      { gap: GAP },
      { words: ["personal", "reader", "owner"] },
    ],
  },
  {
    kind: REASON_KIND,
    says: "the owner as the source or the keeper",
    steps: [{ words: ["owner"], possessive: true }, { gap: GAP }, { words: ["own", "keeping"] }],
  },
  {
    kind: REASON_KIND,
    says: "the owner as the source or the keeper",
    steps: [
      { words: ["owner"] },
      { unless: [[{ words: OWNER_IS }]] },
      { gap: GAP },
      { words: ["keeps", "holds", "kept", "held"] },
    ],
  },
  {
    kind: REASON_KIND,
    says: "a reason given as the private or personal kind",
    steps: [
      { words: ["because"] },
      { gap: GAP, atLeast: 1 },
      { words: ["is", "are", "was", "were"] },
      { gap: GAP },
      { words: ["private", "personal", "owner"] },
    ],
  },
];
const READER = "registry reader";
const NO_SHAPE = `${READER}: printed no shape`;
let interpreter: string | undefined;

/** What a command gave: its stdout, or why not, by place and kind. */
type Answer = { readonly stdout: string } | { readonly failure: string };

/** The kind a text finding prints: what the text named, or what it said. */
export type Kind = typeof NAME_KIND | typeof PATH_KIND | typeof REASON_KIND;

/** One import of the registry: the module it names and the line of the name. */
interface Import {
  readonly module: string;
  readonly line: number;
}

/** The registry as shape.py reads it: its pillars and imports, or the refusal by line and kind. */
type Shape =
  | { readonly pillars: readonly string[]; readonly imports: readonly Import[] }
  | { readonly refused: { readonly line: number | null; readonly kind: string } };

/** One token of a text at its line, the first 1: a word (an identifier's part among them, lowercased, a possessive dropped and noted), a mark, or the break of a blank line; a path's words stand in its place, the first carrying the path and its span. */
interface Token {
  readonly kind: "word" | "mark" | "break";
  readonly text: string;
  readonly word: string;
  readonly possessive: boolean;
  readonly line: number;
  readonly path?: string;
  readonly span?: number;
}

/** What a form asks of the token right before its start: not the indefinite article, or a word that is not the indefinite article. */
type Behind = "no article" | "a word, no article";

/** A step that takes tokens: a word from a set (possessive where said), a word by its prefix, a mark from a set, a literal phrase of words each from its set, or a path the form names, taken whole. */
export type Taking =
  | { readonly words: readonly string[]; readonly possessive?: true }
  | { readonly prefix: string }
  | { readonly marks: readonly string[] }
  | { readonly phrase: readonly (readonly string[])[] }
  | { readonly path: (token: Token) => string | undefined };

/** One step of a form over tokens: one taken, a gap of any words (up to so many, at least so many), a look behind the start, sequences that must not follow, or literal sequences that must not end here; two taking steps always have a gap between them. */
export type Step =
  | Taking
  | { readonly gap: number; readonly atLeast?: number }
  | { readonly behind: Behind }
  | { readonly notEnding: readonly (readonly Step[])[] }
  | { readonly unless: readonly (readonly Step[])[] };

/** Where steps matched: the index after them, and the tree path a path step named. */
interface Matched {
  readonly end: number;
  readonly named?: string;
}

/** One form of text the guard reads: its kind, what it says, its steps over tokens, and the places that spell it by design, which its reading leaves out. */
interface OutsideForm {
  readonly kind: Kind;
  readonly says: string;
  readonly steps: readonly Step[];
  readonly exempt?: readonly string[];
}

/** One place a text meets a form: the form, the line its match starts on, and the tree path a path step named. */
interface Found {
  readonly form: OutsideForm;
  readonly line: number;
  readonly named?: string;
}

/** One place a text meets a form: the line of the text its match starts on, the first 1, and the form's kind. */
interface Met {
  readonly line: number;
  readonly kind: Kind;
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

/** The tokens of a path `text` at `line`: its components' words, standing where the path stands, the first carrying the complete path and the span; a path with no word in it is one placeholder word. */
function pathTokens(text: string, line: number): Token[] {
  const words = [...text.matchAll(INSIDE)].map(([word]) => word);
  const inside = (words.length === 0 ? [""] : words).map(
    (word): Token => ({
      kind: "word",
      text: word,
      word: word.toLowerCase(),
      possessive: false,
      line,
    }),
  );
  const [first, ...others] = inside;

  return first === undefined ? [] : [{ ...first, path: text, span: inside.length }, ...others];
}

/** A word token for `raw` at `line`, its possessive dropped and noted. */
function wordToken(raw: string, line: number): Token {
  const base = raw.replace(/'s$|'$/i, "");

  return { kind: "word", text: raw, word: base.toLowerCase(), possessive: base !== raw, line };
}

/** The tokens of `text`, in order: a line end `\r?\n` read at this one place, a blank line a break; a path first (its first component may start with a separator), as its words; separators between tokens; a word; any other character a mark. */
export function tokensOf(text: string): Token[] {
  const tokens: Token[] = [];
  let line = 1;
  let at = 0;
  while (at < text.length) {
    const char = text[at] ?? "";
    LINE_END.lastIndex = at;
    const end = LINE_END.exec(text);
    if (end !== null) {
      BLANK.lastIndex = at;
      if (BLANK.test(text) && tokens.at(-1)?.kind !== "break") {
        tokens.push({ kind: "break", text: "", word: "", possessive: false, line });
      }
      line += 1;
      at += end[0].length;
      continue;
    }

    PATH.lastIndex = at;
    const path = PATH.exec(text);
    if (path !== null) {
      tokens.push(...pathTokens(path[0], line));
      at += path[0].length;
      continue;
    }
    if (BETWEEN.includes(char)) {
      at += 1;
      continue;
    }

    WORD.lastIndex = at;
    const word = WORD.exec(text);
    if (word !== null) {
      tokens.push(wordToken(word[0], line));
      at += word[0].length;
      continue;
    }

    tokens.push({ kind: "mark", text: char, word: "", possessive: false, line });
    at += 1;
  }

  return tokens;
}

/** The components of the path `token` carries, a leading ./ and a trailing / dropped; a parent's .. stays a component. */
function components(token: Token): string[] {
  return (token.path ?? "").replace(/^\.\//, "").replace(/\/$/, "").split("/");
}

/** The complete path a prompts mention names: a prompts component with a name after it, wherever it sits; undefined for any other path. */
function promptsPath(token: Token): string | undefined {
  const parts = components(token);
  const at = parts.indexOf("prompts");

  return at !== -1 && at < parts.length - 1 ? parts.join("/") : undefined;
}

/** The complete path a private profiles tier mention names: a profiles component with a private tier after it; undefined for any other path. */
function profilesPath(token: Token): string | undefined {
  const parts = components(token);
  const at = parts.indexOf("profiles");

  return at !== -1 && PRIVATE_TIER_NAMES.includes(parts[at + 1] ?? "")
    ? parts.join("/")
    : undefined;
}

/** The path a standalone data tier folder names, `data/<tier>/` alone with its trailing slash; undefined for the store's qualified path, a file under the tier and the plan's bare tier. */
function dataPath(token: Token): string | undefined {
  const [first, second, ...rest] = components(token);
  const standalone =
    first === "data" && PRIVATE_TIER_NAMES.includes(second ?? "") && rest.length === 0;

  return standalone && token.path?.endsWith("/") ? `${first}/${second}` : undefined;
}

/** The path an adapter module mention names, complete from its first component: a pillar and a module after a sources component, under the package when the folder before them is a listed spelling of it, else as written; else undefined. */
function adapterPath(token: Token): string | undefined {
  const parts = components(token);
  const folder = parts.slice(0, -2).join("/");
  const [pillar = "", module = ""] = parts.slice(-2);
  const stem = module.endsWith(".py") ? module.slice(0, -".py".length) : "";
  if (parts.at(-3) !== "sources" || !IDENTIFIER.test(pillar) || !IDENTIFIER.test(stem)) {
    return undefined;
  }

  return PACKAGE_SPELLINGS.includes(folder) ? `${SOURCES}/${pillar}/${module}` : parts.join("/");
}

/** Whether the token right before `at` in `tokens` is as `behind` asks: the indefinite article describes a kind only when it stands right before the head word, as the platform's cost notes have it. */
function behindHolds(behind: Behind, tokens: readonly Token[], at: number): boolean {
  const before = tokens[at - 1];
  const article = before?.kind === "word" && ARTICLE.includes(before.word);

  return behind === "no article" ? !article : before?.kind === "word" && !article;
}

/** Whether the `words` of a phrase stand at `at` in `tokens`, each from its set. */
function phrased(
  words: readonly (readonly string[])[],
  tokens: readonly Token[],
  at: number,
): boolean {
  return words.every((set, index) => {
    const token = tokens[at + index];

    return token?.kind === "word" && set.includes(token.word);
  });
}

/** Whether a path step's `named` path stands at `at` in `tokens`, the path's words taken whole, and `rest` after them: the named path rides along. */
function pathTaken(
  named: (token: Token) => string | undefined,
  rest: readonly Step[],
  tokens: readonly Token[],
  at: number,
): Matched | undefined {
  const token = tokens[at];
  const path = token?.path === undefined ? undefined : named(token);
  const after = path === undefined ? undefined : matched(rest, tokens, at + (token?.span ?? 1));

  return after === undefined ? undefined : { ...after, named: path };
}

/** Whether `step`, taking tokens, matches `tokens` at `at` and `rest` after it. */
function taken(
  step: Taking,
  rest: readonly Step[],
  tokens: readonly Token[],
  at: number,
): Matched | undefined {
  if ("path" in step) return pathTaken(step.path, rest, tokens, at);
  if ("marks" in step) {
    const token = tokens[at];

    return token?.kind === "mark" && step.marks.includes(token.text)
      ? matched(rest, tokens, at + 1)
      : undefined;
  }
  if ("phrase" in step) {
    return phrased(step.phrase, tokens, at)
      ? matched(rest, tokens, at + step.phrase.length)
      : undefined;
  }

  const token = tokens[at];
  if (token === undefined || token.kind !== "word") return undefined;

  const fits =
    "prefix" in step
      ? token.word.startsWith(step.prefix)
      : step.words.includes(token.word) && (step.possessive !== true || token.possessive);

  return fits ? matched(rest, tokens, at + 1) : undefined;
}

/** Whether a gap of `atLeast` to `upTo` words at `at` lets `rest` match after it, the fewest words first. */
function gapped(
  upTo: number,
  atLeast: number,
  rest: readonly Step[],
  tokens: readonly Token[],
  at: number,
): Matched | undefined {
  for (let width = atLeast; width <= upTo; width += 1) {
    const span = tokens.slice(at, at + width);
    if (span.length < width || !span.every((token) => token.kind === "word")) return undefined;

    const after = matched(rest, tokens, at + width);
    if (after !== undefined) return after;
  }

  return undefined;
}

/** The tokens a literal phrase of `steps` takes, the width a look-behind steps back by: one per word, prefix or mark step, a phrase's words each, one per path (its first word) and none for a look. */
function widthOf(steps: readonly Step[]): number {
  return steps.reduce((width, step) => {
    if ("phrase" in step) return width + step.phrase.length;
    if ("gap" in step) return width + (step.atLeast ?? 0);
    if ("behind" in step || "unless" in step || "notEnding" in step) return width;

    return width + 1;
  }, 0);
}

/** Whether `steps` match `tokens` from `at`: the index after the match and the path a path step named, or undefined. */
function matched(
  steps: readonly Step[],
  tokens: readonly Token[],
  at: number,
): Matched | undefined {
  const [step, ...rest] = steps;
  if (step === undefined) return { end: at };
  if ("behind" in step)
    return behindHolds(step.behind, tokens, at) ? matched(rest, tokens, at) : undefined;
  if ("unless" in step) {
    const follows = step.unless.some((sequence) => matched(sequence, tokens, at) !== undefined);

    return follows ? undefined : matched(rest, tokens, at);
  }
  if ("notEnding" in step) {
    const ends = step.notEnding.some(
      (sequence) => matched(sequence, tokens, at - widthOf(sequence))?.end === at,
    );

    return ends ? undefined : matched(rest, tokens, at);
  }
  if ("gap" in step) return gapped(step.gap, step.atLeast ?? 0, rest, tokens, at);

  return taken(step, rest, tokens, at);
}

/** Every place `text` meets a form, by form and start: the form, the line the match starts on, and the tree path named where a path step matched; exemptions and the tree are the caller's. */
export function matchesOf(text: string): Found[] {
  const tokens = tokensOf(text);
  const found: Found[] = [];
  for (const form of OUTSIDE_FORMS) {
    tokens.forEach((token, at) => {
      if (token.kind === "break") return;

      const result = matched(form.steps, tokens, at);
      if (result !== undefined) found.push({ form, line: token.line, named: result.named });
    });
  }

  return found;
}

/** Whether `form`'s reading leaves `path` alone: one of its exempt places, a file exactly or a folder by prefix; the message, under no path, is never exempt. */
function spelledByDesign(form: OutsideForm, path: string | undefined): boolean {
  if (path === undefined) return false;

  return (form.exempt ?? []).some((place) =>
    place.endsWith("/") ? path.startsWith(place) : path === place,
  );
}

/** Whether `paths`, a commit's tree, hold `named` exactly: that file, or a file under that folder. */
function held(paths: readonly string[], named: string): boolean {
  return paths.some((path) => path === named || path.startsWith(`${named}/`));
}

/** Where `text` at `path` (the message under no path) meets the forms, each line and kind once, by line then form: the forms' home is never read, an exempt place leaves its form alone, and a path match counts only while `holds` denies its path. */
export function formsMet(
  text: string,
  path: string | undefined,
  holds: (named: string) => boolean,
): Met[] {
  if (path === FORMS_HOME) return [];

  const met = new Map<string, Met>();
  for (const { form, line, named } of matchesOf(text)) {
    if (spelledByDesign(form, path)) continue;
    if (form.kind === PATH_KIND && named !== undefined && holds(named)) continue;

    met.set(`${line} ${form.kind}`, { line, kind: form.kind });
  }

  return [...met.values()].sort((a, b) => a.line - b.line);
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

/** The findings of the text forms over `commit`: each added line by path and line and each message line by its number, once per kind met, a named path read against `paths`, the commit's tree. */
function textFindings(top: string, commit: string, paths: readonly string[]): string[] {
  const holds = (named: string): boolean => held(paths, named);
  const findings: string[] = [];
  for (const added of addedLines(top, commit)) {
    for (const { kind } of formsMet(added.text, added.path, holds)) {
      findings.push(`${added.path}:${added.line}: ${kind}`);
    }
  }
  const message = answered(git(["log", "-1", "--format=%B", commit], top));
  for (const { line, kind } of formsMet(message, undefined, holds)) {
    findings.push(`message:${line}: ${kind}`);
  }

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
    ...textFindings(top, commit, paths),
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
