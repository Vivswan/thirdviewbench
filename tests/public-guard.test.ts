// The public tree's guard over scratch repositories, each a copy of the guard, the hook and the
// sources package with one thing planted and committed, pushing to bare receivers on disk: every
// kind of finding refused by the commit, the place and the kind, the shared modules, the public
// tier and the test data passing, and the clean tree passing, this checkout among them. A push
// publishes commits, so the pins commit what they plant and read the receiver after the push:
// a private file committed then taken out of the index, an unlisted adapter committed then deleted
// in a later commit, a range back to what the remote holds, a second URL on one remote, fetch or
// push, and each shape of registry.py Python's parser reads where a text match once read nothing.
// Then the hook through its shim: every ref line of the push judged, no bun on PATH refused, and
// the owner's local script at its one place under a scratch configuration folder passing or
// refusing the push by its own exit, the push's lines handed on. The planted adapter name is
// pinned outside the public names before any case relies on it. The text forms, three kinds: each
// named specimen meets its one form and its kind, every audited wording refuses with its determiner
// and without one, the kept phrases meet none, in process, and through the guard over a scratch
// history a page line and a message line of each kind are refused
// by commit, place and kind with neither text printed, a named path the commit's tree holds passes
// where one it lacks refuses, a tier word beside a CI cost note passes, a hunk line shaped like a
// file header is read as content, a path with a space, a quote or a `++ ` opening is named exactly,
// and a file replaced by a folder of its name names the one form line once. Every specimen here is
// spelled in fragments, since the guard and the landing's phrase stop read this file's own added
// lines.

import { expect, setDefaultTimeout, test } from "bun:test";
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

import {
  formsMet,
  GAP,
  JOINERS,
  type Kind,
  matchesOf,
  OUTSIDE_FORMS,
  publicNames,
  type Step,
  type Taking,
  tokensOf,
} from "../scripts/public-guard.mts";
import { SPAWN_BUDGET_MS } from "./helpers/budget.ts";
import { scratch } from "./helpers/scratch.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const SCRIPT = "scripts/public-guard.mts";
const SHIM = ".githooks/pre-push";
const HOOK = ".githooks/pre-push.mts";
const SOURCES = "packages/bench/src/thirdviewbench/data/survey/sources";
const REGISTRY = `${SOURCES}/registry.py`;
const NAMES = `${SOURCES}/public-adapters.txt`;
const PACKAGE_FILES = Bun.spawnSync(["git", "ls-files", "-z", "--", SOURCES], { cwd: ROOT })
  .stdout.toString()
  .split("\0")
  .filter((path) => path !== "");
const COPIED = [SCRIPT, SHIM, HOOK, ".gitignore", ".python-version", ...PACKAGE_FILES];
const PUBLIC = publicNames(readFileSync(join(ROOT, NAMES), "utf8"));
const FIRST = PUBLIC[0] ?? "";
const BASE = readFileSync(join(ROOT, REGISTRY), "utf8");
const PLANTED = "example_set";
const PACKAGE = "thirdviewbench.data.survey.sources";
const LOCAL = join("thirdviewbench", "pre-push.mts");
const ZEROS = "0".repeat(40);
const IDENTITY = ["-c", "user.name=octocat", "-c", "user.email=octocat@example.com"];
const PUSH_ARGS = ["origin", "https://example.com/octocat/example.git"];
const UV_PYTHON_DIR = Bun.spawnSync(["uv", "python", "dir"]).stdout.toString().trim();
const PASSED = { exit: 0, stdout: "", stderr: "" };
const USAGE = "usage: public-guard.mts [--tip <commit> [--known <commit>]]";
const TIER = "tracked under a private tier";
const IMPORTED = "imports an adapter outside the public names";
const MODULE = "an adapter module outside the public names";
const UNDECLARED = "in a folder the registry declares no pillar for";
const UNDECLARED_IMPORT = "imports from a folder the registry declares no pillar for";
const PROFILE = "a profile file outside profiles/public/";
const REMOTE = "points at a second repository";
const OUTSIDE = "names a repository outside this one";
const UNHELD = "names a path this tree does not hold";
const REASON = "says why a file sits outside this one, or what does";
const GUARD_REFUSED = `pre-push: ${SCRIPT} refused the push (exit 1)`;
const ABOVE = "a relative import above the package";
const SHAPE_FILE = `${SOURCES}/shape.py`;
const LOCAL_REFUSED = "pre-push: the local script refused the push (exit 1)";
const NO_BUN = "pre-push: refused, bun is not on PATH and the hook cannot run";
const QUOTED = BASE.replace('"coding":', "'coding':");
const COMMENTED_BRACE = BASE.replace("] = {\n", "] = {  # one block per pillar\n");
// The coding block's one entry as the registry spells it, bare or through declared(), so the variants below move with the registry's text.
const PILOT = /"coding": \((.*),\),\n/.exec(BASE)?.[1] ?? "";
const TRAILING = BASE.replace(`(${PILOT},),`, `(${PILOT},),  # the pilot`);
const NESTED = BASE.replace(`(${PILOT},)`, `tuple([${PILOT}])`);
const RENAMED = BASE.replace("BLOCKS:", "PILLAR_BLOCKS:").replace(
  "registered(BLOCKS)",
  "registered(PILLAR_BLOCKS)",
);
const EMPTY = BASE.replace(
  /^BLOCKS:[^\n]*\{\n[\s\S]*?^\}\n/m,
  "BLOCKS: dict[Pillar, tuple[Source, ...]] = {}\n",
);
const RELATIVE = `${BASE}from .chat import ${PLANTED}\n`;
const DOTTED = `${BASE}import ${PACKAGE}.chat.${PLANTED}\n`;
const ALIASED = `${BASE}from ${PACKAGE}.chat import ${PLANTED} as alias_set\n`;
const PARENTHESISED = [
  BASE,
  `from ${PACKAGE}.coding import (\n    ${FIRST},\n    ${PLANTED},\n)\n`,
  `from ${PACKAGE}.formats import ${PLANTED}\n`,
  `from ${PACKAGE}.records import Source\n`,
].join("");
const STARRED = `${BASE}from ${PACKAGE}.chat import *\n`;
const FOUR_DOTS = `${BASE}from ....common import ${PLANTED}\n`;
const FIVE_DOTS = `${BASE}from .....common import ${PLANTED}\n`;
const SIX_DOTS = `${BASE}from ......common import ${PLANTED}\n`;
const BROKEN = `${BASE}def (\n`;
const UNDECLARED_FROM = `${BASE}from ${PACKAGE}.example_pillar import ${PLANTED}\n`;

interface Case {
  /** The thing planted, in a few words. */
  readonly name: string;

  /** The paths written as hand-written lines, forced into the index and committed. */
  readonly tracked: readonly string[];

  /** The registry's text in the commit, the package's own or a variant of it. */
  readonly registry: string;

  /** The remotes added by name, each a bare receiver by its key, two names sharing a key where their URLs must agree. */
  readonly remotes: Readonly<Record<string, string>>;

  /** The findings, each by place and kind, `{commit}` standing for the commit judged, none for a pass. */
  readonly findings: readonly string[];
}

interface Local {
  /** The local script's state, in a few words. */
  readonly name: string;

  /** The script's text at its place, undefined for no file there. */
  readonly script: string | undefined;

  /** Whether the script echoes the push's arguments and ref lines to stdout. */
  readonly echoes: boolean;

  /** The hook's exit code and stderr, bun's own lines before the hook's matched by their end. */
  readonly expected: { readonly exit: number; readonly stderr: RegExp };
}

/** The exit code and the whole of what a command printed. */
interface Run {
  readonly exit: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

/** `text` as a pattern matching itself alone, its parentheses and dots among the characters escaped. */
function escaped(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** `fragments` joined into one text: a specimen spelled so that no line of this file is itself one of the forms. */
function spelled(fragments: readonly string[]): string {
  return fragments.join("");
}

/** The 1-based line of the first `needle` in `text`. */
function lineOf(text: string, needle: string): number {
  const index = text.indexOf(needle);
  if (index === -1) throw new Error(`no ${needle} in the text`);

  return text.slice(0, index).split("\n").length;
}

// Each specimen, the one form it meets by what the form says, and that form's kind.
const NAMED: readonly (readonly [string, string, Kind])[] = [
  [
    spelled(["tiers of the ", "private", " repository"]),
    "a repository named as private, not one an indefinite article describes",
    OUTSIDE,
  ],
  [
    spelled(["for_the_", "private", "_repository_end_to_end"]),
    "a repository named as private, not one an indefinite article describes",
    OUTSIDE,
  ],
  [
    spelled(["private", " repositories pay for minutes"]),
    "a repository named as private, not one an indefinite article describes",
    OUTSIDE,
  ],
  [
    spelled(["mirrored from their ", "private", " repo"]),
    "a repository named as private, not one an indefinite article describes",
    OUTSIDE,
  ],
  [
    spelled(["read by the ", "private", " sources tree"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [
    spelled(["a second ", "private", " source's streams"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [
    spelled(["a ", "private", " clone's registry"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [
    spelled(["a ", "private", " adapter copied in"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [
    spelled(["a ", "sibling", " checkout's rules"]),
    "a sibling named as a place, beyond the companion's own words",
    OUTSIDE,
  ],
  [
    spelled(["the ", "sibling", " sources tree"]),
    "a sibling named as a place, beyond the companion's own words",
    OUTSIDE,
  ],
  [
    spelled(["the ", "sibling", " sources repository"]),
    "a sibling named as a place, beyond the companion's own words",
    OUTSIDE,
  ],
  [
    spelled(["the ", "other", " tree holds it"]),
    "a second or other one named as the one, not a kind or a bare plural",
    OUTSIDE,
  ],
  [
    spelled(["that ", "other", " repository's key"]),
    "a second or other one named as the one, not a kind or a bare plural",
    OUTSIDE,
  ],
  [
    spelled(["the fleet's ", "other", " repositories use it"]),
    "a second or other one named as the one, not a kind or a bare plural",
    OUTSIDE,
  ],
  [
    spelled(["the ", "other", " sources tree"]),
    "a second or other one named as the one, not a kind or a bare plural",
    OUTSIDE,
  ],
  [
    spelled(["the ", "other", " very old sources tree"]),
    "a second or other one named as the one, not a kind or a bare plural",
    OUTSIDE,
  ],
  [
    spelled(["the ", "private", " hand-made adapters"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [spelled(["outside ", "both", " old repositories"]), "two repositories named as a pair", OUTSIDE],
  [spelled(["outside ", "both", " repositories"]), "two repositories named as a pair", OUTSIDE],
  [spelled(["thirdview", "bench-private"]), "another repository named outright", OUTSIDE],
  [
    spelled(["https://example.com/octocat/thirdview", "bench-private"]),
    "another repository named outright",
    OUTSIDE,
  ],
  [spelled(["../thirdview", "bench-private/"]), "another repository named outright", OUTSIDE],
  [
    spelled(["the ", "private", " sources/tree"]),
    "another tree, checkout, clone, fork, source or adapter set",
    OUTSIDE,
  ],
  [spelled(["derived mostly ", "from personal logs"]), "a derivation from personal data", REASON],
  [spelled(["the owner's ", "very own logs"]), "the owner as the source or the keeper", REASON],
  [
    spelled(["moved again to ", "private"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["--prompts prompts/", "continue.yaml"]),
    "a prompts file or folder named by path",
    UNHELD,
  ],
  [spelled(["under prompts/", "originals/"]), "a prompts file or folder named by path", UNHELD],
  [spelled(["profiles/", "personal/base.yaml"]), "a private profiles tier's folder", UNHELD],
  [
    spelled(["the profiles under ", "data/", "private/"]),
    "a private data tier's folder named standalone, not the store's",
    UNHELD,
  ],
  [spelled(["sources", "/coding/example_set.py"]), "an adapter module named by path", UNHELD],
  [spelled(["sources", "/coding/example_set_v1.py"]), "an adapter module named by path", UNHELD],
  [spelled(["that tree's import ", "closure"]), "what another tree imports", REASON],
  [
    spelled(["lives ", "in the ", "private", " one"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [spelled(["moved to ", "private"]), "a placement in the private one, or in private", REASON],
  [
    spelled(["moved to ", "private", " because it is ours"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["kept in their ", "private", " copy"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["lives in a ", "private", " repository"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["moved to ", "private", " -- see the notes"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["pushed to ", "private", " during the run"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [
    spelled(["copying into the ", "private", " one"]),
    "a placement in the private one, or in private",
    REASON,
  ],
  [spelled(["the file ", "of record"]), "a record file elsewhere", REASON],
  [spelled(["proprie", "tary"]), "an ownership claim", REASON],
  [spelled(["derived ", "from a reader's logs"]), "a derivation from personal data", REASON],
  [spelled(["the owner's ", "own logs"]), "the owner as the source or the keeper", REASON],
  [spelled(["owner's ", "own session logs"]), "the owner as the source or the keeper", REASON],
  [spelled(["the owner ", "keeps it"]), "the owner as the source or the keeper", REASON],
  [spelled(["in the owner's ", "keeping"]), "the owner as the source or the keeper", REASON],
  [
    spelled(["absent because ", "it is personal"]),
    "a reason given as the private or personal kind",
    REASON,
  ],
  [
    spelled(["because the file ", "is private"]),
    "a reason given as the private or personal kind",
    REASON,
  ],
];

// The phrases the tree keeps, each meeting no form: the tier words, a CI cost note in the abstract, a release word, the network words, Python's private names,
// package.json's flag, the upload's destination, the guard's own remote kind, a dataset's companion repository, the handling line of a file taken by path,
// a flag named in the abstract and the store's tier paths.
const KEPT: readonly string[] = [
  "tier: private",
  spelled(["# a private", " repository pays for every job"]),
  spelled(["A private", " repository's nightly is the one run with no gate"]),
  "a private release",
  "a private host, a private key and a private name",
  '"private": true',
  spelled(["the store mirrored to the private hub dataset ", "repository's id"]),
  spelled(["points at a second ", "repository"]),
  spelled(["the companion ", "repository's commit"]),
  "the second file's well-formed tree entry",
  "the private tier's targets and the personal tier's",
  "store/data/private and data/personal/tier.yaml",
  "calibration in the private and personal tiers",
  "a session a sibling stores",
  "Private, never in the repository",
  "a private file committed then taken out of the index",
  "personal under the private name",
  "outside this repository",
  "The subsets kept, by the record's source field",
  "the command takes --prompts FILE",
  "renamed private, with a release file over its trajectory",
  "for that tree's sources' pillar and weight",
  "the sibling form carries no repository and the repository form no key fields",
  "a sibling form with a repository",
  "stored under the private tier",
  "kept in the private hub dataset repository",
  "its default sits in a private module",
  "moved under the private name",
  "the plan writes tier: data/private",
  "kept in the private and personal tiers",
  "a public-tier source may live in a private registry",
  "the registry sits under the private home",
  "other repositories take the template",
  "a private repo pays for its minutes",
  "a host in it is private",
  "every other entry of the repository",
  "so both see one tree",
  "the field part, both over that repository",
  "the private list and the source's own scaffold strings",
  "public for the public registry's, private for every --sources-dir registry's",
  "a private assistant source's record with a rebuilt opening turn",
  "the example sources as private-tier sources",
  "if owner is query and held is not None",
  "the private/personal tiers",
  "kept in the private/personal tiers",
  "stored under the personal/private tiers",
  "stored under the private/personal copy",
  "stored under the personal/private copy",
];

/** One audited wording, hand-written after the audit's rows and the landing's phrases: the text before its determiner, the determiner (empty where the wording has none), the head word the forms read and the rest, with the kinds the wording meets. */
interface Audited {
  readonly lead: string;
  readonly determiner: string;
  readonly head: string;
  readonly rest: string;
  readonly kinds: readonly Kind[];
}

// Every audited wording, spelled apart at its head word so no line here is one; each refuses with its determiner and with the determiner removed.
const AUDITED: readonly Audited[] = [
  { lead: "tiers of ", determiner: "the ", head: "private", rest: " repository", kinds: [OUTSIDE] },
  {
    lead: "read by ",
    determiner: "the ",
    head: "private",
    rest: " sources tree",
    kinds: [OUTSIDE],
  },
  {
    lead: "for ",
    determiner: "the ",
    head: "private",
    rest: " sources' pillar and weight",
    kinds: [OUTSIDE],
  },
  {
    lead: "",
    determiner: "a ",
    head: "private",
    rest: " clone's, none for the public tree",
    kinds: [OUTSIDE],
  },
  {
    lead: "",
    determiner: "a second ",
    head: "private",
    rest: " source's codex-shaped streams",
    kinds: [OUTSIDE],
  },
  {
    lead: "it lives in ",
    determiner: "the ",
    head: "private",
    rest: " repository",
    kinds: [OUTSIDE, REASON],
  },
  {
    lead: "the one ",
    determiner: "the ",
    head: "owner",
    rest: " keeps the calibration in",
    kinds: [REASON],
  },
  { lead: "", determiner: "the ", head: "owner's", rest: " own session logs", kinds: [REASON] },
  { lead: "derived from ", determiner: "a ", head: "reader's", rest: " logs", kinds: [REASON] },
  {
    lead: "moved to ",
    determiner: "the ",
    head: "private",
    rest: " tree",
    kinds: [OUTSIDE, REASON],
  },
  {
    lead: "held in ",
    determiner: "",
    head: "private",
    rest: " repositories",
    kinds: [OUTSIDE, REASON],
  },
  {
    lead: "",
    determiner: "the ",
    head: "private",
    rest: " repository's first run",
    kinds: [OUTSIDE],
  },
  {
    lead: "",
    determiner: "a ",
    head: "private",
    rest: " adapter copied in by accident",
    kinds: [OUTSIDE],
  },
  {
    lead: "the condition profiles live in ",
    determiner: "the ",
    head: "private",
    rest: " repository's folder",
    kinds: [OUTSIDE, REASON],
  },
  {
    lead: "the condition profiles under ",
    determiner: "",
    head: "data/",
    rest: "private/",
    kinds: [UNHELD],
  },
  { lead: "moved to ", determiner: "", head: "private", rest: "", kinds: [REASON] },
  { lead: "that tree's import ", determiner: "", head: "closure", rest: "", kinds: [REASON] },
  { lead: "", determiner: "", head: "proprie", rest: "tary texts", kinds: [REASON] },
  { lead: "--prompts prompts/", determiner: "", head: "continue", rest: ".yaml", kinds: [UNHELD] },
  { lead: "absent because ", determiner: "", head: "it is ", rest: "personal", kinds: [REASON] },
  {
    lead: "kept beside ",
    determiner: "",
    head: "thirdview",
    rest: "bench-private",
    kinds: [OUTSIDE],
  },
  { lead: "outside ", determiner: "", head: "both", rest: " repositories", kinds: [OUTSIDE] },
];

/** No path held: the tree's answer on a named path where it holds nothing of the kind. */
const NONE_HELD = (): boolean => false;

// One planted text per kind: a page line and a message body, each spelled in fragments, with the fragment no output may carry.
const PLANTED_TEXTS: readonly {
  readonly name: string;
  readonly kind: Kind;
  readonly line: string;
  readonly body: string;
  readonly fragment: string;
}[] = [
  {
    name: "a repository named",
    kind: OUTSIDE,
    line: spelled(["mirrored from the ", "private", " repo"]),
    body: spelled(["kept beside thirdview", "bench-private"]),
    fragment: "bench-private",
  },
  {
    name: "a path this tree does not hold",
    kind: UNHELD,
    line: spelled(["see prompts/", "continue-example.yaml"]),
    body: spelled(["under profiles/", "personal/base.yaml"]),
    fragment: "continue-example",
  },
  {
    name: "a reason a file sits elsewhere",
    kind: REASON,
    line: spelled(["the file ", "of record, kept in the ", "private one"]),
    body: spelled(["absent because ", "it is personal"]),
    fragment: "of record",
  },
];

const PLANTED_ADAPTER = `${SOURCES}/coding/${PLANTED}.py`;
const PLANTED_REFUSED = `{commit}: ${PLANTED_ADAPTER}: ${MODULE}`;

const CASES: Case[] = [
  { name: "the clean tree", tracked: [], registry: BASE, remotes: {}, findings: [] },
  {
    name: "a file under each private profiles tier, the public one passing",
    tracked: [
      "profiles/personal/notes.md",
      "profiles/private/example/notes.md",
      "profiles/public/notes.md",
      "profiles/public/NOTICES.md",
    ],
    registry: BASE,
    remotes: {},
    findings: [
      `{commit}: profiles/personal/notes.md: ${TIER}`,
      `{commit}: profiles/private/example/notes.md: ${TIER}`,
    ],
  },
  {
    name: "an adapter module planted in a pillar folder, a public one, the shared modules and formats passing",
    tracked: [
      `${SOURCES}/chat/${PLANTED}.py`,
      `${SOURCES}/coding/${FIRST}.py`,
      `${SOURCES}/formats/${PLANTED}.py`,
      `${SOURCES}/${PLANTED}.py`,
    ],
    registry: BASE,
    remotes: {},
    findings: [`{commit}: ${SOURCES}/chat/${PLANTED}.py: ${MODULE}`],
  },
  {
    name: "a module under a folder the registry declares no pillar for",
    tracked: [`${SOURCES}/example_pillar/${PLANTED}.py`, `${SOURCES}/example_pillar/__init__.py`],
    registry: BASE,
    remotes: {},
    findings: [
      `{commit}: ${SOURCES}/example_pillar/__init__.py: ${UNDECLARED}`,
      `{commit}: ${SOURCES}/example_pillar/${PLANTED}.py: ${UNDECLARED}`,
    ],
  },
  {
    name: "a sixth name in the parenthesised form, an import from formats and from a shared module passing",
    tracked: [],
    registry: PARENTHESISED,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(PARENTHESISED, `    ${PLANTED},`)}: ${IMPORTED}`],
  },
  {
    name: "a relative import of an adapter outside the public names",
    tracked: [],
    registry: RELATIVE,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(RELATIVE, "from .chat")}: ${IMPORTED}`],
  },
  {
    name: "a dotted import of an adapter outside the public names",
    tracked: [],
    registry: DOTTED,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(DOTTED, "import thirdviewbench")}: ${IMPORTED}`],
  },
  {
    name: "an aliased import of an adapter outside the public names, one finding and not three",
    tracked: [],
    registry: ALIASED,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(ALIASED, " as alias_set")}: ${IMPORTED}`],
  },
  {
    name: "an import from a folder the registry declares no pillar for",
    tracked: [],
    registry: UNDECLARED_FROM,
    remotes: {},
    findings: [
      `{commit}: ${REGISTRY}:${lineOf(UNDECLARED_FROM, ".example_pillar")}: ${UNDECLARED_IMPORT}`,
    ],
  },
  {
    name: "a relative import of four dots reaches the top-level package and passes",
    tracked: [],
    registry: FOUR_DOTS,
    remotes: {},
    findings: [],
  },
  {
    name: "a relative import of five dots climbs above the top-level package and refuses",
    tracked: [],
    registry: FIVE_DOTS,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(FIVE_DOTS, "from .....common")}: ${ABOVE}`],
  },
  {
    name: "a relative import of six dots refuses the same way",
    tracked: [],
    registry: SIX_DOTS,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(SIX_DOTS, "from ......common")}: ${ABOVE}`],
  },
  {
    name: "a star import refuses the registry",
    tracked: [],
    registry: STARRED,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(STARRED, "import *")}: a star import`],
  },
  {
    name: "a registry that does not parse refuses",
    tracked: [],
    registry: BROKEN,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(BROKEN, "def (")}: does not parse`],
  },
  {
    name: "single-quoted BLOCKS keys read as pillars, so a planted adapter is refused",
    tracked: [PLANTED_ADAPTER],
    registry: QUOTED,
    remotes: {},
    findings: [PLANTED_REFUSED],
  },
  {
    name: "a comment after BLOCKS's brace read past, so a planted adapter is refused",
    tracked: [PLANTED_ADAPTER],
    registry: COMMENTED_BRACE,
    remotes: {},
    findings: [PLANTED_REFUSED],
  },
  {
    name: "a trailing comment on a block read past, so a planted adapter is refused",
    tracked: [PLANTED_ADAPTER],
    registry: TRAILING,
    remotes: {},
    findings: [PLANTED_REFUSED],
  },
  {
    name: "a nested call in a block read past, so a planted adapter is refused",
    tracked: [PLANTED_ADAPTER],
    registry: NESTED,
    remotes: {},
    findings: [PLANTED_REFUSED],
  },
  {
    name: "BLOCKS renamed refuses the registry rather than skipping the adapter checks",
    tracked: [PLANTED_ADAPTER],
    registry: RENAMED,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}: no one BLOCKS binding`],
  },
  {
    name: "an empty BLOCKS refuses the registry rather than skipping the adapter checks",
    tracked: [PLANTED_ADAPTER],
    registry: EMPTY,
    remotes: {},
    findings: [`{commit}: ${REGISTRY}:${lineOf(EMPTY, "BLOCKS:")}: BLOCKS is empty`],
  },
  {
    name: "a profile file under a planted profiles/ folder, in either case of suffix, the public tier's, the test data's and a page passing",
    tracked: [
      "profiles/example/base.yaml",
      "profiles/example.YAML",
      "tests/profiles/example.yml",
      "profiles/public/example/named.yaml",
      "packages/bench/tests/data/root/profiles/public/example/base.yaml",
      "profiles/public/NOTICES.md",
    ],
    registry: BASE,
    remotes: {},
    findings: [
      `{commit}: profiles/example.YAML: ${PROFILE}`,
      `{commit}: profiles/example/base.yaml: ${PROFILE}`,
      `{commit}: tests/profiles/example.yml: ${PROFILE}`,
    ],
  },
  { name: "one remote", tracked: [], registry: BASE, remotes: { origin: "a" }, findings: [] },
  {
    name: "two remotes at two repositories, a second name at the same repository passing",
    tracked: [],
    registry: BASE,
    remotes: { origin: "a", mirror: "a", second: "b" },
    findings: [`remote second: ${REMOTE}`],
  },
];

const LOCALS: Local[] = [
  { name: "absent", script: undefined, echoes: false, expected: { exit: 0, stderr: /^$/ } },
  {
    name: "present and exiting 0, given the push's arguments and ref lines",
    script: [
      "const refs = await Bun.stdin.text();",
      'console.log("local: " + process.argv.slice(2).join(" ") + " " + refs);',
      "process.exit(0);\n",
    ].join("\n"),
    echoes: true,
    expected: { exit: 0, stderr: /^$/ },
  },
  {
    name: "present and exiting 1, its own lines kept",
    script: 'console.error("local: refused by the owner");\nprocess.exit(1);\n',
    echoes: false,
    expected: {
      exit: 1,
      stderr: new RegExp(`^local: refused by the owner\n${escaped(LOCAL_REFUSED)}\n$`),
    },
  },
  {
    name: "present and unrunnable",
    script: "this is not (valid\n",
    echoes: false,
    expected: { exit: 1, stderr: new RegExp(`\n${escaped(LOCAL_REFUSED)}\n$`) },
  },
];

/** Run `command` from `cwd` to its end, `env` laid over this process's own, an undefined value removing the variable, `stdin` as the command's input. */
function run(
  command: readonly string[],
  cwd: string,
  env: Readonly<Record<string, string | undefined>> = {},
  stdin = "",
): Run {
  const merged: Record<string, string | undefined> = { ...process.env, ...env };
  for (const [name, value] of Object.entries(env)) {
    if (value === undefined) delete merged[name];
  }
  const child = Bun.spawnSync([...command], {
    cwd,
    env: merged,
    stdin: Buffer.from(stdin),
    stdout: "pipe",
    stderr: "pipe",
  });

  return { exit: child.exitCode, stdout: child.stdout.toString(), stderr: child.stderr.toString() };
}

/** The commit `revision` names in the repository at `path`. */
function shaOf(path: string, revision = "HEAD"): string {
  const asked = run(["git", "rev-parse", "--verify", revision], path);
  expect(asked.exit).toBe(0);

  return asked.stdout.trim();
}

/** `files` written under `path` as hand-written lines and forced into its index. */
function forced(path: string, files: readonly string[]): void {
  for (const file of files) {
    mkdirSync(dirname(join(path, file)), { recursive: true });
    writeFileSync(join(path, file), "hand-written\n");
    expect(run(["git", "add", "--force", "--", file], path).exit).toBe(0);
  }
}

/** The index of the repository at `path` committed as `message`; the commit made. */
function committed(path: string, message: string): string {
  expect(run(["git", ...IDENTITY, "commit", "-q", "--allow-empty", "-m", message], path).exit).toBe(
    0,
  );

  return shaOf(path);
}

/** A bare repository at `path`, a receiver the scratch repository pushes to. */
function receiver(path: string): string {
  mkdirSync(path, { recursive: true });
  expect(run(["git", "init", "-q", "--bare"], path).exit).toBe(0);

  return path;
}

/** The commit the receiver at `path` holds as `ref`, main unless another is asked, or undefined when it holds none. */
function held(path: string, ref = "refs/heads/main"): string | undefined {
  const asked = run(["git", "rev-parse", "--verify", "-q", ref], path);

  return asked.exit === 0 ? asked.stdout.trim() : undefined;
}

/** A scratch repository at `path` on main: the guard, the hook, its shim, the ignore rules, the interpreter pin and the sources package copied, the case's registry in place, its paths forced in, committed once; each remote a bare receiver by its key. */
function scratchRepository(
  path: string,
  c: Pick<Case, "tracked" | "registry" | "remotes">,
): string {
  expect(run(["git", "init", "-q", "-b", "main"], path).exit).toBe(0);
  for (const file of COPIED) {
    mkdirSync(dirname(join(path, file)), { recursive: true });
    copyFileSync(join(ROOT, file), join(path, file));
  }
  writeFileSync(join(path, REGISTRY), c.registry);
  expect(run(["git", "add", "--", ...COPIED], path).exit).toBe(0);
  forced(path, c.tracked);
  const commit = committed(path, "planted");
  for (const [name, key] of Object.entries(c.remotes)) {
    const folder = join(path, "remotes", key);
    if (!existsSync(folder)) receiver(folder);
    expect(run(["git", "remote", "add", name, folder], path).exit).toBe(0);
  }

  return commit;
}

/** What the guard answers when it refuses with `findings`, `{commit}` filled with the first twelve of `commit`. */
function refusalOf(findings: readonly string[], commit: string): Run {
  const lines = findings.map((finding) => finding.replace("{commit}", commit.slice(0, 12)));

  return { exit: 1, stdout: "", stderr: `${lines.join("\n")}\n` };
}

/** One line of a push's stdin: main at `local`, the remote's main at `remote`. */
function refLine(local: string, remote = ZEROS): string {
  return `refs/heads/main ${local} refs/heads/main ${remote}\n`;
}

/** `git push` from `tree` to its origin's main through the hooks under .githooks, the local script looked for under `config`. */
function pushed(tree: string, config: string): Run {
  return run(
    ["git", "-c", "core.hooksPath=.githooks", "push", "-q", "origin", "HEAD:refs/heads/main"],
    tree,
    { XDG_CONFIG_HOME: config },
  );
}

/** The lines the hook printed before its own, where a URL must never appear; git's own lines after a refused push name the URL. */
function hookLines(stderr: string): string[] {
  const lines = stderr.split("\n");
  const own = lines.findIndex((line) => line.startsWith("pre-push: "));

  return own === -1 ? lines : lines.slice(0, own + 1);
}

test("the planted name is outside the public names, the first public name is one, and every registry variant differs from the package's own, so every case below plants what it says", () => {
  expect(PUBLIC).not.toContain(PLANTED);
  expect(FIRST).not.toBe("");
  expect(PILOT).toContain(FIRST);
  const variants = [QUOTED, COMMENTED_BRACE, TRAILING, NESTED, RENAMED, EMPTY];
  expect(variants.filter((variant) => variant === BASE)).toEqual([]);
  expect(new Set(variants).size).toBe(variants.length);
});

test.each(CASES)(
  "the guard judges HEAD's tree from the top level whatever the working folder, each finding by commit, place and kind, never a URL: $name",
  (c) => {
    using tree = scratch("public-guard");
    const commit = scratchRepository(tree.path, c);
    const expected = c.findings.length === 0 ? PASSED : refusalOf(c.findings, commit);

    const answer = run(
      ["bun", join(tree.path, SCRIPT)],
      join(tree.path, "packages", "bench", "src"),
    );

    expect(answer).toEqual(expected);
    expect(answer.stderr).not.toContain(join(tree.path, "remotes"));
  },
);

test("this checkout passes the guard: the public tree holds nothing the guard refuses", () => {
  expect(run(["bun", join(ROOT, SCRIPT)], ROOT)).toEqual(PASSED);
});

test("a push publishes commits, not the index: a private file committed then unstaged, an unlisted adapter committed then deleted, each refuses the push to a bare receiver by the commit and the place, leaving no ref; a clean history lands its tip", () => {
  using config = scratch("public-guard-config");

  using hidden = scratch("public-guard");
  const planted = scratchRepository(hidden.path, {
    tracked: ["profiles/private/example.txt"],
    registry: BASE,
    remotes: { origin: "a" },
  });
  expect(
    run(["git", "rm", "-q", "--cached", "profiles/private/example.txt"], hidden.path).exit,
  ).toBe(0);
  const first = pushed(hidden.path, config.path);
  expect(first.exit).not.toBe(0);
  expect(hookLines(first.stderr)).toEqual([
    `${planted.slice(0, 12)}: profiles/private/example.txt: ${TIER}`,
    GUARD_REFUSED,
  ]);
  expect(held(join(hidden.path, "remotes", "a"))).toBeUndefined();

  using deleted = scratch("public-guard");
  const adapter = scratchRepository(deleted.path, {
    tracked: [PLANTED_ADAPTER],
    registry: BASE,
    remotes: { origin: "a" },
  });
  expect(run(["git", "rm", "-q", "--", PLANTED_ADAPTER], deleted.path).exit).toBe(0);
  committed(deleted.path, "deleted again");
  const second = pushed(deleted.path, config.path);
  expect(second.exit).not.toBe(0);
  expect(hookLines(second.stderr)).toEqual([
    `${adapter.slice(0, 12)}: ${PLANTED_ADAPTER}: ${MODULE}`,
    GUARD_REFUSED,
  ]);
  expect(held(join(deleted.path, "remotes", "a"))).toBeUndefined();

  using clean = scratch("public-guard");
  const tip = scratchRepository(clean.path, {
    tracked: [],
    registry: BASE,
    remotes: { origin: "a" },
  });
  expect(pushed(clean.path, config.path)).toEqual(PASSED);
  expect(held(join(clean.path, "remotes", "a"))).toBe(tip);
});

test("the range is what the remote lacks: a private file in commit one, gone in two, passes with one known and is refused by one with nothing known, zeros or no --known; an unknown tip refuses with git's line; --known alone is a usage error", () => {
  using tree = scratch("public-guard");
  const first = scratchRepository(tree.path, {
    tracked: ["profiles/personal/notes.jsonl"],
    registry: BASE,
    remotes: {},
  });
  expect(run(["git", "rm", "-q", "--", "profiles/personal/notes.jsonl"], tree.path).exit).toBe(0);
  const second = committed(tree.path, "gone");
  const script = join(tree.path, SCRIPT);
  const refused = refusalOf([`{commit}: profiles/personal/notes.jsonl: ${TIER}`], first);

  expect(run(["bun", script, "--tip", second, "--known", first], tree.path)).toEqual(PASSED);
  expect(run(["bun", script, "--tip", second, "--known", ZEROS], tree.path)).toEqual(refused);
  expect(run(["bun", script, "--tip", second], tree.path)).toEqual(refused);
  expect(run(["bun", script, "--tip", "HEAD"], tree.path)).toEqual(refused);

  expect(run(["bun", script, "--tip", "f".repeat(40)], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: "git rev-parse: exited 128\n",
  });
  expect(run(["bun", script, "--known", first], tree.path)).toEqual({
    exit: 2,
    stdout: "",
    stderr: `${USAGE}\n`,
  });
});

test("every URL of a remote counts: a second fetch URL added to origin, or a push URL at a second receiver, refuses by the remote's name and keeps git's push from both receivers", () => {
  using config = scratch("public-guard-config");
  for (const flag of ["--add", "--push"]) {
    using tree = scratch("public-guard");
    scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: { origin: "a" } });
    const other = receiver(join(tree.path, "remotes", "b"));
    expect(run(["git", "remote", "set-url", flag, "origin", other], tree.path).exit).toBe(0);

    const answer = run(["bun", join(tree.path, SCRIPT)], tree.path);
    const push = pushed(tree.path, config.path);

    expect(answer).toEqual({ exit: 1, stdout: "", stderr: `remote origin: ${REMOTE}\n` });
    expect(push.exit).not.toBe(0);
    expect(hookLines(push.stderr)).toEqual([`remote origin: ${REMOTE}`, GUARD_REFUSED]);
    expect(held(join(tree.path, "remotes", "a"))).toBeUndefined();
    expect(held(other)).toBeUndefined();
  }
});

test("an argument the guard does not know exits 2 with the usage, and a git that cannot answer exits 1 in the guard's own words, what was asked and the exit, never git's line, which names a path", () => {
  using tree = scratch("public-guard");
  scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const noRepository = { GIT_DIR: join(tree.path, "nowhere") };

  expect(run(["bun", join(tree.path, SCRIPT), "--typo"], tree.path)).toEqual({
    exit: 2,
    stdout: "",
    stderr: `${USAGE}\n`,
  });
  expect(run(["bun", join(tree.path, SCRIPT)], tree.path, noRepository)).toEqual({
    exit: 1,
    stdout: "",
    stderr: "git rev-parse: exited 128\n",
  });
});

test("a reader the guard cannot run refuses by the commit and the kind alone: the reader removed from its tree exits 2 under the interpreter, and with no git on PATH git could not start; no path reaches stderr", () => {
  using tree = scratch("public-guard");
  using empty = scratch("public-guard-path");
  const commit = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const script = join(tree.path, SCRIPT);

  rmSync(join(tree.path, SHAPE_FILE));
  const unread = run(["bun", script], tree.path);
  expect(unread).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${commit.slice(0, 12)}: registry reader: exited 2\n`,
  });
  expect(unread.stderr).not.toContain(tree.path);

  expect(run([process.execPath, script], tree.path, { PATH: empty.path })).toEqual({
    exit: 1,
    stdout: "",
    stderr: "git rev-parse: could not start\n",
  });
});

test("a folder where the names file belongs is refused by the commit and git's kind alone: the blob read exits 128, and no filename listed under that folder reaches stderr", () => {
  using tree = scratch("public-guard");
  scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  rmSync(join(tree.path, NAMES));
  expect(run(["git", "rm", "-q", "--cached", "--", NAMES], tree.path).exit).toBe(0);
  forced(tree.path, [`${NAMES}/${PLANTED}-marker`]);
  const commit = committed(tree.path, "a folder where the names file was");

  const refused = run(["bun", join(tree.path, SCRIPT)], tree.path);
  expect(refused).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${commit.slice(0, 12)}: git cat-file: exited 128\n`,
  });
  expect(refused.stderr).not.toContain(PLANTED);
  expect(refused.stderr).not.toContain(tree.path);
});

test("a push of deletions alone runs no guard: with an unlisted adapter at HEAD, deleting the receiver's obsolete ref passes and the receiver drops it, while the same HEAD pushed, or the hook run with no stdin at all, is refused by that commit", () => {
  using tree = scratch("public-guard");
  using config = scratch("public-guard-config");
  scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: { origin: "a" } });
  const bare = join(tree.path, "remotes", "a");
  const env = { XDG_CONFIG_HOME: config.path };
  const hooked = ["git", "-c", "core.hooksPath=.githooks", "push", "-q", "origin"];

  expect(run([...hooked, "HEAD:refs/heads/obsolete"], tree.path, env)).toEqual(PASSED);
  expect(held(bare, "refs/heads/obsolete")).toBeDefined();

  forced(tree.path, [PLANTED_ADAPTER]);
  const dirty = committed(tree.path, "planted");
  expect(run([...hooked, ":refs/heads/obsolete"], tree.path, env)).toEqual(PASSED);
  expect(held(bare, "refs/heads/obsolete")).toBeUndefined();

  const refused = [`${dirty.slice(0, 12)}: ${PLANTED_ADAPTER}: ${MODULE}`, GUARD_REFUSED];
  const push = pushed(tree.path, config.path);
  expect(push.exit).not.toBe(0);
  expect(hookLines(push.stderr)).toEqual(refused);
  expect(held(bare)).toBeUndefined();
  expect(run([join(tree.path, SHIM), ...PUSH_ARGS], tree.path, env, "")).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${refused.join("\n")}\n`,
  });
});

test("the hook through its shim judges every ref line and skips a deletion: a clean main passes, a second line with a private file on a branch refuses by that commit, no bun on PATH refuses with the shim's line", () => {
  using tree = scratch("public-guard");
  using config = scratch("public-guard-config");
  using empty = scratch("public-guard-path");
  const main = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const env = { XDG_CONFIG_HOME: config.path };
  const shim = [join(tree.path, SHIM), ...PUSH_ARGS];

  expect(run(shim, tree.path, env, refLine(main))).toEqual(PASSED);

  expect(run(["git", "checkout", "-q", "-b", "leak"], tree.path).exit).toBe(0);
  forced(tree.path, ["profiles/personal/notes.jsonl"]);
  const leak = committed(tree.path, "leak");
  const lines = [
    refLine(main),
    `refs/heads/leak ${leak} refs/heads/leak ${ZEROS}\n`,
    `refs/heads/old ${ZEROS} refs/heads/old ${main}\n`,
  ].join("");
  expect(run(shim, tree.path, env, lines)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${leak.slice(0, 12)}: profiles/personal/notes.jsonl: ${TIER}\n${GUARD_REFUSED}\n`,
  });

  expect(run(shim, tree.path, { ...env, PATH: empty.path }, refLine(main))).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${NO_BUN}\n`,
  });
});

test.each(LOCALS)(
  "the owner's local script at its one place under the configuration folder: $name",
  (local) => {
    using tree = scratch("public-guard");
    using config = scratch("public-guard-config");
    const main = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
    if (local.script !== undefined) {
      mkdirSync(dirname(join(config.path, LOCAL)), { recursive: true });
      writeFileSync(join(config.path, LOCAL), local.script);
    }
    const line = refLine(main);

    const answer = run(
      [join(tree.path, SHIM), ...PUSH_ARGS],
      tree.path,
      { XDG_CONFIG_HOME: config.path },
      line,
    );

    expect({ exit: answer.exit, stdout: answer.stdout }).toEqual({
      exit: local.expected.exit,
      stdout: local.echoes ? `local: ${PUSH_ARGS.join(" ")} ${line}\n` : "",
    });
    expect(answer.stderr).toMatch(local.expected.stderr);
  },
);

test("with the variable unset the place is under $HOME/.config, so a file there refuses the push too", () => {
  using tree = scratch("public-guard");
  using home = scratch("public-guard-home");
  const main = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const place = join(home.path, ".config", LOCAL);
  mkdirSync(dirname(place), { recursive: true });
  writeFileSync(place, "process.exit(1);\n");
  // HOME moved hides uv's managed interpreters, which the guard's reader runs under, so uv is told where they stay.
  const env = { XDG_CONFIG_HOME: undefined, HOME: home.path, UV_PYTHON_INSTALL_DIR: UV_PYTHON_DIR };

  expect(run([join(tree.path, SHIM), ...PUSH_ARGS], tree.path, env, refLine(main))).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${LOCAL_REFUSED}\n`,
  });
});

test("each named specimen meets its one form and kind, the kept phrases and the forms' names meet none, a held path passes, a form across a line break is placed at its first line, and a planted path is read outside its exempt places alone", () => {
  for (const [specimen, says, kind] of NAMED) {
    const met = [...new Set(matchesOf(specimen).map((found) => found.form.says))];
    expect(met).toEqual([says]);
    expect(formsMet(specimen, "README.md", NONE_HELD)).toEqual([{ line: 1, kind }]);
  }
  for (const text of [...KEPT, ...OUTSIDE_FORMS.map((form) => form.says)]) {
    expect(formsMet(text, "README.md", NONE_HELD)).toEqual([]);
  }

  const prompt = spelled(["prompts/", "draft.yaml"]);
  expect(formsMet(`--prompts ${prompt}`, "README.md", (named) => named === prompt)).toEqual([]);
  expect(formsMet(`--prompts ${prompt}`, "README.md", NONE_HELD)).toEqual([
    { line: 1, kind: UNHELD },
  ]);

  const broken = spelled(["chore: a note\n\nmoved to the\n", "private", " one"]);
  expect(formsMet(broken, undefined, NONE_HELD)).toEqual([{ line: 3, kind: REASON }]);

  const folder = spelled(["profiles/", "personal/base.yaml"]);
  expect(formsMet(folder, "README.md", NONE_HELD)).toEqual([{ line: 1, kind: UNHELD }]);
  for (const path of [".gitignore", SCRIPT, "tests/x.test.ts", "packages/bench/tests/data/x.txt"]) {
    expect(formsMet(folder, path, NONE_HELD)).toEqual([]);
  }
  for (const path of [".gitignore.local", "tests-of-mine/x.test.ts"]) {
    expect(formsMet(folder, path, NONE_HELD)).toEqual([{ line: 1, kind: UNHELD }]);
  }
  const companion = spelled(["prompts/", "template.txt"]);
  const module = spelled(["sources", "/coding/example_set_v1.py"]);
  const tierFolder = spelled(["data/", "personal/"]);
  for (const text of [companion, module, tierFolder]) {
    expect(formsMet(text, "README.md", NONE_HELD)).toEqual([{ line: 1, kind: UNHELD }]);
    expect(formsMet(text, "packages/bench/tests/test_example.py", NONE_HELD)).toEqual([]);
  }
  expect(formsMet(spelled(["the file ", "of record"]), SCRIPT, NONE_HELD)).toEqual([]);
});

// What may follow an audited wording without changing its reading: a clause, a phrase, a dash, a stray word.
const TAILS = [
  " during the run",
  " although it stays",
  " due to the rule",
  " whose owner left",
  " -- see the notes",
  " zebra",
];

/** The head words whose form takes a modifier after them: the test inserts one and two there. */
const MODIFIED = ["private", "both", "sibling", "other", "second"];

/** The phrases a look-ahead or look-behind `step` carries, none for any other step. */
function phrasesOf(step: Step): readonly (readonly Step[])[] {
  if ("unless" in step) return step.unless;
  if ("notEnding" in step) return step.notEnding;

  return [];
}

/** The entries a taking `step` offers: its words, its marks, the smallest slot of its phrase, its prefix's characters, or the one path reader. */
function entriesOf(step: Taking): number {
  if ("words" in step) return step.words.length;
  if ("marks" in step) return step.marks.length;
  if ("phrase" in step)
    return Math.min(step.phrase.length, ...step.phrase.map((slot) => slot.length));
  if ("prefix" in step) return step.prefix.length;

  return 1;
}

/**
 * Walk `steps`, the form `says` or a look's literal phrase. Looks are zero-width and transparent, so every two
 * consecutive taking steps have exactly one GAP between them and none stands before the first or after the last;
 * a gap is GAP wide with an integer at least in 0 to GAP; a phrase holds no gap; a sequence takes at least once;
 * no list is empty.
 */
function walked(says: string, steps: readonly Step[], literal: boolean): void {
  let taken = false;
  let gapOpen = false;
  for (const step of steps) {
    if ("gap" in step) {
      const atLeast = step.atLeast ?? 0;
      expect([says, literal, taken, gapOpen]).toEqual([says, false, true, false]);
      const bounded = Number.isInteger(atLeast) && atLeast >= 0 && atLeast <= GAP;
      expect([says, step.gap, bounded]).toEqual([says, GAP, true]);
      gapOpen = true;
      continue;
    }
    if ("behind" in step || "unless" in step || "notEnding" in step) {
      const phrases = phrasesOf(step);
      expect([says, "behind" in step || phrases.length > 0]).toEqual([says, true]);
      for (const phrase of phrases) walked(says, phrase, true);
      continue;
    }

    expect([says, literal || !taken || gapOpen, entriesOf(step) > 0]).toEqual([says, true, true]);
    taken = true;
    gapOpen = false;
  }
  expect([says, taken, gapOpen]).toEqual([says, true, false]);
}

test("every form and look phrase keeps the gap rule, looks transparent: one GAP between consecutive taking steps, none first or last, an integer at least in 0 to GAP, no gap in a phrase, a taking step at least, no empty list", () => {
  for (const form of OUTSIDE_FORMS) walked(form.says, form.steps, false);
});

test("every audited wording refuses with its kinds as written, without its determiner, with any word or a modifier in its place, with a modifier after its head, with any tail or a period, after a blank line, and as an identifier", () => {
  const kindsOf = (text: string): string[] =>
    formsMet(text, "README.md", NONE_HELD).map((met) => met.kind);
  for (const wording of AUDITED) {
    const spoken = spelled([wording.lead, wording.determiner, wording.head, wording.rest]);
    const kinds = [...wording.kinds];
    const variants = [
      spoken,
      spelled([wording.lead, wording.head, wording.rest]),
      `${spoken}.`,
      `chore: a note\n\n${spoken}`,
      ...TAILS.map((tail) => `${spoken}${tail}`),
    ];
    if (wording.determiner !== "") {
      variants.push(spelled([wording.lead, "their ", wording.head, wording.rest]));
      variants.push(
        spelled([wording.lead, wording.determiner, "old ", wording.head, wording.rest]),
      );
    }
    if (MODIFIED.includes(wording.head)) {
      variants.push(
        spelled([wording.lead, wording.determiner, wording.head, " old", wording.rest]),
      );
      variants.push(
        spelled([wording.lead, wording.determiner, wording.head, " very old", wording.rest]),
      );
    }
    if (!wording.kinds.includes(UNHELD)) variants.push(spoken.replace(/ /g, "_"));

    for (const variant of variants) expect(kindsOf(variant)).toEqual(kinds);
  }
  expect(AUDITED.filter((wording) => wording.determiner !== "").length).toBeGreaterThan(10);
});

test("added lines and the message are read: a page line naming a repository, a path and a reason and a body naming a tree and a move refuse by commit, place and kind, no text printed; a tier word and a cost note pass; the hook refuses the push", () => {
  using tree = scratch("public-guard");
  using config = scratch("public-guard-config");
  const planted = scratchRepository(tree.path, {
    tracked: [],
    registry: BASE,
    remotes: { origin: "a" },
  });
  const line = spelled([
    "the file ",
    "of record lives in the ",
    "private",
    " repository, prompts/example.yaml",
  ]);
  writeFileSync(join(tree.path, "README.md"), `# the bench\n${line}\n`);
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const page = committed(tree.path, "docs: a page");
  const body = spelled(["moved to the ", "private", " tree"]);
  expect(
    run(
      ["git", ...IDENTITY, "commit", "-q", "--allow-empty", "-m", "chore: a move", "-m", body],
      tree.path,
    ).exit,
  ).toBe(0);
  const moved = shaOf(tree.path);
  const note = spelled(["# a private", " repository pays for every job"]);
  writeFileSync(join(tree.path, "tier.yaml"), `tier: private\n${note}\n`);
  expect(run(["git", "add", "--", "tier.yaml"], tree.path).exit).toBe(0);
  const kept = committed(tree.path, "chore: a tier word beside a CI cost note");
  const script = join(tree.path, SCRIPT);
  const refused = [
    `${moved.slice(0, 12)}: message:3: ${OUTSIDE}`,
    `${moved.slice(0, 12)}: message:3: ${REASON}`,
    `${page.slice(0, 12)}: README.md:2: ${OUTSIDE}`,
    `${page.slice(0, 12)}: README.md:2: ${UNHELD}`,
    `${page.slice(0, 12)}: README.md:2: ${REASON}`,
  ];

  expect(run(["bun", script, "--tip", kept, "--known", planted], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${refused.join("\n")}\n`,
  });
  expect(run(["bun", script, "--tip", kept, "--known", moved], tree.path)).toEqual(PASSED);
  expect(run(["bun", script, "--tip", page, "--known", planted], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${refused.slice(2).join("\n")}\n`,
  });

  const push = pushed(tree.path, config.path);
  expect(push.exit).not.toBe(0);
  expect(hookLines(push.stderr)).toEqual([...refused, GUARD_REFUSED]);
  expect(held(join(tree.path, "remotes", "a"))).toBeUndefined();
});

test("a hunk's lines are content, never a file header: a line `-- x` replaced by a `++ ` line carrying a form is refused at its file and line, where a header-shaped pair once hid it", () => {
  using tree = scratch("public-guard");
  scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  writeFileSync(join(tree.path, "notes.md"), "-- x\n");
  expect(run(["git", "add", "--", "notes.md"], tree.path).exit).toBe(0);
  const before = committed(tree.path, "docs: a note");
  writeFileSync(join(tree.path, "notes.md"), `++ ${spelled(["the file ", "of record"])}\n`);
  expect(run(["git", "add", "--", "notes.md"], tree.path).exit).toBe(0);
  const after = committed(tree.path, "docs: the note replaced");

  expect(
    run(["bun", join(tree.path, SCRIPT), "--tip", after, "--known", before], tree.path),
  ).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${after.slice(0, 12)}: notes.md:1: ${REASON}\n`,
  });
});

test("a path is never read out of a header line: a file named with a space, one named with a quote and one whose content opens with `++ ` are each refused at the exact path and line", () => {
  using tree = scratch("public-guard");
  const planted = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const form = spelled(["the file ", "of record"]);
  const files: Record<string, string> = {
    "how to.md": `# a page\n${form}\n`,
    "opens.md": `++ ${form}\n`,
    'say "hi".md': `${form}\n`,
  };
  for (const [name, text] of Object.entries(files)) {
    writeFileSync(join(tree.path, name), text);
    expect(run(["git", "add", "--", name], tree.path).exit).toBe(0);
  }
  const commit = committed(tree.path, "docs: three pages");
  const at = commit.slice(0, 12);

  expect(
    run(["bun", join(tree.path, SCRIPT), "--tip", commit, "--known", planted], tree.path),
  ).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${at}: how to.md:2: ${REASON}\n${at}: opens.md:1: ${REASON}\n${at}: say "hi".md:1: ${REASON}\n`,
  });
});

test("a file replaced by a folder of its name, and the reverse: the listing drops the deleted path, so the one form line is named once at the child, once at the file, and a deleted parent never names an exempt child's line", () => {
  using tree = scratch("public-guard");
  const planted = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const form = spelled(["the file ", "of record"]);
  const folderForm = spelled(["profiles/", "private/base.yaml"]);
  const staged = (message: string): string => {
    expect(run(["git", "add", "-A", "--", "."], tree.path).exit).toBe(0);
    return committed(tree.path, message);
  };
  const script = join(tree.path, SCRIPT);

  writeFileSync(join(tree.path, "notes"), "x\n");
  const file = staged("docs: a file");
  rmSync(join(tree.path, "notes"));
  mkdirSync(join(tree.path, "notes"));
  writeFileSync(join(tree.path, "notes", "a.md"), "x\n");
  writeFileSync(join(tree.path, "notes", "b.md"), `${form}\n`);
  const folder = staged("docs: a folder of that name");
  rmSync(join(tree.path, "notes"), { recursive: true });
  writeFileSync(join(tree.path, "notes"), `${form}\n`);
  const again = staged("docs: a file again");
  writeFileSync(join(tree.path, "tests"), "x\n");
  const parent = staged("test: a file named tests");
  rmSync(join(tree.path, "tests"));
  mkdirSync(join(tree.path, "tests"));
  writeFileSync(join(tree.path, "tests", "x.test.ts"), `${folderForm}\n`);
  const child = staged("test: an exempt child under it");
  const atFolder = `${folder.slice(0, 12)}: notes/b.md:1: ${REASON}`;
  const atFile = `${again.slice(0, 12)}: notes:1: ${REASON}`;

  expect(run(["bun", script, "--tip", folder, "--known", file], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${atFolder}\n`,
  });
  expect(run(["bun", script, "--tip", again, "--known", folder], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${atFile}\n`,
  });
  expect(run(["bun", script, "--tip", child, "--known", parent], tree.path)).toEqual(PASSED);
  expect(run(["bun", script, "--tip", child, "--known", planted], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${atFile}\n${atFolder}\n`,
  });
});

test.each(PLANTED_TEXTS)(
  "a planted page line and a planted message body refuse by commit, place and kind, the message by its line, with neither planted text printed: $name",
  (planted) => {
    using tree = scratch("public-guard");
    const known = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
    writeFileSync(join(tree.path, "README.md"), `# the bench\n${planted.line}\n`);
    expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
    const page = committed(tree.path, "docs: a page");
    const noted = committed(tree.path, `chore: a note\n\n${planted.body}`);

    const answer = run(
      ["bun", join(tree.path, SCRIPT), "--tip", noted, "--known", known],
      tree.path,
    );

    expect(answer).toEqual({
      exit: 1,
      stdout: "",
      stderr: `${noted.slice(0, 12)}: message:3: ${planted.kind}\n${page.slice(0, 12)}: README.md:2: ${planted.kind}\n`,
    });
    expect(answer.stderr).not.toContain(planted.fragment);
  },
);

test("a named path is read by its complete path: tracked prompts files, a held module and the store's tier pass; an untracked prompts file, a nested one with the root suffix alone, an absent dotfile, an adapter path and a bare tier folder refuse", () => {
  using tree = scratch("public-guard");
  const known = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const script = join(tree.path, SCRIPT);
  const heldFiles = [
    spelled(["prompts/", "held.yaml"]),
    spelled(["store/data/", "personal/tier.yaml"]),
    spelled(["packages/example/prompts/", "nested.yaml"]),
    spelled(["packages/example/prompts/", ".hidden.yaml"]),
    spelled(["_held/prompts/", "under.yaml"]),
    spelled(["tests/helpers/sources", "/coding/example_set.py"]),
  ];
  const passing = [
    `--prompts ${heldFiles[0]}`,
    `the format at ./${SOURCES}/formats/jsonl.py`,
    `the tier at ${heldFiles[1]}`,
    `the nested ${heldFiles[2]}`,
    `the dotfile ${heldFiles[3]}`,
    `the store's ${spelled(["store/data/", "private"])} and the plan's ${spelled(["data/", "private"])}`,
    `under a separator ${heldFiles[4]}`,
    `a helper's module ${heldFiles[5]}`,
  ];
  const refusing = [
    `--prompts ${spelled(["prompts/", "absent.yaml"])}`,
    `an adapter at ${PLANTED_ADAPTER.replace(".py", "_v1.py")}`,
    `the folders ${spelled(["data/", "personal/"])} and ${spelled(["./data/", "private/"])}.`,
    `the nested ${spelled(["other/prompts/", "held.yaml"])}`,
    `the dotfile ${spelled(["prompts/", ".absent.yaml"])}`,
    `under a separator ${spelled(["_absent/prompts/", "held.yaml"])}`,
    `a helper's module ${spelled(["tests/helpers/sources", "/coding/example_set_v1.py"])}`,
    `a parent's ${spelled(["../prompts/", "held.yaml"])} and ${spelled(["../sources", "/coding/example_set.py"])}`,
    `an absolute ${spelled(["/prompts/", "held.yaml"])}`,
  ];
  forced(tree.path, heldFiles);
  writeFileSync(join(tree.path, "README.md"), `# the bench\n${passing.join("\n")}\n`);
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const holding = committed(tree.path, "docs: paths the tree holds");
  expect(run(["bun", script, "--tip", holding, "--known", known], tree.path)).toEqual(PASSED);

  writeFileSync(
    join(tree.path, "README.md"),
    `# the bench\n${passing.join("\n")}\n${refusing.join("\n")}\n`,
  );
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const lacking = committed(tree.path, "docs: paths the tree lacks");
  const at = lacking.slice(0, 12);
  const lines = refusing.map(
    (_, index) => `${at}: README.md:${passing.length + 2 + index}: ${UNHELD}`,
  );

  expect(run(["bun", script, "--tip", lacking, "--known", holding], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${lines.join("\n")}\n`,
  });
});

/** Every spelling of every joiner the guard lists, in every spacing the tokenizer distinguishes: a word spaced; a mark compact, spaced, spaced before and spaced after. */
const JOINER_SPELLINGS: readonly string[] = [
  ...JOINERS.words.map((word) => ` ${word} `),
  ...JOINERS.marks.flatMap((mark) => [mark, ` ${mark} `, ` ${mark}`, `${mark} `]),
];

// The pair matrix, generated: the two tier words in either order, every joiner spelling, with and without a following noun, after a placing verb.
const PAIRS: readonly string[] = ["private", "personal"].flatMap((first) => {
  const second = first === "private" ? "personal" : "private";
  return JOINER_SPELLINGS.flatMap((joiner) =>
    ["", " tiers", " copy"].map((noun) => `stored under the ${first}${joiner}${second}${noun}`),
  );
});

test("every joiner spelling of the matrix renders between two tier words as a shape the pair reading takes, adjacent or a listed word or mark token between, read from the tokenizer and not assumed, so a new joiner fails here first", () => {
  const shapes = [
    ["private", "personal"],
    ...JOINERS.words.map((word) => ["private", word, "personal"]),
    ...JOINERS.marks.map((mark) => ["private", mark, "personal"]),
  ];
  for (const spelling of JOINER_SPELLINGS) {
    const rendered = tokensOf(`private${spelling}personal`).map((token) =>
      token.kind === "mark" ? token.text : token.word,
    );
    expect(shapes.map((shape) => [spelling, shape])).toContainEqual([spelling, rendered]);
  }
  for (const word of JOINERS.words)
    expect(tokensOf(`private ${word} personal`)[1]?.kind).toBe("word");
  for (const mark of JOINERS.marks)
    expect(tokensOf(`private ${mark} personal`)[1]?.kind).toBe("mark");
  expect(JOINER_SPELLINGS.length).toBe(JOINERS.words.length + 4 * JOINERS.marks.length);
});

test("a carriage return before a line end is the line's end on both surfaces: a CRLF README line refuses at its line, and a CRLF message kept verbatim by commit-tree breaks at its blank lines as an LF one does, so no look crosses them", () => {
  using tree = scratch("public-guard");
  const known = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const script = join(tree.path, SCRIPT);
  const paragraphs = [spelled(["stored under the ", "private"]), "", "and personal tiers"];
  writeFileSync(join(tree.path, "README.md"), `# the bench\r\n${paragraphs.join("\r\n")}\r\n`);
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const page = committed(tree.path, "chore: a page");
  expect(run(["bun", script, "--tip", page, "--known", known], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${page.slice(0, 12)}: README.md:2: ${REASON}\n`,
  });

  const message = `chore: a note\r\n\r\n${paragraphs.join("\r\n")}\r\n`;
  const written = run(
    ["git", ...IDENTITY, "commit-tree", "HEAD^{tree}", "-p", "HEAD"],
    tree.path,
    {},
    message,
  );
  expect(written.exit).toBe(0);
  const noted = written.stdout.trim();
  expect(run(["git", "log", "-1", "--format=%B", noted], tree.path).stdout).toContain("\r\n\r\n");
  expect(run(["bun", script, "--tip", noted, "--known", page], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${noted.slice(0, 12)}: message:3: ${REASON}\n`,
  });
});

test("the pair reading holds by construction: every arrangement of the two tier words after a placing verb, every joiner in every spacing, passes on both surfaces, while the tier word alone refuses on both", () => {
  using tree = scratch("public-guard");
  const known = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const script = join(tree.path, SCRIPT);
  expect(PAIRS.length).toBe(2 * JOINER_SPELLINGS.length * 3);
  writeFileSync(join(tree.path, "README.md"), `# the bench\n${PAIRS.join("\n")}\n`);
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const paired = committed(tree.path, `chore: the pairs\n\n${PAIRS.join("\n")}`);
  expect(run(["bun", script, "--tip", paired, "--known", known], tree.path)).toEqual(PASSED);

  const alone = spelled(["stored under the ", "private", " copy"]);
  writeFileSync(join(tree.path, "README.md"), `# the bench\n${alone}\n`);
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const placed = committed(tree.path, `chore: the tier word alone\n\n${alone}`);

  expect(run(["bun", script, "--tip", placed, "--known", paired], tree.path)).toEqual({
    exit: 1,
    stdout: "",
    stderr: `${placed.slice(0, 12)}: README.md:2: ${REASON}\n${placed.slice(0, 12)}: message:3: ${REASON}\n`,
  });
});

test("a clean commit exits 0: the tier words, a CI cost note, a flag named in the abstract and the store's tier paths, on a page and in the message", () => {
  using tree = scratch("public-guard");
  const known = scratchRepository(tree.path, { tracked: [], registry: BASE, remotes: {} });
  const lines = [
    "# the bench",
    "tier: private",
    spelled(["# a private", " repository pays for every job"]),
    "the command takes --prompts FILE",
    "store/data/private and data/personal/tier.yaml",
    "calibration in the private and personal tiers",
    "kept in the private/personal tiers",
    "",
  ];
  writeFileSync(join(tree.path, "README.md"), lines.join("\n"));
  expect(run(["git", "add", "--", "README.md"], tree.path).exit).toBe(0);
  const clean = committed(
    tree.path,
    "chore: the tier words\n\nthe pack, stored under the personal/private tiers, takes --prompts FILE",
  );

  expect(
    run(["bun", join(tree.path, SCRIPT), "--tip", clean, "--known", known], tree.path),
  ).toEqual(PASSED);
});
