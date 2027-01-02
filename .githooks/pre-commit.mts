#!/usr/bin/env bun
// One implementation for the pre-commit hook, through the shim beside this file, and for the CI step,
// which runs it with --tracked. The store and scratch rules take bun's built-ins alone; the denial rule
// reads each language with its own parser, @babel/parser for a bun module and the package's own module
// through uv for a Python one, both set up before the hook runs: bun install and uv sync in CI, the dev
// environment locally. The layout test runs here too when a staged or tracked path lies outside the
// roots, since only CI ran it and main went red on a top-level file twice.
//
// The budget rule is stated over bindings, not spellings: a bun test module, in Bun's four file forms (.test, _test,
// .spec and _spec), fails at the commit when, without importing tests/helpers/budget.ts, it imports child_process or
// makes a call whose callee resolves through the module's own scope to a spawn function: spawn or spawnSync on the
// Bun object, which is the global Bun by its identifier or as globalThis.Bun, or bun's module imported default or
// namespace; a name imported from bun or from child_process by an ES import, named, aliased, default or namespace; a
// destructuring from an imported binding or from the identifier Bun; an alias of any of those. A shadowing local
// binding is no spawn. The guarantee covers accidental omissions and analysis gaps, and excludes in so many words:
// import-equals, a CommonJS require, a destructuring from globalThis, a dynamic import, a reassigned let, a spawn
// through a helper or through the module under test. What bun erases before the module runs, an ambient declaration
// (`declare`, at any depth, an ambient module's block with the imports in it included) or a type-only import or
// export, is erased from the tree before it is read, so it binds nothing, neither the budget nor a spawn, and a
// runtime binding of the same name stands alone (left in, babel keeps a type import as the name's binding when it
// comes first, refuses the declaration as a duplicate when it comes second, and binds a `declare const` tsc would
// refuse inside a block, TS1184, which bun strips all the same); the budget import is the one that resolves from the
// module's own folder to tests/helpers/budget.ts, bare or by either extension; a binding whose initializer leads back
// to itself is nothing. @babel/traverse resolves the bindings; this hook is its only consumer in the repository.
//
// The denial rule's scope, closed: on the bun side a numeric, string or expression-free template literal, a unary
// sign allowed, at node:fs's mode position (index 1, or the single argument of a one-argument call), through the
// listed TypeScript wrapper expressions on the callee or the mode; a mode through a name or a call, a wrapper kind
// not listed, a geteuid reached through a name and a computed template property with an expression in it are out of
// scope and left to review. The Python side is the package's module, fed on stdin. A module that does not parse is a
// finding at the parser's line.
//
// The scratch reaper's two Python files and their two bun twins are no denial pins: their chmod(0) makes the
// artefact the reaper exists for (a test killed after a chmod(0) leaves a folder no one may read; the reaper gives
// rights back and removes it), and there is no root-proof substitute, since the artefact is a mode bit by definition;
// under root the test still passes (the folder is removed) while the give-back step is exercised on every non-root
// run.

import { readFileSync } from "node:fs";
import { posix } from "node:path";
import { parse } from "@babel/parser";
import traverse, { type Binding, type NodePath } from "@babel/traverse";

// The store rule's line: under store/, the mirror of the hub dataset repository, and work/, the local workbench, nothing may be tracked.
const RULE =
  "refused: under store/ and work/, the hub dataset mirror and the local workbench, nothing may be tracked, not:";

// The scratch rule's line: a temp file or folder under tests/ comes from the scratch helpers, never a raw call.
const SCRATCH_RULE =
  "refused: under tests/ a temp file or folder comes from tests/helpers/scratch.ts or pytest's tmp_path, never a raw call, found in:";

// The denial rule's line: a denial under tests/ is pinned by the system's own refusal, never by a mode, the uid or a root skip.
const DENIAL_RULE =
  "refused: under tests/ a denial is pinned by the system's own refusal, never by a mode taken away, the effective uid or a skip on root, found in:";

// The budget rule's line: a bun test module that spawns a process sets its timeout from the budget helper, so a loaded machine's stall fails by kind, never at Bun's default or a figure of its own.
const BUDGET_RULE =
  "refused: under tests/ a bun test module that spawns a process takes its timeout from tests/helpers/budget.ts, never Bun's default or a figure of its own, found in:";

// The layout rule's line: a path outside ROOTS needs the layout test to classify it.
const LAYOUT_RULE =
  "refused: a path outside the members' src/ and tests/, the root tests/, scripts/, profiles/ and prompts/ is staged or tracked, and the layout test leaves the tree unclassified:";

// The hook's one flag.
const USAGE = "usage: pre-commit.mts [--tracked]";

// git's listing of the index's paths, NUL-separated, deletions left out.
const STAGED = ["diff", "--cached", "--name-only", "-z", "--diff-filter=d", "--"];

// git's listing of the tracked paths, NUL-separated.
const TRACKED = ["ls-files", "-z", "--"];

// A raw temp allocation, by the names the two standard libraries give it.
const RAW_TEMP =
  /\b(?:mkdtemp(?:DisposableSync|Sync)?|mkstemp|TemporaryDirectory|TemporaryFile|NamedTemporaryFile)\s*\(/;

// The tests folders the scratch, denial and budget rules read: the repository's own and each member's.
const TEST_PATH = /^(?:tests|packages\/[^/]+\/tests)\//;

// A bun test module: what `bun test` collects under a tests folder, Bun's four file forms, .test, _test, .spec and _spec.
const BUN_TEST = /^(?:tests|packages\/[^/]+\/tests)\/.*[._](?:test|spec)\.[cm]?[jt]sx?$/;

// The budget helper's module by its stem: a test module imports it by a path relative to its own folder, bare or with the .ts extension or the .js one bun maps to it.
const BUDGET_HELPER = "tests/helpers/budget";

// The extensions an import of a .ts module may carry: its own, or .js, which bun resolves to the .ts source.
const SOURCE_EXTENSION = /\.[jt]s$/;

// No binding passed yet, where a resolution starts.
const NO_BINDINGS: ReadonlySet<Binding> = new Set();

// bun's own module and its two spawn names, the global Bun's as well, which globalThis also holds.
const BUN_MODULE = "bun";
const BUN_GLOBAL = "Bun";
const GLOBAL_OBJECT = "globalThis";
const BUN_SPAWNS = new Set(["spawn", "spawnSync"]);

// node's child_process module, both spellings: every export of it spawns.
const CHILD_PROCESS = new Set(["node:child_process", "child_process"]);

// The scratch helpers themselves, the one place a raw temp call belongs.
const SCRATCH_OWNERS = new Set([
  "tests/helpers/scratch.ts",
  "packages/bench/tests/conftest.py",
  "packages/bench/tests/helpers/scratch_reaper.py",
  "tests/helpers/scratch-reaper.ts",
]);

// The Python side of the denial rule: the package's module, fed the files' texts as JSON Lines on stdin.
const PYTHON_SCAN = [
  "uv",
  "run",
  "--no-sync",
  "python",
  "-m",
  "thirdviewbench.hooks.denial_pins",
  "-",
];

// node:fs's chmod names, the sync forms included.
const TS_CHMOD = new Set(["chmod", "fchmod", "lchmod", "chmodSync", "fchmodSync", "lchmodSync"]);

// bun's skip calls, test.skipIf and test.skip.
const TS_SKIPS = new Set(["skipIf", "skip"]);

// The call node kinds, the optional call beside the plain one.
const TS_CALLS = new Set(["CallExpression", "OptionalCallExpression"]);

// The member node kinds, the optional member beside the plain one.
const TS_MEMBERS = new Set(["MemberExpression", "OptionalMemberExpression"]);

// The wrapper expressions a callee or a mode may sit in, each holding its expression.
const TS_WRAPPERS = new Set([
  "ParenthesizedExpression",
  "TSAsExpression",
  "TSSatisfiesExpression",
  "TSNonNullExpression",
  "TSTypeAssertion",
  "TSInstantiationExpression",
]);

// The read of the effective uid, by its name.
const UID_READ = "geteuid";

// The word in a skip call's own source, in any case: a check is spelled isRoot in bun and is_root in Python.
const ROOT_WORD = /root/i;

// A string spells a mode only as octal digits; any other string is no literal mode, so out of scope.
const OCTAL_DIGITS = /^[0-7]+$/;

// The Python scan's failure when uv is off the path: a place and a kind, no stack and no path.
const SCAN_NO_UV = "python scan: uv not found";

// The Python scan's failure for any end but findings or none, refused on rather than read as no findings.
const SCAN_FAILED = "python scan: failed";

// The module's own failure line, the one stderr line the hook repeats; a traceback or the interpreter's words never are.
const SCAN_LINE = /^scan: [A-Za-z][A-Za-z ]*$/;

// The owner's read and write bits: a mode without both takes a right away.
const OWNER_READ_WRITE = 0o600;

// A failed read's kind by errno name: the line names the kind, never the system's message, which carries the absolute path.
const ERRNO_WORDS: Readonly<Record<string, string>> = {
  ENOENT: "no such file or directory",
  EACCES: "permission denied",
  EISDIR: "is a directory",
  ELOOP: "too many levels of symbolic links",
};

// The scratch reaper's four files, whose chmod(0) makes the artefact the reaper removes, no denial pin: the header says why.
const DENIAL_OWNERS = new Set([
  "packages/bench/tests/test_scratch.py",
  "packages/bench/tests/helpers/scratch_common.py",
  "tests/scratch.test.ts",
  "tests/helpers/scratch-common.ts",
]);

// The positions holding one statement, an if's two arms and a loop's, a label's or a with's body, where an erased statement leaves an empty one, as bun leaves it.
const STATEMENT_SLOTS = new Set(["consequent", "alternate", "body"]);

// The code files the scratch and denial rules read.
const CODE = /\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs|py)$/;

// The roots a path may sit under without the layout test: each member's src/ and tests/, the bench's scripts/, and
// at the top the repository's own tests/, scripts/, profiles/ and prompts/; everything else is the dotfiles, the members' own
// files and what sits beside them.
const ROOTS = [
  "packages/bench/src",
  "packages/bench/tests",
  "packages/bench/scripts",
  "packages/gateway/src",
  "packages/gateway/tests",
  "tests",
  "scripts",
  "profiles",
  "prompts",
];

// The folders git never holds: the store, the mirror of the hub dataset repository, and the local workbench.
const NEVER_TRACKED = ["store", "work"];

// The layout test, run from the top when a path lies outside the roots.
const LAYOUT_TEST = ["bun", "test", "tests/layout.test.ts"];

/** What git printed to stdout, or its first stderr line when it failed. */
type Answer = { readonly stdout: string } | { readonly failure: string };

/** Run git with `args`, from `cwd` when given. */
function git(args: readonly string[], cwd?: string): Answer {
  const child = Bun.spawnSync(["git", ...args], { cwd, stdout: "pipe", stderr: "pipe" });
  if (child.exitCode === 0) return { stdout: child.stdout.toString() };

  const [first = ""] = child.stderr.toString().split("\n");
  if (first !== "") return { failure: first };

  return { failure: `git exited ${child.exitCode}` };
}

/** Whether `path` is one of the roots or sits under one. */
function underRoots(path: string): boolean {
  return ROOTS.some((root) => path === root || path.startsWith(`${root}/`));
}

/** Whether `path` is a folder git never holds or sits under one: a file or a link of the name falls under the rule too, as a path the folder's pathspec lists. */
function neverTracked(path: string): boolean {
  return NEVER_TRACKED.some((folder) => path === folder || path.startsWith(`${folder}/`));
}

/** The layout test's own lines when it fails from `top`: each entry it received unclassified, else its error lines; none when it passes. */
function layoutFindings(top: string): string[] {
  const child = Bun.spawnSync(LAYOUT_TEST, { cwd: top, stdout: "pipe", stderr: "pipe" });
  if (child.exitCode === 0) return [];

  // bun test prints the failed expectation as a diff, each received entry on its own + line.
  const lines = `${child.stdout.toString()}${child.stderr.toString()}`.split("\n");
  const entries = lines
    .filter((line) => /^\+\s+"/.test(line))
    .map((line) => line.replace(/^\+\s+/, ""));
  if (entries.length > 0) return entries;

  const errors = lines.filter((line) => line.startsWith("error:"));
  return errors.length > 0 ? errors : [`${LAYOUT_TEST.join(" ")} exited ${child.exitCode}`];
}

/** The text of `path` as judged: the index's copy when staged, the work tree's when tracked, which CI checks out whole. */
function textOf(path: string, top: string, tracked: boolean): Answer {
  // A leading byte-order mark is no character of the text: both parsers read the file as CPython does, without it.
  if (!tracked) {
    const shown = git(["show", `:${path}`], top);
    return "failure" in shown ? shown : { stdout: shown.stdout.replace(/^\uFEFF/, "") };
  }
  try {
    return { stdout: readFileSync(`${top}/${path}`, "utf8").replace(/^\uFEFF/, "") };
  } catch (error) {
    const code = error instanceof Error && "code" in error ? String(error.code) : "";
    const kind = ERRNO_WORDS[code] ?? (code === "" ? "unreadable" : code.toLowerCase());
    return { failure: `${path}: ${kind}` };
  }
}

/** The lines of `text`, the file at `path`, that `pattern` matches, each as path:line. */
function matching(path: string, text: string, pattern: RegExp): string[] {
  return text
    .split("\n")
    .flatMap((line, index) => (pattern.test(line) ? [`${path}:${index + 1}`] : []));
}

/** What the hook reads of a babel node: its kind, its place in the source, and whatever children it holds. */
interface AstNode {
  readonly type: string;
  readonly start?: number | null;
  readonly end?: number | null;
  readonly loc?: { readonly start: { readonly line: number } } | null;
  readonly [key: string]: unknown;
}

/** Whether `value` is a babel node. */
function isNode(value: unknown): value is AstNode {
  return typeof value === "object" && value !== null && typeof (value as AstNode).type === "string";
}

/** Every node under `node`, itself first, in the order babel keeps its children. */
function* nodesUnder(node: AstNode): Generator<AstNode> {
  yield node;
  for (const value of Object.values(node)) {
    const items = Array.isArray(value) ? value : [value];
    for (const item of items) if (isNode(item)) yield* nodesUnder(item);
  }
}

/** The expression a listed wrapper holds; undefined when `node` is no wrapper. */
function heldBy(node: AstNode): AstNode | undefined {
  return TS_WRAPPERS.has(node.type) && isNode(node.expression) ? node.expression : undefined;
}

/** The argument of a unary plus or minus with whether it was the minus; undefined for any other node. */
function unarySign(
  node: AstNode,
): { readonly argument: AstNode; readonly minus: boolean } | undefined {
  if (node.type !== "UnaryExpression" || !isNode(node.argument)) return undefined;
  if (node.operator !== "+" && node.operator !== "-") return undefined;

  return { argument: node.argument, minus: node.operator === "-" };
}

/** `node` with the listed wrappers and the unary signs taken off, with the sign the minuses leave and whether any sign was there: -0 and +0o755 are literal modes, and a signed string reads as JavaScript coerces it. */
function unwrapped(node: AstNode): {
  readonly inner: AstNode;
  readonly sign: 1 | -1;
  readonly signed: boolean;
} {
  let inner = node;
  let sign: 1 | -1 = 1;
  let signed = false;
  for (;;) {
    const held = heldBy(inner);
    const unary = unarySign(inner);
    if (held !== undefined) inner = held;
    else if (unary === undefined) return { inner, sign, signed };
    else {
      inner = unary.argument;
      signed = true;
      if (unary.minus) sign = sign === 1 ? -1 : 1;
    }
  }
}

/** The text of a string literal or of a template literal with no expression in it; undefined for anything else. */
function stringOf(node: AstNode): string | undefined {
  if (node.type === "StringLiteral") return String(node.value);
  const plain =
    node.type === "TemplateLiteral" &&
    Array.isArray(node.expressions) &&
    node.expressions.length === 0;
  const [quasi] = plain && Array.isArray(node.quasis) ? node.quasis : [];
  const cooked = isNode(quasi)
    ? (quasi.value as { cooked?: unknown } | undefined)?.cooked
    : undefined;

  return typeof cooked === "string" ? cooked : undefined;
}

/** The name a call's callee goes by, its wrappers taken off: an identifier's, a member expression's property, or a computed member's string or plain template, through the same wrappers; undefined for any other expression. */
function calleeName(callee: AstNode): string | undefined {
  const { inner: named } = unwrapped(callee);
  if (named.type === "Identifier") return String(named.name);
  if (!TS_MEMBERS.has(named.type) || !isNode(named.property)) return undefined;
  if (named.computed === true) return stringOf(unwrapped(named.property).inner);

  return named.property.type === "Identifier" ? String(named.property.name) : undefined;
}

/** A mode argument's literal value, wrappers and signs taken off: a numeric literal as babel reads it, an unsigned octal-digit string or plain template, or a signed string's decimal coercion; undefined for anything else, out of scope. */
function literalMode(argument: AstNode): number | undefined {
  const { inner: node, sign, signed } = unwrapped(argument);
  if (node.type === "NumericLiteral") return sign * Number(node.value);

  const text = stringOf(node);
  if (text === undefined) return undefined;
  // A signed string is what JavaScript makes of it, a decimal number: +"600" is 600, no octal; an unsigned one spells an octal mode or nothing.
  if (signed) return Number.isNaN(Number(text)) ? undefined : sign * Number(text);

  return OCTAL_DIGITS.test(text) ? Number.parseInt(text, 8) : undefined;
}

/** The mode argument of a chmod call, node:fs's shape being (path or fd, mode, callback) for every name in the set: index 1, or the single argument of a one-argument call; undefined for a call with none. */
function modeArgument(call: AstNode): AstNode | undefined {
  const given = Array.isArray(call.arguments) ? call.arguments.filter(isNode) : [];

  return given[given.length === 1 ? 0 : 1];
}

/** Whether a mode takes a right away from the owner: no mode at all, or read or write missing. */
function removesRights(mode: number): boolean {
  return mode === 0 || (mode & OWNER_READ_WRITE) !== OWNER_READ_WRITE;
}

/** Whether a call pins a denial: a read of the effective uid, a skip with root in its source, or a chmod whose mode argument is a literal that removes rights. */
function callPinsDenial(call: AstNode, code: string): boolean {
  const name = isNode(call.callee) ? calleeName(call.callee) : undefined;
  if (name === undefined) return false;
  if (name === UID_READ) return true;
  if (TS_SKIPS.has(name)) return ROOT_WORD.test(code.slice(call.start ?? 0, call.end ?? 0));
  if (!TS_CHMOD.has(name)) return false;

  const argument = modeArgument(call);
  const mode = argument === undefined ? undefined : literalMode(argument);

  return mode !== undefined && removesRights(mode);
}

/** Whether `node` goes before the module runs: ambient, `declare` on itself or on the declaration it exports, or type-only, an import or export declaration or one of their specifiers so marked. */
function erased(node: AstNode): boolean {
  if (node.declare === true) return true;
  if (isNode(node.declaration) && node.declaration.declare === true) return true;

  return node.importKind === "type" || node.exportKind === "type";
}

/** Write `value` under `key` of `node`: the one place the hook writes into babel's tree, whose nodes are its own. */
function rewrite(node: AstNode, key: string, value: unknown): void {
  (node as unknown as Record<string, unknown>)[key] = value;
}

/**
 * Erase from `tree`, in place, what bun erases before the module runs, the ambient and the
 * type-only nodes, out of every list of nodes under it, a statement list at any depth and an
 * import's specifiers alike, and out of every one-statement position, which keeps an empty
 * statement. The scope babel then reads holds the runtime bindings alone, so an erased name never
 * stands in for a runtime binding of the same name, nor collides with it.
 */
function erase(tree: AstNode): void {
  for (const node of [...nodesUnder(tree)]) {
    for (const [key, value] of Object.entries(node)) {
      if (Array.isArray(value)) {
        const kept = value.filter((item) => !isNode(item) || !erased(item));
        if (kept.length !== value.length) rewrite(node, key, kept);
        continue;
      }
      if (STATEMENT_SLOTS.has(key) && isNode(value) && erased(value)) {
        rewrite(node, key, { type: "EmptyStatement" });
      }
    }
  }
}

/** The babel tree of a bun module at `path`, what bun erases before it runs erased, read through the structural view above, or the line its parse failed at. */
function treeOf(
  path: string,
  code: string,
): { readonly tree: AstNode } | { readonly failedAt: number } {
  // JSX is the parser's own switch for a .tsx or .jsx module; in a .ts one an angle bracket is a type assertion.
  const plugins = /\.[jt]sx$/.test(path)
    ? (["typescript", "jsx"] as const)
    : (["typescript"] as const);
  try {
    const tree = parse(code, {
      sourceType: "module",
      plugins: [...plugins],
      errorRecovery: false,
    }) as unknown as AstNode;
    erase(tree);
    return { tree };
  } catch (error) {
    return { failedAt: (error as { loc?: { line?: number } }).loc?.line ?? 1 };
  }
}

/** The lines of a bun module's `tree` that pin a denial, each once in order: each call that pins one. */
function tsDenialLines(tree: AstNode, code: string): number[] {
  const lines = new Set<number>();
  for (const node of nodesUnder(tree)) {
    if (TS_CALLS.has(node.type) && callPinsDenial(node, code)) lines.add(node.loc?.start.line ?? 1);
  }

  return [...lines].sort((a, b) => a - b);
}

/** What a name or an expression stands for, as far as the budget rule reads it: the global object, the Bun object (the global or bun's module), the child_process module, or a function that spawns. */
type Origin = "global object" | "bun" | "child_process" | "spawn";

/** The bindings a resolution has passed through, so a binding whose initializer leads back to itself resolves to nothing instead of recursing without end. */
type Seen = ReadonlySet<Binding>;

/** Whether the import `source` names the budget helper from the module at `path`: a relative path resolved from the module's folder, its extension, bare, .ts or .js, taken off. */
function importsBudget(path: string, source: string): boolean {
  if (!source.startsWith("./") && !source.startsWith("../")) return false;
  const resolved = posix.normalize(posix.join(posix.dirname(path), source));

  return resolved.replace(SOURCE_EXTENSION, "") === BUDGET_HELPER;
}

/** The module an import binding comes from and what it imports there: the specifier's imported name, or the specifier's own kind for a default or a namespace import. */
function importedFrom(binding: Binding): { readonly module: string; readonly imported: string } {
  const specifier = binding.path.node as unknown as AstNode;
  const declaration = binding.path.parent as unknown as AstNode;
  const module = isNode(declaration.source) ? String(declaration.source.value) : "";
  const imported = isNode(specifier.imported)
    ? String(specifier.imported.name ?? specifier.imported.value)
    : specifier.type;

  return { module, imported };
}

/** An import binding's origin: bun's default or namespace import is the Bun object and its spawn or spawnSync a spawn; child_process's default or namespace import is the module and any other import of it a spawn. */
function importOrigin(binding: Binding): Origin | undefined {
  const { module, imported } = importedFrom(binding);
  const whole = imported === "ImportDefaultSpecifier" || imported === "ImportNamespaceSpecifier";
  if (module === BUN_MODULE && whole) return "bun";
  if (module === BUN_MODULE) return BUN_SPAWNS.has(imported) ? "spawn" : undefined;
  if (CHILD_PROCESS.has(module)) return whole ? "child_process" : "spawn";

  return undefined;
}

/** The key an object pattern binds `identifier` from, through a default value too; undefined when the pattern does not bind it or the key is computed from an expression. */
function destructuredKey(pattern: AstNode, identifier: AstNode): string | undefined {
  const properties = Array.isArray(pattern.properties) ? pattern.properties.filter(isNode) : [];
  for (const property of properties) {
    const value = isNode(property.value) ? property.value : undefined;
    const bound = value?.type === "AssignmentPattern" ? value.left : value;
    if (bound !== identifier || !isNode(property.key)) continue;
    if (property.computed !== true && property.key.type === "Identifier") {
      return String(property.key.name);
    }

    return stringOf(property.key);
  }

  return undefined;
}

/**
 * A const, let or var binding's origin, from what it was declared with, `seen` holding the bindings
 * the resolution passed through: an alias carries its initializer's origin, a destructured name the
 * member it took from the Bun object or the child_process module; a declaration without an
 * initializer, or through another pattern, is nothing of the kind.
 */
function declaratorOrigin(binding: Binding, seen: Seen): Origin | undefined {
  const declarator = binding.path.node as unknown as AstNode;
  if (!isNode(declarator.id) || !isNode(declarator.init)) return undefined;
  const passed = new Set([...seen, binding]);
  const init = binding.path.get("init") as NodePath;
  if (declarator.id.type === "Identifier") return originOf(init, passed);
  if (declarator.id.type !== "ObjectPattern") return undefined;

  const key = destructuredKey(declarator.id, binding.identifier as unknown as AstNode);
  const origin = key === undefined ? undefined : originOf(init, passed);
  if (origin === "child_process") return "spawn";

  return origin === "bun" && key !== undefined && BUN_SPAWNS.has(key) ? "spawn" : undefined;
}

/**
 * An identifier's origin through the scope it is read in: unbound, the global Bun or the global
 * object; bound by an import, the import's origin; bound by a declaration, the declaration's;
 * bound otherwise, a parameter or a function of the module's own, nothing of the kind; a binding
 * already in `seen` leads back to itself and is nothing.
 */
function identifierOrigin(path: NodePath, name: string, seen: Seen): Origin | undefined {
  const binding = path.scope.getBinding(name);
  if (binding === undefined && name === BUN_GLOBAL) return "bun";
  if (binding === undefined) return name === GLOBAL_OBJECT ? "global object" : undefined;
  if (seen.has(binding)) return undefined;
  if (binding.kind === "module") return importOrigin(binding);

  return binding.path.node.type === "VariableDeclarator"
    ? declaratorOrigin(binding, seen)
    : undefined;
}

/** A member expression's origin: Bun on the global object is the Bun object, spawn or spawnSync on the Bun object is a spawn, any member of the child_process module is a spawn. */
function memberOrigin(path: NodePath, seen: Seen): Origin | undefined {
  const property = calleeName(path.node as unknown as AstNode);
  const origin =
    property === undefined ? undefined : originOf(path.get("object") as NodePath, seen);
  if (origin === "global object") return property === BUN_GLOBAL ? "bun" : undefined;
  if (origin === "bun")
    return property !== undefined && BUN_SPAWNS.has(property) ? "spawn" : undefined;

  return origin === "child_process" ? "spawn" : undefined;
}

/** An expression's origin, the listed wrappers taken off: an identifier's through its binding, a member's through its object; anything else is nothing of the kind. */
function originOf(path: NodePath, seen: Seen = NO_BINDINGS): Origin | undefined {
  const node = path.node as unknown as AstNode;
  if (TS_WRAPPERS.has(node.type)) return originOf(path.get("expression") as NodePath, seen);
  if (node.type === "Identifier") return identifierOrigin(path, String(node.name), seen);

  return TS_MEMBERS.has(node.type) ? memberOrigin(path, seen) : undefined;
}

/**
 * The lines of a bun test module's `tree`, the module at `path`, where it reaches for a spawn API,
 * none once it imports the budget helper by a value import: an import of child_process that binds
 * a name, at its line, and each call whose callee resolves through the module's scope to a spawn,
 * at the call's first line.
 */
function tsBudgetLines(path: string, tree: AstNode): number[] {
  const lines = new Set<number>();
  let budgeted = false;
  const spawnCall = (call: NodePath): void => {
    const node = call.node as unknown as AstNode;
    if (originOf(call.get("callee") as NodePath) === "spawn") lines.add(node.loc?.start.line ?? 1);
  };
  traverse(tree as unknown as Parameters<typeof traverse>[0], {
    ImportDeclaration(declaration) {
      const node = declaration.node as unknown as AstNode;
      // A side-effect import, bare or left so by the erasure, binds nothing: neither the budget nor a spawn.
      if (!Array.isArray(node.specifiers) || node.specifiers.length === 0) return;
      const module = isNode(node.source) ? String(node.source.value) : "";
      if (importsBudget(path, module)) budgeted = true;
      if (CHILD_PROCESS.has(module)) lines.add(node.loc?.start.line ?? 1);
    },
    CallExpression: spawnCall,
    OptionalCallExpression: spawnCall,
  });

  return budgeted ? [] : [...lines].sort((a, b) => a - b);
}

/** What the Python scan answered: its exit code and its two streams as text; undefined when it could not be started, uv being off the path. */
function pythonScan(
  records: string,
  top: string,
): { readonly exitCode: number; readonly stdout: string; readonly stderr: string } | undefined {
  try {
    const child = Bun.spawnSync(PYTHON_SCAN, {
      cwd: top,
      stdin: Buffer.from(records),
      stdout: "pipe",
      stderr: "pipe",
    });
    // A scan ended by a signal has no exit code; it ran to no end, which the caller reads as a failure.
    return {
      exitCode: child.exitCode ?? -1,
      stdout: child.stdout.toString(),
      stderr: child.stderr.toString(),
    };
  } catch {
    return undefined;
  }
}

/** The findings of the package's Python reader over `files`, each as path:line, the texts fed as JSON Lines on stdin so the reader above stays the one reader; or why the scan did not run, by place and kind, never its words. */
function pythonDenialLines(
  files: readonly (readonly [string, string])[],
  top: string,
): string[] | { readonly failure: string } {
  if (files.length === 0) return [];

  const records = files.map(([path, text]) => `${JSON.stringify({ path, text })}\n`).join("");
  const scan = pythonScan(records, top);
  if (scan === undefined) return { failure: SCAN_NO_UV };

  // Each line is path:line, a tab, the kind; the hook names the place alone, as its other rules do.
  const found = scan.stdout
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => line.split("\t")[0] ?? line);
  const ran = scan.exitCode === 0 || (scan.exitCode === 1 && found.length > 0);
  if (!ran) {
    const [said = ""] = scan.stderr.split("\n");
    return { failure: SCAN_LINE.test(said) ? `${SCAN_FAILED}: ${said}` : SCAN_FAILED };
  }

  return found;
}

/**
 * The denial and the budget findings of one bun module at `path` with the text `code`, each as
 * path:line: the parser's line alone, under the denial rule, when it does not parse, since the
 * budget rule has no tree to read then; the denial rule's lines unless the module owns a denial
 * scenario; the budget rule's lines when it is a test module.
 */
function bunFindings(
  path: string,
  code: string,
  owner: boolean,
): { readonly denials: string[]; readonly budget: string[] } {
  const read = treeOf(path, code);
  if ("failedAt" in read) return { denials: owner ? [] : [`${path}:${read.failedAt}`], budget: [] };

  const denials = owner ? [] : tsDenialLines(read.tree, code).map((line) => `${path}:${line}`);
  const budget = BUN_TEST.test(path)
    ? tsBudgetLines(path, read.tree).map((line) => `${path}:${line}`)
    : [];

  return { denials, budget };
}

/**
 * The raw temp allocations, the denial pins and the spawns of a bun test module without the budget
 * helper in the code under tests/ among `paths`, each as path:line in the paths' order, an owner of
 * either scenario left out of its rule, or why a text could not be read or the Python side not scanned.
 */
function underTests(
  paths: readonly string[],
  top: string,
  tracked: boolean,
):
  | { readonly raw: string[]; readonly denials: string[]; readonly budget: string[] }
  | { readonly failure: string } {
  const raw: string[] = [];
  const denials: string[] = [];
  const budget: string[] = [];
  const python: [string, string][] = [];
  for (const path of paths.filter((path) => TEST_PATH.test(path) && CODE.test(path))) {
    const text = textOf(path, top, tracked);
    if ("failure" in text) return text;
    if (!SCRATCH_OWNERS.has(path)) raw.push(...matching(path, text.stdout, RAW_TEMP));
    const owner = DENIAL_OWNERS.has(path);
    if (path.endsWith(".py")) {
      if (!owner) python.push([path, text.stdout]);
      continue;
    }
    const found = bunFindings(path, text.stdout, owner);
    denials.push(...found.denials);
    budget.push(...found.budget);
  }
  const scanned = pythonDenialLines(python, top);
  if (!Array.isArray(scanned)) return scanned;
  // The Python side names each kind on a line; the hook names the place once.
  denials.push(...new Set(scanned));
  const order = new Map(paths.map((path, index) => [path, index]));
  const placed = (finding: string): number =>
    order.get(finding.slice(0, finding.lastIndexOf(":"))) ?? 0;
  denials.sort(
    (a, b) =>
      placed(a) - placed(b) ||
      Number(a.slice(a.lastIndexOf(":") + 1)) - Number(b.slice(b.lastIndexOf(":") + 1)),
  );

  return { raw, denials, budget };
}

/** The refusal's lines: each rule that found something, then what it found, in the rules' order. */
function blocks(found: readonly (readonly [string, readonly string[]])[]): string[] {
  return found.flatMap(([rule, lines]) => (lines.length === 0 ? [] : [rule, ...lines]));
}

/** The exit code, 0 clean, 1 refused or git failed, 2 usage, with the reason on stderr. */
function main(args: readonly string[]): number {
  const [mode, ...rest] = args;
  if (rest.length > 0 || (mode !== undefined && mode !== "--tracked")) {
    console.error(USAGE);
    return 2;
  }

  const top = git(["rev-parse", "--show-toplevel"]);
  if ("failure" in top) {
    console.error(top.failure);
    return 1;
  }

  // git ends the path with one newline. A blank at the end of the folder's own name is part of the path.
  const root = top.stdout.replace(/\n$/, "");
  const tracked = mode === "--tracked";
  const listed = git(tracked ? TRACKED : STAGED, root);
  if ("failure" in listed) {
    console.error(listed.failure);
    return 1;
  }

  // NUL-separated, so a newline inside a name is a character of the name, judged by the same rule.
  const paths = listed.stdout.split("\0").filter((path) => path !== "");
  const refused = paths.filter(neverTracked);
  const scanned = underTests(paths, root, tracked);
  if ("failure" in scanned) {
    console.error(scanned.failure);
    return 1;
  }
  const layout = paths.some((path) => !underRoots(path) && !neverTracked(path))
    ? layoutFindings(root)
    : [];
  const lines = blocks([
    [RULE, refused],
    [SCRATCH_RULE, scanned.raw],
    [DENIAL_RULE, scanned.denials],
    [BUDGET_RULE, scanned.budget],
    [LAYOUT_RULE, layout],
  ]);
  if (lines.length === 0) return 0;

  console.error(lines.join("\n"));
  return 1;
}

process.exit(main(process.argv.slice(2)));
