// The paths each served harness's discovery reads under the workspace and the user home, read off an
// installed verbatim bundle by an AST walk, for tests/test_run_harness_reads.py, which holds the
// driver's READS table to them: `bun discovery-reads.mts <bundle>` prints one JSON object, each
// served harness to its sorted rows of {home, path}, home being workspace or user. The bundle is
// esbuild's: a `// src/<file>.ts` or `// node_modules/<file>` marker line opens each source file's
// section, and a file's constants are top-level `var NAME = <expression>;`, a numeric suffix added
// where names clash (CONFIG_DIR3, join56). Each section is parsed on its own with @babel/parser, so
// the four harnesses' two megabytes are read and the rest of the bundle is not. A constant is read
// by name within a harness's own sections, the exact name outranking a suffixed one, then within the
// shared sections (src/shared/, src/git/); its expression is evaluated as the bundle composes paths:
// strings, identifiers, joinNN(...), arrays with spreads, {root, path} rows, .map((x) => ...) and
// .toReversed(). An array constant is consumed whole, never by index, so an added entry is an added
// row. A missing or ambiguous constant fails naming the section prefix and the name, exit 1; no
// path value reaches a failure line.

import { readFileSync } from "node:fs";

import { parse } from "@babel/parser";
import traverse from "@babel/traverse";

type File = ReturnType<typeof parse>;
type Statement = File["program"]["body"][number];
type Expression = Extract<Statement, { type: "ExpressionStatement" }>["expression"];
type ObjectExpression = Extract<Expression, { type: "ObjectExpression" }>;
type ObjectProperty = Extract<ObjectExpression["properties"][number], { type: "ObjectProperty" }>;
type Node = Expression | ObjectProperty["value"];
type Value = string | boolean | Value[] | { [key: string]: Value };
type Home = "workspace" | "user";
type Row = { home: Home; path: string };
type Scope = { prefix: string; bound: Map<string, Value> };
type Section = { name: string; text: string };
type Definition = { section: string; name: string; init: Node };

const SERVED = ["claude-code", "codex", "opencode", "antigravity"] as const;
type Served = (typeof SERVED)[number];

/** The sections a constant may come from after the harness's own: the bundle's shared file system and git modules. */
const SHARED = ["src/shared/", "src/git/"];
/** The vendored opencode core, whose own discovery holds the instruction names, the candidate entries and the configuration names as literals. */
const VENDORED_OPENCODE = "node_modules/@opencode/core/";
const MARKER = /^\/\/ (?<name>(?:src|node_modules)\/\S+)$/gm;
const JOIN = /^join\d*$/;
const NAMES = /^names\d*$/;
const SUFFIX = /\d+$/;

/** The constant's name without the bundler's numeric suffix: CONFIG_DIR for CONFIG_DIR3. */
function stem(name: string): string {
  return name.replace(SUFFIX, "");
}

function text(value: Value): string {
  if (typeof value !== "string")
    throw new Error("a path was expected where the bundle holds a list or a row");
  return value;
}

function list(value: Value): Value[] {
  if (!Array.isArray(value))
    throw new Error("a list was expected where the bundle holds a path or a row");
  return value;
}

function record(value: Value): { [key: string]: Value } {
  if (typeof value !== "object" || Array.isArray(value)) {
    throw new Error("a row was expected where the bundle holds a path, a flag or a list");
  }
  return value;
}

function texts(value: Value): string[] {
  return list(value).map(text);
}

/** The path of each {root, path} row. */
function paths(value: Value): string[] {
  return list(value).map((row) => text(record(row).path ?? ""));
}

/** The bundle cut at its marker lines, one section per source file, the preamble before the first marker dropped. */
function sectionsOf(bundle: string): Section[] {
  const sections: Section[] = [];
  let open: { name: string; start: number } | undefined;
  for (const match of bundle.matchAll(MARKER)) {
    const name = match.groups?.name ?? "";
    if (open !== undefined)
      sections.push({ name: open.name, text: bundle.slice(open.start, match.index) });
    open = { name, start: match.index + match[0].length };
  }
  if (open !== undefined) sections.push({ name: open.name, text: bundle.slice(open.start) });
  return sections;
}

/** The bundle's constants by section, each section parsed once (two may share a name) and evaluated on demand as the bundle composes them. */
class Discovery {
  private readonly files = new Map<Section, File>();
  private readonly definitions = new Map<string, Definition[]>();

  constructor(private readonly sections: Section[]) {}

  /** The constant of the name within the prefix's sections, suffix aside: the exact name outranks a suffixed one. */
  constant(prefix: string, name: string): Value {
    const within = this.definitionsUnder(prefix).filter(
      (definition) => stem(definition.name) === name,
    );
    const exact = within.filter((definition) => definition.name === name);
    const found = exact.length > 0 ? exact : within;
    const [one] = found;
    if (one === undefined || found.length !== 1) {
      throw new Error(`${prefix}: ${found.length} definitions of ${name}, one expected`);
    }
    return this.evaluate(one.init, { prefix, bound: new Map() });
  }

  /** The names of the harness's repository markers, the repositoryMarkers property of its one harness object. */
  markers(prefix: string): string[] {
    const found: Node[] = [];
    for (const section of this.under(prefix)) {
      traverse(this.parsed(section), {
        noScope: true,
        ObjectProperty: (path) => {
          const { node } = path;
          if (
            !node.computed &&
            node.key.type === "Identifier" &&
            node.key.name === "repositoryMarkers"
          )
            found.push(node.value);
        },
      });
    }
    const [one] = found;
    if (one === undefined || found.length !== 1) {
      throw new Error(`${prefix}: ${found.length} repositoryMarkers properties, one expected`);
    }
    return list(this.evaluate(one, { prefix, bound: new Map() })).map((marker) =>
      text(record(marker).name ?? ""),
    );
  }

  /** The vendored opencode discovery's literals, found by shape: the instruction names behind `discovery.claude ?`, and the candidate entries, which spread the configuration names assigned to `names<N>`. */
  opencodeLiterals(): { instructions: string[]; candidates: string[]; names: string[] } {
    const instructions: Value[] = [];
    const candidates: Value[] = [];
    const names: Value[] = [];
    const holding = this.under(VENDORED_OPENCODE).filter(
      (section) =>
        section.text.includes("discovery.claude ?") || section.text.includes(".toReversed()"),
    );
    for (const section of holding) {
      const scope = { prefix: section.name, bound: new Map<string, Value>() };
      traverse(this.parsed(section), {
        noScope: true,
        AssignmentExpression: (path) => {
          const { left, right } = path.node;
          if (
            left.type === "Identifier" &&
            NAMES.test(left.name) &&
            right.type === "ArrayExpression"
          ) {
            this.definitionsUnder(section.name).push({
              section: section.name,
              name: left.name,
              init: right,
            });
            names.push(this.evaluate(right, scope));
          }
        },
        ConditionalExpression: (path) => {
          const { test, consequent } = path.node;
          if (
            test.type === "MemberExpression" &&
            test.object.type === "Identifier" &&
            test.object.name === "discovery"
          ) {
            instructions.push(this.evaluate(consequent, scope));
          }
        },
        VariableDeclarator: (path) => {
          const { id, init } = path.node;
          if (
            id.type === "Identifier" &&
            id.name === "candidates" &&
            init?.type === "ArrayExpression"
          ) {
            candidates.push(this.evaluate(init, scope));
          }
        },
      });
    }
    return {
      instructions: one("instruction names", instructions),
      candidates: one("candidates", candidates),
      names: one("configuration names", names),
    };
  }

  private under(prefix: string): Section[] {
    return this.sections.filter((section) => section.name.startsWith(prefix));
  }

  private parsed(section: Section): File {
    let file = this.files.get(section);
    if (file === undefined) {
      file = parse(section.text, { sourceType: "module", attachComment: false });
      this.files.set(section, file);
    }
    return file;
  }

  /** The top-level `var NAME = <expression>` definitions of the prefix's sections, in the bundle's order. */
  private definitionsUnder(prefix: string): Definition[] {
    let rows = this.definitions.get(prefix);
    if (rows === undefined) {
      rows = this.under(prefix).flatMap((section) => this.declaredIn(section));
      this.definitions.set(prefix, rows);
    }
    return rows;
  }

  private declaredIn(section: Section): Definition[] {
    const rows: Definition[] = [];
    for (const statement of this.parsed(section).program.body) {
      if (statement.type !== "VariableDeclaration") continue;
      for (const { id, init } of statement.declarations) {
        if (id.type === "Identifier" && init != null)
          rows.push({ section: section.name, name: id.name, init });
      }
    }
    return rows;
  }

  /** An identifier inside an expression: the binding of the map it sits in, else the constant of that exact name in the scope's sections, then the shared ones. */
  private named(scope: Scope, name: string): Value {
    const bound = scope.bound.get(name);
    if (bound !== undefined) return bound;
    for (const prefix of [scope.prefix, ...SHARED]) {
      const found = this.definitionsUnder(prefix).filter((definition) => definition.name === name);
      const [one] = found;
      if (one !== undefined && found.length === 1)
        return this.evaluate(one.init, { prefix, bound: new Map() });
      if (found.length > 1)
        throw new Error(`${prefix}: ${found.length} definitions of ${name}, one expected`);
    }
    throw new Error(`${scope.prefix}: 0 definitions of ${name}, one expected`);
  }

  private evaluate(node: Node, scope: Scope): Value {
    switch (node.type) {
      case "StringLiteral":
      case "BooleanLiteral":
        return node.value;
      case "Identifier":
        return this.named(scope, node.name);
      case "ArrayExpression":
        return node.elements.flatMap((element) => {
          if (element === null) throw new Error(`${scope.prefix}: a hole in an array of paths`);
          return element.type === "SpreadElement"
            ? list(this.evaluate(element.argument, scope))
            : [this.evaluate(element, scope)];
        });
      case "ObjectExpression":
        return this.row(node, scope);
      case "CallExpression":
        return this.call(node, scope);
      default:
        throw new Error(`${scope.prefix}: ${node.type} where a path expression was expected`);
    }
  }

  private row(node: ObjectExpression, scope: Scope): Value {
    const row: { [key: string]: Value } = {};
    for (const property of node.properties) {
      if (property.type !== "ObjectProperty" || property.computed) {
        throw new Error(`${scope.prefix}: ${property.type} in a row of paths`);
      }
      const key = keyOf(property);
      if (key === undefined)
        throw new Error(`${scope.prefix}: ${property.key.type} as a row's key`);
      row[key] = this.evaluate(property.value, scope);
    }
    return row;
  }

  /** joinNN(...) of paths, .map((x) => ...) over a list with x bound to each element, and .toReversed(). */
  private call(node: Extract<Expression, { type: "CallExpression" }>, scope: Scope): Value {
    const { callee } = node;
    const args = node.arguments.map((argument) => {
      if (argument.type === "SpreadElement" || argument.type === "ArgumentPlaceholder") {
        throw new Error(`${scope.prefix}: ${argument.type} as a call's argument`);
      }
      return argument;
    });
    if (callee.type === "Identifier" && JOIN.test(callee.name)) {
      return args.map((argument) => text(this.evaluate(argument, scope))).join("/");
    }
    if (
      callee.type === "MemberExpression" &&
      !callee.computed &&
      callee.property.type === "Identifier" &&
      callee.object.type !== "Super"
    ) {
      const receiver = list(this.evaluate(callee.object, scope));
      if (callee.property.name === "toReversed") return receiver.toReversed();
      if (callee.property.name === "map") return this.mapped(receiver, args, scope);
    }
    throw new Error(`${scope.prefix}: a call the discovery's paths do not use`);
  }

  private mapped(receiver: Value[], args: Node[], scope: Scope): Value {
    const [fn] = args;
    const [parameter] = fn?.type === "ArrowFunctionExpression" ? fn.params : [];
    if (
      fn?.type !== "ArrowFunctionExpression" ||
      parameter?.type !== "Identifier" ||
      fn.body.type === "BlockStatement"
    ) {
      throw new Error(`${scope.prefix}: a map over paths with other than one arrow of one name`);
    }
    const body = fn.body;
    return receiver.map((element) =>
      this.evaluate(body, {
        prefix: scope.prefix,
        bound: new Map([...scope.bound, [parameter.name, element]]),
      }),
    );
  }
}

/** A row's key as the bundle spells it, a plain name or a quoted one. */
function keyOf(property: ObjectProperty): string | undefined {
  if (property.key.type === "Identifier") return property.key.name;
  if (property.key.type === "StringLiteral") return property.key.value;
  return undefined;
}

/** The one literal of the label. */
function one(label: string, found: Value[]): string[] {
  const [value] = found;
  if (value === undefined || found.length !== 1)
    throw new Error(`${found.length} ${label} literals, one expected`);
  return texts(value);
}

function rows(workspace: string[], user: string[]): Row[] {
  const seen = new Set<string>();
  const all: Row[] = [
    ...workspace.map((path) => ({ home: "workspace" as const, path })),
    ...user.map((path) => ({ home: "user" as const, path })),
  ];
  return all
    .filter((row) => {
      const key = `${row.home}\t${row.path}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .sort((a, b) => a.home.localeCompare(b.home) || a.path.localeCompare(b.path));
}

/** The git configuration userGitPaths reads under the user home, its includes aside (none without a config). */
function userGit(discovery: Discovery): string[] {
  const git = (name: string) => discovery.constant("src/git/", name);
  return [
    ...texts(git("USER_FILES")),
    text(git("USER_EXCLUDES_FILE")),
    text(git("USER_ATTRIBUTES_FILE")),
  ];
}

/** projectPaths, the unmeasured files, the rules, agents, skills and settings reads, the repository markers, and placementPaths with the git configuration. */
function claudeCode(discovery: Discovery, git: string[]): Row[] {
  const prefix = "src/harnesses/claude-code/";
  const c = (name: string) => discovery.constant(prefix, name);
  const config = text(c("DEFAULT_CONFIG_DIR"));
  const settings = text(c("WORKSPACE_SETTINGS_DIR"));
  const underConfig = [
    "USER_FILE",
    "USER_RULES_DIR",
    "CONFIG_AGENTS_DIR",
    "CONFIG_SKILLS_DIR",
    "SETTINGS_FILE",
    "PROJECTS_DIR",
  ];
  return rows(
    [
      ...texts(c("PROJECT_FILES")),
      text(c("AGENTS_FILE")),
      ...texts(c("UNMEASURED_FILES")),
      text(c("WORKSPACE_RULES_DIR")),
      text(c("WORKSPACE_AGENTS_DIR")),
      text(c("WORKSPACE_SKILLS_DIR")),
      `${settings}/${text(c("SETTINGS_FILE"))}`,
      `${settings}/${text(c("LOCAL_SETTINGS_FILE"))}`,
      text(c("PROJECT_MCP_FILE")),
      ...discovery.markers(prefix),
    ],
    [...underConfig.map((name) => `${config}/${text(c(name))}`), text(c("CONFIG_FILE")), ...git],
  );
}

/** The AGENTS files, the project layer's hooks, config and skills, the .agents skills, the repository markers, and placementPaths with the git configuration. */
function codex(discovery: Discovery, git: string[]): Row[] {
  const prefix = "src/harnesses/codex/";
  const c = (name: string) => discovery.constant(prefix, name);
  const layer = text(c("PROJECT_LAYER_DIR"));
  const home = text(c("DEFAULT_HOME_DIR"));
  const underHome = [
    ...texts(c("AGENTS_FILES")),
    text(c("HOOKS_FILE")),
    text(c("CONFIG_FILE")),
    text(c("USER_SKILLS")),
    text(c("INSTALLATION_FILE")),
  ];
  return rows(
    [
      ...texts(c("AGENTS_FILES")),
      `${layer}/${text(c("HOOKS_FILE"))}`,
      `${layer}/${text(c("CONFIG_FILE"))}`,
      text(c("PROJECT_SKILLS")),
      text(c("AGENTS_SKILLS")),
      ...discovery.markers(prefix),
    ],
    [...underHome.map((name) => `${home}/${name}`), text(c("AGENTS_SKILLS")), ...git],
  );
}

/** The vendored discovery's instruction names, candidate entries and configuration names, the repository markers, and placementPaths with the git configuration. */
function opencode(discovery: Discovery): Row[] {
  const prefix = "src/harnesses/opencode/";
  const c = (name: string) => discovery.constant(prefix, name);
  const { instructions, candidates, names } = discovery.opencodeLiterals();
  const config = text(c("CONFIG_DIR"));
  return rows(
    [...instructions, ...candidates, ...discovery.markers(prefix)],
    [
      ...texts(c("HOME_PATHS")),
      ...names.map((name) => `${config}/${name}`),
      text(c("CONFIG_PATH")),
      ...paths(c("GIT_CONFIGURATION_PATHS")),
    ],
  );
}

/** The rule files and folders, the skill roots, the repository config, each AGENTS_DIRS folder's listing files and plug-in folder, the repository markers, and placementPaths. */
function antigravity(discovery: Discovery): Row[] {
  const prefix = "src/harnesses/antigravity/";
  const c = (name: string) => discovery.constant(prefix, name);
  const entries = [
    "PLUGINS_MANIFEST",
    "RULES_MANIFEST",
    "SKILLS_MANIFEST",
    "HOOKS_FILE",
    "MCP_FILE",
    "PLUGINS_DIR",
  ].map((name) => text(c(name)));
  return rows(
    [
      ...texts(c("RULE_FILES")),
      ...texts(c("DOT_AGENTS_RULE_FILES")),
      ...texts(c("SCOPED_RULE_DIRS")),
      ...texts(c("SCOPED_SKILL_ROOTS")),
      text(c("REPOSITORY_CONFIG")),
      ...texts(c("AGENTS_DIRS")).flatMap((folder) => entries.map((entry) => `${folder}/${entry}`)),
      ...discovery.markers(prefix),
    ],
    [...paths(c("HOME_PATHS")), ...paths(c("CONFIG_PATHS"))],
  );
}

function readsOf(discovery: Discovery): Record<Served, Row[]> {
  const git = userGit(discovery);
  return {
    "claude-code": claudeCode(discovery, git),
    codex: codex(discovery, git),
    opencode: opencode(discovery),
    antigravity: antigravity(discovery),
  };
}

const [bundle] = process.argv.slice(2);
if (bundle === undefined) {
  console.error("usage: bun discovery-reads.mts <bundle>");
  process.exit(2);
}
try {
  const discovery = new Discovery(sectionsOf(readFileSync(bundle, "utf8")));
  console.log(JSON.stringify(readsOf(discovery)));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(1);
}
