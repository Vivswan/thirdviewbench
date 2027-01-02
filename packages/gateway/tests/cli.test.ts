// The command line the scripts share, run as a reader of --help and the Python side will run
// it: the help's usage line, flags and exits in lines the repository's width allows whatever the
// terminal, the usage exits commander would otherwise take at code 1, and commander's own contract
// kept for the options the scripts do not use today. A script's own flags are pinned in its file.

import { expect, setDefaultTimeout, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import type { Command, Option } from "commander";
import { SPAWN_BUDGET_MS } from "../../../tests/helpers/budget.ts";
import { scratch } from "../../../tests/helpers/scratch.ts";
import { turnSchema } from "../generated/sessions.schema.ts";
import { command, declaredConst, type HelpText } from "../src/shared/cli.mts";
import { run } from "./helpers/cli.ts";

setDefaultTimeout(SPAWN_BUDGET_MS);

const ROOT = join(import.meta.dir, "..");
const NEXT = "next: rerun with --help\n";
const WIDE_TERMINAL = 200;

/** A value that must appear nowhere on stderr or stdout: a key typed where a flag's value goes. */
const PLANTED = "planted-raw-key";

const UNRECOGNIZED = "error: unrecognized flag --api-key, its value not shown\n";
const LOOKS_LIKE_A_FLAG = (flags: string): string =>
  `error: option '${flags}' argument looks like a flag, not a value\n`;

const LEAK_CASES: readonly { name: string; args: readonly string[]; stderr: string }[] = [
  { name: "--api-key with the key after it", args: ["--api-key", PLANTED], stderr: UNRECOGNIZED },
  { name: "--api-key=key as one token", args: [`--api-key=${PLANTED}`], stderr: UNRECOGNIZED },
  {
    name: "--api-key with a dash-led key after it",
    args: ["--api-key", `-${PLANTED}`],
    stderr: UNRECOGNIZED,
  },
  {
    name: "-x=key, a single dash",
    args: [`-x=${PLANTED}`],
    stderr: "error: unrecognized flag -x, its value not shown\n",
  },
  {
    name: "--out=-key",
    args: [`--out=-${PLANTED}`],
    stderr: LOOKS_LIKE_A_FLAG("--out <dir>"),
  },
  {
    name: "--window=-key",
    args: [`--window=-${PLANTED}`],
    stderr: LOOKS_LIKE_A_FLAG("--window <n>"),
  },
  {
    name: "--out with no value, --api-key=key after it",
    args: ["--out", `--api-key=${PLANTED}`],
    stderr: LOOKS_LIKE_A_FLAG("--out <dir>"),
  },
  {
    name: "-xkey glued to a single dash",
    args: [`-x${PLANTED}`],
    stderr: "error: unrecognized flag -x, its value not shown\n",
  },
  {
    name: "--help=key",
    args: [`--help=${PLANTED}`],
    stderr: "error: option '-h, --help' takes no value\n",
  },
  {
    name: "-h=key",
    args: [`-h=${PLANTED}`],
    stderr: "error: option '-h, --help' takes no value\n",
  },
  {
    name: "--window with the key as its value",
    args: ["--window", PLANTED],
    stderr: "error: option '--window <n>' argument is invalid: a whole number, one or more\n",
  },
  {
    name: "--window= with nothing after it",
    args: ["--window="],
    stderr: "error: option '--window <n>' argument is invalid: a whole number, one or more\n",
  },
  {
    name: "the key after a bare --, beside a flag",
    args: ["--", "--api-key", PLANTED],
    stderr: "error: too many arguments, 2 value(s) not shown\n",
  },
];

// The repository's own biome layer sits at the checkout root, two levels above the member.
const LINE_WIDTH = (
  Bun.JSONC.parse(readFileSync(join(ROOT, "..", "..", "biome.local.jsonc"), "utf8")) as {
    formatter: { lineWidth: number };
  }
).formatter.lineWidth;

const WORDS = "one word after another ".repeat(12).trim();
const LONG_HELP: HelpText = {
  description: WORDS,
  input: ["input.jsonl", WORDS],
  footer: { "Exits:": { 0: "fine", 1: WORDS, 2: "usage" } },
};
const BARE_HELP: HelpText = { ...LONG_HELP, footer: {} };

/** One script's command line, as the shared tests drive it. */
interface Script {
  /** The script's path from the gateway member's root. */
  readonly script: string;

  /** The line its help opens with. */
  readonly usage: string;

  /** What its help must list as items, as the help spells them: the flags. */
  readonly terms: readonly string[];

  /** What gets a run past its required flags. */
  readonly required: readonly string[];

  /** A flag that takes a value, as the help spells it, to be given a flag or nothing instead. */
  readonly valued?: string;
}

/** One command line every script refuses alike. */
interface UsageCase {
  readonly name: string;
  readonly args: readonly string[];
  readonly stderr: string;
}

const SCRIPTS: readonly Script[] = [
  {
    script: "src/sessions.mts",
    usage:
      "Usage: sessions --log-format <name> [--relay-patterns <file>] [--tail] [--survey] [requests.jsonl]",
    terms: ["--log-format <name>", "--relay-patterns <file>", "--tail", "--survey"],
    required: ["--log-format", "claude-code"],
    valued: "--log-format <name>",
  },
  {
    script: "src/render.mts",
    usage: "Usage: render --out <dir> [--force] [--window <n>] [requests.jsonl]",
    terms: ["--out <dir>", "--force", "--window <n>"],
    required: ["--out", "out"],
    valued: "--out <dir>",
  },
];

/** The usage errors every script refuses alike, each with the flags that get the run past its own. */
function usageCases({ required, valued }: Script): UsageCase[] {
  const cases: UsageCase[] = [
    {
      name: "an unknown flag",
      args: [...required, "--bogus"],
      stderr: "error: unrecognized flag --bogus, its value not shown\n",
    },
    {
      name: "a second positional",
      args: [...required, "one.jsonl", "two.jsonl"],
      stderr: "error: too many arguments, 2 value(s) not shown\n",
    },
  ];
  if (valued === undefined) return cases;

  const [flag = valued] = valued.split(" ");
  cases.push(
    {
      name: "a flag without its value",
      args: [...required, flag],
      stderr: `error: option '${valued}' argument missing\n`,
    },
    {
      name: "a flag where its value should be, --help included",
      args: [...required, flag, "--help"],
      stderr: `error: option '${valued}' argument looks like a flag, not a value\n`,
    },
  );
  return cases;
}

/** A command from the shared module whose usage exit throws, commander's own override, and whose stderr is dropped, so a parse can run in this process. */
function parsing(help: HelpText): Command {
  return command(help)
    .exitOverride()
    .configureOutput({ writeErr: () => undefined });
}

/** The help `program` prints on a 200-column terminal, as commander writes it. */
function helpOf(program: Command): string {
  const written: string[] = [];
  program
    .configureOutput({
      writeOut: (text) => {
        written.push(text);
      },
      getOutHelpWidth: () => WIDE_TERMINAL,
    })
    .outputHelp();

  return written.join("");
}

function longestLine(text: string): number {
  return Math.max(...text.split("\n").map((line) => line.length));
}

test("a wider or narrower help would pass silently, in the body or in the footer: on a 200-column terminal each part's longest line is exactly the repository's width", () => {
  const help = helpOf(command(LONG_HELP));
  const footerAt = help.indexOf("\nExits:\n");

  expect(footerAt).toBeGreaterThan(0);
  expect(longestLine(help.slice(0, footerAt))).toBe(LINE_WIDTH);
  expect(longestLine(help.slice(footerAt))).toBe(LINE_WIDTH);
});

test("an empty footer leaves commander's help as it is: one trailing newline and no blank line after it", () => {
  const help = helpOf(command(BARE_HELP));

  expect(help).toEndWith("\n");
  expect(help).not.toEndWith("\n\n");
});

test("a short alias would reach the usage line verbatim: each flag shows by its long form with its value term, and a command without a name yet shows none", () => {
  const help = helpOf(
    command(BARE_HELP).option("-a, --alpha <v>", "").requiredOption("-r, --req <v>", ""),
  );

  expect(help.split("\n")[0]).toBe("Usage: [--alpha <v>] --req <v> [input.jsonl]");
});

test("a usage line past the width would pass silently where the body is wrapped: it breaks at a flag, each line within the width and the rest aligned under the first", () => {
  let program = command(BARE_HELP);
  for (const letter of ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]) {
    program = program.option(`--${letter}-is-a-long-flag <value>`, "");
  }

  expect(helpOf(program).split("\n").slice(0, 4)).toEqual([
    "Usage: [--alpha-is-a-long-flag <value>] [--beta-is-a-long-flag <value>]",
    "       [--gamma-is-a-long-flag <value>] [--delta-is-a-long-flag <value>]",
    "       [--epsilon-is-a-long-flag <value>] [--zeta-is-a-long-flag <value>] [input.jsonl]",
    "",
  ]);
});

test("a declared parser would lose the dash refusal, or the refusal a negative number: --count <n> with Number refuses --bogus, parses 5 and keeps -5", () => {
  const counted = (): Command => parsing(BARE_HELP).option("--count <n>", "", Number);

  expect(() => counted().parse(["--count", "--bogus"], { from: "user" })).toThrow(
    "error: option '--count <n>' argument looks like a flag, not a value",
  );
  expect(counted().parse(["--count", "5"], { from: "user" }).opts()).toEqual({ count: 5 });
  expect(counted().parse(["--count=-5"], { from: "user" }).opts()).toEqual({ count: -5 });
});

test("a wrapper around a declared parser would call it without its receiver: a parser reading this.name() still gets the option, as under commander", () => {
  const named = parsing(BARE_HELP).option("--name <v>", "", function (this: Option, v: string) {
    return `${this.name()}=${v}`;
  });

  expect(named.parse(["--name", "foo"], { from: "user" }).opts()).toEqual({ name: "name=foo" });
});

test("a parser set for the dash refusal would make commander skip its own gathering: a variadic --tag <v...> gathers a b over its default, keeps the default alone, and refuses --bogus", () => {
  const tagged = (): Command => parsing(BARE_HELP).option("--tag <v...>", "", ["z"]);

  expect(tagged().parse(["--tag", "a", "b"], { from: "user" }).opts()).toEqual({ tag: ["a", "b"] });
  expect(tagged().parse([], { from: "user" }).opts()).toEqual({ tag: ["z"] });
  expect(() => tagged().parse(["--tag", "--bogus"], { from: "user" })).toThrow(
    "error: option '--tag <v...>' argument looks like a flag, not a value",
  );
});

for (const { script, usage, terms } of SCRIPTS) {
  test(`the README's promise drifts silently: ${script} --help and -h alike open with the usage line, list the flags, the variables and the exits within the repository's width, and exit 0`, async () => {
    const help = await run(script, ["--help"]);

    expect(await run(script, ["-h"])).toEqual(help);
    expect(help).toMatchObject({ exitCode: 0, stderr: "" });
    expect(help.stdout.split("\n")[0]).toBe(usage);
    for (const term of [...terms, "-h, --help"]) expect(help.stdout).toContain(`\n  ${term}`);
    expect(help.stdout).toMatch(/\nExits:\n {2}0 {2}\S.*\n {2}1 {2}\S[\s\S]*\n {2}2 {2}\S/);
    expect(help.stdout).toEndWith("\n");
    expect(help.stdout).not.toEndWith("\n\n");
    expect(longestLine(help.stdout)).toBeLessThanOrEqual(LINE_WIDTH);
  });
}

for (const script of SCRIPTS) {
  for (const { name, args, stderr } of usageCases(script)) {
    test(`a usage error exits 2 where commander would exit 1, with the problem and the next step on stderr and nothing created: ${script.script}, ${name}`, async () => {
      using own = scratch("cli");

      expect(await run(script.script, args, { cwd: own.path })).toEqual({
        exitCode: 2,
        stdout: "",
        stderr: stderr + NEXT,
      });
      expect(readdirSync(own.path)).toEqual([]);
    });
  }
}

for (const script of SCRIPTS.filter(({ terms }) => terms.includes("--window <n>"))) {
  for (const { name, args, stderr } of LEAK_CASES) {
    test(`a key typed where a flag's value goes is refused without showing it, in every form commander could echo: ${script.script}, ${name}`, async () => {
      const result = await run(script.script, [...script.required, ...args]);

      expect({ ...result, leaked: `${result.stdout}${result.stderr}`.includes(PLANTED) }).toEqual({
        exitCode: 2,
        stdout: "",
        stderr: stderr + NEXT,
        leaked: false,
      });
    });
  }
}

// The line a worker ends on when its schema declares no field it reads, as the stale stand-in writes it through the shared read.
function behindLine(name: string, field: string, module: string): Record<string, string> {
  return {
    error: `${name} declares no ${field} const: packages/gateway/generated/ is behind packages/bench/src/thirdviewbench/contracts, run bun run bootstrap`,
    path: module,
    kind: "refused",
  };
}

test("a schema const is read as the contract declares it, and a schema declaring none ends the worker before any request with one line naming the module, the schema and the field", async () => {
  // The literal type comes back narrowed, pinned here at compile time, so a reader of the const needs no cast.
  const rule = declaredConst(
    "packages/gateway/generated/sessions.schema.ts",
    "turnSchema",
    turnSchema,
    "reader_rule",
  ) satisfies typeof turnSchema.properties.reader_rule.const;

  expect(rule).toBe(turnSchema.properties.reader_rule.const);

  const sessions = await run("tests/helpers/workers/stale.mts", [], {
    stdin: '{"path": "none.jsonl"}\n',
  });
  const render = await run("tests/helpers/workers/stale.mts", ["--out", "out"], {
    env: {
      ...process.env,
      STAND_IN_STALE: "packages/gateway/generated/render.schema.ts renderRequestSchema text",
    },
  });

  expect([sessions.exitCode, sessions.stdout, JSON.parse(sessions.stderr)]).toEqual([
    1,
    "",
    behindLine("turnSchema", "reader_rule", "packages/gateway/generated/sessions.schema.ts"),
  ]);
  expect([render.exitCode, render.stdout, JSON.parse(render.stderr)]).toEqual([
    1,
    "",
    behindLine("renderRequestSchema", "text", "packages/gateway/generated/render.schema.ts"),
  ]);
});
