// The command line the scripts share: commander, with the flags spelled out in the usage line,
// the help wrapped to the repository's line width whatever the terminal, a usage error exiting 2 and
// naming the next step, the one optional positional with stdin as its default, a flag refusing a flag
// in place of its value, and the footer sections commander has none of its own for (the records
// contract, the exits), set as its own sections are.

import {
  Argument,
  Command,
  type CommanderError,
  type ErrorOptions,
  Help,
  InvalidArgumentError,
  Option,
  type ParseOptions,
} from "commander";
import type { FromSchema } from "json-schema-to-ts";

import type { failureLineSchema } from "../../generated/failure_line.schema.ts";

/** The command failed, and said so in one JSON line on stderr. */
export const EXIT_FAILED = 1;

/** The command line, or the environment the command needs, was wrong, and stderr says what. */
const EXIT_USAGE = 2;

/** The repository's line width, biome.local.jsonc's, which the help fits whatever the terminal. */
const HELP_WIDTH = 100;

/** The input's default, as the help describes it. */
const STDIN = 'stdin, recorded as path "-"';

/** The line after a usage error of commander's own. */
const NEXT_HELP = "next: rerun with --help";

/** The help flags, as command() registers them, which the argv screen knows beside the script's own options. */
const HELP_FLAGS = ["-h", "--help"];

/** The part of commander's invalid-argument line that quotes the value, cut by error(). */
const INVALID_VALUE = / argument '.*' is invalid\.\s*/s;

/** What commander puts before the usage, which its first line shares the width with. */
const USAGE_PREFIX = "Usage: ";

/** A flag's whole number, as digits alone, since Number() would take a sign, an exponent or a hex form. Digits enough to read as Infinity are refused after Number(). */
const WHOLE_NUMBER = /^\d+$/;

/** The one JSON line on stderr at EXIT_FAILED, the shape generated/failure_line.schema.ts declares. The naming fields the schema defaults are kept optional here, so a worker writes the ones it has. */
export type FailureLine = FromSchema<
  typeof failureLineSchema,
  { keepDefaultedPropertiesOptional: true }
>;

/** One property as the generated modules declare it: its const, when it declares one, among whatever else JSON Schema puts there. */
interface Property {
  readonly [keyword: string]: unknown;
  readonly const?: unknown;
}

/** A schema as the generated modules declare one: its properties by name. */
export interface Declared {
  readonly properties: Readonly<Record<string, Property | undefined>>;
}

/** A section's items, each term to its description. JavaScript lists an integer key such as an exit code in numeric order, so the exits stay sorted. */
type Items = Readonly<Record<string, string>>;

/** The footer: each heading, written as commander writes its own ("Exits:"), over its items. */
type Footer = Readonly<Record<string, Items>>;

/** The window flag, as commander hands it over: the requests handled at once. */
export interface WindowFlag {
  readonly window: number;
}

/** What a script's help says beyond its flags. */
export interface HelpText {
  /** The paragraph under the usage line. */
  readonly description: string;

  /** The one optional positional, the input file: its name in the usage, and what it holds. */
  readonly input: readonly [name: string, description: string];

  /** The sections after commander's own: the records contract, the exits. */
  readonly footer: Footer;
}

/** Commander's exit at this repository's codes: it exits 1 for a usage error of its own. */
function exit(error: CommanderError): never {
  process.exit(error.exitCode === 0 ? 0 : EXIT_USAGE);
}

/** Whether commander itself reads `value` as a value, by its own grammar on a command with no flags: a negative number is one, a lone dash too, anything flag-shaped is not. */
function isValue(value: string): boolean {
  return new Command().parseOptions([value]).operands.length === 1;
}

/**
 * A token typed as a flag, split into its flag part and the value attached to it when there is
 * one: a double-dash token at its equals sign, a single-dash token after its first two characters
 * with an equals sign dropped, so a value glued to either is never printed.
 */
function dashed(token: string): { flag: string; inline: string | undefined } {
  if (token.startsWith("--")) {
    const at = token.indexOf("=");
    if (at < 0) return { flag: token, inline: undefined };

    return { flag: token.slice(0, at), inline: token.slice(at + 1) };
  }

  const rest = token.slice(2);
  if (rest === "") return { flag: token, inline: undefined };

  return { flag: token.slice(0, 2), inline: rest.startsWith("=") ? rest.slice(1) : rest };
}

/** How many operands the command takes: one per declared argument, without bound past a variadic one. */
function operandsAllowed(command: Command): number {
  let allowed = 0;
  for (const argument of command.registeredArguments) {
    if (argument.variadic) return Number.POSITIVE_INFINITY;
    allowed += 1;
  }

  return allowed;
}

/** Refuse a flag-shaped token where `option`'s value should be, the token itself unprinted: it may be a key typed after the wrong flag. */
function flagForValue(command: Command, option: Option): never {
  command.error(`error: option '${option.flags}' argument looks like a flag, not a value`, {
    code: "commander.invalidArgument",
  });
}

/** The arguments as the user typed them: `argv` whole under `from: "user"`, else past the runtime and the script, as commander reads process.argv. */
function userArgs(
  argv: readonly string[] | undefined,
  options: ParseOptions | undefined,
): string[] {
  const given = [...(argv ?? process.argv)];

  return options?.from === "user" ? given : given.slice(2);
}

/** The command's options by every flag that names one, long and short. */
function optionsByFlag(command: Command): Map<string, Option> {
  const options = new Map<string, Option>();
  for (const option of command.options) {
    if (option.long !== undefined) options.set(option.long, option);
    if (option.short !== undefined) options.set(option.short, option);
  }

  return options;
}

/**
 * What one token typed as a flag comes to: the option whose value is the next token, or undefined
 * when the token is whole on its own. A token naming no option is refused by its flag part alone,
 * its value never printed, since the value may be a key typed after a flag the script does not
 * have; a value after an equals sign that looks like a flag, or one on an option that takes none,
 * is refused by the option alone.
 */
function screenedFlag(
  command: Command,
  options: ReadonlyMap<string, Option>,
  token: string,
): Option | undefined {
  const { flag, inline } = dashed(token);
  if (HELP_FLAGS.includes(flag)) {
    if (inline !== undefined) {
      command.error(`error: option '${HELP_FLAGS.join(", ")}' takes no value`, {
        code: "commander.invalidArgument",
      });
    }

    return undefined;
  }

  const option = options.get(flag);
  if (option === undefined) {
    command.error(`error: unrecognized flag ${flag}, its value not shown`, {
      code: "commander.unknownOption",
    });
  }

  const takesValue = option.required || option.optional;
  if (inline === undefined) return takesValue ? option : undefined;

  if (!takesValue) {
    command.error(`error: option '${option.flags}' takes no value`, {
      code: "commander.invalidArgument",
    });
  }
  if (!isValue(inline)) flagForValue(command, option);

  return undefined;
}

/** Refuse more operands than the command takes, by their count alone: commander's own line would list them, and one may be a key typed after a stray --. */
function operandsScreened(command: Command, operands: number): void {
  if (operands <= operandsAllowed(command)) return;

  command.error(`error: too many arguments, ${operands} value(s) not shown`, {
    code: "commander.excessArguments",
  });
}

/**
 * Screen `argv` before commander reads a token of it: each token typed as a flag through
 * screenedFlag, a flag-shaped token where an option's value should be refused by the option
 * alone, everything after a lone -- an operand, as commander reads it, and more operands than the
 * command takes refused by their count.
 */
function screened(command: Command, argv: readonly string[]): void {
  const options = optionsByFlag(command);
  let valued: Option | undefined;
  let operands = 0;
  let rest = false;
  for (const token of argv) {
    if (rest || token === "--") {
      operands += rest ? 1 : 0;
      rest = true;
      continue;
    }

    if (valued !== undefined) {
      if (!isValue(token)) flagForValue(command, valued);
      valued = undefined;
      continue;
    }

    if (isValue(token)) {
      operands += 1;
      continue;
    }

    valued = screenedFlag(command, options, token);
  }

  operandsScreened(command, operands);
}

/** The flag as the usage line shows it: its long form, or its short one when that is all it has, with its value term, bracketed unless mandatory. */
function usageFlag(option: Option): string {
  const name = option.long ?? option.short ?? option.flags;
  const term = option.flags.match(/[<[].*$/)?.[0];
  const shown = term === undefined ? name : `${name} ${term}`;

  return option.mandatory ? shown : `[${shown}]`;
}

function itemLines(helper: Help, items: Items): string[] {
  const entries = Object.entries(items);
  const termWidth = Math.max(...entries.map(([term]) => term.length));

  return entries.map(([term, description]) =>
    helper.formatItem(term, termWidth, description, helper),
  );
}

/** The usage's parts joined by spaces over lines within the help's width, broken at a part, each line after the first aligned under the first, since commander never wraps the usage itself. */
function wrappedUsage(parts: readonly string[]): string {
  const budget = HELP_WIDTH - USAGE_PREFIX.length;
  const lines: string[] = [];
  let line = "";
  for (const part of parts) {
    if (line !== "" && `${line} ${part}`.length > budget) {
      lines.push(line);
      line = part;
      continue;
    }

    line = line === "" ? part : `${line} ${part}`;
  }
  lines.push(line);

  return lines.join(`\n${" ".repeat(USAGE_PREFIX.length)}`);
}

/** Commander's help with the flags spelled out in the usage line, and the footer after its own sections, through the same helper and so at the same width. */
class ScriptHelp extends Help {
  readonly footer: Footer;

  constructor(footer: Footer) {
    super();
    this.footer = footer;
  }

  override commandUsage(cmd: Command): string {
    const flags = cmd.options.map(usageFlag);
    const args = cmd.registeredArguments.map((arg) =>
      arg.required ? `<${arg.name()}>` : `[${arg.name()}]`,
    );

    return wrappedUsage([cmd.name(), ...flags, ...args].filter((part) => part !== ""));
  }

  override formatHelp(cmd: Command, helper: Help): string {
    const footer = Object.entries(this.footer).flatMap(([heading, items]) =>
      helper.formatItemList(heading, itemLines(helper, items), helper),
    );

    return [super.formatHelp(cmd, helper), ...footer].join("\n");
  }
}

/** A script's command: argv is screened before commander reads it, so no refusal of commander's own prints a value, and its help is ScriptHelp's. */
class ScriptCommand extends Command {
  readonly footer: Footer;

  constructor(footer: Footer) {
    super();
    this.footer = footer;
  }

  override parse(argv?: readonly string[], options?: ParseOptions): this {
    screened(this, userArgs(argv, options));
    return super.parse(argv, options);
  }

  override parseAsync(argv?: readonly string[], options?: ParseOptions): Promise<this> {
    screened(this, userArgs(argv, options));
    return super.parseAsync(argv, options);
  }

  // Commander's invalid-argument line quotes the value; the flag and the rule say enough, and the value may be a key.
  override error(message: string, errorOptions?: ErrorOptions): never {
    const rendered =
      errorOptions?.code === "commander.invalidArgument"
        ? message.replace(INVALID_VALUE, " argument is invalid: ")
        : message;

    return super.error(rendered, errorOptions);
  }

  override createHelp(): Help {
    return Object.assign(new ScriptHelp(this.footer), this.configureHelp());
  }
}

/** A whole number, one or more, for a flag; anything else is refused as commander refuses an invalid argument. */
function atLeastOne(text: string): number {
  const digits = text.trim();
  if (!WHOLE_NUMBER.test(digits) || !Number.isFinite(Number(digits)) || Number(digits) < 1) {
    throw new InvalidArgumentError("a whole number, one or more");
  }

  return Number(digits);
}

/** `program` with the window flag every worker takes: how many requests it handles at once, one unless told more, the records in request order either way. */
export function withWindowOption(program: Command): Command {
  return program.addOption(
    new Option(
      "--window <n>",
      "the requests handled at once, each a call or a browser context of its own, the records " +
        "written in request order",
    )
      .argParser(atLeastOne)
      .default(1),
  );
}

/**
 * The const `schema.properties[field]` declares, read once at startup. A schema declaring none,
 * generated/ behind its contract, ends the worker on one FailureLine at EXIT_FAILED: the module its
 * path, the schema and field its error, and no request, so the audit reads the worker's own failure.
 * @param module - the generated module's path from the repository root, for the line
 * @param name - the schema's export name, for the line
 * @param schema - the schema as the module exports it
 * @param field - the property whose const is read
 * @returns the const, typed as the schema declares it, so a reader needs no cast
 */
export function declaredConst<
  const Schema extends Declared,
  Field extends string & keyof Schema["properties"],
>(
  module: string,
  name: string,
  schema: Schema,
  field: Field,
): NonNullable<Schema["properties"][Field]>["const"] {
  const value = schema.properties[field]?.const;
  if (value !== undefined) return value as NonNullable<Schema["properties"][Field]>["const"];

  const line: FailureLine = {
    error: `${name} declares no ${field} const: packages/gateway/generated/ is behind packages/bench/src/thirdviewbench/contracts, run bun run bootstrap`,
    path: module,
    kind: "refused",
  };
  console.error(JSON.stringify(line));
  process.exit(EXIT_FAILED);
}

/**
 * The script's command, named after the script file by commander, with the flags left to the script.
 *
 * @returns the command: -h, --help prints the help and exits 0, the input defaults to "-", and a usage error exits 2 naming the next step
 */
export function command(help: HelpText): Command {
  const [name, description] = help.input;

  return new ScriptCommand(help.footer)
    .description(help.description)
    .addArgument(new Argument(`[${name}]`, description).default("-", STDIN))
    .helpOption(HELP_FLAGS.join(", "), "")
    .configureHelp({ helpWidth: HELP_WIDTH })
    .showHelpAfterError(NEXT_HELP)
    .exitOverride(exit);
}
