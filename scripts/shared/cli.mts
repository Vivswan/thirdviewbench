// The command line the scripts share: commander, with the flags spelled out in the usage line,
// the help wrapped to the repository's line width whatever the terminal, a usage error exiting 2 and
// naming the next step, the one optional positional with stdin as its default, a flag refusing a flag
// in place of its value, and the footer sections commander has none of its own for (the records
// contract, the exits), set as its own sections are.

import {
  Argument,
  Command,
  type CommanderError,
  Help,
  InvalidArgumentError,
  Option,
} from "commander";
import type { FromSchema } from "json-schema-to-ts";

import type { failureLineSchema } from "../../generated/failure_line.schema.ts";

import { DEFAULT_POLICY, type Policy } from "./retry.ts";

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

/** What commander puts before the usage, which its first line shares the width with. */
const USAGE_PREFIX = "Usage: ";

/** A flag's whole number, as digits alone, since Number() would take a sign, an exponent or a hex form. Digits enough to read as Infinity are refused after Number(). */
const WHOLE_NUMBER = /^\d+$/;

/** A flag's seconds, as digits with an optional decimal part, for the same reason. */
const SECONDS = /^\d+(?:\.\d+)?$/;

/** The one JSON line on stderr at EXIT_FAILED, the shape generated/failure_line.schema.ts declares. The naming fields the schema defaults are kept optional here, so a worker writes the ones it has. */
export type FailureLine = FromSchema<
  typeof failureLineSchema,
  { keepDefaultedPropertiesOptional: true }
>;

/** A section's items, each term to its description. JavaScript lists an integer key such as an exit code in numeric order, so the exits stay sorted. */
type Items = Readonly<Record<string, string>>;

/** The footer: each heading, written as commander writes its own ("Exits:"), over its items. */
type Footer = Readonly<Record<string, Items>>;

/** The three flags of the retry policy, as commander hands them over: the calls after the first, and the base and the cap of the sleeps in seconds. */
export interface RetryFlags {
  readonly retries: number;
  readonly backoff: number;
  readonly backoffCap: number;
}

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

/** Refuse a flag in place of `option`'s value as commander refuses an invalid value, before any parser of the option's own sees it: commander reads the next token whatever it is. */
function refuseFlag(command: Command, option: Option, value: unknown): void {
  if (typeof value !== "string" || isValue(value)) return;

  command.error(
    `error: option '${option.flags}' argument '${value}' is invalid. a flag, not a value`,
    {
      code: "commander.invalidArgument",
    },
  );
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

/** A script's command: a flag that takes a value refuses a flag in its place, and its help is ScriptHelp's. */
class ScriptCommand extends Command {
  readonly footer: Footer;

  constructor(footer: Footer) {
    super();
    this.footer = footer;
  }

  // Listeners run in registration order, so this one sees the raw value before commander's own
  // parses or gathers it, with the declared parser, its receiver and the defaults left to commander.
  // It covers the command line, the one source the scripts declare: a value from an env-backed
  // option arrives on `optionEnv:<name>` instead and would need a listener of its own.
  override addOption(option: Option): this {
    if (option.required || option.optional) {
      this.on(`option:${option.name()}`, (value: unknown) => refuseFlag(this, option, value));
    }

    return super.addOption(option);
  }

  override createHelp(): Help {
    return Object.assign(new ScriptHelp(this.footer), this.configureHelp());
  }
}

/** A whole number, zero or more, for a flag; anything else is refused as commander refuses an invalid argument. */
function wholeNumber(text: string): number {
  const digits = text.trim();
  if (!WHOLE_NUMBER.test(digits) || !Number.isFinite(Number(digits))) {
    throw new InvalidArgumentError("a whole number, zero or more");
  }

  return Number(digits);
}

/** A whole number, one or more, for a flag; anything else is refused as commander refuses an invalid argument. */
function atLeastOne(text: string): number {
  const digits = text.trim();
  if (!WHOLE_NUMBER.test(digits) || !Number.isFinite(Number(digits)) || Number(digits) < 1) {
    throw new InvalidArgumentError("a whole number, one or more");
  }

  return Number(digits);
}

/** A number of seconds, zero or more, decimals allowed, for a flag; anything else is refused as commander refuses an invalid argument. */
function seconds(text: string): number {
  const figure = text.trim();
  if (!SECONDS.test(figure) || !Number.isFinite(Number(figure))) {
    throw new InvalidArgumentError("a number of seconds, zero or more");
  }

  return Number(figure);
}

/** The policy the three flags name, the seconds made whole milliseconds once, so a route's retry-after-ms equal to a decimal cap stays within it. */
export function policyOf(flags: RetryFlags): Policy {
  return {
    retries: flags.retries,
    backoffMs: Math.round(flags.backoff * 1000),
    capMs: Math.round(flags.backoffCap * 1000),
  };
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

/** `program` with the three retry flags every worker that posts to the gateway takes, their defaults the owner's numbers. */
export function withRetryOptions(program: Command): Command {
  return program
    .addOption(
      new Option(
        "--retries <n>",
        "the calls after the first on a 429, 408, 5xx, connection or timeout failure",
      )
        .argParser(wholeNumber)
        .default(DEFAULT_POLICY.retries),
    )
    .addOption(
      new Option(
        "--backoff <seconds>",
        "the first sleep's window, doubled per attempt, each sleep a random share of it unless the " +
          "route sends Retry-After",
      )
        .argParser(seconds)
        .default(DEFAULT_POLICY.backoffMs / 1000),
    )
    .addOption(
      new Option(
        "--backoff-cap <seconds>",
        "the cap on any one sleep. A Retry-After past it is a budget hold, recorded with hold set " +
          "for the caller to wait out",
      )
        .argParser(seconds)
        .default(DEFAULT_POLICY.capMs / 1000),
    );
}

/**
 * Refuse before any output: the problem, then the step that fixes it, at the usage exit.
 *
 * @param next - what to do before rerunning
 */
export function refuse(command: Command, problem: string, next: string): never {
  command.showHelpAfterError(`next: ${next}`);
  command.error(`error: ${problem}`, { exitCode: EXIT_USAGE });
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
    .helpOption("-h, --help", "")
    .configureHelp({ helpWidth: HELP_WIDTH })
    .showHelpAfterError(NEXT_HELP)
    .exitOverride(exit);
}
