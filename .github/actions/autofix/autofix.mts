// The autofix hook's fixers (action.yml beside this file), run in order over the checkout, then the
// hook's `findings` output: what they could not fix, one line each.
//
// A fixer's verdict comes from its own report. Its exit code alone cannot tell findings from a
// failure. uvx exits 1 when no ruff could be fetched. biome exits 1 on a rejected configuration,
// and again when it processed no file. Both exit 1 on findings too.
//
//   exit 0                                         -> nothing left to report
//   exit 1 and a report of at least one finding    -> findings, and the fix goes on
//   anything else, an empty or missing report too  -> the tool failed: the fix stops there, red
//
// ruff format has no report of what remains. Only its exit 0 passes. A Python syntax error exits 2
// there and stops the fix. The pull request's own gate is red on that file regardless.
//
// ruff's published findings come from a last `ruff check --no-fix` after the format step. The
// format step moves lines, so the fixing pass's own report only decides whether the fix goes on.
// Both passes skip the fleet gate's advisory readability thresholds, RUFF_THRESHOLDS in
// repo-platform's fleet.yml. A pull request green there gets no finding from them.

import { join, relative } from "node:path";
import { setOutput } from "@actions/core";

const ROOT = join(import.meta.dir, "..", "..", "..");
const BIOME = join(ROOT, "node_modules", ".bin", "biome");
const RUFF = "ruff@0.17.2";
const RUFF_THRESHOLDS = "C901,PLR0904,PLR0911,PLR0912,PLR0913,PLR0914,PLR0915,PLR0916,PLR0917";
const RUFF_CHECK = ["--ignore", RUFF_THRESHOLDS, "--output-format", "json", "."];
const FINDINGS_EXIT = 1;

/** How a fixer reports what it left: biome's JSON reporter, ruff's JSON output, or not at all. */
export type Report = "biome" | "ruff" | "none";

/** One fixer: how its verdict is read, whether its findings are published, and its command line. */
export interface Fixer {
  readonly report: Report;
  readonly published: boolean;
  readonly command: readonly string[];
}

/** One fixer's run: its exit code and what it printed, stdout apart from stderr. */
export interface FixerRun {
  readonly fixer: Fixer;
  readonly exit: number;
  readonly stdout: string;
  readonly stderr: string;
}

/** One thing a fixer left: where, the rule, and what it said. */
export interface Finding {
  readonly where: string;
  readonly rule: string;
  readonly message: string;
}

/** What the fixers left: their published findings, or the run of the first fixer that failed. */
export type Outcome = { readonly findings: readonly Finding[] } | { readonly failed: FixerRun };

/** The shape of one diagnostic in biome's JSON report, as far as a finding line reads it. */
interface BiomeDiagnostic {
  readonly category?: string;
  readonly severity?: string;
  readonly message?: unknown;
  readonly location?: { readonly path?: string; readonly start?: { line: number; column: number } };
}

/** The shape of one violation in ruff's JSON output, as far as a finding line reads it. */
interface RuffViolation {
  readonly code: string | null;
  readonly message: string;
  readonly filename: string;
  readonly location: { readonly row: number; readonly column: number };
}

/** biome's check with its safe fixes written, reporting what it left at the lines it leaves. */
export const BIOME_CHECK: Fixer = {
  report: "biome",
  published: true,
  command: ["bun", BIOME, "check", "--write", "--reporter=json", "."],
};

/** ruff's lint with its fixes written. Its report decides the verdict and nothing more. */
export const RUFF_FIX: Fixer = {
  report: "ruff",
  published: false,
  command: ["uvx", RUFF, "check", "--fix", ...RUFF_CHECK],
};

/** ruff's formatter over the lint fixes, reporting nothing. */
export const RUFF_FORMAT: Fixer = {
  report: "none",
  published: false,
  command: ["uvx", RUFF, "format", "."],
};

/** ruff's lint once more, fixing nothing, reporting what is left where the format step left it. */
export const RUFF_REPORT: Fixer = {
  report: "ruff",
  published: true,
  command: ["uvx", RUFF, "check", "--no-fix", ...RUFF_CHECK],
};

/** The hook's fixers, in the order they run. */
const FIXERS: readonly Fixer[] = [BIOME_CHECK, RUFF_FIX, RUFF_FORMAT, RUFF_REPORT];

function parsedJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

/** The error diagnostics of biome's JSON report. Undefined when `stdout` holds no such report. */
function biomeFindings(stdout: string): Finding[] | undefined {
  const report = parsedJson(stdout) as { diagnostics?: BiomeDiagnostic[] } | undefined;
  if (!Array.isArray(report?.diagnostics)) return undefined;

  return report.diagnostics
    .filter((diagnostic) => diagnostic.severity === "error" || diagnostic.severity === "fatal")
    .map((diagnostic) => {
      const { path = "biome", start } = diagnostic.location ?? {};

      return {
        where: start === undefined ? path : `${path}:${start.line}:${start.column}`,
        rule: diagnostic.category ?? "biome",
        message: typeof diagnostic.message === "string" ? diagnostic.message : "",
      };
    });
}

/** The violations of ruff's JSON output. Undefined when `stdout` holds no such output. */
function ruffFindings(stdout: string, cwd: string): Finding[] | undefined {
  const report = parsedJson(stdout);
  if (!Array.isArray(report)) return undefined;

  return (report as RuffViolation[]).map((violation) => {
    const { row, column } = violation.location;

    return {
      where: `${relative(cwd, violation.filename)}:${row}:${column}`,
      rule: violation.code ?? "syntax",
      message: violation.message,
    };
  });
}

/** What `run` reports as left. Undefined when it reports nothing readable. */
function reportedFindings(run: FixerRun, cwd: string): Finding[] | undefined {
  if (run.fixer.report === "biome") return biomeFindings(run.stdout);
  if (run.fixer.report === "ruff") return ruffFindings(run.stdout, cwd);

  return undefined;
}

/** The verdict on `run`: its findings, none for a clean exit, or undefined when the tool failed. */
function verdictOf(run: FixerRun, cwd: string): Finding[] | undefined {
  if (run.exit === 0) return [];
  if (run.exit !== FINDINGS_EXIT) return undefined;

  const findings = reportedFindings(run, cwd);

  return findings === undefined || findings.length === 0 ? undefined : findings;
}

function runFixer(fixer: Fixer, cwd: string): FixerRun {
  const child = Bun.spawnSync([...fixer.command], { cwd, stdout: "pipe", stderr: "pipe" });

  return {
    fixer,
    exit: child.exitCode ?? FINDINGS_EXIT + 1,
    stdout: child.stdout.toString(),
    stderr: child.stderr.toString(),
  };
}

function line(finding: Finding): string {
  return `${finding.where} ${finding.rule} ${finding.message}`;
}

/** The run in the log: its command line, then what it left or printed, then its stderr. */
function echo(run: FixerRun, verdict: readonly Finding[] | undefined): void {
  const left =
    verdict === undefined ? run.stdout : verdict.map((finding) => `${line(finding)}\n`).join("");
  process.stdout.write(`$ ${run.fixer.command.join(" ")}\n${left}${run.stderr}`);
}

/**
 * Run `fixers` in order from `cwd`, each one echoed to this process's stdout.
 *
 * @returns the published findings, or the first run that failed, with the rest not run
 */
export function fix(fixers: readonly Fixer[], cwd: string): Outcome {
  const findings: Finding[] = [];
  for (const fixer of fixers) {
    const run = runFixer(fixer, cwd);
    const verdict = verdictOf(run, cwd);
    echo(run, verdict);

    if (verdict === undefined) return { failed: run };
    if (fixer.published) findings.push(...verdict);
  }

  return { findings };
}

/** Write the hook's `findings` output, one line each, through the runner's own output file. */
export function publish(findings: readonly Finding[]): void {
  setOutput("findings", findings.map(line).join("\n"));
}

function main(): void {
  const outcome = fix(FIXERS, process.cwd());
  if ("failed" in outcome) {
    const { fixer, exit } = outcome.failed;
    console.error(`${fixer.command.join(" ")} exited ${exit}: the fix stops here`);
    process.exit(exit);
  }

  publish(outcome.findings);
}

if (import.meta.main) main();
