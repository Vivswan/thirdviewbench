#!/usr/bin/env bun
// A stand-in for packages/gateway/src/harness.mts in the Python tests: one HarnessContext per request
// built from the request itself, no verbatim and no profile build, so the driver's checks and the
// contexts stage run in seconds. The answer's system prompt carries every laid file's text, its
// messages mirror the ATIF file's steps the request names (one message per step, a tool result
// folded into its call's step as a second message, the turn last) with origins by step, so a cut
// trajectory of N steps maps whole. The failures the driver must meet are read off the request's
// turn text:
//   [refuse]        the request is refused as the real worker refuses one: a failure line naming the
//                   request's position, kind refused, exit 1
//   [die]           the run dies before answering: a plain line on stderr, exit 3
//   [die x<k>]      the same for the first k runs that meet the request; the count is kept under
//                   $STAND_IN_COUNTS, one file per marker and turn, across processes
//   [omit step]     the answer names every step but the last, so the map check fails
//   [omit rule]     the laid files' text is left out of the system prompt, so the rule check fails
//   [name home]     the system prompt names this machine's home folder, so the home check fails
//   [inexact]       the profile reads inexact
//   [fail after]    every request is answered, then a failure line naming no request ends the run, exit 1
// A marker sits in the turn text alone, which the real worker would send as the turn; the answer's
// turn carries the text with the marker taken off.

import { readFileSync } from "node:fs";
import { homedir } from "node:os";

import type { HarnessContext, HarnessRequest } from "../../../../gateway/src/harness/request.mts";
import { requestOf } from "../../../../gateway/src/harness/request.mts";
import type { FailureLine } from "../../../../gateway/src/shared/cli.mts";
import { readLines, writeRecord } from "../../../../gateway/src/shared/stream.mts";
import { firing } from "./counts.ts";

/** A dies marker, with the runs it fires for. */
const DIES_MARKER = /\[die(?: x(?<count>\d+))?\]/;

/** Every marker, to take off the turn the answer carries. */
const MARKERS = /\s*\[(?:refuse|die(?: x\d+)?|omit step|omit rule|name home|inexact|fail after)\]/g;

/** The version the stand-in claims for itself and for verbatim: example values, never a release. */
const HARNESS_VERSION = "0.0.0";
const VERBATIM_VERSION = "0.0.0-standin";

/** One step of the ATIF file as the stand-in reads it: its id, its source and its text parts' texts. */
interface Step {
  readonly id: number;
  readonly source: string;
  readonly texts: string[];
  readonly calls: {
    id: string;
    name: string;
    arguments: Record<string, unknown>;
    output: string;
  }[];
}

/** The steps of the ATIF file the request names, by the records' step lines. */
function stepsOf(path: string): Step[] {
  const steps: Step[] = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (line === "") continue;
    const record = JSON.parse(line) as {
      type: string;
      step?: {
        step_id: number;
        source: string;
        content?: { type: string; text?: string }[];
        actions?: {
          action_id: string;
          name: string;
          arguments?: Record<string, unknown>;
          output?: { type: string; text?: string }[];
        }[];
      };
    };
    if (record.type !== "step" || record.step === undefined) continue;
    const step = record.step;
    steps.push({
      id: step.step_id,
      source: step.source,
      texts: (step.content ?? []).flatMap((part) => (part.text === undefined ? [] : [part.text])),
      calls: (step.actions ?? []).map((action) => ({
        id: action.action_id,
        name: action.name,
        arguments: action.arguments ?? {},
        output: (action.output ?? []).map((part) => part.text ?? "").join("\n"),
      })),
    });
  }

  return steps;
}

/** The answer's messages: one per step, a call's result as a message of its own, the turn last. */
function messagesOf(steps: Step[], turn: string): HarnessContext["messages"] {
  const messages: HarnessContext["messages"][number][] = [];
  for (const step of steps) {
    const role = step.source === "agent" ? "assistant" : "user";
    const parts: HarnessContext["messages"][number]["parts"] = step.texts.map((text) => ({
      type: "text",
      text,
    }));
    for (const call of step.calls) {
      parts.push({ type: "tool_call", id: call.id, name: call.name, arguments: call.arguments });
    }
    messages.push({ role, parts, origin: { from: "step", step: step.id } });
    for (const call of step.calls) {
      messages.push({
        role: "user",
        parts: [
          { type: "tool_result", call_id: call.id, parts: [{ type: "text", text: call.output }] },
        ],
        origin: { from: "action", step: step.id, action: call.id },
      });
    }
  }
  messages.push({ role: "user", parts: [{ type: "text", text: turn }], origin: { from: "turn" } });

  return messages;
}

/** The answer for the request, the markers in its turn read for the failures to stage. */
function answerOf(request: HarnessRequest): HarnessContext {
  const turn = request.turn;
  let steps = stepsOf(request.atif);
  if (turn.includes("[omit step]")) steps = steps.slice(0, -1);
  const laid = turn.includes("[omit rule]") ? [] : request.files.map((file) => file.content);
  const home = turn.includes("[name home]") ? [`Working directory: ${homedir()}/work`] : [];
  const prompt = ["You are the stand-in harness.", ...laid, ...home].join("\n\n");

  return {
    harness: { name: request.harness, version: HARNESS_VERSION },
    verbatim: VERBATIM_VERSION,
    profile: { sha256: "0".repeat(64), exact: !turn.includes("[inexact]") },
    system: [{ text: prompt, origin: { from: "prompt" } }],
    tools: [{ type: "function", name: "read_file", parameters: { type: "object" } }],
    messages: messagesOf(steps, turn.replace(MARKERS, "")),
    params: { max_tokens: 1024 },
    map_lines: ["system[0]    the profile's prompt", ...steps.map((step) => `step ${step.id}`)],
    dropped: [],
  };
}

async function main(path: string): Promise<void> {
  const controller = new AbortController();
  let number = 0;
  let failAfter = false;
  for await (const line of readLines(path, controller.signal)) {
    number += 1;
    const request = requestOf(line);
    failAfter ||= request.turn.includes("[fail after]");
    if (firing(DIES_MARKER, request.turn) !== undefined) {
      console.error("the stand-in died before answering");
      process.exit(3);
    }

    if (request.turn.includes("[refuse]")) {
      const report: FailureLine = {
        error: "StandInError: the stand-in refused the cell as asked",
        path,
        kind: "refused",
        request: number,
      };
      console.error(JSON.stringify(report));
      process.exitCode = 1;
      return;
    }

    await writeRecord(answerOf(request));
  }

  if (failAfter) {
    const report: FailureLine = {
      error: "cannot remove what was laid: Permission denied",
      path,
      kind: "refused",
      request: null,
    };
    console.error(JSON.stringify(report));
    process.exitCode = 1;
  }
}

await main(process.argv[2] ?? "-");
