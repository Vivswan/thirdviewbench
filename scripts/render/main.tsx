// The render page, one Streamdown reply per page, mounted by the window.render the script calls
// through Playwright. A Mermaid block renders only once scrolled into view and a code block's
// highlight arrives after its text, so render waits for both before it resolves.

import { code } from "@streamdown/code";
import { math } from "@streamdown/math";
import { mermaid } from "@streamdown/mermaid";
import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import type { BundledLanguage } from "shiki";
import { Streamdown } from "streamdown";

import type { Rendered, RenderWindow } from "./window.ts";

const SETTLE_TIMEOUT_MS = 30_000;
const POLL_MS = 50;
const MERMAID_BLOCK = '[data-streamdown="mermaid-block"]';
const CODE_BLOCK = '[data-streamdown="code-block"]';
const LOADING_BLOCK = ".animate-spin";
const TOKEN = 'span[style*="--sdm-c"]';
const CLOSED_DETAILS = "details:not([open])";
const PLUGINS = { code, math, mermaid };
const FONT_SANS = getComputedStyle(document.documentElement).getPropertyValue("--font-sans").trim();
const MERMAID = { config: { deterministicIds: true, fontFamily: FONT_SANS } };
const ROOT = createRoot(document.getElementById("root") as HTMLElement);

function Reply({ text }: { readonly text: string }) {
  return (
    <Streamdown
      mode="static"
      controls={false}
      codeBlockMaxHeight={0}
      tableMaxHeight={0}
      mermaid={MERMAID}
      plugins={PLUGINS}
    >
      {text}
    </Streamdown>
  );
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function nextFrame(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

/** Whether a Mermaid block holds its diagram, or Streamdown's own error box for it. */
function mermaidSettled(block: Element): boolean {
  if (block.querySelector('[role="img"] svg') !== null) return true;

  const lines = [...block.querySelectorAll("p")];
  return lines.some((line) => line.textContent?.startsWith("Mermaid Error") === true);
}

/** Whether a code block fenced with a language shiki knows carries shiki's colours; the fallback's spans say inherit. */
function codeSettled(block: Element): boolean {
  const language = block.querySelector("[data-language]")?.getAttribute("data-language") ?? "";
  if (!code.supportsLanguage(language as BundledLanguage)) return true;
  if ((block.querySelector("code")?.textContent ?? "").trim() === "") return true;

  const tokens = [...block.querySelectorAll<HTMLElement>(TOKEN)];
  return tokens.some((token) => token.style.getPropertyValue("--sdm-c").trim() !== "inherit");
}

/** Whether the block can be scrolled into view at all: one inside a closed details never intersects. */
function visible(block: Element): boolean {
  return block.closest(CLOSED_DETAILS) === null;
}

/** The blocks still to come: a fenced block waiting on its lazy renderer shows Streamdown's spinner first. */
function pending(): Element[] {
  const loading = [...document.querySelectorAll(LOADING_BLOCK)];
  const diagrams = [...document.querySelectorAll(MERMAID_BLOCK)].filter((b) => !mermaidSettled(b));
  const codes = [...document.querySelectorAll(CODE_BLOCK)].filter((b) => !codeSettled(b));
  return [...loading, ...diagrams, ...codes].filter(visible);
}

/** Scroll each unsettled block into view in turn until none is left or the deadline passes. Returns the blocks still rendering at the deadline, none once all settled. */
async function settle(): Promise<number> {
  const deadline = Date.now() + SETTLE_TIMEOUT_MS;

  for (let left = pending(); left.length > 0; left = pending()) {
    if (Date.now() > deadline) return left.length;

    left[0]?.scrollIntoView();
    await sleep(POLL_MS);
  }

  await document.fonts.ready;
  await nextFrame();
  await nextFrame();
  return 0;
}

(globalThis as RenderWindow).render = async (text: string): Promise<Rendered> => {
  flushSync(() => ROOT.render(<Reply text={text} />));
  const unsettled = await settle();
  window.scrollTo(0, 0);
  if (unsettled > 0) return { settled: false, pending: unsettled };

  return { settled: true };
};
