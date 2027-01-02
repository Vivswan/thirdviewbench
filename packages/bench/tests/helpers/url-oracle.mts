#!/usr/bin/env bun
// The URL oracle: what the render worker's Chromium, the browser the bootstrap installs, parses a
// text as. Each input goes through `new URL(text)` on a blank page; no page is loaded and nothing
// reaches the network. The input is a JSON array of strings on stdin; the output is the browser's
// name and version on a `#` line, then one JSON line per input in order, {"text", "href",
// "hostname"} where the constructor read a URL and {"text", "throws": <its message>} where it threw.
// The oracle table's Chromium columns (tests/test_pack_oracle.py, ORACLE) are copied from this output by
// hand; its docstring gives the command that feeds the table's candidates in.

import { chromium } from "playwright";

/** One input's reading: the browser's href and hostname, or the constructor's message. */
type Reading =
  | { readonly text: string; readonly href: string; readonly hostname: string }
  | { readonly text: string; readonly throws: string };

/** `new URL(text)` for each text, run inside the page so the browser's own parser answers. */
function readAll(texts: readonly string[]): Reading[] {
  return texts.map((text) => {
    try {
      const url = new URL(text);
      return { text, href: url.href, hostname: url.hostname };
    } catch (error) {
      return { text, throws: String(error) };
    }
  });
}

const inputs: string[] = JSON.parse(await Bun.stdin.text());
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const readings = await page.evaluate(readAll, inputs);
  console.log(`# ${chromium.name()} ${browser.version()}`);
  for (const reading of readings) console.log(JSON.stringify(reading));
} finally {
  await browser.close();
}
