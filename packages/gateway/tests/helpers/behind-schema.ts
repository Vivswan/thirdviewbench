// A preload that serves the sessions worker its generated schema as an emission before the turn
// gained its reader rule would, the module's source edited as it is loaded, never imported here, so
// the worker's own import is the one that meets it: under $BEHIND_SCHEMA "property" the turn schema
// has no reader_rule property, under "const" the property stands without its const, and unset the
// source is served as generated. So a test runs the real worker's startup against a schema behind
// its contract without touching generated/.

import { plugin } from "bun";

const PROPERTY = /,\n {4}"reader_rule": \{\n(?: {6}[^\n]*\n)* {4}\}/;
const REQUIRED = /,\n {4}"reader_rule"(?=,\n)/;
const CONST = /("reader_rule": \{\n) {6}"const": "[^"]*",\n/;

/** `source` with `pattern` applied once; a source it does not match is not the module this preload is for. */
function edited(source: string, pattern: RegExp, replacement: string): string {
  if (!pattern.test(source)) throw new Error(`behind-schema: ${pattern} is not in the module`);

  return source.replace(pattern, replacement);
}

/** The module's source as the case wants it: as generated under no case, and any case but the two named is a typo, refused by name. */
function behind(source: string, kind: string | undefined): string {
  if (kind === undefined) return source;
  if (kind === "property") return edited(edited(source, PROPERTY, ""), REQUIRED, "");
  if (kind === "const") return edited(source, CONST, "$1");

  throw new Error(`behind-schema: BEHIND_SCHEMA is "${kind}", not property or const`);
}

plugin({
  name: "behind-schema",
  setup(build) {
    build.onLoad({ filter: /[\\/]generated[\\/]sessions\.schema\.ts$/ }, async (args) => ({
      contents: behind(await Bun.file(args.path).text(), process.env.BEHIND_SCHEMA),
      loader: "ts",
    }));
  },
});
