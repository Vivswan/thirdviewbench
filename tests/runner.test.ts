// The run of a command the workers share, through a stand-in that echoes each request's text: the
// runner's own refusal of a line that would carry a lone surrogate, which the Python side's reader
// refuses, and its pass of a paired one, so no worker can write such a line whatever its own checks.

import { expect, test } from "bun:test";

import { run } from "./helpers/cli.ts";

const STAND_IN = "tests/helpers/workers/lone.mts";

test("a record carrying a lone surrogate is refused by the runner itself, exit 1 naming the request's line, while a paired one is written whole", async () => {
  const lone = await run(STAND_IN, [], { stdin: '{"text":"half \\ud83d"}\n' });
  const paired = await run(STAND_IN, [], { stdin: '{"text":"\\ud83d\\ude00"}\n' });

  expect([lone, paired]).toEqual([
    {
      exitCode: 1,
      stdout: "",
      stderr: `{"error":"the record carries an ill-formed string, a lone surrogate","path":"-","kind":"refused","line":1}\n`,
    },
    { exitCode: 0, stdout: `{"text":"\u{1F600}"}\n`, stderr: "" },
  ]);
});
