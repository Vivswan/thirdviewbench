# Third View Bench

A benchmark that measures whether a language model keeps a reader's format rule across a long session, scored from the human's view of the rendered reply.

The first view is the model's: tokens in and tokens out. The second is a text grader's: the reply as a string of words. The third is the human's: the reply rendered on screen.

Code: PolyForm Noncommercial 1.0.0, see LICENSE.md.

Bun scripts, each one JSON Lines stream in and one out. The Python side will spawn them later. Once per clone, and after any change under `src/thirdviewbench/contracts/`, `bun run bootstrap` writes the record schemas they import into `generated/`.

- **`bun scripts/sessions.mts [<session.jsonl>]`:** the human turns of one Claude Code session log, stdin when no file is given.
  - **In:** the log's records, one JSON object per line.
  - **Out:** one JSON line per human turn, the `Turn` of `src/thirdviewbench/contracts/sessions.py`.
  - **`--help`** lists the flags and exit codes.
