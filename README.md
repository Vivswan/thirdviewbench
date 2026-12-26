# Third View Bench

A benchmark that measures whether a language model keeps a reader's format rule across a long session, scored from the human's view of the rendered reply.

The first view is the model's: tokens in and tokens out. The second is a text grader's: the reply as a string of words. The third is the human's: the reply rendered on screen.

Code: PolyForm Noncommercial 1.0.0, see LICENSE.md.

Bun scripts, each one JSON Lines stream in and one out, spawned by the Python command below. Once per clone, and after any change under `src/thirdviewbench/contracts/`, `bun run bootstrap` writes the record schemas they import into `generated/`.

- **`bun scripts/sessions.mts [<requests.jsonl>]`:** the human turns of each Claude Code session log the requests name, stdin when no file is given.
  - **In:** one `{"path": <log>}` per line, the `SessionsRequest` of `src/thirdviewbench/contracts/sessions.py`.
  - **Out:** one JSON line per human turn, the `Turn` of the same file, each log's turns before the next log is read; a log with no human turn writes none, and a log that yields a turn carrying a lone surrogate is refused with its request, none of its turns written.
  - **`--help`** lists the flags and exit codes.
- **`bun scripts/classify.mts --model <id> [<requests.jsonl>]`:** a list of choice or yes-or-no questions per request, answered in one call by the Copilot API route the model id selects, stdin when no file is given.
  - **In:** one `ClassifyRequest` of `src/thirdviewbench/contracts/classify.py` per line: a state, its questions (a choice over classes listed in order, or a yes-or-no), and any images.
  - **Out:** one `Classification` per line, one answer per question, from `gpt-6-luna-decisions` (POST /v1/decisions, the model's calibrated probabilities) or a chat model that supports Structured Outputs (a JSON schema response format) and, when images are given, vision (POST /chat/completions).
  - **Retries:** a 429, 408, 5xx, connection or timeout failure is tried again up to five more times, each after the route's Retry-After or a random share of a doubling window from one second, every sleep capped at a minute, and a request whose calls are spent yields a record with `failure` set and no answers rather than ending the run (`--retries`, `--backoff`, `--backoff-cap`). A Retry-After past the cap is a budget hold: the request yields a record with `hold` set (the seconds, and the budget class of the gateway's `x-ratelimit-exceeded` header) and no answers, for the caller to wait out and ask again.
  - **Adding a model:** a decision model is one entry in `scripts/classify/catalog.ts`, which maps a model id to its backend. A chat model needs nothing, since any id the catalog does not name reaches chat.
  - **Adding a route:** one module beside the others under `scripts/classify/`, its catalog entry, and its name in the `backend` literal of `src/thirdviewbench/contracts/classify.py`, re-emitted by `bun run bootstrap`.
  - **Credentials:** the environment alone, set by `eval "$(~/.copilot-env/bin/agent profile env)"`.
  - **`--help`** lists the flags, the variables, and the exit codes.
- **`bun scripts/render.mts --out <dir> [--force] [<requests.jsonl>]`:** each reply rendered to two PNG files under `<dir>`, stdin when no file is given.
  - **In:** one `{"text": <markdown>}` per line, the `RenderRequest` of `src/thirdviewbench/contracts/render.py`.
  - **Out:** one JSON line per reply, the `Render` of the same file: the full-page PNG, the first screen at 720 by 900, and the settings they were rendered under.
  - **`--help`** lists the flags and exit codes.
- **`bun scripts/draft.mts --model <id> [<requests.jsonl>]`:** one reply per request from a chat model through POST /chat/completions, for the drafting calls the personal-tier builder makes (queries, fact checklists), stdin when no file is given.
  - **In:** one `DraftRequest` of `src/thirdviewbench/contracts/draft.py` per line: an id, the messages as chat completions take them, and when wanted a model of its own, a JSON Schema the reply must satisfy (draft 2020-12 as Ajv reads it in strict mode, no format keyword), a temperature, a max_tokens sent as the route's max_completion_tokens, and a reasoning effort. A seed is not taken: the SDK calls it best effort, and the route showed no reproduction at one seed and no system_fingerprint.
  - **Out:** one `Draft` per line: the id, the model asked and the reasoning effort, the reply's text and, under a schema, its parsed JSON, the tokens and the attempts, or `failure` set and no text when the attempts are spent or the reply is refused, not JSON or outside its schema (kind `shape`, not retried, the caller re-asks), or `hold` set and no text when the route holds the request past `--backoff-cap`.
  - **Retries, holds and credentials:** as classify's, the same three flags, the same held record past `--backoff-cap`, and the same three variables.
  - **`--help`** lists the flags, the variables, and the exit codes.
- **`bun scripts/embed.mts --model <id> [<requests.jsonl>]`:** one vector per request from POST /embeddings, for the personal-tier builder's near-duplicate blocking and the haystack's similar picks, stdin when no file is given.
  - **In:** one `EmbedRequest` of `src/thirdviewbench/contracts/embed.py` per line: an id, the text, cut to the model's limit by the caller, and when wanted a model of its own and a width. The text goes as a one-element list, one call per request, so the usage's prompt_tokens is that text's count.
  - **Out:** one `Embedding` per line: the id, the model asked for (the route takes an allow-list of names that all select one model and reports none, and an unknown name is a 400 that ends the run), the vector, unit norm as the route returns it, the token count and the attempts, or `failure` set and an empty vector when the attempts are spent, or `hold` set and an empty vector when the route holds the request past `--backoff-cap`.
  - **Retries, holds and credentials:** as classify's, the same three flags, the same held record past `--backoff-cap`, and the same three variables.
  - **`--help`** lists the flags, the variables, and the exit codes.
- **`scripts/shared/stream.mts`:** imported by all five, never run: the input's lines as they arrive, any stream of items until the reader leaves, and the records written to stdout until it does, the one write every worker's stdout records take, which refuses a record carrying a lone surrogate, so no worker's stdout carries a line a strict JSON reader refuses.
- **`scripts/shared/cli.mts`:** imported by all five, never run: the command line they share through commander, the help wrapped to 100 columns whatever the terminal, a usage error exiting 2, and the three retry flags.
- **`scripts/shared/gateway.ts`:** imported by classify, draft and embed, never run: the Copilot gateway client from the three variables, the SDK's own retries off.
- **`scripts/shared/retry.ts`:** imported by classify, draft and embed, never run: the retry policy of the classify bullet above, around every call those workers make.
- **`scripts/shared/runner.mts`:** imported by classify, draft and embed, never run: the run of the command they share, requests parsed as they arrive, each record written before the next is read, a failure as one stderr line.

The Python command, `uv run thirdviewbench`, drives them:

- **`thirdviewbench audit <path>... [--out <dir>]`:** the silver-truth audit, a classifier's pass over Claude Code session logs whose positives the reader confirms later. Every human turn with the reply before it is asked eleven yes-or-no questions in three classify calls (the reply and the turn, the reply alone, the reply rendered), one record per turn under `--out`, a folder outside the repository or one inside it that git ignores (`private/audit` under the main checkout by default, the normal run).
  - **In:** session logs, or folders walked for them: every `*.jsonl` but the `agent-*.jsonl` subagent logs, whose records the sessions worker reads as sidechain and yields no turn for. A log named outright is read whatever its name.
  - **Out:** `records.jsonl` (the `AuditRecord` of `src/thirdviewbench/contracts/audit.py`: identifiers and numbers, never text), `sessions/` (flagged logs copied whole, named by session id and content hash, so a log that grew keeps its earlier snapshot beside it), `renders/` (a folder per log), `counts.json` (the counts over every record, and the run: its settings, the sessions in flight, calls per minute, the route calls as the worker reported them, the turns it could not record, the logs it could not read).
  - **Several sessions at once:** `--parallel` sessions in flight at the start, each with classify and render workers of its own, raised by one after each session that needed no retry up to `--parallel-cap`, halved when a turn fails on a 429. Records are appended per turn by one writer, one log's turns of one session id in order (two logs of one session, or two session ids in one log, interleave, each in order), so a rerun resumes after the turns already there.
  - **Retries:** classify's, passed through as `--retries`, `--backoff` and `--backoff-cap`. A turn whose call fails past them, or whose worker dies or times out on it past them, gets no record: it is listed in `counts.json` and a rerun audits it again. A log the sessions worker cannot read is listed there too, by its path under the folder walked and that folder's place among the paths given, and the walk goes on at the next log. A sessions worker that dies is run again from the log in hand, under the same retries, and past them the run ends.
  - **Budget hold:** a call the route answers with a Retry-After past `--backoff-cap` (a 429 on the gateway's per-user budget, which resets at one instant for every call in flight) pauses the whole run once until that time: stderr says so, `counts.json` lists the hold with its seconds and budget class, no attempt is charged for the held call, and the same call goes to the worker again after. A Retry-After within the cap stays a retry inside classify: answered on a retry, it is retry pressure, and a 429 that spends the retries halves the ramp, as before.
  - **`--dry-run`** walks and counts, sending nothing. **`--help`** lists the flags; the defaults are the normal run.
- **`thirdviewbench contracts emit`:** the schema modules, what `bun run bootstrap` runs first.
- **`thirdviewbench root check <root> [--release <name>]`:** one data tier, `data/<tier>`, against the layout and the contracts of `src/thirdviewbench/contracts/root.py`, git's ignore rules, the tiers beside it, and its release file.
  - **In:** the tier's folder. `--release` names the release file under `releases/`, implied when the folder holds one release file, skipped when it holds none.
  - **Out:** one line per check on stdout, one line per problem on stderr with the count last, exit 1. What each check names:
    - `layout`: a child outside the layout or a symlink, a `calibration/` in the public tier, a source or a trajectory id named outside the rule, a log without its line in `sessions.jsonl` or a line without its log, a file or a line a contract refuses.
    - `sessions`: a log named unlike its content, an id under two sources, a line whose agent model key disagrees with the source's setting.
    - `trajectories`: a reference to a session the tier lacks, a stacked session of another setting, family or agent model than the task's.
    - `ignored`: a file git ignores in a tracked tier.
    - `overlap`: a session id a sibling tier holds.
    - `release`: a trajectory missing or hashed unlike its pointer file, a profile hash no file carries, a calibration hash the folder does not match.
  - **`--help`** lists the flags.
