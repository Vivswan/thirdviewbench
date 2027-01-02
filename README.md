# Third View Bench

A benchmark of whether a language model keeps a reader's format rule across a long session. It is scored from the human's view of the rendered reply.

## Three views

| View   | What the grader sees           | Whose view it is   |
| ------ | ------------------------------ | ------------------ |
| First  | tokens in, tokens out          | the model's        |
| Second | the reply as a string of words | a text grader's    |
| Third  | the reply rendered on screen   | the human reader's |

Each reader turn scores the reply before it. Did it keep the rule the reader gave, and did the reader push back on how it was shown? The third view is the one that counts.

Results: the first full run lands here as a table. Its columns: model, setting, and the share of reader turns where the rule held under each view. Until then this line is a placeholder.

## Quick start

1. Install, then bootstrap. The bootstrap emits the record schemas into `packages/gateway/generated/` and installs the render worker's browser:
   ```bash
   bun install && uv sync && bun run bootstrap
   ```
   Run it once per clone and after any change under `packages/bench/src/thirdviewbench/contracts/`. On Linux it installs Chromium's system libraries too, as root or through sudo when it asks no password. Else it names the one command and exits 1.
2. Run the tests: `bun test && uv run pytest -q`.
3. For the harness placements (`run --placement project_file`, and the others `--help` lists), the harness worker's first request per harness fetches that harness's verified version into `~/.cache/thirdviewbench/harness/` and builds its profile there by running the harness in verbatim's sandbox against a recorder, about 1.1 to 1.4 GB for the four harnesses (two readings on 2027-01-02) and the one network use after install; the derive itself runs no harness binary, and no cache with no network refuses the cell by name.
4. Name an endpoint group on every command that calls a model, repeated per endpoint: `--endpoint NAME --base-url URL --api-key-env VAR [--headers-env VAR]`. The URL is used as given, its path kept. Name each model `NAME:model`.
   - **Any OpenAI-compatible endpoint is a group:** OpenAI, OpenRouter, vLLM, Ollama, LiteLLM, a vendor's compatibility layer. A model may sit on its own group, and a record names the group, never its URL or key.
   - **The key and the extra headers, as JSON, come from the variables the two `-env` flags name.** Never from a file in the repository or a `.env`, and there is no implicit fallback to an `OPENAI_*` variable.

## Commands

One Python command, `uv run thirdviewbench`, with a branch per stage. Every command and worker lists its flags under `--help`. The data pipeline's five steps, in order, each with its command: [packages/bench/src/thirdviewbench/data/README.md](packages/bench/src/thirdviewbench/data/README.md).

```text
uv run thirdviewbench
|-- contracts emit        the record schemas the bun workers import
|-- audit                 a reader's own session logs
|   |-- scan              keyword hits in a reader's turns, the pairs among them
|   |-- run               one record per reader turn, the find call's answers
|   |-- report            the records against the reader's labels, per question
|   `-- tune              the question set's loop, by phase
|       |-- prepare       before Round 1: locks, round0, shadow, selftest
|       |-- round         one round: brief, validate, select, gate
|       |   `-- rounds    the log: append, status, verify
|       `-- report        after the loop froze: tradeoff, lock, replay, curve
|-- survey                one run summary per run of a source, from the hub
|-- root                  one data tier, store/data/<tier>
|   |-- build             the tier from session records, staged whole or nothing
|   |-- check             the tier against layout, contracts and tier.yaml
|   |-- queues            one queue per bucket from the staged shortlist
|   |-- draft             queries and facts, one line per kept session
|   |-- embed             an embedding row for each session without one
|   `-- continue          rolling-window summaries per session, each reviewed
|-- profile               one reader profile file, or several joined as one set
|   |-- check             the file against the profile shape, then its sha256
|   `-- derive            the profile's three forms, then its sha256
|-- grade                 one vote per judge question over a reply
|-- run                   the generation stage over a recorded trajectory
|-- score                 one score per model and profile over the stored votes
|-- calibrate             the votes against the reader's labels, no model called
`-- pack                  the store's archives and its upload
    |-- data              the upload's plan over store/data, the needle scan over every source
    |-- run               one run's archive from its work folder
    |-- check             the archive read back against the work folder
    `-- upload            the store mirrored to the private hub dataset, one commit
```

- **`--log-format` is required, never sniffed,** when a command reads session logs; the records name the adapter and the file's sha256. Formats: `claude-code` (Claude Code's own logs), `generic` (role-and-message JSONL), `codex` (Codex CLI's rollout files); `audit scan` reads the first two.
- **Stores:** `grade` renders under `--scratch`, else `THIRDVIEWBENCH_SCRATCH`, a store a node restart may wipe and a rerun refills. The audit's flagged logs go to `--store`, else `THIRDVIEWBENCH_STORE`, else `work/audit/sessions`.
- **`counts.json` names the store, its copies and the code the run ran under.** Every records line, `funnel.json`, the graders' store header and the draft report name the code too.
- **The audit's control:** `packages/bench/tests/data/audit/synthetic/`, 46 pushbacks over the nine leaves and 6 controls with their units file. Run `audit run packages/bench/tests/data/audit/synthetic/sessions --log-format claude-code --units packages/bench/tests/data/audit/synthetic/units.jsonl --model NAME:model` with its endpoint group, then `audit report`.
- **Before each push,** `.githooks/pre-push` runs `scripts/public-guard.mts`, the shape guard, which CI runs too. Then it runs your own `$XDG_CONFIG_HOME/thirdviewbench/pre-push.mts` if present (`~/.config` when unset): local, never committed, absent is no finding.

## License

PolyForm Noncommercial 1.0.0, see `LICENSE.md`.
