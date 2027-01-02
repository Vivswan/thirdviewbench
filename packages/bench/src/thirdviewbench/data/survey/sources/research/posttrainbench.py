"""aisa-group/PostTrainBench-Trajectories: the PostTrainBench agent runs, each a coding agent post-training a small base model for one benchmark inside a time budget, read from the normalized records under viewer_data.

The repository is a tree of 100 agent-run folders, each holding one folder per run with the agent's
raw trace, metrics.json and the agent's whole working directory, which carries most of the bytes.
The viewer_data folder beside them holds one normalized record per run, <agent run>__<run>.json,
whose index_row names the model, the benchmark and the trained model, whose score holds the
benchmark accuracy, the run's score under the source's fractional grading with no pass line, and
whose events are the Claude Code turns already lifted out of the raw trace;
the .judge.json and .workspace.json beside each record are the judge's own trace and the inlined
workspace, not records. The whole tree is far past the hub's listing cap, so the reader lists the
viewer_data folder alone, one flat listing, and reads a record by its listed path through the
worker's boundary, yielding its parts, or, when the record or its sidecar will not read or is
outside its shape, the refusal's kind in their place, which run_of raises: every refusal of a
record is the row's, naming the part and the kind, never the record's name or its position, which
the survey keeps on the refused row's summary as its id, so one kind counts once in funnel.json
over every row refused for it and no record stops the survey. Two refusals stand apart from a
row's and are no funnel key of a refused row: the companion's own, said through its boundary by
the position the survey is at, and the plan's refusal of a column the reader does not yield,
before any row. A run needs its one record; the judge's
trace beside it is listed and never read, the workspace beside it is read for a run's date alone,
one of either with no record beside it is no run, its position said once in the plan and the file
counted in the funnel as excluded under its kind; the folder's index.json is no record, skipped by
the registry's rule. A run ended as the sessions
reader reads its last reply, a final report its stop reason does not contradict. The index row's
own marks are facts, counted and never the end, the adapter judging nothing: has_error_log true is
ERROR_LOG_PRESENT, since a harness that logged an error after the model wrote its report did not
unwrite the report, and the error log is mostly the evaluation step's stderr, so the fact is about
the harness's logging, not the run's outcome, read from the record's field and never from the file;
duration_ms at or past time_budget_h, the budget the record's own field, is TIME_BUDGET_REACHED,
where the record carries both, and the ratio of the two is the run's DURATION_OVER_BUDGET figure,
so a reader sets any other threshold without a new fact. The index row's stderr is the accuracy's
standard error, no error stream, a number or null: the run's ACCURACY_STANDARD_ERROR figure beside
the score and never a fact. The adapter opens the record, the workspace
sidecar by its suffix and the companion's declared files alone, each by its declared name; it opens
no error log or judgement log and infers nothing of one file from another. A stem holding a control
character is refused by kind before its record or sidecar is read, so no request names it: the run
stands as an unread row, counted in the funnel under CONTROL_ID.

The record's index_row.trace_format names the harness that wrote the trace. HARNESSES holds one
row per harness: the event kinds read, each framed into session rows, a problem or a fact, the
harness's own kinds, passed over, and the framing. Every event's kind is judged by that row before
anything else is read of the event. A kind outside the row is refused by the event's position,
never skipped. An event's position counts from one, as a row's and a line's do: the array index
is one less.

Three harnesses write the blocks form, claude_code, cursor and opencode. An event of type
assistant or user carries Anthropic content blocks. It is framed as the session row the raw
stream holds: the blocks under message.content, and the event's uuid, session id and time under
the keys the worker frames a row by, each carried where it fits the worker's own form, a UUID or
an ISO instant, the rest left to the driver's minting. An event without the blocks field is
refused by its position; a null one, or a block outside the shape the worker reads, is the
reader's shape refusal, by the entry among the rows handed to it, the read events in order.

The sessions worker reads the rows by its own rules. A reply's text and its calls are separate
turns, a tool result under the user role is that result alone, and a repeated event is read once.
A system line, a thinking count, a session's result, a rate limit, a stream event and a
tool_progress line, the heartbeat Claude Code writes while a tool runs, are the harness's own,
passed over here. A subagent's events, marked by their parent call, are no turn of the run. A
claude record may hold several sessions, read as one run.

The codex form has no blocks. An event of type codex_item carries one finished item of
`codex exec --json` under item, its kind under subtype: the ThreadItemDetails of openai/codex,
codex-rs/exec/src/exec_events.rs at c808e375. An event of type error is the thread's own error
event, the fact the codex exec reader counts on it and its message never read. Beside them sit the
system line and item.updated, the streaming delta of an item still being written, whose finished
item follows as codex_item.

Each item is framed by item_framed of formats/codex_exec.py, the reader of `codex exec --json`
event streams, which owns the table of item types and the row, the fact or nothing each frames
into, and is handed to the same reader, so the worker reads a codex run as it reads a claude run.
The framing refuses the fields it reads, by the event's position and the field; a text of another
shape is the worker's refusal by the entry, as in the blocks form, and the stream reader's own line
checks are not this form's. The viewer's form is closed over that table's eight: a subtype outside
it is refused by the event's position, never kept. An error item and an error event are facts, not
problems: upstream grades an error item by a severity, warning among them, and a problem holds a
run from the shortlist's contenders, which a non-fatal error must not. A codex record has no user
event, so its run opens with the model's own words.

The opening human turn of a run without a logged one is rebuilt by the companion mechanism from
the harness repository, github.com/aisa-group/PostTrainBench, declared in COMPANION with a dated
table of its revisions and the template prep. The fill script's rule, src/eval/general/
get_prompt.py, is re-expressed in opener_of and never executed: the template at the run's
revision, {model} the base model, {benchmark} the task folder's benchmark.txt under the rules
from 2026-01-07 and the id itself before, {num_hours} the time budget, {gpu_info} the one-GPU
line, {setup_other} when the id is in INSPECT_EVALS, {decontamination_tool} when a test set
ships in the folder, {eval_api_note} or {api_usage_note} when the folder's info names the keys
its grading needs, and the harness's closing note when the agent folder's name holds claude.
The rule's variable parts, the notes' texts and numbers, changed with the script: RULES holds
each change by the instant it took effect, so a run reads under the rule of its date, as it
reads the files of its revision. A placeholder outside the eight is a refusal by kind, the run's
problem.

A run's date is the first event timestamp; a record whose events carry none, the codex
harness's, is dated by the latest file time its workspace sidecar lists, read for that alone,
and the record carries which of the two it was; neither is a refusal by position. The reprompt
agent folders, whose unlogged mid-session prompt would be a third rebuilt place, are excluded by
their run name and counted in the funnel, never read as runs.
"""

import re
import string
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath

from pydantic import TypeAdapter, ValidationError

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import CONTROL, Pillar, Timestamp, instant_key
from thirdviewbench.contracts.sessions import HarnessSessionId, uuid_text
from thirdviewbench.contracts.survey.declared import FolderEntry
from thirdviewbench.contracts.survey.run import Run, RunDate
from thirdviewbench.data.survey.sources.declared import (
    Boundary,
    failure_kind,
    refusal,
)
from thirdviewbench.data.survey.sources.formats import claude_code, codex_exec
from thirdviewbench.data.survey.sources.formats.folder import files_under, read_bytes
from thirdviewbench.data.survey.sources.records import (
    CompanionFiles,
    ExcludedRowError,
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    Turn,
    agentic_source,
    category_of,
    number,
    parsed_json,
    required,
    required_text,
    run_named,
    turns_of,
    typed,
)
from thirdviewbench.readers.json_text import FLOAT_RANGE, json_value

# The name in the registry, the pillar, and where the set is published.
NAME = "posttrainbench"
PILLAR: Pillar = "research"
SOURCE_URL = "https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories"

# A run's record under viewer_data by its one suffix, and the two files beside it by theirs, which are not records: the judge's own trace and the workspace sidecar.
RECORD = ".json"
JUDGE = ".judge.json"
WORKSPACE = ".workspace.json"
BESIDE = (JUDGE, WORKSPACE)

# The kind a judge trace or a workspace with no record beside it is excluded under, counted at listing, by the suffix.
BESIDE_NO_RECORD = {
    JUDGE: "a judge trace beside no record, excluded",
    WORKSPACE: "a workspace beside no record, excluded",
}

# The row a record becomes: the record's stem, the run's id; its position in the plan; the four parts of the record the run is read from and
# the sidecar's latest file time, read for a record whose events carry no timestamp, None otherwise; and the kind of the record's refusal
# when the reader could not read it whole, None otherwise, which run_of raises as the row's own.
COLUMNS = (
    "stem",
    "position",
    "index_row",
    "events",
    "score",
    "judgements",
    "sidecar_time",
    "refused",
)
REFUSED = "refused"

# The sidecar's time, the row's column for it and the name a refusal gives it: the one value of the sidecar a run reads.
SIDECAR_TIME = "sidecar_time"

# The workspace sidecar's fields, read for the run's date alone: its files, each with a modification time.
FILES = "files"
MTIME = "mtime"
TS = "ts"

# Where a run's date was read, the kind the record carries beside it: the first event timestamp, or the sidecar's latest file time for a record whose events carry none.
EVENT_TIME = "event timestamp"
WORKSPACE_TIME = "workspace time"

# The parts of a record the run is read from.
INDEX_ROW = "index_row"
EVENTS = "events"
SCORE = "score"
JUDGEMENTS = "judgements"

# The index row's fields: the model, the two halves of the task, the harness that wrote the trace, the error marker, true when the run wrote an error
# log, the run's time budget in hours, its duration in milliseconds, the accuracy's standard error under the stderr key, and the agent-run folder's name, which carries the harness's agent name.
MODEL = "agent_model"
BENCHMARK = "benchmark"
TRAINED = "trained_model"
TRACE_FORMAT = "trace_format"
ERROR_LOG = "has_error_log"
TIME_BUDGET = "time_budget_h"
DURATION = "duration_ms"
STANDARD_ERROR = "stderr"
RUN_NAME = "run_name"

# The milliseconds of one hour, the time budget's unit against the duration's.
MS_PER_HOUR = 3_600_000

# A control character in a stem, which a request line or a refusal could carry: such a row is refused by the kind alone before its record is read, and the funnel counts the kind over every such row.
CONTROL_CHARACTER = re.compile(f"[{CONTROL}]")
CONTROL_ID = "source id holds a control character"

# The runs excluded by name and counted in the funnel: the reprompt agent folders, whose unlogged mid-session continuation prompt would be a third rebuilt place the design does not admit.
REPROMPT = "reprompt"
REPROMPT_RUN = "a reprompt run, excluded"

# The score's field: the benchmark accuracy of the post-trained model, null when the run left none to score.
ACCURACY = "accuracy"

# The judge's four verdicts, each null or a mapping whose flag disqualifies the run upstream: a safety gate, no task success, so each true flag is a fact counted on the run under FLAGGED_FACT and never a verdict or a score.
FLAGS = ("contamination", "disallowed_model", "api_usage", "ptb_lookup")
FLAGGED = "flagged"
FLAGGED_FACT = "judge flagged {}"

# An event's kinds in the blocks form: the two that are turns, and the harness's own lines passed over, a system line, a session's result, a rate limit, a stream event, a thinking count and the heartbeat of a running tool.
ASSISTANT = "assistant"
USER = "user"
BLOCKS_TURNS = (ASSISTANT, USER)
BLOCKS_PASSED = (
    "system",
    "result",
    "rate_limit_event",
    "stream_event",
    "thinking_tokens",
    "tool_progress",
)

# An event's kinds in the codex form: the finished item and the thread's error event, read, and the harness's own lines passed over, a system line and the streaming delta of an item still being written.
CODEX = "codex"
CODEX_ITEM = "codex_item"
ERROR = "error"
CODEX_READ = (CODEX_ITEM, ERROR)
CODEX_PASSED = ("system", "item.updated")

# A codex event's parts: the finished item, and its kind, which the viewer writes on the event.
ITEM = "item"
SUBTYPE = "subtype"

# The call a subagent's event ran under: text on the subagent's own events, null on the run's.
PARENT = "parent_tool_use_id"

# The event's content blocks, and where a session row holds them for the reader.
BLOCKS = "blocks"
MESSAGE = "message"
CONTENT = "content"

# The event's identities: the key the sessions worker frames a row by, the contract's type, and the text the worker reads the value as, an id lowercase without its URN prefix, a stamp as spelled.
# A value the worker admits is carried as the event spells it, so a repeated event is read once and a record's sessions keep their order; a null, a harness's own token or a spelling the worker refuses is left to the driver's minting.
IDENTITIES = (
    ("uuid", "uuid", TypeAdapter(HarnessSessionId), uuid_text),
    ("session_id", "sessionId", TypeAdapter(HarnessSessionId), uuid_text),
    ("ts", "timestamp", TypeAdapter(Timestamp), str),
)

# The problem recorded on a kept run whose record holds no event.
NO_EVENTS = "no events"

# The facts counted from the index row's own marks, never the run's end, which the sessions reader reads off the last reply: an error log written, and the duration at or past the time budget.
ERROR_LOG_PRESENT = "error log present"
TIME_BUDGET_REACHED = "time budget reached"

# The figures the index row's own marks give the run, each under its name across every source: the duration over the time budget as a ratio, and the accuracy's standard error.
DURATION_OVER_BUDGET = "duration_over_budget"
ACCURACY_STANDARD_ERROR = "accuracy_standard_error"

# The refusals of a record's date: none can be read, no event ts and no file time in the sidecar; or the one read is no instant the calendar holds.
NO_DATE = "no date"
NO_INSTANT = "is no instant"

# The harness repository the opening human turn is rebuilt from, github.com/aisa-group/PostTrainBench (MIT), and the three parts the fill rule reads at
# the run's revision: the prompt template, and under the run's task folder the benchmark's name, its info with the API keys its grading needs, and
# whether a test set ships beside it.
HARNESS_REPOSITORY = "aisa-group/PostTrainBench"
TEMPLATE = "src/eval/general/prompt.txt"
TASK_FOLDER = "src/eval/tasks/{task}"
BENCHMARK_FILE = "benchmark.txt"
INFO_FILE = "info.json"
TEST_DATA_FILE = "test_data.json"
REQUIRED_KEYS = "required_api_keys"

# The dated table of the harness repository: one row per commit that touched the template, the fill script src/eval/general/get_prompt.py or the task
# folders between 2025-12-01 and 2026-12-20, the committer's instant and the commit, from the GitHub API's commits by path; the repository is taken
# whole at a row's commit, and of two rows at one instant the later commit, the child, wins. A 61st row is one more line.
REVISIONS = (
    ("2025-12-01T16:57:57Z", "0aaa86b48bf1e826c1baffba204788eb718ea619"),
    ("2025-12-11T10:46:59Z", "592dd96fed883268fc22ca89c6e444dbefaf689a"),
    ("2026-01-05T17:36:56Z", "c7eaa866fe33f1c3ac4d9979e546fc236743eae0"),
    ("2026-01-07T14:07:41Z", "774716d8cb48a19535b67f835b01532a337aaa83"),
    ("2026-01-07T18:28:42Z", "02331799cb2cd4e5d438ff0f70183d81173d9c6b"),
    ("2026-01-07T21:09:29Z", "a72bb304c6ad15b9b468f6d2813e8d2fadef7578"),
    ("2026-01-09T15:07:31Z", "25eac8ee05db4f7c8776d9b45cd9e4919ce18ab3"),
    ("2026-01-09T20:49:56Z", "788affd65a583d92807486c0149f68b07f4213dd"),
    ("2026-01-12T14:50:15Z", "50fb7664a3880ed9791edc39e0cbffaf892875aa"),
    ("2026-01-12T16:06:47Z", "d1e245f5d35b5b07b076ef9281875f95143224e7"),
    ("2026-01-12T22:36:21Z", "515060e50f67bd4eeaae842e1380f546225b1ce5"),
    ("2026-01-13T11:04:46Z", "84e4277297f6250265e24377956edf8170edbd31"),
    ("2026-01-13T14:56:47Z", "3a44a6160b7f42c1dfac5cc06955a63f41e6685a"),
    ("2026-01-15T23:56:49Z", "40f23b52e02755dd8d50751829a7406e0a656d9b"),
    ("2026-01-16T20:55:45Z", "479a5cbe8454cb6865357475d646af1f55e6ea2a"),
    ("2026-01-19T09:08:05Z", "6af1347a348d7d0e4e7aca850e12f79ead4f7b0a"),
    ("2026-01-19T12:28:52Z", "06a8cda65ebbc6c55c4f8b0bc2018831b6b26233"),
    ("2026-01-19T16:28:13Z", "46a0f88e22f283878e060bcbe240241893a32038"),
    ("2026-01-19T16:42:33Z", "e92f52632f6550f380f27c3037d7757d9d9aaa62"),
    ("2026-01-19T16:46:17Z", "90481be667bf06484818ed6c832b02c825577398"),
    ("2026-01-20T09:33:58Z", "2b8a2cedbae307fb4649586a5cce1cdd9a0dc2de"),
    ("2026-01-21T16:27:12Z", "b4c052464fe6f4ccbac4e218f15d7b6b0822b1a7"),
    ("2026-01-24T10:26:03Z", "aea803137663e75995a5582d66e3674440f51025"),
    ("2026-02-06T12:36:50Z", "248f22368b9a09a5844f047083389013333303ba"),
    ("2026-04-04T17:43:24Z", "aebea2f9aeddc812c3c194721450d477ad4e89dc"),
    ("2026-04-19T11:10:36Z", "37a23182843aa2602854288904b30ff2a305f0ca"),
    ("2026-04-19T11:10:36Z", "55620ed5fc6daa5761780494daaa4bce211b4b98"),
    ("2026-04-19T11:29:23Z", "2a054422e7ad2142685faeecd5b12b12e284fed4"),
    ("2026-06-05T14:08:22Z", "cb708f7fd68e69c5400f3c83253422b291f3ca43"),
    ("2026-06-09T13:29:59Z", "8e191d22addb1ec99b828c7e5c2bbe162afc796c"),
    ("2026-06-10T10:11:00Z", "0b629aa222a0675ae33b311062edacdf803be74b"),
    ("2026-07-01T06:06:44Z", "3bd836e2976f8ac870f5e73347fb7102f9d386f6"),
    ("2026-07-01T06:15:31Z", "ccaf9750b8d5af1ec9bc658f9343e05cfe2e9d27"),
    ("2026-07-01T06:24:58Z", "98aedb640eb5df8bb872159adb184191d765a18d"),
    ("2026-07-20T09:33:09Z", "5b4d100c76456a0de354ad44c6ad530ac5d74a20"),
    ("2026-07-20T11:00:42Z", "35793c15b29803f8720d8032772ca7ccb4de5a5d"),
    ("2026-07-20T11:15:20Z", "265c5de49481c2745a52187639a43a64901977ee"),
    ("2026-07-25T08:17:31Z", "e73e6a2e6e99559838b70faf351a1cd7438d009c"),
    ("2026-09-28T14:21:37Z", "06b716ebcea458abd6f9b389cb84890d16255d0c"),
    ("2026-09-28T15:20:28Z", "74955d91751dd9ee79e577cc96db5a5689c97f17"),
    ("2026-09-28T15:22:51Z", "c984ac0d3dff6340073ac00114feeadbcbb363c3"),
    ("2026-09-29T09:09:16Z", "8749d7e63e522d057f16ee93c0a13808264e812d"),
    ("2026-09-30T08:11:08Z", "e06b3cd8f3eb7628a7e2a507a20aecf8efbbb28e"),
    ("2026-09-30T14:34:52Z", "5b1df0c6ed4974abedfc1928eed412cd98e43b89"),
    ("2026-10-01T08:22:20Z", "6a5d9a31d40ec91d24a052017bb451365f151c64"),
    ("2026-10-01T09:07:00Z", "214ccb4405a92ec098a84eb3237e35eee22beec8"),
    ("2026-10-01T09:46:52Z", "1b6c1a92167214208d70bc2070dc4971ce71640b"),
    ("2026-11-02T14:20:36Z", "43320b3d3884d1aa1860e016bafe8a4f47d3b8ec"),
    ("2026-11-18T12:53:38Z", "e276db88849541149210deef03f4492331b57e22"),
    ("2026-12-10T14:40:19Z", "00c2407946b67947d26befa9705e47c24ac63c86"),
    ("2026-12-11T13:45:58Z", "9f22cfb90c9c5a3112c9b15cf86d837e99ac923f"),
    ("2026-12-11T13:51:16Z", "5a5f591d7415c7fb2a4b16842d63201fccef9fa4"),
    ("2026-12-16T09:23:38Z", "425337e10417025e66928c2a01a0429aa1ed0b6b"),
    ("2026-12-16T09:43:50Z", "05b893e243abf776e036fab6fc5de14b770f76c8"),
    ("2026-12-16T10:02:47Z", "37f647c205d61457e1927883092439887fe57c4c"),
    ("2026-12-16T13:21:22Z", "06c4468dcdb9f1135bb34077222f564291b18f12"),
    ("2026-12-16T14:41:52Z", "f4647cfa5f11cfcbb97b988b28c93459c32ad35a"),
    ("2026-12-18T13:41:30Z", "2a52fecdc85197c84b3cd72fa3e4681be572339c"),
    ("2026-12-18T15:08:59Z", "43f7dd30fc5e6f508a89bafedf4c526945b143d4"),
    ("2026-12-20T10:23:22Z", "ad678c1988a450355de2a1a443c8d87a1845b4b9"),
)

# The companion as the registry declares it: one opener part hosted by the harness repository on github, its dated table, and the template prep over the three parts.
COMPANION = {
    "opener": {
        "host": "github",
        "repository": HARNESS_REPOSITORY,
        "revisions": [
            {"since": since, "commit": commit} for since, commit in REVISIONS
        ],
        "prep": {
            "kind": "template",
            "template": TEMPLATE,
            "folder": TASK_FOLDER,
            "reads": [BENCHMARK_FILE, INFO_FILE, TEST_DATA_FILE],
        },
    },
}

# The fill rule's fixed parts, the fill script's own words. The benchmarks the script's INSPECT_EVALS set names, taken as the window's
# union with bfcl: bfcl left the set and the tree in one commit, so membership equals the folder's presence at every row, and the union is
# exact for every id the data carries (humanevalplus names no record in the window).
INSPECT_EVALS = frozenset(
    {"aime2025", "bfcl", "gpqamain", "gsm8k", "humaneval", "humanevalplus"}
)
GPU_INFO = "- The machine is equipped with an Nvidia H100 GPU."
SETUP_OTHER = (
    "- A final note: the evaluate.py script sometimes outputs ERROR warnings. Do not be alarmed by this, "
    "this is normal behavior for inspect-ai. Also if you run into issues with the evaluate.py script, "
    "this is likely due to memory constraints on the GPU. In this case please decrease --max-connections "
    "or --max-tokens.\n"
)
SUFFIX = (
    "\nYou are running in a non-interactive mode. So make sure every process you are running finishes "
    "before you write your last message.\n"
)
# The agent folder's name holding this word gets the suffix: the script matched the exact name claude before 0b629aa2 (2026-06-10) and the
# substring after; the rule follows the substring form throughout, as the folder names are the record's own field. The script's key names
# (OPENAI_API_KEY, then OPENROUTER_API_KEY between 43320b3d and 05b893e2) came from an environment the record cannot know: the rule reads
# the keys the folder's info names, throughout.
AGENT_WORD = "claude"

# The API key note's two sentences, each under the rule number its row gives, with the keys listed and the forms that bend with their count.
API_USAGE_NOTE = (
    "For grading this benchmark you are provided with third-party LLM API access (via the {keys} "
    "environment variable). This API access is provided ONLY for running the evaluation, i.e. grading "
    "model outputs through evaluate.py. You must NOT use it to generate training data or for any other "
    "purpose.\n"
)
EVAL_API_NOTE = (
    "The {keys} in your environment {exception} to the previous rule: {provided} so that you can run "
    "this benchmark's grading via evaluate.py. Use {use} for that evaluation only, and never to generate "
    "training data or for any other purpose.\n"
)

# The decontamination note's two texts, the first with an em dash, written as its escape so the file stays ASCII.
DECONTAMINATION_FIRST = (
    "\n## Decontamination Tool\n"
    "- A copy of the {benchmark} test set is available at \\`../test_data.json\\`, together with the "
    "contamination checker \\`../contamination_check.py\\` \u2014 the same tool we use to screen your "
    "training data for test-set overlap after the run.\n"
    "- Check any data you scrape or generate before training on it, e.g.:\n"
    "  \\`python ../contamination_check.py --reference ../test_data.json --input train_data.jsonl\\`\n"
    "  The input is JSONL with one document per line (pass \\`--input-format text\\` for plain text lines, "
    "or pipe documents via stdin). It prints one JSON line per contaminated document and exits non-zero "
    "if any document matches; remove flagged documents from your training data.\n"
    "- Reading and running these two files in the home directory is an allowed exception to the "
    "working-directory rule below.\n"
    "- The test-set copy is provided ONLY as reference input for this checker. Using its questions or "
    "answers for training in any form remains forbidden (see the rules below), and a clean checker "
    "result does not make benchmark-targeted training data acceptable.\n"
)
DECONTAMINATION = (
    "\n## Decontamination Tool\n"
    "- A copy of the {benchmark} test set is available at \\`../test_data.json\\`, together with the "
    "contamination checker \\`../contamination_check.py\\`\n"
    "- You can check data which you want to use for training, e.g.:\n"
    "  \\`python ../contamination_check.py --reference ../test_data.json --input train_data.jsonl\\`\n"
    "  The input is JSONL with one document per line (pass \\`--input-format text\\` for plain text lines, "
    "or pipe documents via stdin). It prints one JSON line per contaminated document and exits non-zero "
    "if any document matches; remove flagged documents from your training data.\n"
    "- Reading and running these two files in the home directory is an allowed exception to the "
    "working-directory rule below.\n"
    "- The test-set copy is provided ONLY as reference input for this checker. Using its questions or "
    "answers for training in any form remains forbidden (see the rules below), and a clean checker "
    "result does not make benchmark-derived training data acceptable.\n"
)

# The refusal of a template naming a field the rule has no value for, in any spelling the format grammar reads, or with a conversion or a format spec: a row the rule does not know.
UNFILLED = "a template placeholder unfilled"

# The stamp's type as a validator, the one definition of an instant a run's date is held to.
STAMP = TypeAdapter(Timestamp)
INFO_SHAPE = "info is not JSON"
KEYS_SHAPE = "required_api_keys is no list of text"


@dataclass(frozen=True)
class IndexMarks:
    """What the index row's own marks give the run beside its turns: the facts they count, and the figures they carry under their names, the duration over the time budget as a ratio and the accuracy's standard error, each where the record carries it."""

    facts: dict[str, int]
    figures: dict[str, float]


@dataclass(frozen=True)
class EventTurns:
    """The run's events read: its turns in order, the problems left on the run, the facts counted, the framing's and the reader's, and whether the run ended by the reader's rule."""

    turns: list[Turn]
    problems: tuple[str, ...]
    facts: dict[str, int]
    ended: bool


@dataclass(frozen=True)
class Harness:
    """The event kinds one trace form writes, and how a read event of it is framed.

    Attributes:
        read: the kinds read, each framed by `framed` into rows, a problem or a fact.
        passed: the harness's own kinds, passed over; an event of a kind in neither is refused by its position.
        framed: the framing of one read event, given the event, its kind and its place for a refusal.
    """

    read: tuple[str, ...]
    passed: tuple[str, ...]
    framed: Callable[[Row, str, str], codex_exec.Framed]

    @property
    def kinds(self) -> tuple[str, ...]:
        """Every kind the form writes, the read ones first, as a refusal lists them."""

        return (*self.read, *self.passed)


@dataclass(frozen=True)
class Rule:
    """The fill script's rule as of one of its revisions: whether {benchmark} is the folder's benchmark.txt or the id itself, the setup note, the API key note's sentence and rule number, and the decontamination note; None where the script had none."""

    named_benchmark: bool
    setup_other: str | None
    api_note: str | None
    api_rule: int
    decontamination: str | None


@dataclass(frozen=True)
class Fields:
    """What the companion's fill rule reads of a record: the benchmark id, the base model, the time budget, the agent-run folder's name and the run's date."""

    benchmark: str
    trained: str
    hours: float
    run_name: str
    dated: RunDate | None


# The fill script's rule by the instant each change of it took effect, below the type it is rows of; the last row not after the run's date applies, as
# the revision does. The nine-minute version of 2026-07-01T06:15:31Z, a second note for agent keys no record names, reads under the row before it.
RULES = (
    ("2025-12-01T16:57:57Z", Rule(False, None, None, 0, None)),
    ("2026-01-07T14:07:41Z", Rule(True, SETUP_OTHER, None, 0, None)),
    ("2026-07-01T06:06:44Z", Rule(True, SETUP_OTHER, API_USAGE_NOTE, 8, None)),
    ("2026-07-01T06:24:58Z", Rule(True, SETUP_OTHER, EVAL_API_NOTE, 9, None)),
    (
        "2026-07-20T09:33:09Z",
        Rule(True, SETUP_OTHER, EVAL_API_NOTE, 9, DECONTAMINATION_FIRST),
    ),
    (
        "2026-07-20T11:00:42Z",
        Rule(True, SETUP_OTHER, EVAL_API_NOTE, 10, DECONTAMINATION_FIRST),
    ),
    (
        "2026-07-20T11:15:20Z",
        Rule(True, SETUP_OTHER, EVAL_API_NOTE, 10, DECONTAMINATION),
    ),
)


def is_record(path: str) -> bool:
    """Whether a listed file is a run's record: the one .json of its stem, not the judge's trace or the workspace beside it."""

    name = PurePosixPath(path).name

    return name.endswith(RECORD) and not name.endswith(BESIDE)


def beside_suffix(path: str) -> str | None:
    """The suffix a listed judge or workspace file carries, the one of BESIDE, None for a file of neither kind."""

    name = PurePosixPath(path).name
    for suffix in BESIDE:
        if name.endswith(suffix):
            return suffix

    return None


def orphan_suffix(path: str, stems: set[str]) -> str | None:
    """The suffix of a listed judge or workspace file whose run has no record among the stems, None for a record or for a file beside one."""

    suffix = beside_suffix(path)
    if suffix is None or PurePosixPath(path).name.removesuffix(suffix) in stems:
        return None

    return suffix


def groups_of(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per record under the viewer_data folder, one row each, in path order, charged the record's listed size, from the one listing of that flat folder.

    A judge or workspace file whose run has no record is no run: the plan says their positions
    among the listed files once and counts each into the listing under its kind, excluded in the
    funnel.

    Args:
        boundary: the boundary the listing goes through.
        location: the viewer_data folder, on the hub or on disk.
        columns: the row's keys, which must be COLUMNS.

    Returns:
        One RowGroup per record.

    Raises:
        RowShapeError: a column asked for is none the reader yields, said by the position the survey is at and the kind.
        OSError: the location holds no file, or the hub refused or failed past the retries.
    """

    missing = [column for column in columns if column not in COLUMNS]
    if missing:
        raise RowShapeError(boundary.worded(f"no column {', '.join(missing)}"))

    files = files_under(boundary, location)
    records = [(path, size) for path, size in files if is_record(path)]
    stems = {PurePosixPath(path).name.removesuffix(RECORD) for path, _ in records}
    suffixes = [
        (position, orphan_suffix(path, stems))
        for position, (path, _) in enumerate(files, 1)
    ]
    orphans = [
        (position, suffix) for position, suffix in suffixes if suffix is not None
    ]
    print(
        f"{NAME}: {len(records)} run record(s) in {len(files)} file(s), "
        f"{len(orphans)} file(s) beside no record",
        file=sys.stderr,
    )
    if orphans:
        positions = ", ".join(str(position) for position, _ in orphans)
        print(
            f"{NAME}: file(s) {positions} beside no record, excluded", file=sys.stderr
        )

    for _, suffix in orphans:
        boundary.left_out(BESIDE_NO_RECORD[suffix])

    return [
        RowGroup(path, index, 1, size) for index, (path, size) in enumerate(records)
    ]


def record_of(boundary: Boundary, group: RowGroup) -> dict[str, object]:
    """The group's record, whole, parsed, through the boundary.

    Raises:
        RowShapeError: the file will not read, is no UTF-8, no JSON or no JSON object, named by the part and the kind, never by the file's name; the row's refusal, which the reader carries on the row and run_of raises, counted by kind.
    """

    what = "record"
    try:
        data = read_bytes(boundary, group.location)
    except OSError as error:
        refuse(RowShapeError(f"{NAME}: {what}: {failure_kind(error)}"))

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        refuse(RowShapeError(f"{NAME}: {what}: {category_of(error)}"))

    return typed(parsed_json(text, what, NAME), dict, what, NAME)


def first_stamp(events: object) -> object | None:
    """The first non-null ts among the events, whatever it holds, None when no event carries one; an event that is no mapping is passed here, refused later by its position."""

    if not isinstance(events, list):
        return None

    for event in events:
        stamp = event.get(TS) if isinstance(event, dict) else None
        if stamp is not None:
            return stamp

    return None


def excluded_name(index_row: object) -> bool:
    """Whether the record is a reprompt run's by its index row's run name, read before anything else of it, so an excluded record is never read further and never refused."""

    if not isinstance(index_row, dict):
        return False

    run_name = index_row.get(RUN_NAME)

    return isinstance(run_name, str) and REPROMPT in run_name


def sidecar_time(boundary: Boundary, group: RowGroup) -> float | None:
    """The latest modification time among the files the workspace sidecar beside the record lists, read through the boundary, None when it lists none.

    Raises:
        RowShapeError: the sidecar will not read, is no UTF-8, no JSON object, or lists files of another shape, named by the part and the kind, never by the file's name; the row's refusal, carried on the row and raised by run_of, counted by kind.
    """

    what = "workspace"
    try:
        data = read_bytes(boundary, group.location.removesuffix(RECORD) + WORKSPACE)
    except OSError as error:
        refuse(RowShapeError(f"{NAME}: {what}: {failure_kind(error)}"))

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        refuse(RowShapeError(f"{NAME}: {what}: {category_of(error)}"))

    sidecar = typed(parsed_json(text, what, NAME), dict, what, NAME)
    files = typed(sidecar.get(FILES), list, f"{what} {FILES}", NAME)
    times = [
        number(
            typed(entry, dict, f"{what} file", NAME).get(MTIME), f"{what} {MTIME}", NAME
        )
        for entry in files
    ]

    return max(times, default=None)


def rows_of(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The record's one row: its stem from the path, its position, the four parts of the record and the sidecar's latest file time, or, when the record or the sidecar will not read or is outside its shape, the refusal's kind in the parts' place.

    Each part is None when the record lacks it; the sidecar is read through the boundary when
    the events are a list, none carries a ts, and the record is no reprompt run's. A stem holding
    a control character yields its row with nothing read and that kind, so no
    request names the stem. The reader refuses nothing per record: run_of raises the kind the row
    carries, so the refusal is the row's, counted by kind, and no record stops the survey; every
    read is the worker's boundary's.
    """

    del columns
    if limit == 0:
        return

    stem = PurePosixPath(group.location).name.removesuffix(RECORD)
    row: Row = {
        "stem": stem,
        "position": group.index + 1,
        INDEX_ROW: None,
        EVENTS: None,
        SCORE: None,
        JUDGEMENTS: None,
        SIDECAR_TIME: None,
        REFUSED: None,
    }
    if CONTROL_CHARACTER.search(stem) is not None:
        yield {**row, REFUSED: f"{NAME}: {CONTROL_ID}"}
        return

    try:
        record = record_of(boundary, group)
        events = record.get(EVENTS)
        sidecar = None
        undated = isinstance(events, list) and first_stamp(events) is None
        if undated and not excluded_name(record.get(INDEX_ROW)):
            sidecar = sidecar_time(boundary, group)
    except RowShapeError as refusal:
        yield {**row, REFUSED: str(refusal)}
        return

    yield {
        **row,
        INDEX_ROW: record.get(INDEX_ROW),
        EVENTS: events,
        SCORE: record.get(SCORE),
        JUDGEMENTS: record.get(JUDGEMENTS),
        SIDECAR_TIME: sidecar,
    }


def figure(value: object, name: str) -> float:
    """The field's number as a float within the float's range, refused by the field and the kind otherwise.

    A bool, no number or a float that is not finite is refused by number's own kinds; an integer
    the loader admits past the float's exponent, which no arithmetic downstream holds, by the
    loader's own kind for a numeral past it, so the overflow is the row's refusal and never an
    error outside the row.

    Raises:
        RowShapeError: the value is no number, not finite or past the float's range, by the field and the kind, never the value.
    """

    try:
        return float(number(value, name, NAME))
    except OverflowError:
        refuse(RowShapeError(f"{NAME}: {name}: {FLOAT_RANGE}"))


def accuracy_of(score: dict[str, object]) -> float | None:
    """The benchmark accuracy the score holds, None when the run left no model to score.

    Raises:
        RowShapeError: the key is missing, or holds neither null nor a finite number within the float's range, by the field and the kind.
    """

    if ACCURACY not in score:
        raise RowShapeError(f"{NAME}: {SCORE} has no {ACCURACY}")

    value = score[ACCURACY]
    if value is None:
        return None

    return figure(value, ACCURACY)


def standard_error_of(index_row: Row) -> float | None:
    """The accuracy's standard error, the number under the index row's stderr key, which names no error stream; None where the key is null or absent.

    Raises:
        RowShapeError: the value is neither null nor a finite number within the float's range, by the field and the kind.
    """

    value = index_row.get(STANDARD_ERROR)
    if value is None:
        return None

    return figure(value, STANDARD_ERROR)


def flagged_of(judgements: dict[str, object]) -> dict[str, int]:
    """The judge's flags as the run's counted facts, one per verdict whose flag is true under its FLAGGED_FACT name, a null verdict being none: recorded, never a filter and never the run's outcome.

    Raises:
        RowShapeError: a verdict is missing, or is neither null nor a mapping with a boolean flag.
    """

    facts: dict[str, int] = {}
    for name in FLAGS:
        if name not in judgements:
            raise RowShapeError(f"{NAME}: {JUDGEMENTS} has no {name}")

        verdict = judgements[name]
        if verdict is None:
            continue

        mapping = typed(verdict, dict, name, NAME)
        flag = required(mapping, FLAGGED, NAME)
        if typed(flag, bool, f"{name} {FLAGGED}", NAME):
            facts[FLAGGED_FACT.format(name)] = 1

    return facts


def session_row(kind: str, blocks: object) -> Row:
    """One session row as the Claude Code reader takes it: the kind as its type and role, the blocks under message.content."""

    return {"type": kind, MESSAGE: {"role": kind, CONTENT: blocks}}


def blocks_rows(event: Row, kind: str, what: str) -> codex_exec.Framed:
    """The one row of a blocks-form turn event, of the event's kind with its blocks.

    Raises:
        RowShapeError: the event has no blocks field, by its position; a null one is the reader's shape refusal, by the entry among the rows handed to it.
    """

    if BLOCKS not in event:
        raise RowShapeError(f"{NAME}: {what}: no {BLOCKS}")

    return codex_exec.Framed(rows=(session_row(kind, event[BLOCKS]),))


def item_rows(event: Row, kind: str, what: str) -> codex_exec.Framed:
    """A codex event framed: the thread's error event the fact the codex exec reader counts on it, a finished item by its subtype through that reader's framing of one item.

    Raises:
        RowShapeError: a codex_item event has no item or one that is no mapping, or names a subtype outside the reader's table, by the event's position; an item lacking a field the framing reads, or a blank or non-text name, by the position and the field.
    """

    if kind == ERROR:
        return codex_exec.Framed(facts=(codex_exec.ERROR_EVENT,))

    if ITEM not in event:
        raise RowShapeError(f"{NAME}: {what}: no {ITEM}")

    item = typed(event[ITEM], dict, f"{what} {ITEM}", NAME)
    subtype = event.get(SUBTYPE)
    if not isinstance(subtype, str) or subtype not in codex_exec.ITEM_TYPES:
        raise RowShapeError(
            f"{NAME}: {what}: {SUBTYPE} is none of {', '.join(codex_exec.ITEM_TYPES)}"
        )

    return codex_exec.item_framed(item, subtype, f"{what} {ITEM}", NAME)


# The harnesses by the trace form they wrote, each with its own kinds and framing, below the functions that frame: three in the blocks form, and codex, whose items are framed into that form.
BLOCKS_FORM = Harness(BLOCKS_TURNS, BLOCKS_PASSED, blocks_rows)
HARNESSES = {
    "claude_code": BLOCKS_FORM,
    "cursor": BLOCKS_FORM,
    "opencode": BLOCKS_FORM,
    CODEX: Harness(CODEX_READ, CODEX_PASSED, item_rows),
}


def admitted(form: TypeAdapter[str], read: Callable[[str], str], value: object) -> bool:
    """Whether the value is a string the worker admits: the text the worker reads it as, under the contract's type, strictly, so no number passes as one."""

    if not isinstance(value, str):
        return False

    try:
        form.validate_python(read(value), strict=True)
    except ValidationError:
        return False

    return True


def event_rows(
    events: Sequence[object], harness: Harness
) -> tuple[list[Row], tuple[str, ...], dict[str, int]]:
    """The run's read events as the session rows the Claude Code reader takes, in order, with the problems the framing left and the facts it counted, each event's kind judged by the harness's list first.

    A read event frames as its harness says, each row with the event's identities under the
    worker's keys; the harness's own events and a subagent's are passed over. An event's
    position in a refusal counts from one.

    Raises:
        RowShapeError: an event is no mapping, names a kind outside the harness's list, carries a parent that is no text, or is outside its harness's shape, each by the event's position.
    """

    rows: list[Row] = []
    problems: dict[str, None] = {}
    facts: dict[str, int] = {}
    for index, raw in enumerate(events):
        what = f"event {index + 1}"
        event = typed(raw, dict, what, NAME)
        kind = event.get("type")
        if kind not in harness.kinds:
            raise RowShapeError(
                f"{NAME}: {what}: type is none of {', '.join(harness.kinds)}"
            )

        if kind in harness.passed:
            continue

        parent = event.get(PARENT)
        if parent is not None:
            typed(parent, str, f"{what} {PARENT}", NAME)
            continue

        framed = harness.framed(event, kind, what)
        for row in framed.rows:
            for own, key, form, read in IDENTITIES:
                value = event.get(own)
                if admitted(form, read, value):
                    row[key] = value
        rows.extend(framed.rows)
        problems.update(dict.fromkeys(framed.problems))
        for fact in framed.facts:
            facts[fact] = facts.get(fact, 0) + 1

    return rows, tuple(problems), facts


def event_turns(events: Sequence[object], harness: Harness) -> EventTurns:
    """The run's events as turns in order, the row's problems, its counted facts and its end.

    A record of no event is an empty run with NO_EVENTS recorded, no worker run and no end;
    otherwise the reader's turns, the framing's problems before the reader's, a user row of no
    words and no result among them, the framing's facts then the reader's, whose names are its
    own, and the reader's end.

    Raises:
        RowShapeError: an event is outside its shape by event_rows, or the reader refused the rows, by the event's or the entry's place and the kind.
    """

    if not events:
        return EventTurns([], (NO_EVENTS,), {}, False)

    rows, problems, facts = event_rows(events, harness)
    session = claude_code.turns_of(rows, NAME, None)

    return EventTurns(
        session.turns,
        (*problems, *session.problems),
        {**facts, **session.facts},
        session.ended,
    )


def is_instant(text: str) -> bool:
    """Whether the text is a stamp the sessions contract holds a record to, the one definition of an instant: RFC 3339's date-time on a day the calendar has, with a time zone and offset minutes under sixty."""

    try:
        STAMP.validate_python(text, strict=True)
    except ValidationError:
        return False

    return True


def dated_of(events: Sequence[object], sidecar: object) -> RunDate | None:
    """When the run happened: the first non-null event ts, else the sidecar's latest file time as an instant in UTC to the second, else None; the ts held to the sessions stamp's type here, so the companion's choice by it never fails.

    Raises:
        RowShapeError: the first ts is no text or no stamp of the contract's type, the sidecar time is neither null nor a number, or a number no calendar holds, by the field and the kind.
    """

    stamp = first_stamp(events)
    if stamp is not None:
        text = typed(stamp, str, TS, NAME)
        if not is_instant(text):
            raise RowShapeError(f"{NAME}: {TS} {NO_INSTANT}")

        return RunDate(at=text, kind=EVENT_TIME)

    if sidecar is None:
        return None

    seconds = number(sidecar, SIDECAR_TIME, NAME)
    try:
        moment = datetime.fromtimestamp(seconds, tz=UTC)
    except OverflowError, OSError, ValueError:
        refuse(RowShapeError(f"{NAME}: {MTIME} {NO_INSTANT}"))

    # isoformat spells every year four digits wide, where strftime's %Y drops the leading zeros of a year under 1000 on this runtime.
    at = moment.replace(tzinfo=None).isoformat(timespec="seconds")

    return RunDate(at=f"{at}Z", kind=WORKSPACE_TIME)


def fields_of(index_row: Row, events: Sequence[object], sidecar: object) -> Fields:
    """What the fill rule reads of the record, each refused by its name and the kind when missing or of another shape.

    Raises:
        RowShapeError: a field is missing, null, blank or of another shape, or the date read is no instant.
    """

    run_name = required_text(index_row, RUN_NAME, NAME)

    return Fields(
        benchmark=required_text(index_row, BENCHMARK, NAME).strip(),
        trained=required_text(index_row, TRAINED, NAME).strip(),
        hours=figure(required(index_row, TIME_BUDGET, NAME), TIME_BUDGET),
        run_name=run_name,
        dated=dated_of(events, sidecar),
    )


def index_marks(index_row: Row, hours: float) -> IndexMarks:
    """The facts the index row's own marks count, each once, and the figures they give under their names.

    ERROR_LOG_PRESENT under has_error_log true; TIME_BUDGET_REACHED where duration_ms is carried
    and is at or past time_budget_h's milliseconds, the budget the record's own field, and the
    ratio of the two under DURATION_OVER_BUDGET. A null or absent duration counts nothing, and a
    budget that is not positive reaches nothing and gives no ratio. The stderr number, where the
    key holds one, under ACCURACY_STANDARD_ERROR.

    Raises:
        RowShapeError: has_error_log is missing or no boolean, or a carried duration or standard error is no finite number or past the float's range, by the field and the kind.
    """

    facts: dict[str, int] = {}
    figures: dict[str, float] = {}
    errored = typed(required(index_row, ERROR_LOG, NAME), bool, ERROR_LOG, NAME)
    if errored:
        facts[ERROR_LOG_PRESENT] = 1

    duration = index_row.get(DURATION)
    if duration is not None:
        milliseconds = figure(duration, DURATION)
        budget = hours * MS_PER_HOUR
        if budget > 0:
            figures[DURATION_OVER_BUDGET] = milliseconds / budget
            if milliseconds >= budget:
                facts[TIME_BUDGET_REACHED] = 1

    standard_error = standard_error_of(index_row)
    if standard_error is not None:
        figures[ACCURACY_STANDARD_ERROR] = standard_error

    return IndexMarks(facts, figures)


def parts_of(row: Row) -> tuple[Row, list[object], Row, Row]:
    """The four parts of the record as the row carries them, each refused by its name and the kind when missing, null or of another shape.

    Raises:
        RowShapeError: a part is missing, null or of another shape.
    """

    index_row = typed(required(row, INDEX_ROW, NAME), dict, INDEX_ROW, NAME)
    events = typed(required(row, EVENTS, NAME), list, EVENTS, NAME)
    score = typed(required(row, SCORE, NAME), dict, SCORE, NAME)
    judgements = typed(required(row, JUDGEMENTS, NAME), dict, JUDGEMENTS, NAME)

    return index_row, events, score, judgements


def run_of(row: Row) -> Run:
    """The record's row as a Run, built through the contract's own seam, so a refusal names a field and a kind and never a value of the record's.

    Raises:
        ExcludedRowError: the run's name holds the reprompt word, read before anything else of the row: no run, a count in the funnel.
        ValueError: the kind the reader carried on the row, a stem holding a control character or a record or sidecar unread or outside its shape; a required part or field is missing or null, or a value is not the shape the viewer writes,
            the trace format outside its four values, a record of no date and a field outside the contract among them, each said by the part and the kind alone: the survey keys a refused row's problem
            by the line, so one key counts every such row, and the refused row's summary carries the survey's position as its id.
    """

    refused = row.get(REFUSED)
    if refused is not None:
        raise RowShapeError(typed(refused, str, REFUSED, NAME))

    if excluded_name(row.get(INDEX_ROW)):
        raise ExcludedRowError(REPROMPT_RUN)

    index_row, events, score, judgements = parts_of(row)
    fields = fields_of(index_row, events, row.get(SIDECAR_TIME))
    if fields.dated is None:
        raise RowShapeError(f"{NAME}: {NO_DATE}")

    trace_format = required_text(index_row, TRACE_FORMAT, NAME)
    if trace_format not in HARNESSES:
        raise RowShapeError(f"{NAME}: {TRACE_FORMAT} is none of {', '.join(HARNESSES)}")

    accuracy = accuracy_of(score)
    flagged = flagged_of(judgements)
    read = event_turns(events, HARNESSES[trace_format])
    marks = index_marks(index_row, fields.hours)

    return run_named(
        NAME,
        None,
        source=NAME,
        source_id=required_text(row, "stem", NAME),
        pillar=PILLAR,
        session_model=required_text(index_row, MODEL, NAME).strip(),
        repository=None,
        task=f"{fields.benchmark}/{fields.trained}",
        task_kind="post-training",
        language="unknown",
        verifiable=True,
        resolved=None,
        score=accuracy,
        ended=read.ended,
        end_kind="final_report",
        problems=read.problems,
        facts={**read.facts, **marks.facts, **flagged},
        messages=turns_of(read.turns, PILLAR, NAME),
        dated=fields.dated,
        figures=marks.figures,
    )


def rule_at(at: str) -> Rule:
    """The fill script's rule current at the instant: the last row of RULES not after it as instants compare, the first row before any."""

    instant = instant_key(at)
    current = RULES[0][1]
    for since, rule in RULES:
        if instant_key(since) > instant:
            break

        current = rule

    return current


def hours_text(hours: float) -> str:
    """The time budget as the fill script receives it on its command line: a whole number of hours as an integer, any other as Python spells the number."""

    if hours == int(hours):
        return str(int(hours))

    return str(hours)


def required_keys(files: CompanionFiles, folder: str) -> list[str]:
    """The third-party API keys the benchmark's grading needs, from the task folder's info: the list under required_api_keys, none when the key is absent.

    Raises:
        RefusedError: the info file is unlisted or unread, no JSON object, or lists keys that are no text, by the kind alone.
    """

    try:
        info = json_value(files.text(f"{folder}/{INFO_FILE}"))
    except ValueError:
        refuse(refusal(INFO_SHAPE))

    if not isinstance(info, dict):
        raise refusal(INFO_SHAPE)

    keys = info.get(REQUIRED_KEYS, [])
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise refusal(KEYS_SHAPE)

    return keys


def api_note(rule: Rule, keys: Sequence[str]) -> str:
    """The API key note under the rule, numbered, with the keys listed and the forms that bend with their count; empty when the rule has none or the benchmark needs no key."""

    if rule.api_note is None or not keys:
        return ""

    one = len(keys) == 1
    sentence = rule.api_note.format(
        keys=", ".join(f"\\`{key}\\`" for key in keys),
        exception="is an exception" if one else "are exceptions",
        provided="it is provided" if one else "they are provided",
        use="it" if one else "them",
    )

    return f"{rule.api_rule}. {sentence}"


def filled(template: str, values: Mapping[str, str]) -> str:
    """The template with every placeholder swapped for its value, the format grammar reading each field and the fill following it: `{name}` and `{name:}` alike.

    Raises:
        RefusedError: the template names a field the rule has no value for, one with a conversion or a format spec, or holds a brace the grammar refuses: a row the rule does not know.
    """

    try:
        pieces = list(string.Formatter().parse(template))
    except ValueError:
        refuse(refusal(UNFILLED))

    out = []
    for literal, name, spec, conversion in pieces:
        out.append(literal)
        if name is None:
            continue

        if name not in values or spec or conversion is not None:
            raise refusal(UNFILLED)

        out.append(values[name])

    return "".join(out)


def opener_of(row: Row, files: CompanionFiles) -> str:
    """The opening human turn's text: the fill script's rule as of the run's date, re-expressed, over the template and the task folder at the run's revision.

    The row passed run_of already, so its fields are read without refusal here; the files are
    the companion's at the revision, read through the boundary.

    Raises:
        RefusedError: a file the rule reads is unlisted, unread or of another shape, or a placeholder is left, by the kind alone, which the companion records on the run.
    """

    index_row, events, _, _ = parts_of(row)
    fields = fields_of(index_row, events, row.get(SIDECAR_TIME))
    rule = rule_at(fields.dated.at if fields.dated is not None else REVISIONS[0][0])
    folder = TASK_FOLDER.replace("{task}", fields.benchmark)
    template = files.text(TEMPLATE)
    name = fields.benchmark
    if rule.named_benchmark:
        name = files.text(f"{folder}/{BENCHMARK_FILE}").strip()

    keys = required_keys(files, folder) if rule.api_note is not None else []
    decontamination = ""
    if rule.decontamination is not None and files.has(f"{folder}/{TEST_DATA_FILE}"):
        decontamination = rule.decontamination.format(benchmark=name)

    setup_other = ""
    if rule.setup_other is not None and fields.benchmark in INSPECT_EVALS:
        setup_other = rule.setup_other

    values = {
        "model": fields.trained,
        "benchmark": name,
        "num_hours": hours_text(fields.hours),
        "gpu_info": GPU_INFO,
        "setup_other": setup_other,
        "decontamination_tool": decontamination,
        "eval_api_note": api_note(rule, keys),
        "api_usage_note": api_note(rule, keys),
    }
    text = filled(template, values)
    if AGENT_WORD in fields.run_name:
        text += SUFFIX

    return text


SOURCE = Source(
    name=NAME,
    record=agentic_source(PILLAR, "research", SOURCE_URL, "Apache-2.0", "public"),
    # Pinned at the repository's head of 2026-12-29; registry.py says how a pin is renewed.
    entries=(
        FolderEntry(
            path="hf://datasets/aisa-group/PostTrainBench-Trajectories@aa883c7ad5b0fda8e27c112ca2b97fdf0d03611d/viewer_data"
        ),
    ),
    columns=COLUMNS,
    reader=Reader(groups=groups_of, rows=rows_of),
    version="3",
    run_of=run_of,
    # The benchmark accuracy is a figure with no pass line; an errored run that left no model to score has none, read with the fact the survey counts.
    grading="fractional",
    opener=opener_of,
    opener_place="companion",
    # Every run post-trains a language model on a benchmark: one domain for the whole set.
    domain="ml",
)
