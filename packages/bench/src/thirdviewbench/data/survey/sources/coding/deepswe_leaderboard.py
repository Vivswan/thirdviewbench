"""datacurve/deep-swe-leaderboard: the DeepSWE leaderboard's evaluation artifacts, one folder per job under raw/jobs, each holding one run folder per trajectory with result.json, agent/trajectory.json and verifier/reward.txt.

Every job ran mini-swe-agent under Harbor, whose trajectory.json is ATIF v1, the single-document
form the dataset ships, so this adapter declares it by the one parse and forward of the v1 module
at its read boundary, before the steps go through the bench's v2 reader, and the model is the
trajectory's own session model; the day the dataset ships v2, that call goes. A listing of the whole repository was
cut at 100,000 files, so the reader lists the job folders, then each job's run folders, and reads a
folder's three files by name. A job folder with no run folder is counted in the plan line and in
the funnel's exclusions, not read, a run folder lacking one of its three files is said once by its
position and excluded, not read, and a file that is there but outside its shape is refused by the
row's position: no line names a
folder taken from a listing, a listing or a read that fails names the position and the kind, and
the run's source id is result.json's own id, never a path. The reward is one integer or decimal
on the file's one line, no exponent, the full reward 1. The repository and its language live in
the leaderboard's corpus, which the folders do not carry.

The run's end is read from two records and the turns stay as the log carries them.

result.json is Harbor's record of the run. exception_info null is no error recorded and the run
ended, a mapping is the error that ended it, its text compared with nothing and copied nowhere,
and the key absent is never an end.

agent/trajectory.json is mini-swe-agent's log converted to ATIF, and mini-swe-agent ends a run on
the agent's submission: the command its instructions name, `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
(SWE-agent/mini-swe-agent, src/minisweagent/config/mini.yaml). The environment runs it, reads the
marker on the output's first line with a return code of 0, and raises Submitted carrying an exit
message in place of the observation (src/minisweagent/environments/local.py, _check_finished; the
docker and singularity environments repeat it); the agent loop appends that exit message and stops
(src/minisweagent/agents/default.py, run).

Harbor's conversion of that log makes steps of the system message, the opening user message and
the assistant messages, hangs the tool messages and any later user message on the last agent step
as its observation, and drops the exit message, which matches no branch (laude-institute/harbor,
src/harbor/agents/installed/mini_swe_agent.py). So a submitted run's last step is the agent step
whose tool call holds the command, with no observation.

A run the harness recorded no error for whose closing step is the agent's, a call's command carrying
the marker as a whole word, declares the source_end kind, so the complete filter reads its end from
the record. Every other run declares final_report, and the filter reads its turns as it reads any
run's: the opening alone, a step cut by a limit with its observation last, and a closing report
with no call among them. A command's text is matched and copied nowhere.
"""

import re
import sys
from collections.abc import Iterator, Sequence

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.root import Pillar
from thirdviewbench.contracts.survey.declared import FolderEntry
from thirdviewbench.contracts.survey.run import EndKind, Message, Run, ToolCall
from thirdviewbench.data.survey.sources.declared import Boundary, failure_kind
from thirdviewbench.data.survey.sources.formats import atif, atif_v1
from thirdviewbench.data.survey.sources.formats.folder import folders_under, read_bytes
from thirdviewbench.data.survey.sources.records import (
    ExcludedRowError,
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    agentic_source,
    category_of,
    parsed_json,
    required,
    required_text,
    turns_of,
    typed,
)

# The name in the registry and where the set is published.
NAME = "deepswe-leaderboard"

# The pillar the source belongs to.
PILLAR: Pillar = "coding"
SOURCE_URL = "https://huggingface.co/datasets/datacurve/deep-swe-leaderboard"

# The three files of a run folder, which sits at <location>/<job>/<run>, by their paths inside it, in the order they are read.
RESULT = "result.json"
TRAJECTORY = "agent/trajectory.json"
REWARD = "verifier/reward.txt"
FILES = (RESULT, TRAJECTORY, REWARD)

# The row a run folder becomes: its position in the plan, which a refusal names in place of the folder, its two JSON files parsed and the reward file's text.
COLUMNS = ("position", "lacks", "result", "trajectory", "reward")

# The kind a run folder lacking one of the three files is excluded under, by the file.
LACKING = {name: f"a run folder lacking {name}, excluded" for name in FILES}

# The kind a job folder with no run folder under it is excluded under, counted at listing, since no row of it travels.
NO_RUN_FOLDER = "a job folder with no run folder, excluded"

# The one form the reward file takes, one integer or decimal with no exponent, and the number that resolves the run.
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
FULL_REWARD = 1

# result.json's record of the error that ended the run, null when none did; its text is never read.
EXCEPTION = "exception_info"

# The word mini-swe-agent reads on the first line of a command's output as the agent's submission (SWE-agent/mini-swe-agent, src/minisweagent/environments/local.py, _check_finished), which the agent's closing command echoes.
MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# The marker as a whole word, looked for in the closing step's commands: a longer word around it is not the marker.
SUBMISSION = re.compile(rf"\b{MARKER}\b")


def groups_of(
    boundary: Boundary, location: str, columns: Sequence[str]
) -> list[RowGroup]:
    """One group per run folder under the jobs folder, one row each, in path order, the job folders listed first and each job's folders on their own. No file is listed, so the bytes a read fetches are not known here and stand at zero.

    Args:
        boundary: the boundary every listing goes through.
        location: the jobs folder, on the hub or on disk.
        columns: the row's keys, which must be COLUMNS.

    Returns:
        One RowGroup per run folder, a job folder with none counted on stderr and into the listing under NO_RUN_FOLDER, excluded in the funnel.

    Raises:
        ValueError: a column asked for is none the folder reader yields, or a job folder could not be listed, named by its position and the failure's kind.
        OSError: the location is not there or holds no folder, or the hub refused or failed listing it.
    """

    missing = [column for column in columns if column not in COLUMNS]
    if missing:
        raise ValueError(boundary.worded(f"no column {', '.join(missing)}"))

    jobs = folders_under(boundary, location)
    folders: list[str] = []
    empty = 0
    for index, job in enumerate(jobs, 1):
        try:
            folders.extend(folders_under(boundary, job))
        except FileNotFoundError:
            empty += 1
        except OSError as error:
            refuse(ValueError(f"{NAME}: job {index}: {failure_kind(error)}"))

    print(
        f"{NAME}: {len(folders)} run folder(s) in {len(jobs) - empty} job folder(s), "
        f"{empty} empty job folder(s) not read",
        file=sys.stderr,
    )
    boundary.left_out(NO_RUN_FOLDER, empty)

    return [RowGroup(folder, index, 1, 0) for index, folder in enumerate(folders)]


def text_in(boundary: Boundary, group: RowGroup, name: str) -> str | None:
    """The named file of the group's run folder, whole, as text, or None when the folder lacks it.

    Raises:
        ValueError: the file cannot be read, or is no UTF-8, named by the row's position, the file's name and the kind, never the folder's path.
    """

    where = f"row {group.index + 1} {name}"
    try:
        return read_bytes(boundary, f"{group.location}/{name}").decode("utf-8")
    except FileNotFoundError:
        return None
    except OSError as error:
        refuse(ValueError(f"{NAME}: {where}: {failure_kind(error)}"))
    except UnicodeDecodeError as error:
        refuse(ValueError(f"{NAME}: {where}: {category_of(error)}"))


def rows_of(
    boundary: Boundary, group: RowGroup, columns: Sequence[str], limit: int | None
) -> Iterator[Row]:
    """The run folder's one row: the row's position, the file it lacks or None, the two JSON files parsed and the reward file's text.

    A folder lacking one of the three files is said once on stderr by its position and yields its
    row with the lack named and its parts None, which run_of excludes.

    Raises:
        ValueError: a file cannot be read, is no UTF-8 or no JSON, named by the row's position and the file's name.
    """

    del columns
    if limit == 0:
        return

    position = group.index + 1
    texts: dict[str, str] = {}
    for name in FILES:
        text = text_in(boundary, group, name)
        if text is None:
            print(
                f"{NAME}: row {position} lacks {name} and is excluded", file=sys.stderr
            )
            yield {
                "position": position,
                "lacks": name,
                "result": None,
                "trajectory": None,
                "reward": None,
            }
            return

        texts[name] = text

    yield {
        "position": position,
        "lacks": None,
        "result": parsed_json(texts[RESULT], f"row {position} {RESULT}", NAME),
        "trajectory": parsed_json(
            texts[TRAJECTORY], f"row {position} {TRAJECTORY}", NAME
        ),
        "reward": texts[REWARD],
    }


def reward_of(text: str, where: str) -> float:
    """The reward the reward file holds, one integer or decimal on its one line.

    Raises:
        RowShapeError: the text is anything else, named by the row and the file, never by its words.
    """

    if NUMBER.fullmatch(text.strip()) is None:
        raise RowShapeError(f"{NAME}: {where} {REWARD} is not one number")

    return float(text)


def ended_of(result: dict[str, object], where: str) -> bool:
    """Whether the harness recorded no error for the run: result.json's exception_info present and null. A mapping is the harness's record of the error that ended the run, its text left unread, and the key absent is never an end.

    Raises:
        RowShapeError: the key holds neither null nor a mapping.
    """

    if EXCEPTION not in result:
        return False

    error = result[EXCEPTION]
    if error is None:
        return True

    typed(error, dict, f"{where} {EXCEPTION}", NAME)

    return False


def command_of(call: ToolCall) -> str:
    """The command the call runs, as the source gave it: the bare string, or the arguments' command; empty where the call runs none."""

    match call.arguments:
        case str() as command:
            return command
        case {"command": str() as command}:
            return command
        case _:
            return ""


def submits(messages: Sequence[Message]) -> bool:
    """Whether the run's closing step is the agent's submission: the last assistant turn, with nothing but tool results after it, makes a call whose command carries the marker as a whole word. The commands' text is matched and kept by nothing."""

    for message in reversed(messages):
        if message.kind == "tool_result":
            continue

        if message.kind != "assistant":
            return False

        return any(SUBMISSION.search(command_of(call)) for call in message.tool_calls)

    return False


def end_kind_of(ended: bool, messages: Sequence[Message]) -> EndKind:
    """The kind of end the run declares: source_end for a run the harness recorded no error for whose closing step submits, final_report for every other."""

    if ended and submits(messages):
        return "source_end"

    return "final_report"


def run_of(row: Row) -> Run:
    """The run folder's row as a Run, its source id the one result.json records.

    Raises:
        ExcludedRowError: the folder lacks one of the three files, read before anything else of the row: no run, a count in the funnel under the file.
        ValueError: a required field is missing or null, or a value is not the shape the leaderboard writes, named by the row's position.
        RowShapeError: the trajectory is outside ATIF v1 as the forward reads it or outside ATIF v2 as the reader holds it, or its model name is blank, each by the file's place and the kind alone, so the funnel keys the kind; the survey adds the row.
    """

    position = typed(required(row, "position", NAME), int, "a row's position", NAME)
    lacks = row.get("lacks")
    if lacks is not None:
        raise ExcludedRowError(LACKING[typed(lacks, str, "a row's lacks", NAME)])

    where = f"row {position}"
    result = typed(
        required(row, "result", NAME, position), dict, f"{where} {RESULT}", NAME
    )
    trajectory = typed(
        required(row, "trajectory", NAME, position), dict, f"{where} {TRAJECTORY}", NAME
    )
    # The dataset ships ATIF v1: the one declaration, the one parse and the forward at the boundary, never a look at the document.
    # From here to the reader a refusal names the file's place and the kind alone, never the row: the survey adds the
    # row's position to its summary, so the funnel keys the kind.
    try:
        records = atif_v1.forward(atif_v1.parsed(trajectory, TRAJECTORY), TRAJECTORY)
    except atif_v1.ForwardError as error:
        refuse(RowShapeError(f"{NAME}: {error}"))
    read = atif.root_of(atif.document_of(records, NAME, TRAJECTORY), NAME, TRAJECTORY)
    # The blank is refused here, by the kind alone, so the funnel counts it under one key and the Run's contract never renders pydantic's input_value for it.
    model = read.record.trajectory.agent.model
    if model is None or model.name is None or not model.name.strip():
        raise RowShapeError(f"{NAME}: has an empty model_name")
    reward = reward_of(required_text(row, "reward", NAME, position), where)
    ended = ended_of(result, where)
    messages = turns_of(atif.turns_of(read, NAME, TRAJECTORY), PILLAR, NAME, position)

    return Run(
        source=NAME,
        source_id=required_text(result, "id", NAME, position),
        pillar=PILLAR,
        session_model=model.name.strip(),
        repository=None,
        task=required_text(result, "task_name", NAME, position),
        task_kind="feature",
        language="unknown",
        verifiable=True,
        resolved=reward == FULL_REWARD,
        ended=ended,
        end_kind=end_kind_of(ended, messages),
        problems=(atif.NO_STEPS,) if not read.steps else (),
        messages=messages,
    )


SOURCE = Source(
    name=NAME,
    record=agentic_source(PILLAR, "swe", SOURCE_URL, "CC-BY-4.0", "public"),
    # Pinned at the repository's head of 2026-12-28; registry.py says how a pin is renewed.
    entries=(
        FolderEntry(
            path="hf://datasets/datacurve/deep-swe-leaderboard@0618ccdd613e1f0043604f8f4474321e7fe12e29/raw/jobs"
        ),
    ),
    columns=COLUMNS,
    reader=Reader(groups=groups_of, rows=rows_of),
    version="1",
    run_of=run_of,
    # The verifier's reward is the full reward, 1, or not: the source's own pass-or-fail verdict.
    grading="pass_fail",
)
