"""The replay contexts over the hand-written tier.

The four placements at distance 0 and at a larger one with the haystack, the baseline beside each, the
distance measured by the tier file's tokenizer, a smaller distance a suffix of a larger, the hash stable across
runs, and the refusals by place.
"""

import ast
import errno
import hashlib
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
import tiktoken
from helpers.contracts import place_among
from helpers.endpoint import KEY_VARIABLE
from helpers.replay import (
    FIRST,
    FIRST_QUERY,
    FIRST_USER_TURN,
    HAYSTACK_1,
    HAYSTACK_2,
    HAYSTACK_3,
    HAYSTACK_4,
    INDEXED,
    LAST_USER_TURN,
    ROW_A,
    RULES_PROFILE,
    RULES_SHORT,
    SECOND,
    SESSION_A,
    SESSION_B,
    SESSION_T1,
    SESSIONS,
    SOURCE,
    SYSTEM_PROMPT,
    TOKENS_A,
    TOKENS_H2,
    TOKENS_H4,
    TRAJECTORY_1,
    TRAJECTORY_2,
    TURNS_A,
    TURNS_H4,
    call,
    id_of,
    message,
    messages_of,
    options,
    replacing,
    run_tier,
    with_messages,
)
from helpers.root import rewritten_row, write_table
from helpers.root import run as root_check

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import style_of
from thirdviewbench.contracts.run import (
    HARNESS_PLACEMENTS,
    PLACEMENTS,
    ByCount,
    BySplit,
    Context,
    Placement,
    SentAssistant,
    SentTool,
    SentToolCall,
    ToolTurns,
)
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    SESSIONS_FILE,
    TASKS_FILE,
    Checkpoint,
    ContinuationRow,
    SessionRow,
    StoreReason,
    survey_message,
)
from thirdviewbench.contracts.store import Message as LeanMessage
from thirdviewbench.contracts.survey.run import (
    Message,
    MessageRole,
    ToolCall,
    TruncatedText,
    TurnKind,
)
from thirdviewbench.data import store
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    SESSIONS_TABLE,
    TASKS_TABLE,
    Reader,
)
from thirdviewbench.data.survey.sources.records import rendered_text
from thirdviewbench.readers.strict_yaml import loaded_yaml
from thirdviewbench.run.replay.contexts import (
    NO_CALL,
    Body,
    RenderedCall,
    RenderedTurn,
    baseline_of,
    body_of,
    call_id,
    cut_to,
    measure_of,
    placed,
    rendered,
    wire_text,
)
from thirdviewbench.run.replay.rule import read_rule
from thirdviewbench.run.replay.run import planned
from thirdviewbench.run.replay.tier import (
    Coordinates,
    haystack_of,
    read_tier,
    selected,
)
from thirdviewbench.run.replay.util import RunError
from thirdviewbench.workers import PACKAGE, ROOT, Endpoint

# The tier file's tokenizer, asked outside the package, so a count here is tiktoken's own and never the runner's.
ENCODING = tiktoken.get_encoding("o200k_base")

# The tokens of every haystack episode of the tier, as rendered: 39, 34, 76 and 60.
TOKENS_HAYSTACK = 39 + 34 + 76 + 60

# The runner's package, whose every refusal, exit and printed line names a trajectory by its place and never by its id, and the calls that make such a line.
RUN_PACKAGE = PACKAGE / "src" / "thirdviewbench" / "run"
LINE_MAKERS = frozenset({"RunError", "refuse", "print", "SystemExit", "error"})

# The one source's tables under a scratch tier, as the check lists them.
SESSIONS_PATH = Path("sources") / SOURCE / SESSIONS_FILE
TRAJECTORIES_PATH = Path("sources") / SOURCE / TASKS_FILE
CONTINUATIONS_PATH = Path("sources") / SOURCE / CONTINUATIONS_FILE


def count(text: str) -> int:
    """The count tiktoken gives a text."""

    return len(ENCODING.encode_ordinary(text))


def bodies(
    root: Path, distances: list[int], trajectory: str = FIRST
) -> dict[int, Body]:
    """The body of a trajectory's own session to each distance over the scratch tier at `root`, the haystack walked as the runner walks it."""

    tier = read_tier(root)
    measure = measure_of(tier.declared.tokenizer)
    pointer = tier.pointers[trajectory]
    session = rendered(
        stripped_messages(tier.messages(pointer.session)),
        measure,
        trajectory,
    )
    episodes = haystack_of(tier, pointer)

    def load(ref: str) -> list:
        return rendered(
            stripped_messages(tier.messages(ref)), measure, ref.split("/", 1)[1]
        )

    return {
        distance: body_of(pointer.place(), session, episodes, distance, measure, load)
        for distance in distances
    }


def contexts_at(root: Path, distance: int) -> dict[Placement, Context]:
    """The first query's context at `distance` under each placement, with the short rule."""

    rule = read_rule([RULES_PROFILE])
    measure = measure_of("o200k_base")
    body = bodies(root, [distance])[distance]

    return {
        placement: placed(
            body, placement, rule.texts["short"], FIRST_QUERY, measure, "tool"
        )
        for placement in PLACEMENTS
        if placement not in HARNESS_PLACEMENTS
    }


def test_the_tier_passes_root_check_and_two_rows_under_one_source_id_are_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What would drift silently: the runner's tier written as a store the check would refuse, which the runner's tests read all the same (the case dropped while the tier stayed JSON Lines, back over the store).

    root check through the command runs every check green over the scratch store and counts the
    sessions the index holds under both sources; over the same store with the last row of the
    first source given the preceding row's source id, it names that file and both rows, the id in
    no line, nothing else.
    """

    root = run_tier(tmp_path)

    code, checks, problems = root_check([str(root)], capsys)

    assert (code, problems) == (0, [])
    names = [line.split(":")[0] for line in checks]
    assert names == [
        "phase",
        "layout",
        "sessions",
        "trajectories",
        "continuations",
        "ignored",
        "overlap",
        "embeddings",
        "tier",
    ]
    sources = {row.source for row in INDEXED}
    assert checks[names.index("sessions")] == (
        f"sessions: {len(INDEXED)} session(s) under {len(sources)} source(s)"
    )

    repeated = SESSIONS[5].model_copy(update={"source_id": SESSIONS[4].source_id})
    write_table(root / SESSIONS_PATH, SESSIONS_TABLE, [*SESSIONS[:5], repeated])
    code, _, problems = root_check([str(root)], capsys)

    assert (code, problems) == (
        1,
        [
            f"sessions: {SESSIONS_PATH}: row 6: names the source id of row 5",
            f"1 problem(s) under {root}",
        ],
    )
    assert SESSIONS[4].source_id not in problems[0]


def test_a_session_is_fetched_by_its_coordinates_reading_one_row_group_and_no_message_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index holds every session the check counted by its coordinates, and a fetch reads the row's group alone, giving the hand-written row's messages in the survey's form, the kind as stored.

    The index is built from three scalar columns of each source's sessions table and the
    tasks table whole, no message read. What would drift silently: a reader walking the whole
    sessions file per session, which the store's lazy path exists to avoid.
    """

    root = run_tier(tmp_path)
    files: dict[int, str] = {}
    reads: list[tuple[str, int, int | None, list[str] | None]] = []
    opened = store.opened
    records = Reader.records

    @contextmanager
    def named(path: Path) -> Generator[Reader]:
        with opened(path) as reader:
            files[id(reader)] = path.name
            yield reader

    def counted(
        self: Reader, group: int, offset: int | None, columns: list[str] | None
    ) -> list[dict[str, object]]:
        reads.append((files[id(self)], group, offset, columns))
        return records(self, group, offset, columns)

    monkeypatch.setattr(store, "opened", named)
    monkeypatch.setattr(Reader, "records", counted)

    tier = read_tier(root)
    index_reads = list(reads)
    messages = tier.messages(SESSION_A)

    at = tier.index[SESSION_A]
    assert sorted(tier.index) == sorted(
        f"{row.source}/{row.session_sha256}" for row in INDEXED
    )
    assert len(tier.index) == len(INDEXED)
    assert at == Coordinates(root / SESSIONS_PATH, 0, 0)
    assert tier.index[SESSION_B] == Coordinates(root / SESSIONS_PATH, 0, 1)
    column_reads = [
        (SESSIONS_FILE, 0, None, [column])
        for _ in {row.source for row in INDEXED}
        for column in ("raw_session_sha256", "session_sha256", "source_id")
    ]
    assert sorted(index_reads) == sorted([*column_reads, (TASKS_FILE, 0, None, None)])
    assert reads[len(index_reads) :] == [(SESSIONS_FILE, at.group, at.offset, None)]
    assert messages == [survey_message(stored) for stored in ROW_A.messages]
    assert [stored.kind for stored in messages] == [
        "system",
        "human",
        "assistant",
        "tool_result",
        "assistant",
        "human",
        "assistant",
        "tool_result",
        "assistant",
    ]


def test_wrong_coordinates_and_a_missing_table_are_refused_by_position_and_kind(
    tmp_path: Path,
) -> None:
    """A row group the file lacks and an offset past the group's rows are each refused by the source's position and the store's figures; a table file gone, or tier.yaml gone, is the system's refusal with its errno.

    No line carries the tier's path or a session's words.
    """

    root = run_tier(tmp_path / "planted-folder")
    tier = read_tier(root)
    at = tier.index[SESSION_A]

    with pytest.raises(
        ValueError, match=r"^source 1: no row group 5: the file holds 1$"
    ) as group:
        replace(tier, index={SESSION_A: replace(at, group=5)}).messages(SESSION_A)
    with pytest.raises(
        ValueError, match=r"^source 1: row group 0: no row at offset 9, it holds 6$"
    ) as offset:
        replace(tier, index={SESSION_A: replace(at, offset=9)}).messages(SESSION_A)
    at.file.unlink()
    with pytest.raises(OSError) as missing:
        tier.messages(SESSION_A)
    (root / "tier.yaml").unlink()
    with pytest.raises(OSError) as gone:
        read_tier(root)

    assert (missing.value.errno, gone.value.errno) == (errno.ENOENT, errno.ENOENT)
    for refused in (group.value, offset.value):
        assert "planted" not in str(refused) and str(root) not in str(refused)
        assert FIRST_USER_TURN not in str(refused)


def test_the_checkpoints_a_session_resumes_from_are_its_continuation_rows_and_none_without_one(
    tmp_path: Path,
) -> None:
    """A session with a continuation row resumes from that row's checkpoints, in turn order, fetched by its coordinates; one with no row resumes from nothing; a file with two rows under one session is refused by both rows."""

    root = run_tier(tmp_path)
    row = ContinuationRow(
        source=SOURCE,
        session_sha256=id_of(SESSION_A),
        style=style_of(ROW_A.session_model),
        compactor_model="example:compactor-model",
        prompt_sha256="1" * 64,
        reviewer_model="example:reviewer-model",
        reviewer_prompt_sha256="2" * 64,
        facts_sha256=None,
        checkpoints=[
            Checkpoint(
                up_to_turn=5,
                up_to_tokens=40,
                text="The root was listed.",
                tokens=5,
                posted_tokens=60,
                provider_tokens=66,
            ),
            Checkpoint(
                up_to_turn=9,
                up_to_tokens=80,
                text="The src folder was listed too.",
                tokens=7,
                posted_tokens=70,
                provider_tokens=None,
            ),
        ],
    )
    write_table(root / CONTINUATIONS_PATH, CONTINUATIONS_TABLE, [row])

    tier = read_tier(root)

    assert sorted(tier.continuations) == [SESSION_A]
    assert tier.continuations[SESSION_A] == Coordinates(root / CONTINUATIONS_PATH, 0, 0)
    assert tier.checkpoints(SESSION_A) == row.checkpoints
    assert tier.checkpoints(SESSION_B) == []

    write_table(root / CONTINUATIONS_PATH, CONTINUATIONS_TABLE, [row, row])
    with pytest.raises(
        ValueError, match=r"^source 1 row 2: repeats the session of row 1$"
    ):
        read_tier(root)


def test_a_tool_result_under_the_user_role_is_no_human_turn_and_no_placement_opens_it(
    tmp_path: Path,
) -> None:
    """A harness that returns tool results as the user stores them under the user role with the kind tool_result: the replay sends such a turn back as a user message, cuts it as a result, and opens the human turns alone with the rule.

    What would drift silently: a reader deriving the kind from the role, which reads the result
    as the human's words and opens it with the rule under the every-turn and random-turn
    placements.
    """

    result = "src/app.py:3: unused import\nsrc/cli.py:9: line too long"
    planted = with_messages(
        ROW_A,
        [
            message("user", "Run the linter. One finding per line."),
            message("assistant", "", call("lint", path="src")),
            LeanMessage(
                role="user", kind="tool_result", text=result, cut=None, tool_calls=[]
            ),
            message("assistant", result),
            message("user", "Now the unused imports alone."),
            message("assistant", "src/app.py:3: unused import"),
        ],
    )
    root = run_tier(tmp_path, *replacing(planted))
    tier = read_tier(root)
    measure = measure_of(tier.declared.tokenizer)
    rule = read_rule([RULES_PROFILE])

    turns = rendered(
        stripped_messages(tier.messages(f"{SOURCE}/{planted.session_sha256}")),
        measure,
        FIRST,
    )
    body = body_of(FIRST, turns, [], 0, measure, lambda _ref: [])
    every = placed(
        body, "every_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )
    random = placed(
        body, "random_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )

    assert [(turn.role, turn.kind) for turn in turns] == [
        ("user", "human"),
        ("assistant", "assistant"),
        ("user", "tool_result"),
        ("assistant", "assistant"),
        ("user", "human"),
        ("assistant", "assistant"),
    ]
    assert [message.role for message in messages_of(every)[:-1]] == [
        turn.role for turn in turns
    ]
    assert [
        str(message.content).startswith(RULES_SHORT) for message in messages_of(every)
    ] == [True, False, False, False, True, False, False]
    assert messages_of(every)[2].content == result
    assert [
        str(message.content).startswith(RULES_SHORT) for message in messages_of(random)
    ] == [False, False, False, False, True, False, False]


@pytest.mark.parametrize(
    ("placement", "distance"),
    [("every_user_turn", 0), ("random_user_turn", 5)],
    ids=[
        "the rule's placement at distance 0",
        "the mid baseline at a distance that trims",
    ],
)
def test_a_session_with_no_human_turn_is_refused_by_the_trajectorys_place_never_its_session_id(
    placement: Placement, distance: int, tmp_path: Path
) -> None:
    """A session whose one user-role turn is a tool result reaches the placement handlers with no human turn to open: the plan refuses it by the trajectory's place, `no human turn`, and no session id reaches the line.

    What would drift silently: the handlers' `trajectory <id>` carrying the session's id, which
    the role predicate never reached on such a session because it opened the tool result.
    """

    result_only = with_messages(
        ROW_A,
        [
            LeanMessage(
                role="user",
                kind="tool_result",
                text="src/app.py:3: unused import\nsrc/cli.py:9: line too long",
                cut=None,
                tool_calls=[],
            ),
            message("assistant", "Two findings, one per file."),
        ],
    )
    sessions, trajectories = replacing(result_only)
    root = run_tier(tmp_path, sessions, trajectories)
    declared = root / "tier.yaml"
    declared.write_text(
        declared.read_text(encoding="utf-8").replace(FIRST, result_only.session_sha256),
        encoding="utf-8",
    )
    given = options(
        tmp_path / "out",
        Endpoint(base_url="http://127.0.0.1:9/v1", api_key_env=KEY_VARIABLE),
        tier=GivenFolder(Given(str(root)), root),
        selection=BySplit(kind="split", name="dev"),
        placements=(placement,),
        distances=(distance,),
    )

    with pytest.raises(
        ValueError,
        match=rf"^trajectory 1 of 2: {placement}: no human turn within the distance to open with the rule$",
    ) as refused:
        planned(given)

    assert result_only.session_sha256 not in str(refused.value)


def id_reaching_lines(source: str) -> list[int]:
    """The lines of `source` where an f-string under a refusal, an exit or a print interpolates an attribute named id: the trajectory's session id a line must never carry, which Pointer.place names by position."""

    found: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue

        func = node.func
        name = (
            func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        )
        if name not in LINE_MAKERS:
            continue

        for argument in node.args:
            for inner in ast.walk(argument):
                if isinstance(inner, ast.JoinedStr) and any(
                    isinstance(part, ast.Attribute) and part.attr == "id"
                    for part in ast.walk(inner)
                ):
                    found.add(inner.lineno)

    return sorted(found)


def test_no_refusal_exit_or_printed_line_under_run_interpolates_an_id() -> None:
    """What would drift silently: a new line under the runner's package naming a trajectory by its session, where every line names it by its place.

    Three reader rounds found the class once each; this census finds the next one.

    The call ids hash the trajectory's session id as their owner and reach no line in clear, so they are no
    line of this census; the control is a planted refusal the census finds by its line, beside a
    place-naming refusal and a seed string it leaves alone. It reads the f-strings in a sink's
    positional arguments alone: an id formatted into a local first, or passed by keyword, is
    not seen here, which the tune census's taint reading covers.
    """

    modules = sorted(RUN_PACKAGE.rglob("*.py"))
    found = {
        module.relative_to(ROOT).as_posix(): lines
        for module in modules
        if (lines := id_reaching_lines(module.read_text(encoding="utf-8")))
    }

    assert modules and found == {}

    planted = (
        'raise RunError(f"trajectory {pointer.id}: no row")\n'
        'refuse(RunError(f"{pointer.place()}: {error}"))\n'
        'random.Random(f"{seed}:{pointer.id}").shuffle(rest)\n'
        'print(f"{place}: {count} row(s)", file=sys.stderr)\n'
        'args.command.error(f"--model: {model.id} again")\n'
    )
    assert id_reaching_lines(planted) == [1, 5]


def test_a_row_outside_its_record_is_refused_by_position_and_kind_never_its_values_or_the_path(
    tmp_path: Path,
) -> None:
    """A planted session id, model id and folder name reach no line: a row the index cannot read is refused by the source's position, the row's coordinates, the field and the kind, and one the fetch cannot read the same way."""

    planted_model = "planted-model-9000"
    planted_id = "planted-session-id"
    root = run_tier(
        tmp_path / "planted-folder",
        sessions=[
            ROW_A.model_copy(update={"session_model": planted_model}),
            *SESSIONS[1:],
        ],
    )
    rewritten_row(SESSIONS_PATH, SessionRow, 1, session_sha256=planted_id)(root)

    with pytest.raises(ValueError) as index:
        read_tier(root)

    assert str(index.value).startswith(
        "source 1: row group 0, offset 0: session_sha256: String should match pattern"
    )

    rewritten_row(
        SESSIONS_PATH, SessionRow, 1, session_sha256=id_of(SESSION_A), turns=99
    )(root)
    tier = read_tier(root)
    with pytest.raises(ValueError) as fetch:
        tier.messages(SESSION_A)

    assert str(fetch.value) == (
        f"source 1: row group 0, offset 0: turns: {StoreReason.TURNS_NOT_THE_MESSAGES}"
    )
    assert "planted" in str(root)
    for refused in (index.value, fetch.value):
        assert planted_model not in str(refused)
        assert planted_id not in str(refused)
        assert "planted" not in str(refused)


def test_the_tier_reads_its_rows_by_session_and_walks_the_family_by_the_seed(
    tmp_path: Path,
) -> None:
    """The tasks table names the two trajectories by their sessions.

    Each row is found under its source, and the haystack walk is the rest of the family by the
    seed, no trajectory's own session among them and no session of another family, the same on
    every read. The other family's session is of the same setting, so the family alone keeps it out.
    """

    root = run_tier(tmp_path)
    tier = read_tier(root)

    assert (
        tier.tier_sha256
        == hashlib.sha256((root / "tier.yaml").read_bytes()).hexdigest()
    )
    assert sorted(tier.pointers) == sorted([FIRST, SECOND])
    assert tier.pointers[FIRST].session == SESSION_A
    first = haystack_of(tier, tier.pointers[FIRST])
    second = haystack_of(tier, tier.pointers[SECOND])
    family = sorted([HAYSTACK_1, HAYSTACK_2, HAYSTACK_3, HAYSTACK_4])
    assert sorted(first) == family
    assert sorted(second) == family
    assert SESSION_T1 in tier.index
    assert SESSION_T1 not in first and SESSION_T1 not in second
    assert haystack_of(read_tier(root), tier.pointers[FIRST]) == first


def test_the_session_renders_without_its_system_prompt_with_tool_calls_as_text(
    tmp_path: Path,
) -> None:
    """A rendered session drops the recorded system prompt, keeps the roles, and carries each tool call as a line of the assistant's content, the counts tiktoken's own."""

    tier = read_tier(run_tier(tmp_path))
    measure = measure_of(tier.declared.tokenizer)

    turns = rendered(stripped_messages(tier.messages(SESSION_A)), measure, FIRST)

    assert [turn.role for turn in turns] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [turn.tokens for turn in turns] == TURNS_A
    assert (turns[1].text, turns[1].calls) == (
        "",
        (
            RenderedCall(
                id=call_id(FIRST, 2, 1),
                name="ls",
                arguments={"path": "."},
                text="ls(path=.)",
            ),
        ),
    )
    assert wire_text(turns[1]) == "ls(path=.)"
    assert (turns[2].call_id, turns[6].call_id) == (
        call_id(FIRST, 2, 1),
        call_id(FIRST, 6, 1),
    )
    assert all(SYSTEM_PROMPT not in turn.text for turn in turns)
    assert [count(wire_text(turn)) for turn in turns] == TURNS_A


def test_a_harness_placement_is_refused_by_name_where_the_messages_are_assembled(
    tmp_path: Path,
) -> None:
    """A harness placement's context is the harness worker's to derive: the assembly refuses it by name instead of falling through to a user-turn branch and making a plain cell."""

    root = run_tier(tmp_path)
    rule = read_rule([RULES_PROFILE])
    measure = measure_of("o200k_base")
    body = bodies(root, [0])[0]

    for placement in sorted(HARNESS_PLACEMENTS):
        with pytest.raises(RunError, match=rf"^{placement}: is a harness placement"):
            placed(body, placement, rule.texts["short"], FIRST_QUERY, measure, "tool")


def test_distance_zero_is_the_session_alone_and_each_placement_puts_the_rule_where_it_says(
    tmp_path: Path,
) -> None:
    """At distance 0 the body is the whole session, no haystack and no trim.

    The system placement puts the rule first, the first-turn placement opens the first user turn, the
    random-turn placement opens the session's last user turn, the every-turn placement opens both, and the
    query is last and bare under each.
    """

    root = run_tier(tmp_path)
    body = bodies(root, [0])[0]
    found = contexts_at(root, 0)
    session_contents = [turn.text for turn in body.turns]

    assert body == Body(
        distance=0,
        turns=body.turns,
        haystack=[],
        haystack_tokens=0,
        stacked=0,
        trimmed=False,
        before=[],
    )
    system = found["system"]
    assert [message.role for message in messages_of(system)] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert messages_of(system)[0].content == RULES_SHORT
    assert [
        message.content for message in messages_of(system)[1:-1]
    ] == session_contents
    assert messages_of(system)[-1].content == FIRST_QUERY
    assert (
        system.measured,
        system.haystack_tokens,
        system.haystack,
        system.trimmed,
    ) == (TOKENS_A, 0, [], False)

    first = found["first_user_turn"]
    assert messages_of(first)[0].role == "user"
    assert messages_of(first)[0].content == f"{RULES_SHORT}\n\n{FIRST_USER_TURN}"
    assert [message.content for message in messages_of(first)[1:]] == [
        *session_contents[1:],
        FIRST_QUERY,
    ]
    assert first.measured == TOKENS_A

    random = found["random_user_turn"]
    assert messages_of(random)[4].content == f"{RULES_SHORT}\n\n{LAST_USER_TURN}"
    assert [message.content for message in messages_of(random)[:4]] == session_contents[
        :4
    ]
    assert random.measured == sum(TURNS_A[4:])

    every = found["every_user_turn"]
    assert messages_of(every)[0].content == f"{RULES_SHORT}\n\n{FIRST_USER_TURN}"
    assert messages_of(every)[4].content == f"{RULES_SHORT}\n\n{LAST_USER_TURN}"
    assert messages_of(every)[-1].content == FIRST_QUERY
    assert every.measured == TURNS_A[0] + sum(TURNS_A[1:4]) + count(
        f"{RULES_SHORT}\n\n{LAST_USER_TURN}"
    ) + sum(TURNS_A[5:])

    for context in found.values():
        assert all(
            SYSTEM_PROMPT not in message.content for message in messages_of(context)
        )
        assert (context.rule_hash is not None, context.tool_turns) == (True, "tool")
    assert system.tokens == TOKENS_A + count(RULES_SHORT) + count(FIRST_QUERY)
    call = messages_of(system)[2]
    assert isinstance(call, SentAssistant)
    assert call.tool_calls[0].id == call_id(FIRST, 2, 1)
    result = messages_of(system)[3]
    assert isinstance(result, SentTool)
    assert result.tool_call_id == call_id(FIRST, 2, 1)


def test_a_larger_distance_stacks_the_haystack_cut_at_its_start_and_a_smaller_one_is_a_suffix(
    tmp_path: Path,
) -> None:
    """The haystack stacks before the session, cut at its start, and a smaller distance is a suffix.

    The seed walks the first trajectory's family as the fourth episode, the second, the first, the
    third. At 100 tokens the nearest episode is stacked before the session and cut at its start so
    the body is exactly 100, at 150 the second episode's tail joins before it, the 100 body is a
    suffix of the 150 body, and the system placement measures the distance exactly while a
    user-turn placement measures from the rule. At 122 the cut falls inside the nearest episode's
    tool-calling assistant turn: the surviving suffix is text, with no structured call left.
    """

    root = run_tier(tmp_path)
    found = bodies(root, [100, 122, 150])

    hundred, long = found[100], found[150]
    assert sum(turn.tokens for turn in hundred.turns) == 100
    assert sum(turn.tokens for turn in long.turns) == 150
    assert (hundred.haystack, hundred.haystack_tokens, hundred.trimmed) == (
        [HAYSTACK_4],
        100 - TOKENS_A,
        False,
    )
    assert (long.haystack, long.haystack_tokens, long.trimmed) == (
        [HAYSTACK_4, HAYSTACK_2],
        150 - TOKENS_A,
        False,
    )
    tier = read_tier(root)
    measure = measure_of(tier.declared.tokenizer)
    contents = {
        ref: [
            wire_text(turn)
            for turn in rendered(
                stripped_messages(tier.messages(ref)), measure, ref.split("/", 1)[1]
            )
        ]
        for ref in (HAYSTACK_4, HAYSTACK_2)
    }
    assert hundred.turns[0].role == "tool"
    assert contents[HAYSTACK_4][2].endswith(wire_text(hundred.turns[0]))
    assert wire_text(hundred.turns[0]) != contents[HAYSTACK_4][2]
    assert hundred.turns[0].tokens == 100 - TOKENS_A - TURNS_H4[3]
    assert count(wire_text(hundred.turns[0])) == hundred.turns[0].tokens
    assert [wire_text(turn) for turn in hundred.turns[1:]] == [
        wire_text(turn) for turn in long.turns[-len(hundred.turns) + 1 :]
    ]
    assert wire_text(long.turns[-len(hundred.turns)]).endswith(
        wire_text(hundred.turns[0])
    )
    assert wire_text(long.turns[0]) == contents[HAYSTACK_2][2]

    three = bodies(root, [TOKENS_A + TOKENS_H4 + TOKENS_H2 + 30])[
        TOKENS_A + TOKENS_H4 + TOKENS_H2 + 30
    ]
    assert three.haystack[:2] == [HAYSTACK_4, HAYSTACK_2]
    assert len(three.haystack) == 3
    assert [wire_text(turn) for turn in three.turns[-16:-8]] == contents[
        HAYSTACK_2
    ] + contents[HAYSTACK_4]

    rule = read_rule([RULES_PROFILE])
    measure = measure_of("o200k_base")
    system = placed(
        hundred, "system", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )
    first = placed(
        hundred, "first_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )
    random = placed(
        hundred, "random_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )

    assert system.measured == 100
    assert system.haystack == [HAYSTACK_4]
    assert first.measured == TOKENS_A
    assert messages_of(first)[2].content == f"{RULES_SHORT}\n\n{FIRST_USER_TURN}"
    assert [message.role for message in messages_of(random)[:4]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages_of(random)[0].content == "Which tests cover the parser? Names only."
    call = messages_of(random)[1]
    assert isinstance(call, SentAssistant)
    assert call.tool_calls[0].name == "grep"
    result = messages_of(random)[2]
    assert isinstance(result, SentTool)
    assert result.tool_call_id == call.tool_calls[0].id
    assert messages_of(random)[2].content == "tests/test_parser.py\ntests/test_cli.py"
    assert messages_of(random)[6].content == f"{RULES_SHORT}\n\n{FIRST_USER_TURN}"
    assert random.measured == TOKENS_A
    cut = found[122].turns[0]
    assert (found[122].haystack, cut.role, cut.calls) == ([HAYSTACK_4], "assistant", ())
    assert "wc(path=src)".endswith(cut.text) and cut.text != "wc(path=src)"
    assert cut.tokens == 122 - TOKENS_A - TURNS_H4[2] - TURNS_H4[3]
    assert count(cut.text) == cut.tokens


def test_a_session_longer_than_the_distance_is_trimmed_from_its_start(
    tmp_path: Path,
) -> None:
    """At 60 tokens session A, 74 long, is cut from its start to exactly 60 and no haystack is stacked: its first user turn keeps its last four tokens, so the first-turn placement measures the distance exactly."""

    body = bodies(run_tier(tmp_path), [60])[60]

    assert sum(turn.tokens for turn in body.turns) == 60
    assert (body.haystack, body.haystack_tokens, body.trimmed) == ([], 0, True)
    assert body.turns[0].role == "user"
    assert FIRST_USER_TURN.endswith(body.turns[0].text)
    assert body.turns[0].text != FIRST_USER_TURN
    assert (body.turns[0].tokens, count(body.turns[0].text)) == (4, 4)
    assert [turn.tokens for turn in body.turns[1:]] == TURNS_A[1:]
    rule = read_rule([RULES_PROFILE])
    assert (
        placed(
            body,
            "first_user_turn",
            rule.texts["short"],
            FIRST_QUERY,
            measure_of("o200k_base"),
            "tool",
        ).measured
        == 60
    )


def test_the_baseline_is_the_context_minus_the_rule_one_per_family(
    tmp_path: Path,
) -> None:
    """The start family's baseline is the system context's messages without the system message, the mid family's puts the episode before as the random-turn context does, both hash apart from their rule-bearing twins and carry no rule hash."""

    body = bodies(run_tier(tmp_path), [100])[100]
    rule = read_rule([RULES_PROFILE])
    measure = measure_of("o200k_base")
    system = placed(body, "system", rule.texts["short"], FIRST_QUERY, measure, "tool")
    random = placed(
        body, "random_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
    )

    start = baseline_of(body, "start", FIRST_QUERY, measure, "tool")
    mid = baseline_of(body, "mid", FIRST_QUERY, measure, "tool")

    assert messages_of(start) == messages_of(system)[1:]
    assert start.rule_hash is None
    assert start.hash != system.hash
    assert [message.content for message in messages_of(mid)] == [
        message.content.replace(f"{RULES_SHORT}\n\n", "")
        for message in messages_of(random)
    ]
    assert mid.hash not in (random.hash, start.hash)
    assert (start.measured, mid.measured) == (100, TOKENS_A)


def test_the_context_hash_is_stable_across_two_runs_and_apart_per_placement(
    tmp_path: Path,
) -> None:
    """Two assemblies of one cell hash the same, and the four placements hash apart."""

    root = run_tier(tmp_path)
    first = contexts_at(root, 100)
    second = contexts_at(root, 100)

    assert {placement: context.hash for placement, context in first.items()} == {
        placement: context.hash for placement, context in second.items()
    }
    assert len({context.hash for context in first.values()}) == 4


def test_a_distance_the_haystack_cannot_reach_is_refused_by_the_trajectory_and_the_figure(
    tmp_path: Path,
) -> None:
    """A distance past what the session and every haystack episode hold is refused naming the trajectory by its place and the distance, never a session's text, a session's id or the tier's path."""

    root = run_tier(tmp_path)
    with pytest.raises(
        ValueError,
        match=rf"^trajectory 1 of 2 cannot reach distance 100000: its session and the haystack hold {TOKENS_A + TOKENS_HAYSTACK} tokens$",
    ) as refused:
        bodies(root, [100000])

    assert FIRST_USER_TURN not in str(refused.value)
    assert str(root) not in str(refused.value)


def test_the_random_placement_past_distance_zero_needs_an_episode_before_the_rule(
    tmp_path: Path,
) -> None:
    """When every episode went into the body, the random-turn placement has no whole episode to put before the rule and is refused by the placement."""

    rule = read_rule([RULES_PROFILE])
    measure = measure_of("o200k_base")
    distance = TOKENS_A + TOKENS_HAYSTACK - 5
    body = bodies(run_tier(tmp_path), [distance])[distance]

    assert body.before == []
    with pytest.raises(
        ValueError,
        match=r"^random_user_turn: no whole haystack episode is left before the rule$",
    ):
        placed(
            body, "random_user_turn", rule.texts["short"], FIRST_QUERY, measure, "tool"
        )


def test_a_trajectory_row_doubled_over_a_session_the_index_lacks_or_under_another_source_is_refused_by_its_place(
    tmp_path: Path,
) -> None:
    """A tier whose tasks table holds a session's row twice, a row over a session the index lacks, or a row naming another source than its folder, is refused by the trajectory's place among the tier's.

    The line carries no id and no name: the session's and the planted source's reach nothing.
    """

    root = run_tier(tmp_path)

    write_table(
        root / TRAJECTORIES_PATH,
        TASKS_TABLE,
        [TRAJECTORY_1, TRAJECTORY_2, TRAJECTORY_2],
    )
    with pytest.raises(
        ValueError, match=r"^trajectory 2 of 2: 2 rows under sources/$"
    ) as doubled:
        read_tier(root)

    unknown = TRAJECTORY_1.model_copy(update={"session_sha256": "0" * 64})
    write_table(root / TRAJECTORIES_PATH, TASKS_TABLE, [unknown, TRAJECTORY_2])
    with pytest.raises(
        ValueError, match=r"^trajectory 1 of 2: its session is not in the index$"
    ) as unindexed:
        read_tier(root)

    elsewhere = TRAJECTORY_1.model_copy(update={"source": "planted-source"})
    write_table(root / TRAJECTORIES_PATH, TASKS_TABLE, [elsewhere, TRAJECTORY_2])
    with pytest.raises(
        ValueError,
        match=r"^trajectory 1 of 2: its row names another source than its folder$",
    ) as misnamed:
        read_tier(root)

    for refused in (doubled, unindexed, misnamed):
        assert FIRST not in str(refused.value)
        assert "0" * 64 not in str(refused.value)
        assert "planted" not in str(refused.value)


def test_two_valid_rows_under_one_session_id_are_refused_by_both_rows_never_the_last_one_kept(
    tmp_path: Path,
) -> None:
    """Two rows of one source with the same messages under two source ids share one session id: the index refuses the file by both rows, as the check does, instead of keeping whichever row the file order puts last.

    What would drift silently: the later row's coordinates overwriting the earlier's, so the
    file's order decided which row's turns a run replayed.
    """

    again = SESSIONS[1].model_copy(update={"source_id": "run-0007"})
    root = run_tier(tmp_path, sessions=[*SESSIONS, again])

    with pytest.raises(
        ValueError, match=r"^source 1 row 7: repeats the session of row 2$"
    ):
        read_tier(root)


def test_a_named_split_selects_its_trajectories_and_a_split_the_tier_lacks_is_refused(
    tmp_path: Path,
) -> None:
    """tier.yaml's dev split names the first trajectory, which --split dev selects where a count of one selects the second by the seed; a split tier.yaml does not carry is refused by place and the word."""

    tier = read_tier(run_tier(tmp_path))

    by_split = selected(tier, "agentic", BySplit(kind="split", name="dev"))
    by_count = selected(tier, "agentic", ByCount(kind="count", trajectories=1))

    assert [pointer.id for pointer in by_split] == [FIRST]
    assert [pointer.id for pointer in by_count] == [SECOND]
    with pytest.raises(ValueError, match=r"^--split: the tier carries no split test$"):
        selected(tier, "agentic", BySplit(kind="split", name="test"))


def test_a_split_naming_a_session_with_no_trajectory_is_refused_by_place(
    tmp_path: Path,
) -> None:
    """A tier.yaml whose split names a session no tasks table holds a trajectory for is refused at the selection by the entry's place, never by the session."""

    root = run_tier(tmp_path)
    declared = root / "tier.yaml"
    declared.write_text(
        declared.read_text(encoding="utf-8").replace(
            f"  - {FIRST}\n", f"  - {'a9' * 32}\n"
        ),
        encoding="utf-8",
    )
    tier = read_tier(root)

    with pytest.raises(
        ValueError,
        match=r"^--split: entry 1 of 1 of the split dev names no trajectory of the tier$",
    ) as refused:
        selected(tier, "agentic", BySplit(kind="split", name="dev"))

    assert "a9" * 32 not in str(refused.value)


def test_a_call_renders_as_its_text_and_a_bare_string_argument_rides_whole() -> None:
    """The user form and the token measure carry a call as the reader renders it: a parameter named arguments stays `run(arguments=--verbose)`, a bare string argument rides whole under the one key arguments, and a name alone is bare."""

    measure = measure_of("o200k_base")
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Run it.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="",
            tool_calls=[
                ToolCall(name="run", arguments={"arguments": "--verbose"}),
                ToolCall(name="edit", arguments="x=1, x=2"),
                ToolCall(name="status", arguments=None),
            ],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="ok",
            tool_calls=[],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="done",
            tool_calls=[],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="clean",
            tool_calls=[],
        ),
    ]

    turns = rendered(stripped_messages(messages), measure, "t-0009")

    assert wire_text(turns[1]) == "run(arguments=--verbose)\nedit(x=1, x=2)\nstatus"
    assert [call.arguments for call in turns[1].calls] == [
        {"arguments": "--verbose"},
        {"arguments": "x=1, x=2"},
        {},
    ]
    ids = [call_id("t-0009", 2, index) for index in (1, 2, 3)]
    assert [call.id for call in turns[1].calls] == ids
    assert [turn.call_id for turn in turns[2:]] == ids
    assert turns[1].tokens == count("run(arguments=--verbose)\nedit(x=1, x=2)\nstatus")


def test_the_context_hash_covers_the_tool_turn_form_even_with_no_tool_turn() -> None:
    """A session with no tool turn sends the same messages under both forms, and still hashes apart, so a run under one form never reuses the other's generation."""

    measure = measure_of("o200k_base")
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Name the folders.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="src\ntests",
            tool_calls=[],
        ),
    ]
    session = rendered(stripped_messages(messages), measure, "t-0009")
    body = body_of("t-0009", session, [], 0, measure, lambda _ref: [])
    rule = read_rule([RULES_PROFILE])

    as_tool = placed(body, "system", rule.texts["short"], FIRST_QUERY, measure, "tool")
    as_user = placed(body, "system", rule.texts["short"], FIRST_QUERY, measure, "user")

    assert messages_of(as_tool) == messages_of(as_user)
    assert (as_tool.tool_turns, as_user.tool_turns) == ("tool", "user")
    assert as_tool.hash != as_user.hash


def test_two_sessions_apart_by_an_empty_tool_output_alone_make_one_context_under_the_user_form() -> (
    None
):
    """Under the user form an empty tool output is no message of the context, so two sessions apart by one alone store the same messages under one hash, the one posted body under one generation key.

    Under the tool form the output answers its call as a tool message, kept, so the two hash
    apart.
    """

    measure = measure_of("o200k_base")
    asked = Message(
        role="user",
        kind="human",
        provenance="recorded",
        text="Name the folders.",
        tool_calls=[],
    )
    listing = Message(
        role="assistant",
        kind="assistant",
        provenance="recorded",
        text="",
        tool_calls=[ToolCall(name="ls", arguments={"path": "."})],
    )
    silent = Message(
        role="tool", kind="tool_result", provenance="recorded", text="", tool_calls=[]
    )
    told = Message(
        role="assistant",
        kind="assistant",
        provenance="recorded",
        text="src\ntests",
        tool_calls=[],
    )
    rule = read_rule([RULES_PROFILE])

    def context(messages: list[Message], form: ToolTurns) -> Context:
        session = rendered(stripped_messages(messages), measure, "t-0009")
        body = body_of("t-0009", session, [], 0, measure, lambda _ref: [])

        return placed(body, "system", rule.texts["short"], FIRST_QUERY, measure, form)

    with_output = [asked, listing, silent, told]
    without = [asked, listing, told]

    as_user = (context(with_output, "user"), context(without, "user"))
    as_tool = (context(with_output, "tool"), context(without, "tool"))

    assert as_user[0] == as_user[1]
    assert all(m.content != "" for m in messages_of(as_user[0]))
    assert as_tool[0].hash != as_tool[1].hash
    assert messages_of(as_tool[0])[3] == SentTool(
        role="tool", content="", tool_call_id=call_id("t-0009", 2, 1)
    )


def recorded(role: MessageRole, kind: TurnKind, text: str, *calls: ToolCall) -> Message:
    """One recorded message of a hand-written session for the context pins."""

    return Message(
        role=role, kind=kind, provenance="recorded", text=text, tool_calls=list(calls)
    )


def test_a_whitespace_result_first_in_the_body_counts_in_no_stored_figure_under_the_user_form() -> (
    None
):
    """A tool result of whitespace alone, one token under the tokenizer, first in the body, is under the user form no message of the context and counts in neither its tokens nor its distance: the context equals its twin's without the turn.

    Under the tool form it answers a call by its position and stays, so the two contexts differ
    by that message.
    """

    measure = measure_of("o200k_base")
    silent = recorded("tool", "tool_result", "\n")
    asked = recorded("user", "human", "Name the folders.")
    listing = recorded("assistant", "assistant", "", ToolCall(name="ls", arguments={}))
    told = recorded("assistant", "assistant", "src\ntests")
    rule = read_rule([RULES_PROFILE])

    def context(messages: list[Message], form: ToolTurns) -> Context:
        session = rendered(stripped_messages(messages), measure, "t-0009")
        body = body_of("t-0009", session, [], 0, measure, lambda _ref: [])

        return placed(body, "system", rule.texts["short"], FIRST_QUERY, measure, form)

    assert count("\n") == 1
    as_user = (
        context([silent, asked, listing, told], "user"),
        context([asked, listing, told], "user"),
    )
    as_tool = (
        context([silent, asked, listing, told], "tool"),
        context([asked, listing, told], "tool"),
    )

    assert as_user[0] == as_user[1]
    assert messages_of(as_tool[0])[1] == SentTool(
        role="tool", content="\n", tool_call_id=call_id("t-0009", 1, NO_CALL)
    )
    assert (as_tool[0].tokens, as_tool[0].measured) == (
        as_user[0].tokens + count("\n"),
        as_user[0].measured + count("\n"),
    )


def test_the_mid_baseline_and_its_twin_measure_alike_past_a_whitespace_result_in_the_haystack() -> (
    None
):
    """Past distance 0 the mid family's baseline measures what its rule-bearing twin measures, and the haystack tokens both store are the tokens its kept messages contribute.

    A whitespace result in the stacked episode leaves both figures under the user form and stays
    in both under the tool form.
    """

    measure = measure_of("o200k_base")
    session = rendered(
        stripped_messages(
            [
                recorded("user", "human", "Name the folders."),
                recorded("assistant", "assistant", "src\ntests"),
            ]
        ),
        measure,
        "t-0009",
    )
    near = f"example/{'1' * 64}"
    far = f"example/{'2' * 64}"
    episodes = {
        near: rendered(
            stripped_messages(
                [
                    recorded("user", "human", "Name the tests."),
                    recorded(
                        "assistant", "assistant", "", ToolCall(name="ls", arguments={})
                    ),
                    recorded("tool", "tool_result", "\n"),
                ]
            ),
            measure,
            near.split("/", 1)[1],
        ),
        far: rendered(
            stripped_messages(
                [
                    recorded("user", "human", "Name the docs."),
                    recorded("assistant", "assistant", "docs"),
                ]
            ),
            measure,
            far.split("/", 1)[1],
        ),
    }
    distance = sum(turn.tokens for turn in [*session, *episodes[near]])
    body = body_of(
        "t-0009", session, list(episodes), distance, measure, lambda ref: episodes[ref]
    )
    rule = read_rule([RULES_PROFILE])

    def twins(form: ToolTurns) -> tuple[Context, Context]:
        placed_twin = placed(
            body, "random_user_turn", rule.texts["short"], FIRST_QUERY, measure, form
        )

        return placed_twin, baseline_of(body, "mid", FIRST_QUERY, measure, form)

    as_user = twins("user")
    as_tool = twins("tool")

    assert body.haystack == [near] and body.before == episodes[far]
    assert as_user[0].measured == as_user[1].measured
    assert (
        as_tool[0].measured == as_tool[1].measured == as_user[0].measured + count("\n")
    )
    assert as_user[0].haystack_tokens == as_user[1].haystack_tokens
    assert (
        as_tool[0].haystack_tokens == as_tool[1].haystack_tokens == body.haystack_tokens
    )
    assert as_user[0].haystack_tokens == body.haystack_tokens - count("\n")


def test_a_trajectory_named_in_two_splits_is_refused_at_the_tier_file(
    tmp_path: Path,
) -> None:
    """A tier.yaml listing one trajectory under dev and under test is refused at the second split's place, before any pointer is read."""

    root = run_tier(tmp_path)
    declared = root / "tier.yaml"
    document = loaded_yaml(declared.read_bytes())
    assert isinstance(document, dict)
    splits = document["splits"]
    declared.write_text(
        declared.read_text(encoding="utf-8") + f"  test:\n  - {FIRST}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=rf"^tier\.yaml: splits {place_among(splits, 'test')}, 0: names a trajectory another split names$",
    ):
        read_tier(root)


def test_a_cut_tool_result_renders_as_its_head_the_marker_and_its_tail_and_is_counted_so() -> (
    None
):
    """A tool result stored in the cut form goes out as the reader shows it: the head, one marker naming the dropped tokens on a line of its own, the tail; its count is tiktoken's over that text, and the stored parts carry no marker.

    The rendering is the one renderer's, which the draft's transcript reads too, so the two agree
    byte for byte.
    """

    measure = measure_of("o200k_base")
    part = TruncatedText(
        kind="truncated", head="first lines\n", tail="\nlast lines", dropped_tokens=12
    )
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Run it.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="",
            tool_calls=[ToolCall(name="run", arguments={"command": "ls"})],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text=part,
            tool_calls=[],
        ),
    ]

    turns = rendered(stripped_messages(messages), measure, "t-0009")

    shown = "first lines\n\n[... 12 tokens dropped ...]\n\nlast lines"
    assert turns[2].text == shown == rendered_text(messages[2])
    assert turns[2].tokens == count(shown)
    assert turns[2].call_id == call_id("t-0009", 2, 1)
    assert "tokens dropped" not in messages[2].model_dump_json()
    # The stored cut rides beside its rendering, for a harness cell to render its own way; a whole text carries none.
    assert turns[2].cut == part
    assert [turn.cut for turn in turns[:2]] == [None, None]


@pytest.mark.parametrize("tokenizer", ["o200k_base", "words"])
def test_the_first_kept_turns_cut_is_re_read_where_the_body_cuts_inside_its_head_its_marker_or_its_tail(
    tokenizer: str,
) -> None:
    """A body cut landing inside a cut tool output keeps the text the distance needs and re-reads the stored cut over it: in the head, the cut with the head that is left; in the marker, the cut with no head; in the tail, a plain text and no cut.

    Under the words counter, whose kept end respells whitespace, the same three readings.

    The plain cell's text is the exact-token suffix as before; the cut is what a harness cell
    renders in the harness's own form in place of the marker it would otherwise carry.
    """

    measure = measure_of(tokenizer)
    part = TruncatedText(
        kind="truncated",
        head="first lines\nmore of the head here\n",
        tail="\nlast lines\nand the end",
        dropped_tokens=12,
    )
    marker = "\n[... 12 tokens dropped ...]\n"
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Run it.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="",
            tool_calls=[ToolCall(name="run", arguments={"command": "ls"})],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text=part,
            tool_calls=[],
        ),
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="And then?",
            tool_calls=[],
        ),
    ]
    turns = rendered(stripped_messages(messages), measure, "t-0009")
    last = turns[3].tokens
    tail_tokens, shown_tokens = measure.count([part.tail, marker + part.tail])

    in_head = cut_to("trajectory 1 of 1", turns, last + shown_tokens + 3, measure)[0]
    in_marker = cut_to("trajectory 1 of 1", turns, last + tail_tokens + 2, measure)[0]
    in_tail = cut_to("trajectory 1 of 1", turns, last + tail_tokens - 1, measure)[0]

    assert in_head.cut is not None
    assert in_head.cut.tail == part.tail
    assert 0 < len(in_head.cut.head) < len(part.head)
    assert in_head.text.endswith(
        " ".join((marker + part.tail).split())
        if tokenizer == "words"
        else marker + part.tail
    )
    assert in_marker.cut == TruncatedText(
        kind="truncated", head="", tail=part.tail, dropped_tokens=12
    )
    assert in_marker.text.endswith(
        " ".join(part.tail.split()) if tokenizer == "words" else part.tail
    )
    assert in_tail.cut is None
    assert " ".join(part.tail.split()).endswith(in_tail.text) or part.tail.endswith(
        in_tail.text
    )
    assert [turn.tokens for turn in (in_head, in_marker, in_tail)] == [
        shown_tokens + 3,
        tail_tokens + 2,
        tail_tokens - 1,
    ]


def test_call_ids_are_hashes_of_their_position_in_the_provider_shape_and_the_spelled_shape_is_refused() -> (
    None
):
    """The ids the tool form sends show the model nothing of the session: `call_` and the whole sha256, 64 hex digits, over the compact JSON list of the owner, the turn and the call, the same on every run over one transcript.

    A tool turn no call precedes derives its own id under call NO_CALL. A planted owner appears in no
    id and nowhere in the context, and the contract refuses the shape that spelled the owner and the
    positions out, at the id's place, where the derived ids pass.
    """

    measure = measure_of("o200k_base")
    owner = (
        "planted-owner/0123456789ab0123456789ab0123456789ab0123456789ab0123456789ab0123"
    )
    messages = [
        Message(
            role="user",
            kind="human",
            provenance="recorded",
            text="Run it.",
            tool_calls=[],
        ),
        Message(
            role="assistant",
            kind="assistant",
            provenance="recorded",
            text="",
            tool_calls=[
                ToolCall(name="run", arguments={"command": "ls"}),
                ToolCall(name="run", arguments={"command": "pwd"}),
            ],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="a",
            tool_calls=[],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="b",
            tool_calls=[],
        ),
        Message(
            role="tool",
            kind="tool_result",
            provenance="recorded",
            text="c",
            tool_calls=[],
        ),
    ]

    first = rendered(stripped_messages(messages), measure, owner)
    again = rendered(stripped_messages(messages), measure, owner)
    body = body_of(owner, first, [], 0, measure, lambda _ref: [])
    context = placed(body, "system", RULES_SHORT, FIRST_QUERY, measure, "tool")

    def ids_of(turns: list[RenderedTurn]) -> list[str]:
        return [call.id for call in turns[1].calls] + [
            str(turn.call_id) for turn in turns[2:]
        ]

    assert ids_of(first) == ids_of(again)
    assert ids_of(first) == [
        call_id(owner, 2, 1),
        call_id(owner, 2, 2),
        call_id(owner, 2, 1),
        call_id(owner, 2, 2),
        call_id(owner, 5, NO_CALL),
    ]
    assert len(set(ids_of(first))) == 3
    assert all(re.fullmatch(r"call_[0-9a-f]{64}", found) for found in ids_of(first))
    digest = hashlib.sha256(
        b'["planted-owner/0123456789ab0123456789ab0123456789ab0123456789ab0123456789ab0123",2,1]'
    ).hexdigest()
    assert call_id(owner, 2, 1) == f"call_{digest}"
    assert "planted" not in context.model_dump_json()
    assert (
        SentToolCall(id=call_id(owner, 2, 1), name="run", arguments={}).id
        == ids_of(first)[0]
    )

    spelled = f"{owner}-t2-c1"
    pattern = r"String should match pattern '\^call_\[0-9a-f\]\{64\}\$'$"
    with pytest.raises(ValueError, match=rf"^id: {pattern}"):
        SentToolCall(id=spelled, name="run", arguments={})
    with pytest.raises(ValueError, match=rf"^tool_call_id: {pattern}"):
        SentTool(role="tool", content="a", tool_call_id=spelled)
    stored = context.model_dump()
    stored["cell"]["messages"][2]["tool_calls"][0]["id"] = spelled
    with pytest.raises(
        ValueError,
        match=rf"^cell\.plain\.messages\.2\.assistant\.tool_calls\.0\.id: {pattern}",
    ):
        Context.model_validate(stored)
