"""The tier store: its records over hand-written rows, the session id over the lean form against today's derivation, the schema derived from the records, and the writer's rules read back from the file.

What would drift silently: the session id is the tier's name for a session and every trajectory,
pick and embedding row names one by it, so the lean form's bytes are held equal to the survey
form's; the Parquet files are the wire format every root command and the replay read, so the
schema, the compression, the page index, the statistics and the row-group bound are read back
from a written file, never from the writer's arguments.
"""

import hashlib
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Annotated, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.contracts import TIER_FILE
from pydantic import BaseModel, create_model

from thirdviewbench.contracts.refusal import JSON_DEPTH, RefusalError
from thirdviewbench.contracts.root import Style, style_of
from thirdviewbench.contracts.store import (
    Author,
    Checkpoint,
    ContinuationRow,
    Cut,
    EmbeddingRow,
    Fact,
    Message,
    ModelAuthor,
    ModelScore,
    Query,
    SessionRow,
    Storage,
    TaskRow,
    TierFile,
    ToolCall,
    id_bytes,
    lean_message,
    survey_message,
)
from thirdviewbench.contracts.survey.run import Message as SurveyMessage
from thirdviewbench.contracts.survey.run import ToolCall as SurveyToolCall
from thirdviewbench.data import store
from thirdviewbench.data.build.folder.hashes import session_id_of
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    EMBEDDINGS_TABLE,
    PART_SUFFIX,
    ROW_GROUP_BYTES,
    SESSIONS_TABLE,
    TABLES,
    TASKS_TABLE,
    StoreError,
    Table,
    column_values,
    fetch_row,
    opened,
    read_rows,
    row_groups,
    schema_of,
    write_rows,
)
from thirdviewbench.data.survey.sources.records import session_bytes, session_id
from thirdviewbench.readers.strict_yaml import validated

SOURCE = "example-source"

# A session in the survey's form, hand-written: a tool call whose arguments' keys are not in alphabetical order and hold every JSON kind, a bare command string, a call with no arguments, a tool result the build cut, and a rebuilt closing turn.
ARGUMENTS = {
    "cmd": "ls",
    "args": ["-l", "a b"],
    "n": 2,
    "ok": True,
    "ratio": 0.5,
    "none": None,
    "big": 1e100,
    "word": "\u00e9",
}


SURVEY = [
    SurveyMessage(
        role="user",
        text="List the files here. One per line, no prose.",
        tool_calls=[],
        kind="human",
        provenance="recorded",
    ),
    SurveyMessage(
        role="assistant",
        text="",
        tool_calls=[
            SurveyToolCall(name="run", arguments=ARGUMENTS),
            SurveyToolCall(name="shell", arguments="git status"),
            SurveyToolCall(name="ping", arguments=None),
        ],
        kind="assistant",
        provenance="recorded",
    ),
    SurveyMessage(
        role="tool",
        text={
            "kind": "truncated",
            "head": "a.txt\n",
            "tail": "\nz.txt",
            "dropped_tokens": 7,
        },
        tool_calls=[],
        kind="tool_result",
        provenance="recorded",
    ),
    SurveyMessage(
        role="assistant",
        text="a.txt\nz.txt",
        tool_calls=[],
        kind="assistant",
        provenance="rebuilt",
    ),
]


LEAN = [lean_message(message) for message in SURVEY]


# The survey's tool call arguments as the lean form spells them: the key order as given.
CANONICAL = (
    '{"cmd":"ls","args":["-l","a b"],"n":2,"ok":true,"ratio":0.5,"none":null,'
    '"big":1e+100,"word":"\u00e9"}'
)


def session_row(messages: list[Message], **facts: object) -> SessionRow:
    """A session row over the messages: its hash, its id and the counts its messages determine from them, the other fields hand-written, any of them given instead."""

    digest = hashlib.sha256(id_bytes(messages)).hexdigest()
    cuts = [message.cut for message in messages if message.cut is not None]

    return SessionRow.model_validate(
        {
            "source": SOURCE,
            "session_sha256": digest,
            "source_id": "session-0001",
            "raw_session_sha256": None,
            "repo_sha256": None,
            "session_model": "example-model",
            "domain": None,
            "task_kind": "session",
            "tokens": 48,
            "turns": len(messages),
            "human_turns": sum(1 for message in messages if message.kind == "human"),
            "tool_outputs_truncated": len(cuts),
            "tokens_dropped": sum(cut.dropped_tokens for cut in cuts),
            "dictated_format": True,
            "own_format_instruction": False,
            "messages": messages,
            **facts,
        }
    )


SESSION = session_row(LEAN)


CHECKPOINTS = [
    Checkpoint(
        up_to_turn=2,
        up_to_tokens=30,
        text="The user asked for a listing.",
        tokens=6,
    ),
    Checkpoint(
        up_to_turn=4,
        up_to_tokens=48,
        text="The listing came back.",
        tokens=5,
    ),
]

# A second checkpoint's fields past the marks, which the order pins move.
LATER = {"text": "b", "tokens": 1}


CONTINUATION = ContinuationRow(
    source=SOURCE,
    session_sha256=SESSION.session_sha256,
    style="codex",
    compactor_model="compactor-model",
    reviewer_model="reviewer-model",
    checkpoints=CHECKPOINTS,
)


MODEL_AUTHOR = Author(
    kind="model",
    model=ModelAuthor(
        id="drafter-model",
        reasoning="medium",
        scores=[ModelScore(scorer="decider-model", score=0.9)],
    ),
)


TRAJECTORY = TaskRow(
    source=SOURCE,
    session_sha256=SESSION.session_sha256,
    queries=[
        Query(
            prompt="What did the session list?",
            kind="normal",
            author=MODEL_AUTHOR,
            facts=[
                Fact(text="Two files.", author=Author(kind="human", model=None)),
                Fact(text="One per line.", author=Author(kind="dataset", model=None)),
            ],
        )
    ],
)


# Two embedding rows under two models of two widths, every coordinate exact in float32, so a row reads back equal.
EMBEDDINGS = [
    EmbeddingRow(
        source=SOURCE,
        session_sha256=SESSION.session_sha256,
        input_sha256="f" * 64,
        embed_model="embed-model",
        input="human_and_assistant_turns",
        cut=False,
        tokens=12,
        vector=[0.5, -0.25, 0.125],
    ),
    EmbeddingRow(
        source=SOURCE,
        session_sha256=SESSION.session_sha256,
        input_sha256="f" * 64,
        embed_model="other-model",
        input="human_and_assistant_turns_without_shared_lines",
        cut=True,
        tokens=None,
        vector=[0.75, -0.5],
    ),
]


ROWS: dict[str, list[BaseModel]] = {
    SESSIONS_TABLE.name: [SESSION, session_row(LEAN[:2], source_id="session-0002")],
    CONTINUATIONS_TABLE.name: [CONTINUATION],
    TASKS_TABLE.name: [TRAJECTORY],
    EMBEDDINGS_TABLE.name: EMBEDDINGS,
}


# The text of one large session row, and how many make the input past three row groups: 48 rows of a quarter mebibyte each, twelve mebibytes, against a four-mebibyte bound.
LARGE_TEXT = 256 * 1024
LARGE_ROWS = 48


def large_row(number: int) -> SessionRow:
    """One session row of about LARGE_TEXT bytes, its text opened by its number so no two rows share an id."""

    messages = [
        Message(
            role="user",
            kind="human",
            text=f"{number:04d}" + "x" * LARGE_TEXT,
            cut=None,
            tool_calls=[],
        ),
        Message(role="assistant", kind="assistant", text="ok", cut=None, tool_calls=[]),
    ]

    return session_row(messages, source_id=f"session-{number:04d}")


def nested(depth: int) -> dict[str, object]:
    """A tool call's arguments nested `depth` containers deep: the object, then lists down to a leaf."""

    value: object = "leaf"
    for _ in range(depth - 1):
        value = [value]

    return {"k": value}


def nested_text(depth: int) -> str:
    """The arguments of nested(depth) in their one spelling."""

    return '{"k":' + "[" * (depth - 1) + '"leaf"' + "]" * (depth - 1) + "}"


@pytest.fixture(scope="module")
def large_file(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[SessionRow]]:
    """A sessions file of LARGE_ROWS large rows, written once for the module, with the rows."""

    rows = [large_row(number) for number in range(LARGE_ROWS)]
    path = tmp_path_factory.mktemp("store") / SESSIONS_TABLE.name
    write_rows(path, SESSIONS_TABLE, rows)

    return path, rows


def test_the_lean_form_hashes_to_today_s_session_id_and_a_reordered_key_moves_it() -> (
    None
):
    """The lean messages' id bytes are the survey form's session_bytes byte for byte, so the id is the same.

    The arguments' key order is part of it, so a row over reordered arguments under the old id is
    refused at the id by the rule, and a row under a cut id at the id by its pattern, since the id
    is the digest whole.
    """

    assert id_bytes(LEAN) == session_bytes(SURVEY)
    assert session_id_of(id_bytes(LEAN)) == session_id(SURVEY)
    assert LEAN[1].tool_calls[0].arguments_json == CANONICAL
    assert LEAN[1].tool_calls[1].arguments_json == '"git status"'
    assert LEAN[1].tool_calls[2].arguments_json is None
    assert LEAN[2].text == "a.txt\n"
    assert LEAN[2].cut == Cut(tail="\nz.txt", dropped_tokens=7)

    reordered = ToolCall(
        name="run",
        arguments_json='{"args":["-l","a b"],"cmd":"ls","n":2,"ok":true,"ratio":0.5,"none":null,"big":1e+100,"word":"\u00e9"}',
    )
    moved = [
        LEAN[0],
        LEAN[1].model_copy(update={"tool_calls": [reordered, *LEAN[1].tool_calls[1:]]}),
        *LEAN[2:],
    ]
    assert id_bytes(moved) != id_bytes(LEAN)

    with pytest.raises(RefusalError) as stale:
        session_row(moved, session_sha256=SESSION.session_sha256)
    assert (
        str(stale.value)
        == "session_sha256: is not the sha256 of the messages' id bytes"
    )

    with pytest.raises(RefusalError) as cut_short:
        session_row(LEAN, session_sha256=SESSION.session_sha256[:12])
    assert cut_short.value.error is not None
    assert [(e["loc"], e["type"]) for e in cut_short.value.error.errors()] == [
        (("session_sha256",), "string_pattern_mismatch")
    ]


def survey_admits(depth: int) -> bool:
    """Whether the survey's tool call takes arguments nested `depth` containers deep."""

    try:
        SurveyToolCall(name="run", arguments=nested(depth))
    except RefusalError:
        return False

    return True


def test_the_lean_form_reads_back_as_the_survey_s_message_but_for_a_rebuilt_provenance() -> (
    None
):
    """What would drift silently: a reader of the store deriving a turn's kind from its role, which reads a tool result under the user role as the human's words.

    The kind is stored and read back as the survey marked it; the rebuilt word alone is gone,
    read back as recorded.
    """

    read_back = [survey_message(message) for message in LEAN]

    assert [message.provenance for message in SURVEY] == [
        "recorded",
        "recorded",
        "recorded",
        "rebuilt",
    ]
    assert read_back == [
        message.model_copy(update={"provenance": "recorded"}) for message in SURVEY
    ]
    assert [lean_message(message) for message in read_back] == LEAN
    assert session_bytes(read_back) == id_bytes(LEAN)
    assert [message.kind for message in LEAN] == [
        "human",
        "assistant",
        "tool_result",
        "assistant",
    ]
    result = SurveyMessage(
        role="user",
        text="a.txt",
        tool_calls=[],
        kind="tool_result",
        provenance="recorded",
    )
    assert lean_message(result).kind == "tool_result"
    assert survey_message(lean_message(result)) == result


def test_the_identity_holds_at_the_depth_the_survey_admits_and_stops_where_it_stops() -> (
    None
):
    """The deepest arguments the survey admits, at or past its JSON_DEPTH, construct in the lean form too and hash to one id through the survey's serializer.

    One container deeper is refused by the survey and by the store alike, the store at the field
    by the listed kind, never as a raw error from the serializer or from id_bytes.
    """

    admitted = max(
        depth for depth in range(JSON_DEPTH - 2, JSON_DEPTH + 4) if survey_admits(depth)
    )
    assert admitted >= JSON_DEPTH
    assert not survey_admits(admitted + 1)

    deep = SurveyMessage(
        role="assistant",
        text="",
        tool_calls=[SurveyToolCall(name="run", arguments=nested(admitted))],
        kind="assistant",
        provenance="recorded",
    )
    lean = lean_message(deep)

    assert lean.tool_calls[0].arguments_json == nested_text(admitted)
    assert id_bytes([lean]) == session_bytes([deep])
    assert session_row([lean]).session_sha256 == session_id([deep])

    with pytest.raises(RefusalError) as refused:
        ToolCall(name="run", arguments_json=nested_text(admitted + 1))
    assert (
        str(refused.value)
        == "arguments_json: is not the one JSON spelling of an object or a string"
    )


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ('{"b":1,"a":2}', True),
        ('"git status"', True),
        ('{"a": 1}', False),
        ('{"a":1,"a":2}', False),
        ("not json", False),
        ("1", False),
        ("[1]", False),
    ],
    ids=[
        "an object in its one spelling",
        "a string",
        "a space",
        "a repeated key",
        "no JSON",
        "a number",
        "a list",
    ],
)
def test_a_tool_call_s_arguments_are_one_json_spelling_of_an_object_or_a_string(
    text: str, accepted: bool
) -> None:
    """The stored arguments are the value's one spelling, so the id read back from the value is the id written; another spelling, another kind and a text that is no JSON are refused at the field by kind, the text in no line."""

    if accepted:
        assert ToolCall(name="run", arguments_json=text).arguments_json == text
        return

    with pytest.raises(RefusalError) as refused:
        ToolCall(name="run", arguments_json=text)
    assert (
        str(refused.value)
        == "arguments_json: is not the one JSON spelling of an object or a string"
    )


@pytest.mark.parametrize(
    ("build", "line"),
    [
        (
            lambda: Message(
                role="tool", kind="human", text="a", cut=None, tool_calls=[]
            ),
            "kind: is no kind of the message's role",
        ),
        (
            lambda: Message(
                role="assistant",
                kind="tool_result",
                text="a",
                cut=None,
                tool_calls=[],
            ),
            "kind: is no kind of the message's role",
        ),
        (
            lambda: Message(
                role="assistant",
                kind="assistant",
                text="a",
                cut=Cut(tail="b", dropped_tokens=1),
                tool_calls=[],
            ),
            "cut: is cut on a turn that is no tool result",
        ),
        (
            lambda: Message(
                role="user",
                kind="human",
                text="a",
                cut=Cut(tail="b", dropped_tokens=1),
                tool_calls=[],
            ),
            "cut: is cut on a turn that is no tool result",
        ),
        (
            lambda: Message(
                role="tool",
                kind="tool_result",
                text="a",
                cut=None,
                tool_calls=[ToolCall(name="run", arguments_json=None)],
            ),
            "tool_calls: carries a tool call on a tool result",
        ),
        (
            lambda: Message(
                role="user",
                kind="tool_result",
                text="a",
                cut=Cut(tail="b", dropped_tokens=1),
                tool_calls=[ToolCall(name="run", arguments_json=None)],
            ),
            "tool_calls: carries a tool call on a tool result",
        ),
        (
            lambda: ContinuationRow.model_validate(
                CONTINUATION.model_dump()
                | {
                    "checkpoints": [
                        CHECKPOINTS[0].model_dump(),
                        {"up_to_turn": 2, "up_to_tokens": 48, **LATER},
                    ]
                }
            ),
            "checkpoints.1: does not pass the checkpoint before it in both up_to_turn and up_to_tokens",
        ),
        (
            lambda: ContinuationRow.model_validate(
                CONTINUATION.model_dump()
                | {
                    "checkpoints": [
                        CHECKPOINTS[0].model_dump(),
                        {"up_to_turn": 5, "up_to_tokens": 30, **LATER},
                    ]
                }
            ),
            "checkpoints.1: does not pass the checkpoint before it in both up_to_turn and up_to_tokens",
        ),
        (
            lambda: ContinuationRow.model_validate(
                CONTINUATION.model_dump() | {"checkpoints": []}
            ),
            "checkpoints: List should have at least 1 item after validation, not 0",
        ),
        (
            lambda: ContinuationRow.model_validate(
                CONTINUATION.model_dump() | {"style": "gemini-cli"}
            ),
            "style: Input should be 'claude-code', 'codex', 'antigravity' or 'opencode'",
        ),
        (
            lambda: Author(kind="model", model=None),
            "model: is model with no model record beside it",
        ),
        (
            lambda: Author(kind="human", model=MODEL_AUTHOR.model),
            "model: carries a model record under a kind that is no model",
        ),
        (
            lambda: ModelAuthor(
                id="m",
                reasoning="low",
                scores=[
                    ModelScore(scorer="s", score=0.5),
                    ModelScore(scorer="s", score=0.6),
                ],
            ),
            "scores.1: names a scorer again",
        ),
        (
            lambda: TRAJECTORY.model_validate(
                TRAJECTORY.model_dump() | {"queries": []}
            ),
            "queries: List should have at least 1 item after validation, not 0",
        ),
        (
            lambda: session_row(LEAN, human_turns=5),
            "human_turns: exceeds turns",
        ),
        (
            lambda: session_row(LEAN, human_turns=2),
            "human_turns: is not the count of human turns among the messages",
        ),
        (
            lambda: session_row(LEAN, turns=3),
            "turns: is not the messages' count",
        ),
        (
            lambda: session_row(LEAN, tool_outputs_truncated=0),
            "tool_outputs_truncated: is not the count of cut outputs among the messages",
        ),
        (
            lambda: session_row(LEAN, tokens_dropped=8),
            "tokens_dropped: is not the sum of the cuts' dropped tokens",
        ),
        (
            lambda: EMBEDDINGS[0].model_validate(
                EMBEDDINGS[0].model_dump() | {"vector": [0.5, 1e39]}
            ),
            "vector.1: Input should be less than or equal to 340282346638528859811704183484516925440",
        ),
        (
            lambda: validated({**TIER_FILE, "tokenizer": "made-up"}, TierFile),
            "tokenizer: Input should be ",
        ),
    ],
    ids=[
        "a human kind under the tool role",
        "a tool result kind under the assistant role",
        "a cut on an assistant turn",
        "a cut on a human turn under the user role",
        "a tool call on a tool result under the tool role",
        "a tool call on a tool result cut under the user role",
        "a checkpoint not later in turns",
        "a checkpoint not later in tokens",
        "no checkpoint",
        "a style outside the closed set",
        "the kind model with no record",
        "a model record under a person",
        "a scorer twice",
        "a trajectory with no query",
        "more human turns than turns",
        "human turns other than the messages' human turns",
        "turns other than the messages",
        "cut outputs other than the messages",
        "dropped tokens other than the cuts",
        "a coordinate past float32",
        "a tokenizer the counter does not know",
    ],
)
def test_a_record_outside_its_rule_is_refused_at_its_place_by_kind(
    build: Callable[[], object], line: str
) -> None:
    """Each rule a store record carries beyond its fields' shapes refuses at the field or the position, with the closed set's members or the bound where the kind is one, and never the value given."""

    with pytest.raises(RefusalError) as refused:
        build()
    assert str(refused.value).startswith(line)
    assert "made-up" not in str(refused.value)
    assert "gemini-cli" not in str(refused.value)
    assert "1e+39" not in str(refused.value)


@pytest.mark.parametrize(
    ("session_model", "style"),
    [
        ("claude-opus-4-5", "claude-code"),
        ("Claude-3-7-sonnet", "claude-code"),
        ("us.anthropic.claude-opus-4-8", "claude-code"),
        ("aws_anthropic_bedrock-claude-opus-4-8", "claude-code"),
        ("anthropic/claude-opus-4-7", "claude-code"),
        ("vertex_ai/claude-sonnet-4-5", "claude-code"),
        ("litellm_proxy/team/claude-opus-4-8", "claude-code"),
        ("gpt-5", "codex"),
        ("GPT-4.1", "codex"),
        ("o1", "codex"),
        ("o3-mini", "codex"),
        ("o4-mini-high", "codex"),
        ("codex-mini-latest", "codex"),
        ("azure_openai_gpt-5.5", "codex"),
        ("openai/gpt-5.2", "codex"),
        ("openai:gpt-5.2-codex", "codex"),
        ("gemini-3-pro", "antigravity"),
        ("Gemini-2.5-flash", "antigravity"),
        ("gcp_google_gemini-3-pro", "antigravity"),
        ("Antigravity \u00b7 Gemini 4 Neon", "antigravity"),
        ("pi \u00b7 Gemini 3", "antigravity"),
        ("vertex_ai/gemini-3-pro", "antigravity"),
        ("litellm_proxy/team/gemini-3-pro", "antigravity"),
        ("google/gemini-4-neon", "antigravity"),
    ],
)
def test_the_style_follows_the_session_model_s_family_by_its_word_tokens(
    session_model: str, style: Style
) -> None:
    """The three families by a word token of the id in either case: a provider prefix, a gateway route or a display form with a middle dot around the family's word still picks the family.

    Once, the id's opening alone was read, so every prefixed or display-formed id fell to
    opencode.
    """

    assert style_of(session_model) == style


@pytest.mark.parametrize(
    "session_model",
    [
        "llama-3-70b",
        "qwen3-coder",
        "openai/some-model",
        "claudia-1",
        "xgpt9",
        "geminix-2",
        "go1-mini",
        "",
        None,
    ],
)
def test_an_id_with_no_family_token_and_a_session_with_none_take_opencode(
    session_model: str | None,
) -> None:
    """An id whose tokens hold no family word, a provider prefix alone among them, or a family word inside a longer token, claudia or xgpt9, picks opencode, as a blank id and a session with no session model do.

    A token is read whole, never as a prefix or a substring.
    """

    assert style_of(session_model) == "opencode"


def test_tier_yaml_s_record_round_trips() -> None:
    """The tier file holds the tier's facts once per tier, every one stated, and dumps as read."""

    assert validated(TIER_FILE, TierFile).model_dump() == TIER_FILE


@pytest.mark.parametrize("table", TABLES, ids=[table.name for table in TABLES])
def test_every_table_s_rows_read_back_equal(
    tmp_path: Path, table: Table[BaseModel]
) -> None:
    """Hand-written rows written then read are equal records, and the part is gone once the file stands.

    Among the rows: the nested message struct, the nullable cut both ways, a tool call with its
    keys out of order, the checkpoints, the authors of each kind and the float32 vector.
    """

    path = tmp_path / table.name
    rows = ROWS[table.name]

    assert write_rows(path, table, rows) == len(rows)
    assert read_rows(path, table) == rows
    assert sorted(entry.name for entry in tmp_path.iterdir()) == [table.name]
    assert fetch_row(path, table, 0, len(rows) - 1) == rows[-1]


def field_paths(model: type[BaseModel], where: str = "") -> set[str]:
    """Every field of the record and of the records under it, by its dotted path, a list's item under its field's path."""

    paths = set()
    for name, field in model.model_fields.items():
        path = f"{where}{name}"
        paths.add(path)
        nested_record = nested_model(field.annotation)
        if nested_record is not None:
            paths |= field_paths(nested_record, f"{path}.")

    return paths


def nested_model(annotation: object) -> type[BaseModel] | None:
    """The record an annotation holds, directly, under an optional or as a list's item, None for a scalar."""

    args = getattr(annotation, "__args__", ())
    for candidate in (annotation, *args):
        base = getattr(candidate, "__origin__", candidate)
        if isinstance(base, type) and issubclass(base, BaseModel):
            return base

        inner = getattr(candidate, "__args__", ())
        if inner and candidate is not annotation:
            found = nested_model(candidate)
            if found is not None:
                return found

    return None


def schema_paths(kind: pa.DataType | pa.Schema, where: str = "") -> set[str]:
    """Every field of the schema and of the structs under it, by its dotted path, a list's item under its field's path."""

    paths = set()
    if isinstance(kind, pa.Schema):
        fields = list(kind)
    elif pa.types.is_struct(kind):
        fields = [kind.field(index) for index in range(kind.num_fields)]
    elif pa.types.is_list(kind):
        return schema_paths(kind.value_type, where)
    else:
        return paths

    for field in fields:
        path = f"{where}{field.name}"
        paths.add(path)
        paths |= schema_paths(field.type, f"{path}.")

    return paths


def leaf_types(kind: pa.DataType | pa.Schema) -> list[pa.DataType]:
    """Every leaf type under the schema, lists and structs opened."""

    if isinstance(kind, pa.Schema):
        return [leaf for field in kind for leaf in leaf_types(field.type)]

    if pa.types.is_struct(kind):
        return [
            leaf
            for index in range(kind.num_fields)
            for leaf in leaf_types(kind.field(index).type)
        ]

    if pa.types.is_list(kind):
        return leaf_types(kind.value_type)

    return [kind]


@pytest.mark.parametrize("table", TABLES, ids=[table.name for table in TABLES])
def test_the_schema_holds_every_field_of_the_record(table: Table[BaseModel]) -> None:
    """Every field of the record, nested ones included, is a field of the derived schema and no other is, and every string is a large string."""

    schema = schema_of(table.model)

    assert schema_paths(schema) == field_paths(table.model)
    assert not any(pa.types.is_string(leaf) for leaf in leaf_types(schema))
    assert any(pa.types.is_large_string(leaf) for leaf in leaf_types(schema))


def test_the_vector_is_float32_and_the_optional_fields_alone_are_nullable() -> None:
    """The float32 mark narrows the vector's items and nothing else; an optional field's column is nullable and a required one's is not, the nested cut among them."""

    embeddings = schema_of(EmbeddingRow)
    sessions = schema_of(SessionRow)
    message = sessions.field("messages").type.value_type

    assert embeddings.field("vector").type == pa.list_(
        pa.field("item", pa.float32(), nullable=False)
    )
    assert embeddings.field("tokens").type == pa.int64()
    assert [field.name for field in embeddings if field.nullable] == ["tokens"]
    assert [field.name for field in sessions if field.nullable] == [
        "raw_session_sha256",
        "repo_sha256",
        "session_model",
        "domain",
    ]
    assert message.field("cut").nullable
    assert not message.field("text").nullable
    assert message.field("tool_calls").type.value_type.field("arguments_json").nullable


class Mapped(BaseModel):
    """A scratch record with a mapping field, which no column holds."""

    scores: dict[str, int]


class Paired(BaseModel):
    """A scratch record with a tuple field."""

    pair: tuple[int, int]


class Mixed(BaseModel):
    """A scratch record with a union of two members."""

    value: int | str


class Numbered(BaseModel):
    """A scratch record with a Literal of numbers."""

    level: Literal[1, 2]


class Holding(BaseModel):
    """A scratch record holding the mapping record in a list."""

    inner: list[Mapped]


@pytest.mark.parametrize(
    ("model", "line"),
    [
        (Mapped, "scores: no Arrow type for the field's annotation"),
        (Paired, "pair: no Arrow type for the field's annotation"),
        (Mixed, "value: no Arrow type for the field's annotation"),
        (Numbered, "level: no Arrow type for the field's annotation"),
        (Holding, "inner.scores: no Arrow type for the field's annotation"),
    ],
    ids=[
        "a mapping",
        "a tuple",
        "a union of two",
        "a Literal of numbers",
        "a mapping under a list",
    ],
)
def test_a_field_outside_the_schema_rule_is_refused_by_its_name(
    model: type[BaseModel], line: str
) -> None:
    """A record whose field the rule does not map is refused by the field's path, never written as an object column no reader would type."""

    with pytest.raises(TypeError) as refused:
        schema_of(model)
    assert str(refused.value) == line


# Every type a field may hold, by a name: the mark rule is held over each, paired with every mark.
MARKABLE: dict[str, object] = {
    "a float": float,
    "an optional float": float | None,
    "an integer": int,
    "a string": str,
    "a boolean": bool,
    "a Literal": Literal["a", "b"],
    "a list of floats": list[float],
    "a list of lists of floats": list[list[float]],
    "a record": Cut,
    "a list of records": list[Cut],
}


# The pairs a mark narrows, with the type it narrows to; every other pair is refused.
NARROWED: dict[tuple[Storage, str], pa.DataType] = {
    (Storage.FLOAT32, "a float"): pa.float32(),
    (Storage.FLOAT32, "an optional float"): pa.float32(),
}


@pytest.mark.parametrize(
    ("mark", "name"),
    [(mark, name) for mark in Storage for name in MARKABLE],
    ids=[f"{mark.value} on {name}" for mark in Storage for name in MARKABLE],
)
def test_every_mark_on_every_type_is_narrowed_or_refused_never_discarded(
    mark: Storage, name: str
) -> None:
    """A Storage mark on a field either narrows its type or refuses the field by name; a list, a struct and a scalar it does not narrow are refused, so a mark is never silently dropped.

    What would drift silently: the walk once applied a mark to scalars alone, so a float32 mark
    on a list of floats wrote doubles with no word said.
    """

    kind = MARKABLE[name]
    annotation = Annotated[kind, mark]
    model = create_model("Example", item=(annotation, ...))
    narrowed = NARROWED.get((mark, name))

    if narrowed is None:
        with pytest.raises(TypeError) as refused:
            schema_of(model)
        assert (
            str(refused.value)
            == f"item: the {mark.value} mark on a type it does not narrow"
        )
        return

    plain = schema_of(create_model("Plain", item=(kind, ...))).field("item").type
    found = schema_of(model).field("item").type

    assert found == narrowed
    assert found != plain


def test_the_written_file_carries_the_writer_s_rules(
    large_file: tuple[Path, list[SessionRow]],
) -> None:
    """Read back from the footer of a twelve-mebibyte input: the row groups, the compression, the page index, the statistics and the schema.

    Three row groups or more, each within the bound in Arrow's own measure; zstd on every column;
    the offset index on every column; statistics and the column index on the top-level scalar
    columns and on no nested one; the schema as derived, large strings included.
    """

    path, rows = large_file
    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata

    assert metadata.num_row_groups >= 3
    assert metadata.num_rows == len(rows)
    assert all(
        parquet.read_row_group(index).nbytes <= ROW_GROUP_BYTES
        for index in range(metadata.num_row_groups)
    )
    assert parquet.schema_arrow.equals(schema_of(SessionRow))

    chunks = [
        metadata.row_group(group).column(column)
        for group in range(metadata.num_row_groups)
        for column in range(metadata.row_group(group).num_columns)
    ]
    assert {chunk.compression for chunk in chunks} == {"ZSTD"}
    assert all(chunk.has_offset_index for chunk in chunks)
    assert {chunk.path_in_schema: chunk.is_stats_set for chunk in chunks} == {
        chunk.path_in_schema: "." not in chunk.path_in_schema for chunk in chunks
    }
    assert {chunk.path_in_schema: chunk.has_column_index for chunk in chunks} == {
        chunk.path_in_schema: "." not in chunk.path_in_schema for chunk in chunks
    }
    assert "messages.list.element.text" in {chunk.path_in_schema for chunk in chunks}


def test_fetch_row_reads_one_group_by_position_and_refuses_a_position_outside(
    large_file: tuple[Path, list[SessionRow]],
) -> None:
    """A row is fetched by its row group and offset as the footer counts them, and a group past the file or before it, an offset past the group or a negative one is refused by the figures alone."""

    path, rows = large_file
    metadata = pq.ParquetFile(path).metadata
    counts = [
        metadata.row_group(index).num_rows for index in range(metadata.num_row_groups)
    ]

    assert fetch_row(path, SESSIONS_TABLE, 1, 2) == rows[counts[0] + 2]
    assert fetch_row(path, SESSIONS_TABLE, len(counts) - 1, counts[-1] - 1) == rows[-1]

    with pytest.raises(StoreError) as past_groups:
        fetch_row(path, SESSIONS_TABLE, len(counts), 0)
    assert (
        str(past_groups.value)
        == f"no row group {len(counts)}: the file holds {len(counts)}"
    )

    with pytest.raises(StoreError) as before_groups:
        fetch_row(path, SESSIONS_TABLE, -1, 0)
    assert str(before_groups.value) == f"no row group -1: the file holds {len(counts)}"
    assert before_groups.value.__context__ is None

    with pytest.raises(StoreError) as past_int32:
        fetch_row(path, SESSIONS_TABLE, 2**31, 0)
    assert (
        str(past_int32.value) == f"no row group {2**31}: the file holds {len(counts)}"
    )

    with pytest.raises(StoreError) as past_rows:
        fetch_row(path, SESSIONS_TABLE, 0, counts[0])
    assert (
        str(past_rows.value)
        == f"row group 0: no row at offset {counts[0]}, it holds {counts[0]}"
    )

    with pytest.raises(StoreError) as negative:
        fetch_row(path, SESSIONS_TABLE, 0, -1)
    assert (
        str(negative.value) == f"row group 0: no row at offset -1, it holds {counts[0]}"
    )


def test_one_column_is_read_with_the_position_each_value_is_fetched_back_by(
    large_file: tuple[Path, list[SessionRow]],
) -> None:
    """The session column over a file of several row groups comes in file order, each value with the group and offset fetch_row takes the row back by; a column that is no field is refused by its name before the file opens."""

    path, rows = large_file
    placed = list(column_values(path, SESSIONS_TABLE, "session_sha256"))

    assert [value for value, _, _ in placed] == [row.session_sha256 for row in rows]
    assert len({group for _, group, _ in placed}) >= 3
    assert all(
        fetch_row(path, SESSIONS_TABLE, group, offset).session_sha256 == value
        for value, group, offset in placed[:: len(placed) // 5]
    )

    with pytest.raises(TypeError) as refused:
        next(column_values(path, SESSIONS_TABLE, "planted"))
    assert str(refused.value) == "planted: no field of the table's record"


def test_a_file_without_the_column_is_refused_by_the_column_s_name(
    tmp_path: Path,
) -> None:
    """A file of the table's shape but for one column, written past the writer, is refused by the column reader by the column's name and kind, where the library would read a projection of it as nothing; the row readers refuse the same file at the field."""

    path = tmp_path / SESSIONS_TABLE.name
    table = pa.Table.from_pylist([SESSION.model_dump()], schema=schema_of(SessionRow))
    pq.write_table(table.drop_columns(["session_sha256"]), path)

    with pytest.raises(StoreError) as refused:
        list(column_values(path, SESSIONS_TABLE, "session_sha256"))
    assert str(refused.value) == "no session_sha256 column: not a table of the store"

    with pytest.raises(StoreError) as rows:
        read_rows(path, SESSIONS_TABLE)
    assert str(rows.value) == "row 1: session_sha256: Field required"

    with pytest.raises(StoreError) as fetched:
        fetch_row(path, SESSIONS_TABLE, 0, 0)
    assert str(fetched.value) == "row group 0, offset 0: session_sha256: Field required"


def test_a_column_s_value_outside_the_field_s_contract_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """A swapped file whose column holds values the field's contract refuses is refused by the column reader at the value's position with the field's kind, the value in no line, so a consumer never takes a stranger's id for a session's."""

    path = tmp_path / SESSIONS_TABLE.name
    pq.write_table(
        pa.table(
            {
                "session_sha256": pa.array(
                    [("4cc7aa2e7c29" * 6)[:64], "planted-value"], pa.large_string()
                )
            }
        ),
        path,
    )

    with pytest.raises(StoreError) as refused:
        list(column_values(path, SESSIONS_TABLE, "session_sha256"))
    assert str(refused.value).startswith(
        "row group 0, offset 1: session_sha256: String should match pattern"
    )
    assert "planted-value" not in str(refused.value)


def test_a_vector_of_another_width_under_its_model_is_refused_by_position(
    tmp_path: Path,
) -> None:
    """Two widths under one model are refused before the file lands and when read from a file written past the writer, by the two rows' numbers; two widths under two models pass, and the lazy fetch of one row stands outside the rule."""

    narrow = EMBEDDINGS[0].model_copy(update={"vector": [0.5, 0.5]})
    path = tmp_path / EMBEDDINGS_TABLE.name

    with pytest.raises(StoreError) as refused:
        write_rows(path, EMBEDDINGS_TABLE, [EMBEDDINGS[0], narrow])
    assert (
        str(refused.value)
        == "row 2: a vector of another width than row 1's under its model"
    )
    assert list(tmp_path.iterdir()) == []

    assert write_rows(path, EMBEDDINGS_TABLE, EMBEDDINGS) == 2

    ragged = tmp_path / "ragged.parquet"
    documents = [row.model_dump() for row in (EMBEDDINGS[1], EMBEDDINGS[0], narrow)]
    pq.write_table(
        pa.Table.from_pylist(documents, schema=schema_of(EmbeddingRow)), ragged
    )
    with pytest.raises(StoreError) as read_back:
        read_rows(ragged, EMBEDDINGS_TABLE)
    assert (
        str(read_back.value)
        == "row 3: a vector of another width than row 2's under its model"
    )
    assert fetch_row(ragged, EMBEDDINGS_TABLE, 0, 2) == narrow


def test_a_row_outside_its_record_is_refused_by_its_number_and_the_contract_s_words(
    tmp_path: Path,
) -> None:
    """A row of a file written past the writer that breaks the record's rule is refused by its number in the file and the contract's place and kind, the row's values in no line."""

    path = tmp_path / SESSIONS_TABLE.name
    second = SESSION.model_dump() | {
        "human_turns": 9,
        "source_id": "planted-source-id",
    }
    pq.write_table(
        pa.Table.from_pylist(
            [SESSION.model_dump(), second], schema=schema_of(SessionRow)
        ),
        path,
    )

    with pytest.raises(StoreError) as refused:
        read_rows(path, SESSIONS_TABLE)
    assert str(refused.value) == "row 2: human_turns: exceeds turns"

    with pytest.raises(StoreError) as fetched:
        fetch_row(path, SESSIONS_TABLE, 0, 1)
    assert str(fetched.value) == "row group 0, offset 1: human_turns: exceeds turns"


def test_a_stored_string_that_is_no_utf8_is_refused_by_kind_behind_the_boundary(
    tmp_path: Path,
) -> None:
    """A string column holding bytes that decode to no UTF-8, written past the writer, is refused as an unreadable file by kind alone, by every reader, the bytes in no line and no cause chained."""

    path = tmp_path / SESSIONS_TABLE.name
    table = pa.Table.from_pylist([SESSION.model_dump()], schema=schema_of(SessionRow))
    index = table.schema.get_field_index("task_kind")
    planted = pa.array([b"plan\xff\xfeted"], pa.large_binary()).cast(
        pa.large_string(), safe=False
    )
    pq.write_table(table.set_column(index, table.schema.field(index), planted), path)

    for read in (
        lambda: read_rows(path, SESSIONS_TABLE),
        lambda: fetch_row(path, SESSIONS_TABLE, 0, 0),
        lambda: list(column_values(path, SESSIONS_TABLE, "task_kind")),
    ):
        with pytest.raises(StoreError) as refused:
            read()
        assert str(refused.value) == "not a readable Parquet file"
        assert refused.value.__context__ is None

    assert [
        value for value, _, _ in column_values(path, SESSIONS_TABLE, "session_sha256")
    ] == [SESSION.session_sha256]


def test_no_parquet_file_is_refused_by_kind_and_a_missing_one_by_its_errno(
    tmp_path: Path,
) -> None:
    """A file that is no Parquet is refused by kind alone, its path in no line, and a file the system cannot open raises the system's own error with its errno, for the caller's placing."""

    planted = tmp_path / "planted-folder-name" / "sessions.parquet"
    planted.parent.mkdir()
    planted.write_bytes(
        b"not parquet at all, long enough to hold a footer's worth\n" * 4
    )

    with pytest.raises(StoreError) as refused:
        read_rows(planted, SESSIONS_TABLE)
    assert str(refused.value) == "not a Parquet file the reader takes"
    assert refused.value.__context__ is None

    with pytest.raises(FileNotFoundError) as missing:
        read_rows(tmp_path / "planted-folder-name" / "missing.parquet", SESSIONS_TABLE)
    assert missing.value.errno == 2


def test_a_failed_write_leaves_neither_the_file_nor_the_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that fails after a row group went into the part removes the part and lands nothing, so a reader never meets half a table."""

    def failing(batches: Iterable[pa.RecordBatch]) -> Iterator[pa.Table]:
        yield from row_groups(batches)
        raise RuntimeError("planted")

    monkeypatch.setattr(store, "row_groups", failing)
    path = tmp_path / SESSIONS_TABLE.name

    with pytest.raises(RuntimeError):
        write_rows(path, SESSIONS_TABLE, [SESSION])
    assert list(tmp_path.iterdir()) == []
    assert not path.with_name(path.name + PART_SUFFIX).exists()


def test_a_table_carries_the_metadata_it_was_written_with_and_none_by_default(
    tmp_path: Path,
) -> None:
    """write_rows puts the given key-value metadata on the file, what a table says of itself beside its rows, read back by key through the store's reader, the Arrow schema's own entry left out; a table written with none carries none.

    The rows read the same either way.
    """

    said = tmp_path / "said.parquet"
    plain = tmp_path / "plain.parquet"
    write_rows(
        said, CONTINUATIONS_TABLE, [CONTINUATION], metadata={"note": "hand-written"}
    )
    write_rows(plain, CONTINUATIONS_TABLE, [CONTINUATION])

    with opened(said) as reader:
        assert reader.metadata() == {"note": "hand-written"}
    with opened(plain) as reader:
        assert reader.metadata() == {}
    assert read_rows(said, CONTINUATIONS_TABLE) == read_rows(plain, CONTINUATIONS_TABLE)
