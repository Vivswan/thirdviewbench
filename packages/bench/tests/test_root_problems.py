"""thirdviewbench root check over the hand-written tiers, the problems: each problem is one stderr line and the count closes, a file's text never reaches stderr, and a stored key given twice is named by its place, never by its text.

A row of the four tables is named by its file and its number, a session by its id, a content
hash, and a planted value, a style, a prompt hash or a session model, by its field and kind alone.
The walk and the layout are test_root_layout.py's and the passing tiers and hashes
test_root_tiers.py's.
"""

from pathlib import Path

import pytest
import yaml
from helpers.contracts import CODING_SHARES, RESEARCH_SHARES, SELECTION, place_among
from helpers.root import (
    BASE,
    CHAT,
    CHAT_SESSION,
    CHAT_SESSIONS,
    CONTINUATION,
    CONTINUATIONS,
    CONTROL_FILE,
    PUBLIC,
    SESSIONS,
    SIMILAR,
    SOURCE,
    SOURCE_YAML,
    SPEC,
    SUBAGENT,
    TASK,
    TASKS,
    TIER_BYTES,
    TIER_YAML,
    TRAJECTORY,
    TRAJECTORY_PLACE,
    Mutation,
    Prepare,
    apply,
    embedding,
    message,
    model_author,
    placed,
    rewritten_row,
    run,
    scratch_tiers,
    session_row,
    steps,
    with_column,
    with_continuations,
    with_embeddings,
    with_sessions,
    with_trajectories,
    with_trajectory,
    without_column,
    write_table,
)

from thirdviewbench.contracts.root import PROFILE_NAME, SOURCE_NAME, ContinuationSpec
from thirdviewbench.contracts.store import (
    Author,
    ContinuationRow,
    EmbeddingRow,
    SessionRow,
    TaskRow,
)
from thirdviewbench.data.build.continuations.continuations import spec_metadata
from thirdviewbench.data.store import CONTINUATIONS_TABLE, TASKS_TABLE, write_rows
from thirdviewbench.readers.strict_yaml import loaded_yaml

# tier.yaml as the scratch tier holds it, which the cases that change it start from.


CHAT_SOURCE_YAML = (PUBLIC / CHAT / "source.yaml").read_bytes()


# The chat source's line count, for the cases that give a key twice in lines planted after it.
CHAT_SOURCE_LINES = CHAT_SOURCE_YAML.count(b"\n")


BASE_BYTES = placed(PUBLIC, BASE).read_bytes()


# An anchored mapping giving a key twice, for a tier.yaml that merges it in with <<.
MERGE_PREFIX = b"base: &base\n  splits:\n    dev: [x]\n  splits: {}\n"


# A criterion planted where a message once carried it whole: as a stray key and as the text of a tagged scalar.
PLANTED = b"could this reader take the answer from the first screen"


# tier.yaml with the planted text as a key given twice, whose second line the loader names.
PLANTED_TWICE = TIER_BYTES + PLANTED + b": 1\n" + PLANTED + b": 2\n"


def line_of(text: bytes, prefix: bytes) -> int:
    """The line of `text` that opens with `prefix`, counted from one: where a case names a parser position inside a committed file, the line follows the file."""

    return next(
        number
        for number, line in enumerate(text.split(b"\n"), 1)
        if line.startswith(prefix)
    )


# tier.yaml's seed and tokenizer keys by their lines in the file, for the cases that name a parser position at them, and the file as written, for the places its keys take.
SEED_LINE = line_of(TIER_BYTES, b"seed:")


TOKENIZER_LINE = line_of(TIER_BYTES, b"tokenizer:")


TIER_KEYS = loaded_yaml(TIER_BYTES)
assert isinstance(TIER_KEYS, dict)


# The chat source's document with the retired key appended, for the case refusing it by position.
RETIRED_KEY_YAML = CHAT_SOURCE_YAML + b"release: public\n"
RETIRED_KEYS = loaded_yaml(RETIRED_KEY_YAML)
assert isinstance(RETIRED_KEYS, dict)


# The chat source's source_url key by its line, for the case that plants a bad scalar at it.
CHAT_URL_LINE = line_of(CHAT_SOURCE_YAML, b"source_url:")


# The scores a planted model author carries under a scorer the drafting lacks.
OTHER_SCORES = {"other-judge": 0.91}


# The files of the four tables as a line names them.
SESSIONS_FILE = str(SESSIONS)


TASKS_LISTING = str(TASKS)


CONTINUATIONS_FILE = str(CONTINUATIONS)


OTHER_SOURCE = Path("sources/other-source")


# A fourth agentic session under example-source, of another session model.
OTHER_MODEL = session_row(
    "example-source",
    [message("user", "Rename the tag."), message("assistant", "v2")],
    "session-0004",
    "other-model",
    9,
)


OTHER_SOURCE_FILES = {
    f"{OTHER_SOURCE}/source.yaml": SOURCE_YAML,
    f"{OTHER_SOURCE}/LICENSE.md": b"# License\n",
}


assert SPEC is not None
# The committed spec under another reviewer prompt: a spec tier.yaml does not pin.
OTHER_SPEC = SPEC.model_copy(update={"reviewer_prompt_sha256": "0" * 64})


def continuations_under(spec: ContinuationSpec | None) -> Prepare:
    """The public tier's continuations file rewritten with its row under `spec` in the table's metadata, or carrying no spec at all."""

    def prepare(root: Path) -> None:
        write_rows(
            root / CONTINUATIONS,
            CONTINUATIONS_TABLE,
            [CONTINUATION],
            metadata=None if spec is None else spec_metadata(spec),
        )

    return prepare


def query_author(author: Author) -> TaskRow:
    """The trajectory with its model query's author replaced, the query's facts as they are."""

    dataset_query, model_query = TRAJECTORY.queries
    return TRAJECTORY.model_copy(
        update={
            "queries": [
                dataset_query,
                model_query.model_copy(update={"author": author}),
            ]
        }
    )


# The lines the trajectory and the continuation earn once example-source's sessions file is refused whole: every reference dangles.
UNSTORED = [
    f"trajectories: {TASKS_LISTING}: row 1: session_sha256 names a session its source lacks",
    f"continuations: {CONTINUATIONS_FILE}: row 1: names a session its source lacks",
]


@pytest.mark.parametrize(
    ("mutation", "lines"),
    [
        (
            {f"{SOURCE}/sessions.jsonl": b"{}\n"},
            [f"layout: {SOURCE}/sessions.jsonl: not in the layout"],
        ),
        (
            {f"{SOURCE}/sessions/{TASK.session_sha256}.jsonl": b"{}\n"},
            [
                f"layout: {SOURCE}/sessions/: not in the layout",
                f"layout: {SOURCE}/sessions/{TASK.session_sha256}.jsonl: not in the layout",
            ],
        ),
        ({str(TIER_YAML): None}, ["layout: tier.yaml: missing"]),
        (
            {f"{SOURCE}/source.yaml": None},
            [f"layout: {SOURCE}/source.yaml: missing"],
        ),
        (
            lambda root: placed(root, Path("sources/empty-source")).mkdir(),
            ["layout: sources/empty-source/source.yaml: missing"],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"head: 20000", b"head: 30000")},
            [
                "layout: tier.yaml: tool_output_truncation: head and tail together exceed the threshold"
            ],
        ),
        (
            rewritten_row(SESSIONS, SessionRow, 1, session_sha256="f" * 64),
            [
                f"layout: {SESSIONS_FILE}: row 1: session_sha256: is not the sha256 of the messages' id bytes",
                *UNSTORED,
            ],
        ),
        (
            rewritten_row(SESSIONS, SessionRow, 2, turns=3),
            [
                f"layout: {SESSIONS_FILE}: row 2: turns: is not the messages' count",
                *UNSTORED,
            ],
        ),
        (
            {str(SESSIONS): b"PAR1 half of a file"},
            [
                f"layout: {SESSIONS_FILE}: not a Parquet file the reader takes",
                *UNSTORED,
            ],
        ),
        (
            with_sessions(
                [TASK.model_copy(update={"session_model": None}), SUBAGENT, SIMILAR]
            ),
            [
                f"sessions: {SESSIONS_FILE}: row 1: session_model missing, the source is agentic"
            ],
        ),
        (
            with_sessions(
                [CHAT_SESSION.model_copy(update={"session_model": "example-model"})],
                CHAT_SESSIONS,
            ),
            [
                f"sessions: {CHAT_SESSIONS}: row 1: session_model present, the source is chat"
            ],
        ),
        (
            with_sessions(
                [TASK.model_copy(update={"domain": "physics"}), SUBAGENT, SIMILAR]
            ),
            [
                f"sessions: {SESSIONS_FILE}: row 1: domain present, the source is not research"
            ],
        ),
        (
            with_sessions([TASK, SUBAGENT, SIMILAR, TASK]),
            [f"sessions: {SESSIONS_FILE}: row 4: repeats the session of row 1"],
        ),
        (
            with_sessions(
                [
                    TASK,
                    SUBAGENT.model_copy(update={"source_id": "session-0001"}),
                    SIMILAR,
                ]
            ),
            [f"sessions: {SESSIONS_FILE}: row 2: names the source id of row 1"],
        ),
        (
            with_sessions(
                [
                    TASK.model_copy(
                        update={"raw_session_sha256": ("abcdef012345" * 6)[:64]}
                    ),
                    SUBAGENT.model_copy(
                        update={"raw_session_sha256": ("abcdef012345" * 6)[:64]}
                    ),
                    SIMILAR,
                ]
            ),
            [f"sessions: {SESSIONS_FILE}: row 2: names the raw session hash of row 1"],
        ),
        (
            steps(
                OTHER_SOURCE_FILES,
                with_sessions(
                    [SIMILAR.model_copy(update={"source": "other-source"})],
                    OTHER_SOURCE / "sessions.parquet",
                ),
            ),
            [
                f"layout: {OTHER_SOURCE}/sessions.parquet: row 1: its session is also under {SESSIONS_FILE}, row 3"
            ],
        ),
        (
            steps(
                OTHER_SOURCE_FILES,
                with_sessions([OTHER_MODEL], OTHER_SOURCE / "sessions.parquet"),
            ),
            [
                f"layout: {OTHER_SOURCE}/sessions.parquet: row 1: names another source than its folder"
            ],
        ),
        (
            with_trajectory(TRAJECTORY.model_copy(update={"session_sha256": "a" * 64})),
            [
                f"trajectories: {TASKS_LISTING}: row 1: session_sha256 names a session its source lacks",
            ],
        ),
        (
            steps(
                OTHER_SOURCE_FILES,
                lambda root: write_table(
                    root / OTHER_SOURCE / "tasks.parquet",
                    TASKS_TABLE,
                    [TRAJECTORY],
                ),
            ),
            [
                f"layout: {OTHER_SOURCE}/tasks.parquet: row 1: names another source than its folder",
                f"layout: {OTHER_SOURCE}/tasks.parquet: row 1: its trajectory is also under {TASKS_LISTING}, row 1",
            ],
        ),
        (
            rewritten_row(
                TASKS,
                TaskRow,
                1,
                queries=[
                    {**query, "facts": []} if index == 0 else query
                    for index, query in enumerate(TRAJECTORY.model_dump()["queries"])
                ],
            ),
            [
                f"layout: {TASKS_LISTING}: row 1: queries.0.facts: List should have at least 1 item after validation, not 0",
            ],
        ),
        (
            with_continuations([CONTINUATION.model_copy(update={"style": "codex"})]),
            [
                f"continuations: {CONTINUATIONS_FILE}: row 1: style is not the one its session model picks"
            ],
        ),
        (
            with_sessions(
                [
                    row.model_copy(
                        update={"session_model": "anthropic/claude-opus-4-7"}
                    )
                    for row in (TASK, SUBAGENT, SIMILAR)
                ]
            ),
            [
                f"continuations: {CONTINUATIONS_FILE}: row 1: style is not the one its session model picks"
            ],
        ),
        (
            # The second checkpoint states the trajectory's first fact, which the task's turns through its mark never say: the leak check reads tasks.parquet, no rebuild and no hash on the row.
            with_continuations(
                [
                    CONTINUATION.model_copy(
                        update={
                            "checkpoints": [
                                CONTINUATION.checkpoints[0],
                                CONTINUATION.checkpoints[1].model_copy(
                                    update={"text": "One file per line."}
                                ),
                            ]
                        }
                    )
                ]
            ),
            [
                (
                    f"continuations: {CONTINUATIONS_FILE}: row 1: checkpoint 2 states fact 1 of "
                    f"{sum(len(query.facts) for query in TRAJECTORY.queries)}, absent from its input"
                )
            ],
        ),
        (
            with_continuations(
                [CONTINUATION.model_copy(update={"session_sha256": "a" * 64})]
            ),
            [
                f"continuations: {CONTINUATIONS_FILE}: row 1: names a session its source lacks"
            ],
        ),
        (
            with_continuations([CONTINUATION, CONTINUATION]),
            [
                f"continuations: {CONTINUATIONS_FILE}: row 2: repeats the session of row 1"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES[: TIER_BYTES.index(b"continuations:\n")]},
            [
                f"continuations: {CONTINUATIONS_FILE}: 1 row(s) and tier.yaml pins no continuation spec"
            ],
        ),
        (
            continuations_under(None),
            [f"continuations: {CONTINUATIONS_FILE}: carries no spec"],
        ),
        (
            continuations_under(OTHER_SPEC),
            [
                f"continuations: {CONTINUATIONS_FILE}: stands under a spec tier.yaml does not pin"
            ],
        ),
        (
            steps(
                with_embeddings(
                    [
                        embedding(
                            "example-source", TASK.session_sha256, [1.0, 0.0, 0.0, 0.0]
                        ),
                        embedding(
                            "example-source",
                            SUBAGENT.session_sha256,
                            [0.0, 1.0, 0.0, 0.0],
                        ),
                        embedding(
                            "example-source",
                            SIMILAR.session_sha256,
                            [0.0, 0.0, 1.0, 0.0],
                        ),
                    ]
                ),
                with_embeddings(
                    [
                        embedding(
                            "chat-source", CHAT_SESSION.session_sha256, [0.0, 0.0, 1.0]
                        )
                    ],
                    CHAT,
                ),
            ),
            [
                f"embeddings: model 1 of 1: vectors of length 3 in {CHAT}/embeddings.parquet, 4 in {SOURCE}/embeddings.parquet"
            ],
        ),
        (
            with_embeddings(
                [
                    embedding(
                        "example-source", TASK.session_sha256, [1.0, 0.0, 0.0, 0.0]
                    ),
                    embedding(
                        "example-source", SUBAGENT.session_sha256, [0.0, 1.0, 0.0, 0.0]
                    ),
                    embedding(
                        "example-source", SIMILAR.session_sha256, [0.0, 0.0, 1.0, 0.0]
                    ),
                    embedding("example-source", "a" * 64, [0.0, 0.0, 0.0, 1.0]),
                ]
            ),
            [
                f"embeddings: {SOURCE}/embeddings.parquet: row 4 names a session with no row in {SOURCE}/sessions.parquet",
                f"embeddings: {CHAT}: 1 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1",
            ],
        ),
        (
            steps(
                with_embeddings(
                    [
                        embedding(
                            "example-source", TASK.session_sha256, [1.0, 0.0, 0.0, 0.0]
                        ),
                        embedding(
                            "example-source",
                            SUBAGENT.session_sha256,
                            [0.0, 1.0, 0.0, 0.0],
                        ),
                    ]
                ),
                rewritten_row(
                    SOURCE / "embeddings.parquet",
                    EmbeddingRow,
                    2,
                    vector=[0.0, 1.0, 0.0],
                ),
            ),
            [
                f"layout: {SOURCE}/embeddings.parquet: row 2: a vector of another width than row 1's under its model"
            ],
        ),
        ({"notes.txt": b"hi\n"}, ["layout: notes.txt: not in the layout"]),
        (
            {f"{SOURCE}/trajectories/t-0003/session.jsonl": b"{}\n"},
            [
                f"layout: {SOURCE}/trajectories/: not in the layout",
                f"layout: {SOURCE}/trajectories/t-0003/: not in the layout",
                f"layout: {SOURCE}/trajectories/t-0003/session.jsonl: not in the layout",
            ],
        ),
        (
            # The retired trajectories table: its rows in today's shape, under the name no layout holds.
            steps(
                lambda root: write_table(
                    root / SOURCE / "trajectories.parquet", TASKS_TABLE, [TRAJECTORY]
                )
            ),
            [f"layout: {SOURCE}/trajectories.parquet: not in the layout"],
        ),
        (
            {"haystack/pool.jsonl": b"{}\n"},
            [
                "layout: haystack/: not in the layout",
                "layout: haystack/pool.jsonl: not in the layout",
            ],
        ),
        (
            {"sources/Bad Source/source.yaml": SOURCE_YAML},
            [f"layout: sources/Bad Source: a source name matches {SOURCE_NAME}"],
        ),
        (
            {f"{SOURCE}/source.yaml": SOURCE_YAML.replace(b"family: cli\n", b"")},
            [f"layout: {SOURCE}/source.yaml: coding.family: Field required"],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"family: cli", b"family: games"
                )
            },
            [
                f"layout: {SOURCE}/source.yaml: coding.family: Input should be 'swe', 'cli', 'research', 'tools' or 'data'"
            ],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"pillar: coding", b"pillar: desk"
                )
            },
            [f"layout: {SOURCE}/source.yaml: union_tag_invalid under pillar"],
        ),
        (
            {
                "sources/chat-source/source.yaml": CHAT_SOURCE_YAML.replace(
                    b"family: chat", b"family: cli"
                )
            },
            [
                "layout: sources/chat-source/source.yaml: chat.family: Input should be 'chat'"
            ],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.replace(
                    b"  scorers:\n    - decider-model\n", b"  scorers: []\n"
                )
            },
            [
                f"layout: {TIER_YAML}: drafting.scorers: List should have at least 1 item after validation, not 0"
            ],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.replace(
                    b"    similarity: 0.9\n", b"    similarity: 1.5\n"
                )
            },
            [
                f"layout: {TIER_YAML}: drafting.thresholds.similarity: Input should be less than or equal to 1"
            ],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.split(b"  drafters:\n")[0]
                + b"  drafters: []\n  scorers:\n"
                + TIER_BYTES.split(b"  scorers:\n")[1]
            },
            [
                f"layout: {TIER_YAML}: drafting.drafters: List should have at least 1 item after validation, not 0"
            ],
        ),
        (
            {
                f"{SOURCE}/source.yaml": SOURCE_YAML.replace(
                    b"license: CC-BY-4.0", b'license: ""'
                )
            },
            [
                f"layout: {SOURCE}/source.yaml: coding.license: String should have at least 1 character"
            ],
        ),
        (
            {str(TIER_YAML): b"a: b: c\n"},
            [f"layout: {TIER_YAML}: YAML: ScannerError at line 1, column 5"],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.replace(
                    b"tokenizer: o200k_base", b"tokenizer: 2026-02-30"
                )
            },
            [
                f"layout: {TIER_YAML}: YAML: a !!timestamp value could not be built from its text at line {TOKENIZER_LINE}, column 12"
            ],
        ),
        (
            {str(TIER_YAML): b"name: \xff\n"},
            [
                f"layout: {TIER_YAML}: YAML: ReaderError, invalid start byte at position 6"
            ],
        ),
        (
            {str(TIER_YAML): b"name: a\x00b\n"},
            [
                f"layout: {TIER_YAML}: YAML: ReaderError, special characters are not allowed at position 7"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"seed: 7\n"},
            [
                f"layout: {TIER_YAML}: YAML: a key given twice at line {TIER_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7", b"seed: true")},
            [f"layout: {TIER_YAML}: seed: Input should be a valid integer"],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.replace(
                    b"near_duplicate: null", b"near_duplicate: 2"
                )
            },
            [
                "layout: tier.yaml: near_duplicate: Input should be less than or equal to 1"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"splits: 2\n"},
            ["layout: tier.yaml: splits: Input should be a valid dictionary"],
        ),
        (
            {"profiles/example/named.yaml": b"- plain\n"},
            [
                "layout: profiles/example/named.yaml: Input should be a valid dictionary or instance of Profile",
            ],
        ),
        (
            {str(TIER_YAML): MERGE_PREFIX + TIER_BYTES + b"<<: *base\n"},
            [
                f"layout: {TIER_YAML}: YAML: the merge key << is not allowed at line {(MERGE_PREFIX + TIER_BYTES).count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"<<: {}\n<<: {}\n"},
            [
                f"layout: {TIER_YAML}: YAML: the merge key << is not allowed at line {TIER_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(TIER_YAML): b"!!map [x]\n"},
            [f"layout: {TIER_YAML}: YAML: ConstructorError at line 1, column 1"],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7", b'seed: !!int ""')},
            [
                f"layout: {TIER_YAML}: YAML: a !!int value could not be built from its text at line {SEED_LINE}, column 7"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7", b"seed: !!timestamp bad")},
            [
                f"layout: {TIER_YAML}: YAML: a !!timestamp value could not be built from its text at line {SEED_LINE}, column 7"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b'"a\\nb": 1\n'},
            [
                f"layout: {TIER_YAML}: {place_among(TIER_KEYS, 'a\nb')}: Extra inputs are not permitted"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"=: a\n"},
            [
                f"layout: {TIER_YAML}: YAML: a mapping key must be a plain string at line {TIER_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"? [a, b]\n: 1\n"},
            [
                f"layout: {TIER_YAML}: YAML: a mapping key must be a plain string at line {TIER_BYTES.count(b'\n') + 1}, column 3"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7", b"seed: !!bool maybe")},
            [
                f"layout: {TIER_YAML}: YAML: a !!bool value could not be built from its text at line {SEED_LINE}, column 7"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7", b"seed: !!bool 0")},
            [
                f"layout: {TIER_YAML}: YAML: a !!bool value could not be built from its text at line {SEED_LINE}, column 7"
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES + b"true: 1\nTrue: 2\n"},
            [
                f"layout: {TIER_YAML}: YAML: a mapping key must be a plain string at line {TIER_BYTES.count(b'\n') + 1}, column 1"
            ],
        ),
        (
            {"profiles/baselines/base.yaml": b"reader: a reader\n"},
            [
                "layout: profiles/baselines/base.yaml: a base file, which baselines/ never holds, its files standing alone"
            ],
        ),
        (
            {"profiles/baselines/other.yaml": b"reader: a reader\nconditions: []\n"},
            ["layout: profiles/baselines/other.yaml: rule: Field required"],
        ),
        (
            {str(BASE): b"rule: x\n"},
            [
                f"layout: {BASE}: key 1 of 1: Extra inputs are not permitted",
            ],
        ),
        (
            {"profiles/example/control.yaml": b"rule: x\ncheck: [a, a]\n"},
            [
                "layout: profiles/example/control.yaml: check: gives entry 1 again as entry 2",
            ],
        ),
        (
            {"profiles/stray.md": b"# Notes\n"},
            ["layout: profiles/stray.md: not in the layout"],
        ),
        (
            {"profiles/example/a+b.yaml": b"rule: x\n"},
            [
                f"layout: profiles/example/a+b.yaml: a profile name matches {PROFILE_NAME}"
            ],
        ),
        (
            {str(CONTROL_FILE): b"rule: x\nconditions: [beta, alpha]\n"},
            [
                f"layout: {CONTROL_FILE}: conditions: must list each condition once, in alphabetical order",
            ],
        ),
        (
            {"profiles/example/named.yaml": b'rule: "\\U00110000"\n'},
            [
                "layout: profiles/example/named.yaml: YAML: the reader raised ValueError at line 1, column 10",
            ],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES.replace(
                    b"tokenizer: o200k_base\n", b'tokenizer: "\\U00110000"\n'
                )
            },
            [
                f"layout: {TIER_YAML}: YAML: the reader raised ValueError at line {TOKENIZER_LINE}, column 15"
            ],
        ),
        (
            {
                "sources/chat-source/source.yaml": CHAT_SOURCE_YAML.replace(
                    b"source_url: https://example.com/chats\n",
                    b'source_url: "\\U00110000"\n',
                )
            },
            [
                f"layout: sources/chat-source/source.yaml: YAML: the reader raised ValueError at line {CHAT_URL_LINE}, column 16"
            ],
        ),
        (
            {"profiles/example/named.yaml": b"rule: x\ncheck: false\n"},
            [
                "layout: profiles/example/named.yaml: check: Input should be a valid list",
            ],
        ),
        (
            {"profiles/example/rules.yaml": b"rule: x\nconditions: 1\n"},
            [
                "layout: profiles/example/rules.yaml: conditions: Input should be a valid list",
            ],
        ),
        (
            {str(TIER_YAML): TIER_BYTES.replace(b"seed: 7\n", b"seed: !foo bar\n")},
            [
                f"layout: {TIER_YAML}: YAML: a tag the loader does not know at line {SEED_LINE}, column 7"
            ],
        ),
        (
            with_trajectories([TRAJECTORY, TRAJECTORY]),
            [
                f"trajectories: {TASKS_LISTING}: row 2: repeats the session of row 1",
            ],
        ),
        (
            with_sessions(
                [CHAT_SESSION.model_copy(update={"domain": "physics"})], CHAT_SESSIONS
            ),
            [
                f"sessions: {CHAT_SESSIONS}: row 1: domain present, the source is not research"
            ],
        ),
        (
            with_trajectory(
                query_author(
                    model_author("stranger-model", "medium", {"decider-model": 0.91})
                )
            ),
            [
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author names no drafter of the drafting"
            ],
        ),
        (
            with_trajectory(
                query_author(
                    model_author("example-model", "high", {"decider-model": 0.91})
                )
            ),
            [
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author names no drafter of the drafting"
            ],
        ),
        (
            with_trajectory(
                query_author(model_author("example-model", "medium", OTHER_SCORES))
            ),
            [
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author.scores {place_among(OTHER_SCORES, 'other-judge', 'entry')} names no scorer of the drafting",
                f"tier: tier.yaml: {TRAJECTORY_PLACE} queries.1.author.scores lacks {place_among(TIER_KEYS['drafting']['scorers'], 'decider-model', 'scorer')} of the drafting",
            ],
        ),
        (
            without_column(SESSIONS, "repo_sha256"),
            [
                f"layout: {SESSIONS_FILE}: row 1: repo_sha256: Field required",
                *UNSTORED,
            ],
        ),
        (
            with_column(SESSIONS, "content_sha256", "f" * 64),
            [
                f"layout: {SESSIONS_FILE}: row 1: {place_among(SessionRow.model_fields, 'content_sha256')}: Extra inputs are not permitted",
                *UNSTORED,
            ],
        ),
        (
            rewritten_row(SESSIONS, SessionRow, 1, session_sha256="0" * 12),
            [
                f"layout: {SESSIONS_FILE}: row 1: session_sha256: String should match pattern '^[0-9a-f]{{64}}$'",
                *UNSTORED,
            ],
        ),
        (
            rewritten_row(SESSIONS, SessionRow, 1, repo_sha256="0" * 16),
            [
                f"layout: {SESSIONS_FILE}: row 1: repo_sha256: String should match pattern '^[0-9a-f]{{64}}$'",
                *UNSTORED,
            ],
        ),
        (
            with_column(CONTINUATIONS, "input_sha256", "c" * 64),
            [
                f"layout: {CONTINUATIONS_FILE}: row 1: {place_among(ContinuationRow.model_fields, 'input_sha256')}: Extra inputs are not permitted",
            ],
        ),
        (
            {
                str(TIER_YAML): TIER_BYTES
                + b"splits:\n  dev:\n    - "
                + b"f" * 64
                + b"\n"
            },
            ["tier: tier.yaml: splits.dev.0 names no trajectory row under sources/"],
        ),
        (
            {"releases/dev-0001.yaml": b"seed: 7\n"},
            [
                "layout: releases/: not in the layout",
                "layout: releases/dev-0001.yaml: not in the layout",
            ],
        ),
        (
            lambda root: placed(root, Path("releases")).mkdir(),
            ["layout: releases/: not in the layout"],
        ),
        (
            {f"{CHAT}/source.yaml": RETIRED_KEY_YAML},
            [
                f"layout: {CHAT}/source.yaml: chat: {place_among(RETIRED_KEYS, 'release')}: Extra inputs are not permitted"
            ],
        ),
    ],
    ids=[
        "a sessions index of the old layout",
        "a session log of the old layout",
        "no tier.yaml",
        "a source folder without its source.yaml",
        "an empty source folder",
        "a tier.yaml whose truncation keeps more than its threshold",
        "a session row whose hash is not its messages', the file refused whole",
        "a session row whose turns are not its messages' count, the file refused whole",
        "a sessions file that is no Parquet file",
        "an agentic session with no session model",
        "a chat session with a session model",
        "a coding session carrying a domain",
        "a session stored twice in one file",
        "two rows of one source under one source id",
        "two rows of one source under one picked run",
        "a session stored under two sources",
        "a row under another source than its folder",
        "a trajectory whose own session is stored nowhere",
        "a trajectory row under another source than its folder, its id under two sources",
        "a trajectory row outside the contract, the file refused whole",
        "a continuation of another style than its session model picks",
        "a continuation of the default style under a provider-prefixed Claude session model",
        "a continuation whose checkpoint states a fact of the trajectory absent from its input",
        "a continuation of a session stored nowhere",
        "two continuations of one session",
        "continuations under a tier.yaml with no spec",
        "a continuations table carrying no spec in its metadata",
        "a continuations table under a spec tier.yaml does not pin",
        "two vector widths under one model across two files",
        "an embedding row of a session stored nowhere",
        "two vector widths under one model in one file, the reader's refusal",
        "a child outside the layout",
        "a trajectory folder of the old layout",
        "a retired trajectories table under a source",
        "a haystack folder of the old layout",
        "a source named outside the rule",
        "a source.yaml without a family",
        "a source.yaml with an unknown family",
        "a source.yaml with an unknown pillar",
        "a chat source of an agentic family",
        "a tier.yaml drafting record with no scorer",
        "a tier.yaml similarity threshold above one",
        "a tier.yaml drafting record with no drafter",
        "a source.yaml with an empty license",
        "a tier.yaml that is not YAML",
        "a tier.yaml with an impossible date",
        "a tier.yaml that is not UTF-8",
        "a tier.yaml with a NUL",
        "a tier.yaml giving a key twice",
        "a tier.yaml whose seed is a boolean",
        "a tier.yaml whose near-duplicate cosine is above one",
        "a tier.yaml whose splits are a count",
        "a profile that is no mapping",
        "a tier.yaml merging an anchored mapping",
        "a tier.yaml with two merge keys",
        "a tier.yaml tagged a map over a sequence",
        "a tier.yaml whose seed is an empty tagged int",
        "a tier.yaml with a bad tagged timestamp",
        "a tier.yaml with a key spanning lines",
        "a tier.yaml with the value key",
        "a tier.yaml with a sequence as a key",
        "a tier.yaml whose seed is a tagged bool of other text",
        "a tier.yaml whose seed is a tagged bool of a digit",
        "a tier.yaml with two spellings of a bool key",
        "a base file under baselines",
        "a standalone profile without its rule",
        "a refused base, its siblings unresolved",
        "a profile with a check line twice",
        "a stray file under profiles",
        "a profile named with a plus",
        "a profile with conditions out of alphabetical order",
        "a profile with a quoted escape past the code space",
        "a tier.yaml with a quoted escape past the code space",
        "a source.yaml with a quoted escape past the code space",
        "a check that is a boolean, once a TypeError",
        "conditions that are a number, once a TypeError",
        "a tier.yaml under a tag the loader does not know",
        "a session's trajectory row repeated within its file, the task's continuation stale over the doubled facts",
        "a chat session carrying a domain",
        "a model author the drafting lists no drafter for",
        "a model author at another effort than its drafter",
        "a scores key the drafting names no scorer for",
        "a sessions file of the shape before repo_sha256, the file refused whole",
        "a sessions file with the retired content_sha256 column, the file refused whole",
        "a session hash cut to 12 hex digits, the file refused whole",
        "a repository hash cut to 16 hex digits, the file refused whole",
        "a continuations file with the retired input_sha256 column, the file refused whole",
        "a split naming a session with no trajectory row",
        "a release file of the old layout",
        "an empty release folder of the old layout",
        "a source.yaml with the retired release key",
    ],
)
def test_each_problem_is_one_stderr_line_and_the_count_closes(
    mutation: Mutation,
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One change to the clean tier, the exact line it earns, and exit 1. A line that drifted, or a crash in place of one, would leave the reader guessing which file to fix."""

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (1, [*lines, f"{len(lines)} problem(s) under {root}"])


@pytest.mark.parametrize(
    ("content", "line"),
    [
        (
            b"rule: x\n" + PLANTED + b": y\n",
            "layout: profiles/example/named.yaml: key 2 of 2: Extra inputs are not permitted",
        ),
        (
            b'rule: x\ncheck: [!!int "' + PLANTED + b'"]\n',
            "layout: profiles/example/named.yaml: YAML: a !!int value could not be built from its text at line 2, column 9",
        ),
    ],
    ids=["a stray key", "a tagged scalar"],
)
def test_a_files_text_never_reaches_stderr_as_a_stray_key_or_a_tagged_scalar(
    content: bytes,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stored file's text never prints: a key the contract does not know is named by its place among the keys, and a scalar its tag cannot build by its line, column and tag, where each once printed the planted sentence whole."""

    root = scratch_tiers(tmp_path) / "public"
    apply(root, {"profiles/example/named.yaml": content})

    code, _, err = run([str(root)], capsys)

    assert (code, err) == (
        1,
        [line, f"1 problem(s) under {root}"],
    )
    assert all(PLANTED.decode() not in found for found in err)


def test_a_selections_source_name_is_named_by_its_place_never_by_its_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A selection's shares key their sources by name, stored strings pydantic's location carries: a name outside the source name's form is refused by its place among the keys, and the planted sentence appears nowhere."""

    root = scratch_tiers(tmp_path) / "public"
    shares = {
        **CODING_SHARES,
        "sources": {PLANTED.decode(): {"weight": 1.0, "chosen": 7}},
    }
    selection = {**SELECTION, "shares": [shares, RESEARCH_SHARES]}
    apply(
        root,
        {
            str(TIER_YAML): TIER_BYTES
            + yaml.safe_dump({"selection": selection}, sort_keys=False).encode()
        },
    )

    code, _, err = run([str(root)], capsys)

    assert code == 1
    assert err[0].startswith(f"layout: {TIER_YAML}: selection")
    assert all(PLANTED.decode() not in found for found in err)


@pytest.mark.parametrize(
    ("mutation", "lines"),
    [
        (
            {
                "profiles/example/named.yaml": b"rule: x\n"
                + PLANTED
                + b": 1\n"
                + PLANTED
                + b": 2\n"
            },
            [
                "layout: profiles/example/named.yaml: YAML: a key given twice at line 3, column 1",
            ],
        ),
        (
            {str(BASE): b"reader: r\n" + PLANTED + b": 1\n" + PLANTED + b": 2\n"},
            [f"layout: {BASE}: YAML: a key given twice at line 3, column 1"],
        ),
        (
            {str(TIER_YAML): PLANTED_TWICE},
            [
                f"layout: {TIER_YAML}: YAML: a key given twice at line {TIER_BYTES.count(b'\n') + 2}, column 1"
            ],
        ),
        (
            {
                "sources/chat-source/source.yaml": CHAT_SOURCE_YAML
                + PLANTED
                + b": 1\n"
                + PLANTED
                + b": 2\n"
            },
            [
                f"layout: sources/chat-source/source.yaml: YAML: a key given twice at line {CHAT_SOURCE_LINES + 2}, column 1"
            ],
        ),
        (
            {
                "sources/chat-source/source.yaml": CHAT_SOURCE_YAML
                + b"&k "
                + PLANTED
                + b": 1\n*k : 2\n"
            },
            [
                f"layout: sources/chat-source/source.yaml: YAML: a key given twice at line {CHAT_SOURCE_LINES + 1}, column 1"
            ],
        ),
    ],
    ids=[
        "a profile",
        "its base",
        "tier.yaml's planted key",
        "a source.yaml",
        "a source.yaml repeating the key through an alias",
    ],
)
def test_a_repeated_key_is_named_by_its_place_never_by_its_text(
    mutation: Mutation,
    lines: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The loader's own refusal of a repeated key once printed the key's text whole on every path, where the writer printed kind and mark alone.

    The repeat is named at the mark of the repeated key as composed, an alias repeat at its anchor's, and the
    planted sentence appears nowhere, on stdout or stderr, which keeps StrictLoaderError's word that its
    problems name no text of the file.
    """

    root = scratch_tiers(tmp_path) / "public"
    apply(root, mutation)

    code, out, err = run([str(root)], capsys)

    assert (code, err) == (1, [*lines, f"{len(lines)} problem(s) under {root}"])
    assert all(PLANTED.decode() not in found for found in [*out, *err])
