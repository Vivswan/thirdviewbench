"""What the root check test modules share: the hand-written tiers, their text files under tests/data/root and their four tables as rows written through the store's writer into a scratch copy, one run of the check, and a case's row rewrites."""

import hashlib
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import BaseModel

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import Embedder, style_of
from thirdviewbench.contracts.store import (
    Author,
    Checkpoint,
    ContinuationRow,
    EmbeddingRow,
    Fact,
    Message,
    ModelAuthor,
    ModelScore,
    Query,
    SessionRow,
    TaskRow,
    TierFile,
    id_bytes,
)
from thirdviewbench.contracts.survey.run import DERIVED_KIND, MessageRole, TurnKind
from thirdviewbench.data.build.continuations.continuations import NO_FACTS, facts_of
from thirdviewbench.data.build.folder.documents import yaml_bytes
from thirdviewbench.data.store import (
    CONTINUATIONS_TABLE,
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    TASKS_TABLE,
    Table,
    schema_of,
    write_rows,
)
from thirdviewbench.profile.resolve import PROFILES_FOLDER, profiles_tier
from thirdviewbench.readers.strict_yaml import loaded_yaml, parsed, validated
from thirdviewbench.workers import PACKAGE

# The committed checkout: the tiers' text files under store/data/<tier>, as the check pairs them with profiles/<tier>
# beside the store, and the public tier's tier.yaml and profiles the cases change, relative to the tier.
CHECKOUT = PACKAGE / "tests" / "data" / "root"


DATA = CHECKOUT / "store" / "data"


PUBLIC = DATA / "public"


PROFILES = CHECKOUT / "profiles" / "public"


TIERS = ("public", "personal", "partner")


SOURCE = Path("sources/example-source")


CHAT = Path("sources/chat-source")


WRAPPED = Path("sources/wrapped-source")


SESSIONS = SOURCE / "sessions.parquet"


TASKS = SOURCE / "tasks.parquet"


CONTINUATIONS = SOURCE / "continuations.parquet"


CHAT_SESSIONS = CHAT / "sessions.parquet"


TIER_YAML = Path("tier.yaml")


BASE = Path("profiles/example/base.yaml")


CONTROL_FILE = Path("profiles/example/control.yaml")


# The committed files' bytes, which a case rewrites in one place.
SOURCE_YAML = (PUBLIC / SOURCE / "source.yaml").read_bytes()


TIER_BYTES = (PUBLIC / TIER_YAML).read_bytes()


# The committed tier.yaml parsed, for the continuation spec the hand-written rows are written under.
TIER_DOC = parsed(PUBLIC / TIER_YAML, TierFile)


SPEC = TIER_DOC.continuations


def message(role: MessageRole, text: str, kind: TurnKind | None = None) -> Message:
    """One lean message of a hand-written session, no cut and no tool call, its kind the role's own unless given: a tool result under the user role."""

    return Message(
        role=role,
        kind=DERIVED_KIND[role] if kind is None else kind,
        text=text,
        cut=None,
        tool_calls=[],
    )


def session_row(
    source: str,
    messages: list[Message],
    source_id: str,
    session_model: str | None,
    tokens: int,
    **facts: object,
) -> SessionRow:
    """A session row over the messages, its hash and id from them, its turns counted, the other fields hand-written unless given."""

    digest = hashlib.sha256(id_bytes(messages)).hexdigest()
    fields: dict[str, object] = {
        "source": source,
        "session_sha256": digest,
        "source_id": source_id,
        "raw_session_sha256": None,
        "repo_sha256": None,
        "session_model": session_model,
        "domain": None,
        "task_kind": "session",
        "language": "en",
        "tokens": tokens,
        "turns": len(messages),
        "human_turns": sum(1 for message in messages if message.kind == "human"),
        "tool_outputs_truncated": 0,
        "tokens_dropped": 0,
        "dictated_format": False,
        "own_format_instruction": False,
        "messages": messages,
    }

    return SessionRow.model_validate({**fields, **facts})


# The public tier's four sessions: the task, a second agent session, the similar one personal holds a copy of, and a chat.
TASK = session_row(
    "example-source",
    [
        message("user", "List the files here. One per line, no prose."),
        message("assistant", "a.txt\nb.txt"),
        message("user", "Now the tests folder."),
        message("assistant", "x.py\ny.py"),
    ],
    "session-0001",
    "example-model",
    48,
    dictated_format=True,
)


SUBAGENT = session_row(
    "example-source",
    [
        message("user", "From now on, answer with file names only."),
        message("assistant", "Understood."),
    ],
    "session-0002",
    "example-model",
    20,
)


SIMILAR = session_row(
    "example-source",
    [message("user", "Rename the branch."), message("assistant", "feat/example")],
    "session-0003",
    "example-model",
    12,
)


CHAT_SESSION = session_row(
    "chat-source",
    [
        message("user", "How do I rename a git branch?"),
        message("assistant", "git branch -m new-name"),
    ],
    "chat-0001",
    None,
    16,
    task_kind="chat",
)


# personal's copy of the similar session reworded, so public starts clean, and the copy as it is, the one overlap a case plants.
REWORDED = session_row(
    "example-source",
    [message("user", "Rename the branch."), message("assistant", "feat/other")],
    "session-0003",
    "example-model",
    12,
)


# partner's two sessions under a source of another family, of another family than the public trajectory's own.
PARTNER_SESSIONS = [
    session_row(
        "wrapped-source",
        [
            message("user", "Close the socket when the handshake fails."),
            message("assistant", "The socket closes on a failed handshake."),
        ],
        "wrapped-0001",
        "example-model",
        30,
    ),
    session_row(
        "wrapped-source",
        [
            message("user", "Retry the upload once on a timeout."),
            message("assistant", "The upload retries once."),
        ],
        "wrapped-0002",
        "example-model",
        28,
    ),
]


TASK_ID = TASK.session_sha256


POOL_ID = SIMILAR.session_sha256


HUMAN = Author(kind="human", model=None)


DATASET = Author(kind="dataset", model=None)


def model_author(id: str, reasoning: str, scores: dict[str, float]) -> Author:
    """A model author with the scores that kept its text, by scorer."""

    return Author(
        kind="model",
        model=ModelAuthor(
            id=id,
            reasoning=reasoning,
            scores=[
                ModelScore(scorer=scorer, score=score)
                for scorer, score in scores.items()
            ],
        ),
    )


def ref(row: SessionRow) -> str:
    """The session as a reference names it, <source>/<id>."""

    return f"{row.source}/{row.session_sha256}"


# The public tier's one trajectory: the task's, a dataset query with two human facts and a model query with three model facts, each with the score that kept it.
TRAJECTORY = TaskRow(
    source="example-source",
    session_sha256=TASK.session_sha256,
    queries=[
        Query(
            prompt="Now the docs folder.",
            kind="normal",
            author=DATASET,
            facts=[
                Fact(text="One file per line.", author=HUMAN),
                Fact(text="No prose around the list.", author=HUMAN),
            ],
        ),
        Query(
            prompt="And the scripts folder.",
            kind="normal",
            author=model_author("example-model", "medium", {"decider-model": 0.91}),
            facts=[
                Fact(
                    text="One file per line.",
                    author=model_author(
                        "example-model", "medium", {"decider-model": 0.88}
                    ),
                ),
                Fact(
                    text="Names each file alone.",
                    author=model_author(
                        "other-model", "medium", {"decider-model": 0.84}
                    ),
                ),
                Fact(
                    text="No prose around the list.",
                    author=model_author(
                        "other-model", "medium", {"decider-model": 0.8}
                    ),
                ),
            ],
        ),
    ],
)


# The trajectory's row by its file and number, as the tier check names it.
TRAJECTORY_PLACE = f"{TASKS} row 1"


# personal's trajectory over its copy of the similar session, no model-drafted text in it.
PERSONAL_TRAJECTORY = TaskRow(
    source="example-source",
    session_sha256=REWORDED.session_sha256,
    queries=[
        Query(
            prompt="Rename it back.",
            kind="normal",
            author=HUMAN,
            facts=[Fact(text="Names the branch.", author=DATASET)],
        )
    ],
)


def facts_hash_over(trajectories: list[TaskRow]) -> str | None:
    """The hash the task's continuation row names its facts by over the trajectories given, the fill's own reading: None when none of them is the task's."""

    return facts_of(trajectories).get(TASK.session_sha256, NO_FACTS).sha256


# The task's continuation, current by the fill's reading: its content hash, the style its model picks, the tier file's prompt hashes, its facts hash, and two checkpoints, the first post reported at 1.3 times its posted count, the second unreported.
CONTINUATION = ContinuationRow(
    source="example-source",
    session_sha256=TASK.session_sha256,
    style=style_of(TASK.session_model),
    compactor_model="example:compactor-model",
    prompt_sha256=SPEC.prompts[style_of(TASK.session_model)].sha256,
    reviewer_model="example:reviewer-model",
    reviewer_prompt_sha256=SPEC.reviewer_prompt_sha256,
    facts_sha256=facts_hash_over([TRAJECTORY]),
    checkpoints=[
        Checkpoint(
            up_to_turn=2,
            up_to_tokens=30,
            text="The user asked for a listing.",
            tokens=6,
            posted_tokens=40,
            provider_tokens=52,
        ),
        Checkpoint(
            up_to_turn=4,
            up_to_tokens=48,
            text="The tests folder's listing came back.",
            tokens=8,
            posted_tokens=50,
            provider_tokens=None,
        ),
    ],
)


# What a clean run of the public tier says, outside a git work tree, with {root} the path as given; the ratio is CONTINUATION's first checkpoint's, the provider's count over the posted.
CLEAN = [
    "phase: trajectories, 1 tasks file(s) under sources/",
    "layout: sources 2, sessions 4, trajectories 1, profiles 4, calibration absent",
    "sessions: 4 session(s) under 2 source(s)",
    "trajectories: 1 trajectory(ies)",
    f"continuations: 1 continuation(s) under 1 source(s) in 1 file(s), against the tier file's spec; largest count ratio, the provider's over the tier's: model 1 of 1 outside the cap table {52 / 40:.4f} over 1 post(s), 1 unreported",
    "ignored: skipped, {root} is outside a git work tree, the profiles tier outside a git work tree",
    "overlap: 4 session(s) against partner, personal",
    "embeddings: skipped, no embeddings file under sources/",
    "tier: tier.yaml over trajectories 1, splits none, calibration not present here, embedder none, drafting over 4 model-drafted text(s)",
]


# A case's change to a scratch tier: a step run over its root before the check, or bytes to write at a path, None to remove the file there.
type Prepare = Callable[[Path], None]


type Mutation = dict[str, bytes | None] | Prepare


def write_table(path: Path, table: Table, rows: Sequence[BaseModel]) -> None:
    """The rows written as the table at the path through the store's writer, the folder made when missing."""

    path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(path, table, rows)


def with_trajectory(row: TaskRow) -> Prepare:
    """The public tier's tasks file rewritten with the row."""

    return with_trajectories([row])


def with_trajectories(rows: list[TaskRow]) -> Prepare:
    """The public tier's tasks file rewritten with the rows."""

    def prepare(root: Path) -> None:
        write_table(root / TASKS, TASKS_TABLE, rows)

    return prepare


def with_sessions(rows: list[SessionRow], relative: Path = SESSIONS) -> Prepare:
    """A sessions file rewritten with the rows."""

    def prepare(root: Path) -> None:
        write_table(root / relative, SESSIONS_TABLE, rows)

    return prepare


def with_continuations(rows: list[ContinuationRow]) -> Prepare:
    """The public tier's continuations file rewritten with the rows."""

    def prepare(root: Path) -> None:
        write_table(root / CONTINUATIONS, CONTINUATIONS_TABLE, rows)

    return prepare


def rewritten_row(
    relative: Path, model: type[BaseModel], number: int, **fields: object
) -> Prepare:
    """The file's row `number`, from one, rewritten with the fields past the contract, through pyarrow under the record's schema: what a planted row outside the contract looks like on disk."""

    def prepare(root: Path) -> None:
        path = root / relative
        records = pq.read_table(path).to_pylist()
        records[number - 1].update(fields)
        pq.write_table(pa.Table.from_pylist(records, schema=schema_of(model)), path)

    return prepare


def without_column(relative: Path, column: str) -> Prepare:
    """The file rewritten without the column, through pyarrow: what a table of the shape before the field looks like on disk, which the reader refuses at the field."""

    def prepare(root: Path) -> None:
        path = root / relative
        pq.write_table(pq.read_table(path).drop_columns([column]), path)

    return prepare


def with_column(relative: Path, column: str, value: str) -> Prepare:
    """The file rewritten with one more text column holding `value` in every row, through pyarrow: what a table of a shape since retired looks like on disk, which the reader refuses at the column."""

    def prepare(root: Path) -> None:
        path = root / relative
        table = pq.read_table(path)
        pq.write_table(
            table.append_column(column, pa.array([value] * table.num_rows)), path
        )

    return prepare


# The embedding model the cases' rows and tier files name, as NAME:model.
EMBEDDER = "example:example-embedder"


# Four unit vectors no two of which share a direction, one per public session.
AXES = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


# A vector at a cosine of 0.9572 with the first axis, and one with the second: above 0.9, said with its margin.
NEAR_FIRST = [0.95, 0.05, 0.2, 0.2]


NEAR_SECOND = [0.05, 0.95, 0.2, 0.2]


NEAR_WORDS = "cosine 0.9572 above 0.9 by 0.057"


def embedding(
    source: str, session: str, vector: list[float], model: str = EMBEDDER
) -> EmbeddingRow:
    """One embedding row of the session under the model, over its human and assistant turns whole."""

    return EmbeddingRow(
        source=source,
        session_sha256=session,
        input_sha256="f" * 64,
        embed_model=model,
        input="human_and_assistant_turns",
        cut=False,
        tokens=3,
        vector=vector,
    )


def with_embeddings(rows: list[EmbeddingRow], source: Path = SOURCE) -> Prepare:
    """A source's embeddings file written with the rows."""

    def prepare(root: Path) -> None:
        write_table(root / source / "embeddings.parquet", EMBEDDINGS_TABLE, rows)

    return prepare


def tier_file_at(root: Path, embedder: str | None, cosine: float | None) -> None:
    """The tier's tier.yaml with its embedder, given as NAME:model and written as its two fields, and its cosine rewritten through the writer; the rest of the file stays."""

    declared = parsed(root / TIER_YAML, TierFile)
    named = None
    if embedder is not None:
        endpoint, _, model = embedder.partition(":")
        named = Embedder(endpoint=endpoint, model=model)
    (root / TIER_YAML).write_bytes(
        yaml_bytes(
            declared.model_copy(update={"embedder": named, "near_duplicate": cosine})
        )
    )


def without_drafting(data: bytes) -> bytes:
    """tier.yaml's bytes with no drafting block, through the writer: the file as the sessions phase holds it, before any draft."""

    declared = validated(loaded_yaml(data), TierFile)

    return yaml_bytes(declared.model_copy(update={"drafting": None}))


def sessions_phase(root: Path) -> None:
    """The public tier taken back to the sessions phase: its tasks and continuations files gone and its tier.yaml before any draft."""

    (root / TASKS).unlink()
    (root / CONTINUATIONS).unlink()
    (root / TIER_YAML).write_bytes(without_drafting(TIER_BYTES))


def two_tiers(tmp_path: Path, trajectories: bool = False) -> tuple[Path, Path]:
    """The public tier beside one private tier under a data folder: the scratch tiers with partner gone and personal renamed private, public in the sessions phase unless `trajectories` keeps its trajectory and continuation."""

    data = scratch_tiers(tmp_path)
    shutil.rmtree(data / "partner")
    public = data / "public"
    private = data / "private"
    (data / "personal").rename(private)
    if not trajectories:
        sessions_phase(public)

    return public, private


def public_axes(public: Path, near_within: bool) -> None:
    """The public tier's two embeddings files, one row per session on its own axis, the similar session at a cosine of 0.9572 with the subagent's under `near_within`."""

    similar = NEAR_SECOND if near_within else AXES[2]
    with_embeddings(
        [
            embedding(SOURCE.name, TASK.session_sha256, AXES[0]),
            embedding(SOURCE.name, SUBAGENT.session_sha256, AXES[1]),
            embedding(SOURCE.name, SIMILAR.session_sha256, similar),
        ]
    )(public)
    with_embeddings([embedding(CHAT.name, CHAT_SESSION.session_sha256, AXES[3])], CHAT)(
        public
    )


def steps(*mutations: Mutation) -> Prepare:
    """The mutations run in order over a root, as one."""

    def prepare(root: Path) -> None:
        for mutation in mutations:
            apply(root, mutation)

    return prepare


def continued_over(trajectories: list[TaskRow]) -> Prepare:
    """The public tier's tasks file rewritten with the rows and its continuations file with the task's row current over them, the facts hash the fill would write: a tier that stays coherent once its trajectories change."""

    return steps(
        with_trajectories(trajectories),
        with_continuations(
            [
                CONTINUATION.model_copy(
                    update={"facts_sha256": facts_hash_over(trajectories)}
                )
            ]
        ),
    )


def placed(root: Path, relative: Path) -> Path:
    """Where a path the check lists sits: under the root, or under the profiles tier beside the root's store for one listed under profiles/."""

    if relative.parts[:1] == (PROFILES_FOLDER,):
        return profiles_tier(root) / Path(*relative.parts[1:])

    return root / relative


def copy_checkout(
    tmp_path: Path, ignore: Callable[[str, list[str]], set[str]] | None = None
) -> Path:
    """A scratch copy of the hand-written checkout, the tiers under store/data/ and the profiles tier beside the store, as the check pairs them, less what `ignore` leaves out: the data folder."""

    checkout = tmp_path / "checkout"
    shutil.copytree(CHECKOUT, checkout, ignore=ignore)

    return checkout / "store" / "data"


def scratch_tiers(tmp_path: Path, personal_shares: bool = False) -> Path:
    """A scratch copy of the hand-written checkout: the committed text files, and the tables written from the rows, under store/data/<tier> with the profiles tier beside the store.

    Personal's copy of the similar session is reworded so public starts clean, or, under
    `personal_shares`, the copy as it is, the one overlap the tiers can hold.
    """

    data = copy_checkout(tmp_path)
    public = data / "public"
    write_table(public / SESSIONS, SESSIONS_TABLE, [TASK, SUBAGENT, SIMILAR])
    write_table(public / CHAT_SESSIONS, SESSIONS_TABLE, [CHAT_SESSION])
    write_table(public / TASKS, TASKS_TABLE, [TRAJECTORY])
    write_table(public / CONTINUATIONS, CONTINUATIONS_TABLE, [CONTINUATION])

    personal = data / "personal"
    held = SIMILAR if personal_shares else REWORDED
    write_table(personal / SESSIONS, SESSIONS_TABLE, [held])
    write_table(
        personal / TASKS,
        TASKS_TABLE,
        [
            PERSONAL_TRAJECTORY.model_copy(
                update={"session_sha256": held.session_sha256}
            )
        ],
    )

    write_table(
        data / "partner" / WRAPPED / "sessions.parquet",
        SESSIONS_TABLE,
        PARTNER_SESSIONS,
    )

    return data


def run(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The command over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["root", "check", *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()


def clean_lines(root: Path) -> list[str]:
    """CLEAN with the root filled in."""

    return [line.format(root=root) for line in CLEAN]


def apply(root: Path, mutation: Mutation) -> None:
    """Run the mutation over the root: a step as it is, or each path written or removed where the check lists it, under the root or under the profiles tier beside its store."""

    if callable(mutation):
        mutation(root)
        return

    for relative, content in mutation.items():
        path = placed(root, Path(relative))
        if content is None:
            path.unlink()
            continue

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
