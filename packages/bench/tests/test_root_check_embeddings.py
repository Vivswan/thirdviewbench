"""The embeddings part of root check over hand-written store tiers: every fact of the gate broken one at a time beside its passing control, a file the reader refuses here and in a sibling, the cosine flag's range, the tier file's embedder."""

import shutil
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.contracts import TIER_FILE as TIER_DOCUMENT
from helpers.root import (
    AXES,
    CHAT,
    CHAT_SESSION,
    CLEAN,
    EMBEDDER,
    REWORDED,
    SIMILAR,
    SOURCE,
    SUBAGENT,
    TASK,
    embedding,
    message,
    run,
    scratch_tiers,
    session_row,
    tier_file_at,
    with_embeddings,
    with_sessions,
)

import thirdviewbench.data.build.check.embeddings as embeddings_module
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.store import EmbeddingRow, TierFile
from thirdviewbench.data.build.embed.embeddings import near_pairs, unit_vectors
from thirdviewbench.data.store import EMBEDDINGS_TABLE, StoreError, read_rows, schema_of

# The public tier's two sources and the personal tier's one, as a pair line labels a session.
AGENT = SOURCE.name
CHAT_NAME = CHAT.name

# A vector at a cosine of exactly 0.8 with the first axis once its coordinates are float32, and one at 0.5 with every axis.
NEAR_FIRST = [0.36, 0.09, 0.18, 0.18]
FAR = [0.5, 0.5, 0.5, 0.5]

# What a clean run of the public tier with an embeddings file per source says, partner and personal beside it with none, {root} the path as given.
WITH_STORES = [
    *CLEAN[:7],
    "embeddings: 4 row(s) under 1 model(s) in 2 file(s), pairs checked above 0.9, against partner unchecked: no embeddings file, against personal unchecked: no embeddings file",
    CLEAN[8].replace("embedder none", "embedder with 4 row(s)"),
]
EMBEDDINGS_LINE = WITH_STORES[7]
TIER_LINE = WITH_STORES[8]
CHECKED_AGAINST = EMBEDDINGS_LINE.replace(
    "against personal unchecked: no embeddings file",
    "against personal under model 1 of 1 checked",
)
UNCHECKED_UNDER = EMBEDDINGS_LINE.replace(
    "against personal unchecked: no embeddings file",
    "against personal under model 1 of 1 unchecked: {reason}",
)

# The embeddings outcome when the tier file's embedder has no rows under either source.
NO_ROWS = "pairs under model 2 of 2 unchecked, rows missing"

# The personal tier's second session in the sibling cases.
SECOND = session_row(
    AGENT,
    [message("user", "A second personal session."), message("assistant", "Noted.")],
    "session-0009",
    "example-model",
    6,
)

# One tier.yaml the contract accepts, which each refusal case below changes in one place.
TIER = {
    **TIER_DOCUMENT,
    "embedder": {"endpoint": "example", "model": "example-embedder"},
    "near_duplicate": 0.9,
}

# A mutation of the scratch tiers: a function over the public tier.
type Mutation = Callable[[Path], None]


def public_rows(
    vectors: dict[str, list[float]], model: str = EMBEDDER
) -> list[EmbeddingRow]:
    """One row per public agentic session under the model, each with the vector given."""

    return [
        embedding(AGENT, session, vector, model) for session, vector in vectors.items()
    ]


def axes() -> dict[str, list[float]]:
    """The three agentic sessions on their own axes, in file order."""

    return {
        TASK.session_sha256: AXES[0],
        SUBAGENT.session_sha256: AXES[1],
        SIMILAR.session_sha256: AXES[2],
    }


def with_stores(tmp_path: Path) -> Path:
    """The scratch public tier with an embeddings file per source over the standing axes and its tier.yaml naming the embedder at 0.9."""

    public = scratch_tiers(tmp_path) / "public"
    with_embeddings(public_rows(axes()))(public)
    with_embeddings([embedding(CHAT_NAME, CHAT_SESSION.session_sha256, AXES[3])], CHAT)(
        public
    )
    tier_file_at(public, EMBEDDER, 0.9)

    return public


def personal_rows(vectors: dict[str, list[float]], model: str = EMBEDDER) -> Mutation:
    """Personal's source with an embeddings file of one row per session given, under the model."""

    def mutate(public: Path) -> None:
        rows = [
            embedding(AGENT, session, vector, model)
            for session, vector in vectors.items()
        ]
        with_embeddings(rows)(public.parent / "personal")

    return mutate


def row_with_session(public: Path) -> None:
    """The example file with one more row first, for a session stored nowhere."""

    with_embeddings(public_rows({("0123456789ab" * 6)[:64]: FAR, **axes()}))(public)


def duplicated_row(public: Path) -> None:
    """The example file with its first session twice, the first time under a far vector."""

    rows = public_rows(axes())
    again = rows[0].model_copy(update={"vector": FAR})
    with_embeddings([again, *rows])(public)


def narrower_chat(public: Path) -> None:
    """The chat file with a vector of three."""

    with_embeddings(
        [embedding(CHAT_NAME, CHAT_SESSION.session_sha256, [0.0, 0.0, 1.0])], CHAT
    )(public)


def chat_at(vector: list[float]) -> Mutation:
    """The chat file with the one vector given."""

    def mutate(public: Path) -> None:
        with_embeddings(
            [embedding(CHAT_NAME, CHAT_SESSION.session_sha256, vector)], CHAT
        )(public)

    return mutate


def same_chat(public: Path) -> None:
    """The chat file with the example file's first vector, as float32 multiplies it a hair past one."""

    chat_at(NEAR_FIRST)(public)
    with_embeddings(public_rows({**axes(), TASK.session_sha256: NEAR_FIRST}))(public)


def without_chat_store(public: Path) -> None:
    """The chat file gone, its session without a row."""

    (public / CHAT / "embeddings.parquet").unlink()


def short_example(public: Path) -> None:
    """The example file cut to its first session's row."""

    with_embeddings(public_rows({TASK.session_sha256: AXES[0]}))(public)


def personal_orphan_row(public: Path) -> None:
    """Personal's file with its session under a far vector, and a row for a session it stores nowhere, under the example file's first vector."""

    personal_rows({REWORDED.session_sha256: FAR, ("abcdefabcdef" * 6)[:64]: AXES[0]})(
        public
    )


def personal_orphan_first(public: Path) -> None:
    """Personal's file with the orphan row first, under a far vector, and its session's row second, under the example file's first vector, so the pair names the file's second row."""

    personal_rows({("abcdefabcdef" * 6)[:64]: FAR, REWORDED.session_sha256: AXES[0]})(
        public
    )


def personal_row_missing(public: Path) -> None:
    """Personal's source with two sessions and a row for the first alone, under the example file's first vector."""

    with_sessions([REWORDED, SECOND])(public.parent / "personal")
    personal_rows({REWORDED.session_sha256: AXES[0]})(public)


def personal_widths(example: int, other: int) -> Mutation:
    """Personal with two sources, example-source and other-source, each with a session of its own and an embeddings file of the given vector length, the example file's first vector where the length is four."""

    def mutate(public: Path) -> None:
        personal = public.parent / "personal"
        other_source = Path("sources/other-source")
        with_sessions(
            [SECOND.model_copy(update={"source": "other-source"})],
            other_source / "sessions.parquet",
        )(personal)
        for name, folder, row, width in (
            (AGENT, SOURCE, REWORDED, example),
            ("other-source", other_source, SECOND, other),
        ):
            vector = [1.0] + [0.0] * (width - 1)
            with_embeddings([embedding(name, row.session_sha256, vector)], folder)(
                personal
            )

    return mutate


def personal_refused_store(public: Path) -> None:
    """Personal's source with an embeddings file missing every column but the session's."""

    pq.write_table(
        pa.table({"session_sha256": [("abcdefabcdef" * 6)[:64]]}),
        public.parent / "personal" / SOURCE / "embeddings.parquet",
    )


def retired_input_row(public: Path) -> None:
    """The example file written past the writer, its first row's input the value the rows carried before the turns were embedded, first_user_turn."""

    documents = [row.model_dump() for row in public_rows(axes())]
    documents[0]["input"] = "first_user_turn"
    pq.write_table(
        pa.Table.from_pylist(documents, schema=schema_of(EmbeddingRow)),
        public / SOURCE / "embeddings.parquet",
    )


def other_embedder(public: Path) -> None:
    """The tier file naming an embedder no file has rows for."""

    tier_file_at(public, "example:other-embedder", 0.9)


def unnamed_embedder(public: Path) -> None:
    """The tier file naming no embedder and no cosine."""

    tier_file_at(public, None, None)


def no_rows_unnamed(public: Path) -> None:
    """Both files with no rows, and the tier file naming no embedder."""

    with_embeddings([])(public)
    with_embeddings([], CHAT)(public)
    tier_file_at(public, None, None)


def pair_line(first: str, second: str, cosine: str) -> str:
    """The problem line of a near pair within the public tier, the chat session first."""

    return f"embeddings: {first} and {second} are near duplicates under model 1 of 1: {cosine}"


# The two rows a pair line names, by file and row number: the chat source's one row and the agentic source's first.
CHAT_AT = f"{CHAT}/embeddings.parquet row 1"
TASK_AT = f"{SOURCE}/embeddings.parquet row 1"


@pytest.mark.parametrize(
    ("mutate", "flags", "embeddings_line", "tier_line", "problems"),
    [
        (None, [], EMBEDDINGS_LINE, TIER_LINE, []),
        (
            row_with_session,
            [],
            EMBEDDINGS_LINE.replace("4 row(s)", "5 row(s)"),
            TIER_LINE.replace("4 row(s)", "5 row(s)"),
            [
                f"embeddings: {SOURCE}/embeddings.parquet: row 1 names a session with no row in {SOURCE}/sessions.parquet"
            ],
        ),
        (
            duplicated_row,
            [],
            EMBEDDINGS_LINE.replace("4 row(s)", "5 row(s)"),
            TIER_LINE.replace("4 row(s)", "5 row(s)"),
            [
                f"embeddings: {SOURCE}/embeddings.parquet: rows 1 and 2 both name one session under model 1 of 1"
            ],
        ),
        (
            narrower_chat,
            [],
            EMBEDDINGS_LINE,
            TIER_LINE,
            [
                f"embeddings: model 1 of 1: vectors of length 3 in {CHAT}/embeddings.parquet, 4 in {SOURCE}/embeddings.parquet"
            ],
        ),
        (
            chat_at(NEAR_FIRST),
            ["--near-duplicate", "0.7"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 0.7"),
            TIER_LINE,
            [pair_line(CHAT_AT, TASK_AT, "cosine 0.8000 above 0.7 by 0.1")],
        ),
        (chat_at(NEAR_FIRST), [], EMBEDDINGS_LINE, TIER_LINE, []),
        (
            chat_at(NEAR_FIRST),
            ["--near-duplicate", "0.8"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 0.8"),
            TIER_LINE,
            [],
        ),
        (
            chat_at(NEAR_FIRST),
            ["--near-duplicate", "0.7999"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 0.7999"),
            TIER_LINE,
            [pair_line(CHAT_AT, TASK_AT, "cosine 0.8000 above 0.7999 by 0.0001")],
        ),
        (
            chat_at([0.80001, 0.6, 0.0, 0.0]),
            ["--near-duplicate", "0.8"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 0.8"),
            TIER_LINE,
            [pair_line(CHAT_AT, TASK_AT, "cosine 0.8000 above 0.8 by 3.6e-06")],
        ),
        (
            same_chat,
            ["--near-duplicate", "1"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 1.0"),
            TIER_LINE,
            [],
        ),
        (
            same_chat,
            ["--near-duplicate", "0.99999999"],
            EMBEDDINGS_LINE.replace("above 0.9", "above 0.99999999"),
            TIER_LINE,
            [pair_line(CHAT_AT, TASK_AT, "cosine 1.0000 above 0.99999999 by 1e-08")],
        ),
        (
            without_chat_store,
            [],
            "embeddings: 3 row(s) under 1 model(s) in 1 file(s), pairs under model 1 of 1 unchecked, rows missing",
            TIER_LINE.replace("4 row(s)", "3 row(s)"),
            [
                f"embeddings: {CHAT}: 1 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1"
            ],
        ),
        (
            short_example,
            [],
            "embeddings: 2 row(s) under 1 model(s) in 2 file(s), pairs under model 1 of 1 unchecked, rows missing",
            TIER_LINE.replace("4 row(s)", "2 row(s)"),
            [
                f"embeddings: {SOURCE}: 2 session(s) without a row under model 1 of 1: sessions.parquet row(s) 2, 3"
            ],
        ),
        (
            personal_rows({REWORDED.session_sha256: AXES[0]}),
            [],
            CHECKED_AGAINST,
            TIER_LINE,
            [
                f"embeddings: {TASK_AT} and personal:{SOURCE}/embeddings.parquet row 1 are near duplicates under model 1 of 1: cosine 1.0000 above 0.9 by 0.1"
            ],
        ),
        (
            personal_rows({REWORDED.session_sha256: [0.6, 0.8, 0.0, 0.0]}),
            [],
            CHECKED_AGAINST,
            TIER_LINE,
            [],
        ),
        (
            personal_orphan_row,
            [],
            f"{CHECKED_AGAINST}, 1 row(s) there stored under no session left out",
            TIER_LINE,
            [],
        ),
        (
            personal_orphan_first,
            [],
            f"{CHECKED_AGAINST}, 1 row(s) there stored under no session left out",
            TIER_LINE,
            [
                f"embeddings: {TASK_AT} and personal:{SOURCE}/embeddings.parquet row 2 are near duplicates under model 1 of 1: cosine 1.0000 above 0.9 by 0.1"
            ],
        ),
        (
            personal_rows({REWORDED.session_sha256: AXES[0]}, "example:other-embedder"),
            [],
            UNCHECKED_UNDER.format(reason="no rows there"),
            TIER_LINE,
            [],
        ),
        (
            personal_rows({}),
            [],
            UNCHECKED_UNDER.format(reason="no rows there"),
            TIER_LINE,
            [],
        ),
        (
            personal_row_missing,
            [],
            UNCHECKED_UNDER.format(reason="1 session(s) there without a row"),
            TIER_LINE,
            [],
        ),
        (
            personal_rows({REWORDED.session_sha256: [0.0, 0.0, 1.0]}),
            [],
            UNCHECKED_UNDER.format(reason="vectors of length 3 there and 4 here"),
            TIER_LINE,
            [],
        ),
        (
            personal_widths(4, 3),
            [],
            UNCHECKED_UNDER.format(reason="vectors of length 3 and 4 there and 4 here"),
            TIER_LINE,
            [],
        ),
        (
            personal_widths(3, 4),
            [],
            UNCHECKED_UNDER.format(reason="vectors of length 3 and 4 there and 4 here"),
            TIER_LINE,
            [],
        ),
        (
            personal_refused_store,
            [],
            EMBEDDINGS_LINE.replace(
                "against personal unchecked: no embeddings file",
                f"against personal unchecked: {SOURCE}/embeddings.parquet: row 1: source: Field required",
            ),
            TIER_LINE,
            [],
        ),
        (
            other_embedder,
            [],
            EMBEDDINGS_LINE.replace("under 1 model(s)", "under 2 model(s)").replace(
                "pairs checked above 0.9", f"pairs checked above 0.9, {NO_ROWS}"
            ),
            TIER_LINE.replace("embedder with 4 row(s)", "embedder without rows"),
            [
                f"embeddings: {CHAT}: 1 session(s) without a row under model 2 of 2: sessions.parquet row(s) 1",
                f"embeddings: {SOURCE}: 3 session(s) without a row under model 2 of 2: sessions.parquet row(s) 1, 2, 3",
                "tier: tier.yaml: the embedder has no rows in the tier's embeddings files",
            ],
        ),
        (
            unnamed_embedder,
            [],
            EMBEDDINGS_LINE.replace(
                "pairs checked above 0.9, against partner unchecked: no embeddings file, against personal unchecked: no embeddings file",
                "pairs unchecked, no cosine given",
            ),
            TIER_LINE.replace("embedder with 4 row(s)", "embedder none"),
            [],
        ),
        (
            no_rows_unnamed,
            ["--near-duplicate", "0.9"],
            "embeddings: 0 row(s) under 0 model(s) in 2 file(s), no rows to pair",
            TIER_LINE.replace("embedder with 4 row(s)", "embedder none"),
            [],
        ),
    ],
    ids=[
        "clean",
        "a row whose session is stored nowhere",
        "two rows for one session and model",
        "two vector lengths under one model",
        "a pair above the threshold across two sources",
        "the same pair under the tier file's higher cosine, the control",
        "the same pair at exactly the threshold, not above it",
        "the same pair just under the threshold, the control",
        "a pair a hair above the threshold, the margin said",
        "identical vectors at a threshold of one, the product held to one",
        "identical vectors just under one",
        "a file gone, its session without a row, so no pair verdict",
        "a file cut short, its other sessions without a row",
        "a pair across public and personal",
        "a far pair across public and personal, the control",
        "a sibling row stored under no session, left out of the comparison",
        "a sibling orphan row before its session's row, the pair names the file's own row",
        "a sibling with rows under another model alone, unchecked by name",
        "a sibling file of no rows, unchecked by name",
        "a sibling session without its row, unchecked by name",
        "a sibling file of another length, unchecked by name",
        "a sibling of two lengths, unchecked by name",
        "a sibling of two lengths the other way round, unchecked by name",
        "a sibling file the reader refuses, unchecked by name",
        "a tier file naming an embedder with no rows",
        "a tier file naming no embedder, so the pairs go unchecked",
        "files of no rows under no embedder, with a cosine given",
    ],
)
def test_a_tier_with_an_embeddings_file_per_source_passes_and_each_fact_broken_fails_by_name(
    mutate: Mutation | None,
    flags: list[str],
    embeddings_line: str,
    tier_line: str,
    problems: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The embeddings check names each broken fact in one row, and the same tier with that fact changed back passes.

    A session stored nowhere, a session twice under one model, two vector lengths under one model
    across files, a near-duplicate pair within the tier at the flag's cosine and one against a
    sibling tier at the tier file's, a session without a row under a model, which also withholds
    the pair verdict, and a tier file whose embedder has no rows. A sibling is checked under a model
    only when it holds rows under it in this tier's one length and every session of its own has
    its row, else said unchecked with the reason, whatever its vectors would pair with; a sibling
    row stored under no session is left out and counted. A cosine exactly at the threshold is not
    above it, one a hair above is, said with its margin, and two equal vectors read as one and not
    more. With no cosine from either, the pairs go unchecked and say so; with a cosine and no
    rows at all, that is said.
    """

    public = with_stores(tmp_path)
    if mutate is not None:
        mutate(public)
    expected = [line.format(root=public) for line in WITH_STORES]
    expected[7] = embeddings_line
    expected[8] = tier_line
    code = 1 if problems else 0
    trailer = [f"{len(problems)} problem(s) under {public}"] if problems else []

    assert run([str(public), *flags], capsys) == (
        code,
        expected,
        [*problems, *trailer],
    )


def test_a_file_the_reader_cannot_open_is_one_layout_line_and_the_report_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A zero-byte or corrupt Parquet file raised through the whole report once; it is one named line of the layout now, the session it should cover is named without a row, and every other check is still reported."""

    public = with_stores(tmp_path)
    (public / CHAT / "embeddings.parquet").write_bytes(b"")

    code, out, err = run([str(public)], capsys)

    assert (code, len(out)) == (1, 9)
    assert err == [
        f"layout: {CHAT}/embeddings.parquet: not a Parquet file the reader takes",
        f"embeddings: {CHAT}: 1 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1",
        f"2 problem(s) under {public}",
    ]


def test_a_row_under_an_input_the_rows_no_longer_carry_is_refused_by_position_and_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A landed row naming the input the fill wrote before the turns were embedded, the first user turn alone, is refused where its file is read, by its row and the field's closed set, never by the value.

    The table is the data thread's to regenerate: no reader converts it.
    """

    public = with_stores(tmp_path)
    retired_input_row(public)

    code, out, err = run([str(public)], capsys)

    assert (code, len(out)) == (1, 9)
    assert err == [
        f"layout: {SOURCE}/embeddings.parquet: row 1: input: Input should be 'human_and_assistant_turns' or 'human_and_assistant_turns_without_shared_lines'",
        f"embeddings: {SOURCE}: 3 session(s) without a row under model 1 of 1: sessions.parquet row(s) 1, 2, 3",
        f"2 problem(s) under {public}",
    ]
    assert not any("first_user_turn" in line for line in [*out, *err])


def flipped(offset: int) -> Callable[[bytes], bytes]:
    """The file's bytes with the one at `offset` inverted."""

    def corrupt(data: bytes) -> bytes:
        damaged = bytearray(data)
        damaged[offset] ^= 0xFF
        return bytes(damaged)

    return corrupt


@pytest.mark.parametrize(
    ("corrupt", "kind"),
    [
        (lambda _: b"", "not a Parquet file the reader takes"),
        (flipped(-8), "not a Parquet file the reader takes"),
    ],
    ids=["zero bytes", "the footer's length byte flipped"],
)
def test_a_sibling_file_the_reader_cannot_read_is_unchecked_by_its_relative_path_alone(
    corrupt: Callable[[bytes], bytes],
    kind: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A damaged embeddings file in a sibling tier is the sibling's own problem: this tier's pairs against it go unchecked, exit 0, whatever the damage raised in the reader.

    A zero-byte file is pyarrow's own refusal and a flipped footer byte an OSError, each naming
    the file by the path it was opened under, absolute for a sibling even when the root is given
    relative. The store's reader turns each into its one refusal, and the standing names the file
    by its tier-relative path and the refusal by its kind alone, so no line of the report carries
    the machine's path.
    """

    public = with_stores(tmp_path)
    personal_rows({REWORDED.session_sha256: FAR})(public)
    sibling_store = public.parent / "personal" / SOURCE / "embeddings.parquet"
    sibling_store.write_bytes(corrupt(sibling_store.read_bytes()))
    with pytest.raises(StoreError) as refusal:
        read_rows(sibling_store, EMBEDDINGS_TABLE)
    assert str(refusal.value) == kind
    monkeypatch.chdir(tmp_path / "checkout")
    expected = [line.format(root="store/data/public") for line in WITH_STORES]
    expected[7] = EMBEDDINGS_LINE.replace(
        "against personal unchecked: no embeddings file",
        f"against personal unchecked: {SOURCE}/embeddings.parquet: {kind}",
    )

    assert run(["store/data/public"], capsys) == (0, expected, [])


def test_a_sibling_embeddings_file_the_system_refuses_ends_the_check_at_the_tiers_name_and_the_files_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OS error under a tier beside the root is placed as one under the root is: the line names the sibling tier, the file's tier-relative path and the errno's words, never the machine's path; once it was the bare error, its place lost."""

    public = with_stores(tmp_path)
    personal_rows({REWORDED.session_sha256: FAR})(public)
    reading = embeddings_module.read_rows

    def refusing_personal(path: Path, *rest: object) -> object:
        if "personal" in path.parts:
            raise PermissionError(13, "Permission denied", str(path))

        return reading(path, *rest)

    monkeypatch.setattr(embeddings_module, "read_rows", refusing_personal)

    code, _, err = run([str(public)], capsys)

    assert (code, err) == (
        1,
        [f"root check: personal: {SOURCE}/embeddings.parquet: Permission denied"],
    )
    assert str(tmp_path) not in "\n".join(err)


@pytest.mark.parametrize("value", ["0", "1.5", "nan", "-0.5"])
def test_a_cosine_outside_zero_to_one_is_refused_at_the_command_line(
    value: str, tmp_path: Path
) -> None:
    """A cosine of zero would name every pair and one above one none, so --near-duplicate is refused outside (0, 1] before any file is read, exit 2."""

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(
            ["root", "check", str(tmp_path), "--near-duplicate", value]
        )

    assert refusal.value.code == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"near_duplicate": 0.0},
        {"near_duplicate": 1.5},
        {"near_duplicate": None},
        {"embedder": None},
        {"embedder": ""},
    ],
    ids=[
        "a cosine of zero",
        "a cosine above one",
        "an embedder without its cosine",
        "a cosine without its embedder",
        "an empty embedder",
    ],
)
def test_a_tier_file_names_its_embedder_and_cosine_together_within_the_cosines_range(
    changes: dict[str, object],
) -> None:
    """A tier file that named an embedder without the cosine it was checked under, or the reverse, or a cosine no pair check could run at, would record nothing; the contract refuses each.

    The base every change is laid over is one the contract accepts, pinned beside these, so each
    refusal comes from its own change and never from a field the base lacks.
    """

    assert TierFile.model_validate(TIER).near_duplicate == 0.9
    with pytest.raises(RefusalError):
        TierFile.model_validate({**TIER, **changes})


def test_a_tier_beside_the_root_with_no_source_folder_is_no_tier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder beside the root with no source folder under sources/, a work tree's own folder among them, is no tier: it is left out of the standing, where a tier with no embeddings file is named unchecked."""

    public = with_stores(tmp_path)
    shutil.rmtree(public.parent / "partner" / "sources")

    code, out, err = run([str(public)], capsys)

    assert (code, err) == (0, [])
    assert out[7] == EMBEDDINGS_LINE.replace(
        "against partner unchecked: no embeddings file, ", ""
    )


def test_a_pair_check_over_an_empty_side_compares_to_nothing() -> None:
    """An empty side of a pair check compares to nothing rather than failing in numpy: no pair over one vector against an empty set, and none over an empty set against no sibling."""

    assert near_pairs(unit_vectors([[1.0, 0.0]]), unit_vectors([]), 0.5) == []
    assert near_pairs(unit_vectors([]), None, 0.5) == []
