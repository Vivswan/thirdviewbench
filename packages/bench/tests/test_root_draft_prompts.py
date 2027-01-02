"""The draft's prompts file: the owner's approved words read in the owner's keys, the frame around them and the file's name in the report, pinned over hand-written sessions and planted files.

What would drift silently: a word, a newline or a heading in the repository's file, a placeholder
filled twice, a file read at import, a path in a refusal, a record naming the file by anything but
the sha256 of its bytes.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Annotated

import jsonschema
import pytest
from helpers.audit import PLANTED
from helpers.contracts import place_among
from helpers.root_draft import (
    FORBIDDEN_SCRIPTS,
    LOG_B,
    LOGS,
    MODELS_ARGV,
    SCORERS,
    SESSION_B,
    asked,
    options,
    score_request,
    scripted,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.draft import Draft, DraftPrompts, takes
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import NonEmpty
from thirdviewbench.contracts.survey.run import Run
from thirdviewbench.data.build.draft.pipeline import (
    REFUSED_QUESTION,
    declined,
    entries_of,
)
from thirdviewbench.data.build.draft.prompts import (
    FILE,
    fact_messages,
    fact_score_messages,
    query_messages,
    query_score_messages,
    score_schema,
    scorer_questions,
    shipped,
    transcript,
)
from thirdviewbench.data.build.draft.run import (
    draft,
    plan,
)
from thirdviewbench.data.build.draft.select import score_of
from thirdviewbench.data.build.text.boilerplate import stripped_messages
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import PROMPTS_FOLDER, read_set
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.strict_yaml import loaded_yaml
from thirdviewbench.workers import ROOT

# The scorer's system line as the repository's file spells it, and the line a candidate file carries in its place.
SCORER_LINE = "  system: You are a strict"
OTHER_SCORER_LINE = "  system: You are a careful, strict"

# The frame's heading for the human turn, and another heading a candidate file carries.
HUMAN_HEADING = "      human: user\n"
OTHER_HEADING = "      human: person\n"


def shipped_keys() -> list[str]:
    """The top-level keys of the repository's prompts file as written, the positions a stray key is counted among."""

    document = loaded_yaml(shipped().path.read_bytes())
    assert isinstance(document, dict)

    return list(document)


def candidate_prompts(path: Path, *replacements: tuple[str, str]) -> Path:
    """The repository's prompts file with each replacement applied to its text once, written at `path`: a --prompts file of the same shape."""

    text = shipped().path.read_text(encoding="utf-8")
    for old, new in replacements:
        assert text.count(old) == 1
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")

    return path


def a_run(text: str) -> Run:
    """A one-turn session whose human turn is `text`, for the transcript's heading."""

    return Run.model_validate(
        {
            "source": "example-source",
            "source_id": "example-row-1",
            "pillar": "coding",
            "session_model": "example/model-a",
            "repository": None,
            "task": "example-task",
            "task_kind": "bug fix",
            "language": "python",
            "verifiable": True,
            "resolved": None,
            "ended": True,
            "end_kind": "final_report",
            "messages": [
                {
                    "role": "user",
                    "kind": "human",
                    "text": text,
                    "provenance": "recorded",
                    "tool_calls": [],
                }
            ],
        }
    )


def test_the_shipped_prompts_render_the_parents_messages_byte_for_byte() -> None:
    """The repository's prompts file renders, over a hand-written session, the owner's approved templates as the owner's harness composed them, byte for byte.

    So a changed word, newline or heading in the file, in the templates' fill or in the
    transcript fails the pin. The sha256s asserted were taken from the owner's file (sha256
    272d4edce2c53bdb42873c000abc2631def223e3a1ca5da6e191ba588d2f4fe1, the words of record before
    the drafter's, the frame's and the scorer's files were merged into prompts/draft.yaml)
    composed as its harness did, independently of this code: str.format over the template, the
    redraft paragraph and the headings as the frame spells them, then the reply-shape line
    appended, over the same session, three candidates and the same kept lists. Pinned: the
    drafter's system message, the full-detail words, the transcript, the user message of the
    first and the redraft query round and of the first and the redraft fact round, and the
    scorer's questions for a query and a fact as JSON triples of type, name and instructions.
    """

    def message(
        role: str, kind: str, text: str, calls: list[dict[str, object]] | None = None
    ) -> dict[str, object]:
        return {
            "role": role,
            "kind": kind,
            "text": text,
            "provenance": "recorded",
            "tool_calls": calls or [],
        }

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    run = Run.model_validate(
        {
            "source": "example-source",
            "source_id": "example-row-1",
            "pillar": "coding",
            "session_model": "example/model-a",
            "repository": None,
            "task": "example-task",
            "task_kind": "bug fix",
            "language": "python",
            "verifiable": True,
            "resolved": None,
            "ended": True,
            "end_kind": "final_report",
            "messages": [
                message("system", "system", "You fix bugs in the repository."),
                message(
                    "user", "human", "The parser test fails on an empty file. Fix it."
                ),
                message(
                    "assistant",
                    "assistant",
                    "I will read the parser first.",
                    [{"name": "read_file", "arguments": {"path": "src/parser.py"}}],
                ),
                message("tool", "tool_result", "def parse(text): return text.split()"),
                message(
                    "assistant",
                    "assistant",
                    "An empty file gives an empty list; the test expected None. I changed "
                    "the test to expect [] and ran it: it passes.",
                ),
            ],
        }
    )
    texts = shipped().texts
    session = transcript(texts.drafter.frame, stripped_messages(run.messages))
    kept_queries = [
        "What did the fix change in the parser test?",
        "Which file did the assistant read first?",
    ]
    query_text = "Which file did the assistant read first?"
    kept_facts = [
        "The assistant read src/parser.py first.",
        "The test now expects an empty list.",
    ]

    rendered = {
        "drafter": digest(texts.drafter.system),
        "full_detail": digest(texts.drafter.full_detail_phrase),
        "transcript": digest(session),
        "query first": [
            digest(m.content) for m in query_messages(texts, session, 3, [])
        ],
        "query redraft": [
            digest(m.content) for m in query_messages(texts, session, 3, kept_queries)
        ],
        "fact first": [
            digest(m.content) for m in fact_messages(texts, session, query_text, 3, [])
        ],
        "fact redraft": [
            digest(m.content)
            for m in fact_messages(texts, session, query_text, 3, kept_facts)
        ],
        "query questions": digest(
            json.dumps(
                [
                    [q.type, q.name, q.instructions]
                    for q in scorer_questions(texts.scorer.questions.query)
                ]
            )
        ),
        "fact questions": digest(
            json.dumps(
                [
                    [q.type, q.name, q.instructions]
                    for q in scorer_questions(texts.scorer.questions.fact)
                ]
            )
        ),
    }

    drafter = "53b5920035ff635426b0304cef3053c5fb03a4c18d22bad2c191481a75d37121"
    assert rendered == {
        "drafter": drafter,
        "full_detail": "5ac6f757fa749a3480120ffcac938c596850d820faee7221a2d46891e9add17f",
        "transcript": "c6766954fff59c29ee674ff18c8cd5b9155aba79f271d0b09759b783b4955d1e",
        "query first": [
            drafter,
            "ce1a43fb6c7eaf83c76f60297dacbc3e1b2ca13ac8f3fc22d670801f3bb9257b",
        ],
        "query redraft": [
            drafter,
            "a9d56adaac3e60ba4406cb72593c2fa6e264b6058bf227ab5f6cd7100825e3f6",
        ],
        "fact first": [
            drafter,
            "0253f33e2c75b6a0085dde015a431fd6a60c42b7b2767984cbe8d192f12db4e9",
        ],
        "fact redraft": [
            drafter,
            "5b28d4433dd56235251847246dc649b5d689b91a3931d93e2cfb2d50563cb4c1",
        ],
        "query questions": "2080e5b6ce38f2624e15220742b36f85cdcd5c0deae56950404d07f086be10dc",
        "fact questions": "49664fbe18d433b49b0f991e37da0a7bc6827035b246aedab505876cc2980c6a",
    }


def test_a_placeholder_spelt_inside_the_session_or_a_kept_candidate_is_never_filled() -> (
    None
):
    """A template is filled in one pass, so a session or a kept candidate that spells a placeholder keeps it as written, as the f-strings before the file did; a fill that replaced name by name would read the session's text for the next name."""

    texts = shipped().texts
    session = "user:\nformat {candidates} and {kept_block} as {session}"
    kept = ["one {full_detail_phrase}", "two {what} {listed}"]

    ask = query_messages(texts, session, 2, kept)[1].content

    assert session in ask
    assert ask.endswith(
        "\n- one {full_detail_phrase}\n- two {what} {listed}\n\n\n"
        'Return JSON object: {"queries": [2 strings], "full_detail": string}.'
    )


def test_a_prompts_file_switches_the_rendered_words_and_the_report_names_it_by_its_bytes(
    tmp_path: Path,
) -> None:
    """A --prompts file drafts in its own words, and the report names it by the sha256 of its bytes, as it names the repository's file by that file's bytes: the record is the file, never a name."""

    planted = "Planted words. "
    candidate = candidate_prompts(
        tmp_path / "candidate.yaml",
        ("  system: |\n    You read", f"  system: |\n    {planted}You read"),
    )
    source = read_set(candidate, DraftPrompts)

    theirs = plan(
        options(tmp_path / "theirs.jsonl", prompts=source, scripts=FORBIDDEN_SCRIPTS)
    )
    ours = plan(options(tmp_path / "ours.jsonl", scripts=FORBIDDEN_SCRIPTS))
    their_messages = query_messages(source.texts, "a session", 2, [])
    our_messages = query_messages(shipped().texts, "a session", 2, [])

    assert theirs.settings.prompts == hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert (
        ours.settings.prompts == hashlib.sha256(shipped().path.read_bytes()).hexdigest()
    )
    assert theirs.settings.prompts != ours.settings.prompts
    assert their_messages[0].content == planted + our_messages[0].content
    assert their_messages[1] == our_messages[1]


def test_a_run_under_other_prompts_refuses_the_records_file_by_the_field(
    tmp_path: Path,
) -> None:
    """A rerun under a --prompts file the records were not drafted under refuses the file before any call, naming prompts among the differing settings: a line drafted under other words is another run's."""

    out = tmp_path / "records.jsonl"
    draft(options(out))
    candidate = candidate_prompts(
        tmp_path / "candidate.yaml",
        ("You read a recorded session", "You read one recorded session"),
    )

    with pytest.raises(
        ValueError,
        match=r"drafted under other settings, prompts: another setting is a new --out",
    ):
        draft(
            options(
                out,
                prompts=read_set(candidate, DraftPrompts),
                scripts=FORBIDDEN_SCRIPTS,
            )
        )


def test_the_prompts_file_is_read_once_per_run_and_not_when_the_parser_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run opens the repository's prompts file once, at its options, and building the command tree opens none.

    The count is at the one open the shared regular-file read makes; the help names the default
    by its fixed place, so no command opens the file before a draft run.
    """

    read: list[str] = []
    opened = os.open

    def counted(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        file = Path(os.fsdecode(path))
        if file.parent == ROOT / PROMPTS_FOLDER:
            read.append(file.name)
        return opened(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", counted)
    build_parser()
    built = list(read)
    plan(options(tmp_path / "records.jsonl", scripts=FORBIDDEN_SCRIPTS))

    assert (built, read) == ([], [FILE])


def test_the_command_line_takes_a_prompts_file_and_refuses_a_malformed_one_by_its_name_and_the_place(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--prompts hands the run the file's words and the printed report names the file by its hash; a malformed file is the flag's usage error, exit 2, by the file's name, the place and the kind, with no word of the file's text on stderr."""

    good = candidate_prompts(tmp_path / "good.yaml", (SCORER_LINE, OTHER_SCORER_LINE))
    bad = candidate_prompts(
        tmp_path / "bad.yaml",
        ('"walk me through".{kept_block}', f'"walk me through".{PLANTED}'),
    )
    out = tmp_path / "records.jsonl"
    line = [
        "root",
        "draft",
        "--log-folder",
        str(LOGS),
        "--out",
        str(out),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *MODELS_ARGV,
        "--dry-run",
        "--prompts",
    ]

    args = build_parser().parse_args([*line, str(good)])
    args.run(args)
    printed = json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args([*line, str(bad)])
    err = capsys.readouterr().err

    assert printed["settings"]["prompts"] == (
        hashlib.sha256(good.read_bytes()).hexdigest()
    )
    assert refused.value.code == 2
    assert err.endswith(
        "error: argument --prompts: bad.yaml: drafter.query_prompt: names other "
        "placeholders than its fill supplies, or misses one\n"
    )
    assert PLANTED[:20] not in err


@pytest.mark.parametrize(
    ("replacement", "line"),
    [
        (
            ('"walk me through".{kept_block}', f'"walk me through".{PLANTED}'),
            "drafter.query_prompt: names other placeholders than its fill supplies, or misses one",
        ),
        (
            (
                "Under facts, write {candidates}",
                "Under facts, write {candidates} {planted}",
            ),
            "drafter.fact_prompt: names other placeholders than its fill supplies, or misses one",
        ),
        (
            ("Under facts, write {candidates}", "Under facts, write {candidates"),
            "drafter.fact_prompt: is no well-formed template: a brace is unmatched, or a placeholder carries a conversion or a format",
        ),
        (
            ("{listed}", PLANTED),
            "drafter.frame.kept: names other placeholders than its fill supplies, or misses one",
        ),
        (
            (
                'sequence markers ("then", "next", "also")?\'\n',
                f'sequence markers ("then", "next", "also")?\'\nplanted: "{PLANTED}"\n',
            ),
            f"{place_among(shipped_keys(), 'planted')}: Extra inputs are not permitted",
        ),
        (
            ("drafter:\n", 'version: "2026-12-31.1"\ndrafter:\n'),
            f"{place_among(shipped_keys(), 'version', before='drafter')}: Extra inputs are not permitted",
        ),
        (
            (
                'full_detail_phrase: "explain everything, leave nothing out"',
                'full_detail_phrase: " "',
            ),
            "drafter.full_detail_phrase: String should match pattern '\\S'",
        ),
    ],
    ids=[
        "a placeholder missing",
        "a placeholder the fill never supplies",
        "an unmatched brace",
        "a frame paragraph missing its placeholder",
        "a stray key",
        "a version line",
        "a blank word",
    ],
)
def test_a_malformed_prompts_file_is_refused_by_its_name_the_place_and_the_kind_never_by_a_text(
    replacement: tuple[str, str], line: str, tmp_path: Path
) -> None:
    """A prompts file whose template names other placeholders than its fill supplies, is no well-formed template, carries a stray key, a version line or a blank word is refused by the file's name, the place and the kind.

    A nested place is said by its field path, a key the file wrote by its position among the
    keys. A planted text in the file reaches no line, since a template's words are a prompt.
    """

    candidate = candidate_prompts(tmp_path / "candidate.yaml", replacement)

    with pytest.raises(FileRefusalError) as refused:
        read_set(candidate, DraftPrompts)

    assert str(refused.value) == f"candidate.yaml: {line}"
    assert PLANTED[:20] not in str(refused.value)


def test_a_template_declared_tomorrow_is_held_to_its_declaration_by_construction() -> (
    None
):
    """A model declaring one more template with its placeholders beside it is checked by that declaration alone, nothing registered elsewhere.

    An ill-formed text and other placeholders are refused at the new field's place; the declared
    placeholder passes.
    """

    class Extended(DraftPrompts):
        extra: Annotated[NonEmpty, takes("later")]

    document = shipped().texts.model_dump()

    with pytest.raises(RefusalError) as ill_formed:
        Extended.model_validate({**document, "extra": "{oops"})
    with pytest.raises(RefusalError) as other:
        Extended.model_validate({**document, "extra": "{other}"})
    places = [
        refused.value.error.errors()[0]["ctx"]["error"].place
        for refused in (ill_formed, other)
    ]
    assert places == [("extra",), ("extra",)]
    assert Extended.model_validate({**document, "extra": "one {later}"}).extra == (
        "one {later}"
    )


def test_a_prompts_file_with_another_heading_switches_the_transcript(
    tmp_path: Path,
) -> None:
    """A --prompts file whose frame names the human turn otherwise changes the transcript's headings, and the repository's file keeps its own."""

    candidate = candidate_prompts(
        tmp_path / "candidate.yaml", (HUMAN_HEADING, OTHER_HEADING)
    )
    source = read_set(candidate, DraftPrompts)
    messages = stripped_messages(a_run("Which test fails?").messages)

    assert (
        transcript(source.texts.drafter.frame, messages),
        transcript(shipped().texts.drafter.frame, messages),
    ) == (
        "person:\nWhich test fails?",
        "user:\nWhich test fails?",
    )


def test_a_malformed_repository_prompts_file_is_refused_by_its_place_never_by_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repository prompts file the loader cannot parse refuses the default by the file's place under the repository and the parser's kind, in the library and as --prompts' usage error.

    The repository root's path is a stored value and reaches neither the refusal nor stderr.
    """

    (tmp_path / PROMPTS_FOLDER).mkdir()
    (tmp_path / PROMPTS_FOLDER / FILE).write_bytes(b"drafter: [\n")
    monkeypatch.setattr(question_sets, "ROOT", tmp_path)
    out = tmp_path / "records.jsonl"
    opening = f"{PROMPTS_FOLDER}/{FILE}: YAML: ParserError"

    with pytest.raises(FileRefusalError) as refused:
        shipped()
    with pytest.raises(SystemExit) as exited:
        args = build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                "--score",
                "0.5",
                "--similarity",
                "0.9",
                *MODELS_ARGV,
                "--dry-run",
            ]
        )
        args.run(args)
    err = capsys.readouterr().err

    assert str(refused.value).startswith(opening)
    assert exited.value.code == 2
    assert f"--prompts: {opening}" in err
    assert str(tmp_path) not in err


def test_a_question_named_twice_is_refused_by_the_lists_place_on_both_routes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A prompts file listing one question name twice for a kind is refused by the list's place and the kind, through the loader and as --prompts' usage error, since the scorer's answers come back keyed by name."""

    candidate = candidate_prompts(
        tmp_path / "twice.yaml",
        ("      - name: no_leakage\n", "      - name: grounded\n"),
    )
    out = tmp_path / "records.jsonl"

    with pytest.raises(FileRefusalError) as refused:
        read_set(candidate, DraftPrompts)
    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args(
            [
                "root",
                "draft",
                "--log-folder",
                str(LOGS),
                "--out",
                str(out),
                "--score",
                "0.5",
                "--similarity",
                "0.9",
                *MODELS_ARGV,
                "--dry-run",
                "--prompts",
                str(candidate),
            ]
        )
    err = capsys.readouterr().err

    assert str(refused.value) == (
        "twice.yaml: scorer.questions.query: names a question twice"
    )
    assert exited.value.code == 2
    assert err.endswith(
        "argument --prompts: twice.yaml: scorer.questions.query: names a question twice\n"
    )


def test_the_batched_scorer_puts_the_session_first_and_keys_the_reply_by_candidate_id() -> (
    None
):
    """The batched scorer's messages are the owner's harness's composition: the recorded session first, for facts the query line, the predicates, the candidates numbered from one, and the id-keyed reply shape, pinned over a hand-written batch.

    So the batches of one session share the longest prefix the provider can cache: the system
    message and the opening are the same bytes for a query batch and a fact batch of one session.
    """

    texts = shipped().texts
    session = "user:\nWhich test fails on main?\n\nassistant:\nOne: test_round_trip."
    predicates = {
        kind: "\n".join(f"- {q.name}: {q.instructions}" for q in questions)
        for kind, questions in (
            ("query", texts.scorer.questions.query),
            ("fact", texts.scorer.questions.fact),
        )
    }
    opening = f"Recorded session:\n\n{session}\n\n"

    queries = query_score_messages(
        texts,
        session,
        ["Which test fails on main?", "What did the run change?"],
    )
    facts = fact_score_messages(
        texts,
        session,
        "Which test fails on main?",
        ["test_round_trip fails on the empty input.", "One test fails."],
    )

    assert (
        queries[0].content
        == facts[0].content
        == ("You are a strict, calibrated evaluation scorer. Reply with JSON alone.")
    )
    assert queries[1].content == (
        f"{opening}"
        "Score each candidate query below on these 3 predicates (probability of yes in "
        f"[0.0, 1.0]):\n{predicates['query']}\n\n"
        "Candidate queries:\n- 1: Which test fails on main?\n- 2: What did the run change?\n\n"
        'Reply with JSON alone: {"<id>": {"grounded": float, "specific": float, '
        '"no_leakage": float}, ...}'
    )
    assert facts[1].content == (
        f"{opening}"
        "Query asked at the end: Which test fails on main?\n\n"
        "Score each candidate fact below on these 3 predicates (probability of yes in "
        f"[0.0, 1.0]):\n{predicates['fact']}\n\n"
        "Candidate facts:\n- 1: test_round_trip fails on the empty input.\n- 2: One test fails.\n\n"
        'Reply with JSON alone: {"<id>": {"true_in_log": float, "necessary": float, '
        '"specific": float}, ...}'
    )


def test_a_prompts_file_with_another_scorer_line_switches_the_scorers_words(
    tmp_path: Path,
) -> None:
    """A --prompts file with one word added to the scorer's system line changes the batched scorer's system message, and the rest of the ask stays the repository's."""

    candidate = candidate_prompts(
        tmp_path / "candidate.yaml", (SCORER_LINE, OTHER_SCORER_LINE)
    )
    source = read_set(candidate, DraftPrompts)

    theirs = query_score_messages(source.texts, "S", ["c"])
    ours = query_score_messages(shipped().texts, "S", ["c"])

    assert theirs[0].content == (
        "You are a careful, strict, calibrated evaluation scorer. Reply with JSON alone."
    )
    assert theirs[0].content != ours[0].content
    assert theirs[1] == ours[1]


def answered(parsed: dict[str, object]) -> Draft:
    """A scorer's answered record over a batch, its parsed reply as given."""

    return Draft(
        id="r",
        requested_model="example:scorer-a",
        reasoning=None,
        model="example:scorer-a",
        text=json.dumps(parsed),
        parsed=parsed,
        input_tokens=None,
        output_tokens=None,
        attempts=1,
        failure=None,
        hold=None,
    )


def test_the_scorers_reply_is_keyed_by_candidate_id_and_null_marks_a_declined_question() -> (
    None
):
    """The reply schema over a batch of two names the ids "1" and "2" as the ask numbers the candidates, each the probability of yes per question name or null where the scorer declines, and no other id.

    A reply missing an id or adding one is outside the schema; one with null under every
    question of a candidate is inside it.
    """

    questions = scorer_questions(shipped().texts.scorer.questions.query)
    names = [question.name for question in questions]
    schema = score_schema(2, questions)
    validator = jsonschema.Draft202012Validator(schema)
    scored = dict.fromkeys(names, 0.5)

    assert (list(schema["properties"]), schema["required"]) == (["1", "2"], ["1", "2"])
    assert schema["additionalProperties"] is False
    assert validator.is_valid({"1": scored, "2": dict.fromkeys(names)})
    assert not validator.is_valid({"1": scored})
    assert not validator.is_valid({"1": scored, "2": scored, "3": scored})
    assert not validator.is_valid({"1": scored, "2": {**scored, "extra": 0.5}})


def test_a_declined_candidate_is_one_refusal_per_scorer_and_scores_none_whatever_its_other_answers() -> (
    None
):
    """A scorer's entries come back in candidate order whatever order its reply keyed them in.

    A candidate with null under any question counts one refusal from that scorer, the problem's
    name counting candidates, and has no score from it; a fully answered one scores its least
    probability.
    """

    names = ["grounded", "specific", "no_leakage"]
    whole = {"grounded": 0.9, "specific": 0.6, "no_leakage": 0.8}
    partly = {"grounded": 0.9, "specific": None, "no_leakage": 0.8}
    got = answered({"2": dict.fromkeys(names), "1": whole, "3": partly})

    assert entries_of(got) == [whole, dict.fromkeys(names), partly]
    assert declined(got) == [REFUSED_QUESTION, REFUSED_QUESTION]
    assert [score_of(entry) for entry in entries_of(got)] == [0.6, None, None]


def test_a_prompts_file_with_another_scorer_line_changes_the_words_every_scorer_call_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs over one session, the repository's file and a candidate with one word added to its scorer's system line, send different scorer requests.

    The repository run's system message is the file's line, the candidate run's carries the
    added word, and the ask under both opens with the recorded session as the file lays it out.
    """

    candidate = candidate_prompts(
        tmp_path / "candidate.yaml", (SCORER_LINE, OTHER_SCORER_LINE)
    )
    request = score_request(SESSION_B, SCORERS[0].id)

    (tmp_path / "ours").mkdir()
    ours_counts = scripted(tmp_path / "ours", monkeypatch, {})
    draft(options(tmp_path / "ours" / "records.jsonl", paths=(LOG_B,)))
    ours = asked(ours_counts)[request]
    (tmp_path / "theirs").mkdir()
    theirs_counts = scripted(tmp_path / "theirs", monkeypatch, {})
    draft(
        options(
            tmp_path / "theirs" / "records.jsonl",
            paths=(LOG_B,),
            prompts=read_set(candidate, DraftPrompts),
        )
    )
    theirs = asked(theirs_counts)[request]

    assert ours != theirs
    assert ours[0] == shipped().texts.scorer.system
    assert (
        theirs[0]
        == "You are a careful, strict, calibrated evaluation scorer. Reply with JSON alone."
    )
    assert ours[1] == theirs[1]
    assert ours[1].startswith("Recorded session:\n\n")


def test_the_estimate_counts_the_loaded_drafter_words_under_the_runs_tokenizer(
    tmp_path: Path,
) -> None:
    """The estimate's words around the session are the loaded prompts file rendered over an empty session and counted under the run's tokenizer, so no constant can drift from the file's words.

    Three words added to the drafter's system line add three tokens to every drafter call of every
    session under the words tokenizer, and the scorer's and the embedder's estimates stay.
    """

    candidate = candidate_prompts(
        tmp_path / "prompts.yaml",
        ("You read a recorded session", "You read alpha beta gamma a recorded session"),
    )
    theirs = plan(
        options(
            tmp_path / "theirs.jsonl",
            prompts=read_set(candidate, DraftPrompts),
            scripts=FORBIDDEN_SCRIPTS,
        )
    )
    ours = plan(options(tmp_path / "ours.jsonl", scripts=FORBIDDEN_SCRIPTS))
    settings = ours.settings
    calls = (1 + settings.queries) * len(ours.selected)

    assert settings.tokenizer == "words"
    assert [
        theirs.estimate.models[d].input_tokens - ours.estimate.models[d].input_tokens
        for d in settings.drafters
    ] == [3 * calls] * len(settings.drafters)
    assert [theirs.estimate.models[scorer] for scorer in settings.scorers] == [
        ours.estimate.models[scorer] for scorer in settings.scorers
    ]
    assert (
        theirs.estimate.models[settings.embedder]
        == ours.estimate.models[settings.embedder]
    )


def test_the_estimate_counts_the_loaded_scorer_words_under_the_runs_tokenizer(
    tmp_path: Path,
) -> None:
    """Two words added to the scorer's system line add two tokens to every call of every scorer of every session under the words tokenizer, and the drafters' and the embedder's estimates stay."""

    candidate = candidate_prompts(
        tmp_path / "prompts.yaml",
        (SCORER_LINE, "  system: You are a careful and strict"),
    )
    theirs = plan(
        options(
            tmp_path / "theirs.jsonl",
            prompts=read_set(candidate, DraftPrompts),
            scripts=FORBIDDEN_SCRIPTS,
        )
    )
    ours = plan(options(tmp_path / "ours.jsonl", scripts=FORBIDDEN_SCRIPTS))
    settings = ours.settings

    assert settings.scorers
    for scorer in settings.scorers:
        assert (
            theirs.estimate.models[scorer].calls == ours.estimate.models[scorer].calls
        )
        assert (
            theirs.estimate.models[scorer].input_tokens
            - ours.estimate.models[scorer].input_tokens
            == 2 * ours.estimate.models[scorer].calls
        )
    assert [theirs.estimate.models[d] for d in settings.drafters] == [
        ours.estimate.models[d] for d in settings.drafters
    ]
    assert (
        theirs.estimate.models[settings.embedder]
        == ours.estimate.models[settings.embedder]
    )
