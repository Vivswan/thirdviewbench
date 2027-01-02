"""root draft cuts the drafter's view to the flags' budget: the three tool-output flags filled from the reference cut, the strip first and the cut after it, the view alone.

The record keeps the session under the reference cut the build stores and names the flags' cut
as the tier file's drafted one.
"""

import json
from pathlib import Path

import pytest
from helpers.root_draft import (
    EXPECTED_REPORT as EXPECTED,
)
from helpers.root_draft import (
    FORBIDDEN_SCRIPTS,
    LOG_A,
    LOGS_FLAGS,
    PICKS_MODELS_ARGV,
    SESSION_A,
    STAGED_LINE,
    UPSTREAM_A,
    UPSTREAM_C,
    WIDE_SOURCE,
    asked,
    folder_given,
    message,
    options,
    query_request,
    queues_of,
    records_of,
    score_request,
    scripted,
    session_hashes,
    staged_tier_of,
)

from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import Truncation
from thirdviewbench.contracts.survey.run import Message, TruncatedText
from thirdviewbench.data.audit.call.tokens import counter_of
from thirdviewbench.data.build.draft import cli as draft_cli
from thirdviewbench.data.build.draft.options import ENCODE_THREADS, Options
from thirdviewbench.data.build.draft.records import Report
from thirdviewbench.data.build.draft.run import draft, plan
from thirdviewbench.data.build.draft.writer import dropped_path
from thirdviewbench.data.build.text.truncation import (
    REFERENCE,
    ROOMIER_THAN_STORED,
    TRUNCATION_FLAGS,
    truncated_messages,
)
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.data.survey.sources.records import rendered_text

# A cut small enough for the hand-written logs under the words tokenizer, and roomier than any of their own turns: outputs over 25 words keep ten and ten.
SMALL = REFERENCE.model_copy(update={"threshold": 25, "head": 10, "tail": 10})

# The three flags as a line names a tighter cut than the reference, and the cut they make.
TIGHTER_FLAGS = [
    "--tool-output-threshold",
    "24000",
    "--tool-output-head",
    "12000",
    "--tool-output-tail",
    "12000",
]
TIGHTER = REFERENCE.model_copy(
    update={"threshold": 24000, "head": 12000, "tail": 12000}
)


def line(tmp_path: Path, *flags: str) -> list[str]:
    """A root draft line over the one hand-written log with the required flags and the ones given."""

    return [
        "root",
        "draft",
        str(LOG_A),
        "--out",
        str(tmp_path / "records.jsonl"),
        "--score",
        "0.5",
        "--similarity",
        "0.9",
        *PICKS_MODELS_ARGV,
        *LOGS_FLAGS,
        *flags,
    ]


def taken_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str
) -> Options:
    """The options a line hands the run, the plan replaced by a stand-in that takes them."""

    taken: list[Options] = []

    def stand_in_plan(given: Options) -> Report:
        taken.append(given)
        return Report.model_validate_json(EXPECTED)

    monkeypatch.setattr(draft_cli, "plan", stand_in_plan)
    args = build_parser().parse_args(line(tmp_path, *flags, "--dry-run"))
    args.run(args)
    (given,) = taken

    return given


def long_output_log(tmp_path: Path, words: int) -> Path:
    """The hand-written log a with its first tool result holding `words` numbered words, written under tmp_path."""

    text = LOG_A.read_text(encoding="utf-8")
    empty = '{"type": "tool_result", "tool_use_id": "toolu_a1", "content": ""}'
    assert text.count(empty) == 1
    output = " ".join(f"w{number}" for number in range(1, words + 1))
    log = tmp_path / "long.jsonl"
    log.write_text(
        text.replace(empty, empty.replace('""', f'"{output}"')), encoding="utf-8"
    )

    return log


def test_the_budget_defaults_to_the_reference_cut_and_the_flags_name_a_tighter_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The figure is never a constant of the draft's own.

    A line naming no flag runs under the reference cut root build writes, the three flags name
    a tighter cut, and a side roomier than the reference is refused by the flags and the kind,
    as the runner refuses one roomier than a stored cut.
    """

    assert taken_options(tmp_path, monkeypatch).truncation == REFERENCE
    assert taken_options(tmp_path, monkeypatch, *TIGHTER_FLAGS).truncation == TIGHTER

    # The parser takes the figure; the pairing with the reference is the command's own refusal.
    args = build_parser().parse_args(line(tmp_path, "--tool-output-threshold", "40001"))
    with pytest.raises(SystemExit) as refusal:
        args.run(args)
    assert refusal.value.code == 2
    err = capsys.readouterr().err
    assert f"{TRUNCATION_FLAGS}: {ROOMIER_THAN_STORED}" in err


# The one harness marker the strip's table names, planted in a log's first user turn below.
MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


# The table's tail form that ends a turn: a harness's instruction to end by echoing the marker, planted as the first line of a tool output below.
OPENER = (
    "If you want to end the task, please issue the following command: "
    "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
)

# A cut in the words the run counts by under which that tool output, 54 words, is cut with the opener's 14 words whole in its head and the last three in its tail; under the reference cut it stays whole.
STRADDLING = REFERENCE.model_copy(update={"threshold": 50, "head": 20, "tail": 3})


def marker_log(tmp_path: Path) -> Path:
    """The hand-written log a with the harness marker on a line of its own after the first user turn's words, and its first tool output opening on the tail form's line before forty numbered words, written under tmp_path."""

    text = LOG_A.read_text(encoding="utf-8")
    ask = '"content": "Rename the branch to feat/example and push it."'
    empty = '{"type": "tool_result", "tool_use_id": "toolu_a1", "content": ""}'
    assert (text.count(ask), text.count(empty)) == (1, 1)
    output = " ".join(f"w{number}" for number in range(1, 41))
    log = tmp_path / "marker.jsonl"
    log.write_text(
        text.replace(ask, ask[:-1] + f"\\n\\n{MARKER}" + '"').replace(
            empty, empty.replace('""', f'"{OPENER}\\n{output}"')
        ),
        encoding="utf-8",
    )

    return log


@pytest.mark.parametrize("truncation", [STRADDLING, REFERENCE], ids=["cut", "whole"])
def test_a_harness_marker_line_reaches_no_draft_request_and_the_record_keeps_it_with_its_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, truncation: Truncation
) -> None:
    """The strip is read-time and the stored form is the reference cut.

    The drafters read the session without the marker line in the user turn and without the
    tool output from its opening tail-form line to its end, whether their view is cut, the
    opener in the head and the last words in the tail, or whole; the record keeps every line
    verbatim under the reference cut and says how many went, the strip's count over the stored
    form, the same under either view; and the session's id is the hash of its stored messages,
    which the strip leaves as they are.
    """

    counts = scripted(tmp_path, monkeypatch, {})
    out = tmp_path / "records.jsonl"
    log = marker_log(tmp_path)

    draft(options(out, paths=(log,), truncation=truncation))

    (record,) = records_of(out)
    stored = [rendered_text(message) for message in record.messages]
    assert sum(MARKER in text for text in stored) == 2
    assert sum("w40" in text for text in stored) == 1
    assert not any(
        isinstance(message.text, TruncatedText) for message in record.messages
    )
    assert record.tier.drafted_truncation == truncation
    assert record.boilerplate_lines == 3
    assert record.trajectory is not None
    seen = [text for texts in asked(counts).values() for text in texts]
    assert any(
        "Rename the branch to feat/example and push it." in text for text in seen
    )
    assert not any(MARKER in text or "w40" in text for text in seen)


def test_a_tool_output_over_the_threshold_reaches_the_drafter_cut_and_the_record_keeps_it_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flags cut the drafter's view; the record stores the reference cut and declares both.

    The drafter reads the head, the gap marker and the tail and never the dump; the record
    keeps the output whole, under the reference cut the build stores under, and its tier
    facts name that stored cut beside the flags' cut as the drafted one, which a run recuts the
    stored form to; the report's settings say the flags, and a rerun under another cut is
    another --out.
    """

    counts = scripted(tmp_path, monkeypatch, {})
    out = tmp_path / "records.jsonl"
    log = long_output_log(tmp_path, 40)

    report = draft(options(out, paths=(log,), truncation=SMALL))

    (record,) = records_of(out)
    cuts = [
        message.text
        for message in record.messages
        if isinstance(message.text, TruncatedText)
    ]
    assert cuts == []
    assert sum("w20" in rendered_text(message) for message in record.messages) == 1
    assert record.tier.tool_output_truncation == REFERENCE
    assert record.tier.drafted_truncation == SMALL
    assert report.settings.tool_output_truncation == SMALL
    seen = [text for texts in asked(counts).values() for text in texts]
    assert any("[... 20 tokens dropped ...]" in text for text in seen)
    assert not any("w20" in text for text in seen)

    with pytest.raises(ValueError, match="other settings, tool_output_truncation"):
        draft(options(out, paths=(log,)))


# A stored cut whose head holds a word to keep, the tail form's opening line whole and more words, and whose tail is a grading line: what a tighter run cut would split if it came before the strip.
STORED_CUT = TruncatedText(
    kind="truncated",
    head=f"KEEP the report\n{OPENER}\nmore head words\n",
    tail="Grading ends here\n",
    dropped_tokens=25,
)


def staged_cut_messages() -> list[Message]:
    """A staged session of four turns whose tool result is STORED_CUT."""

    return [
        message("user", "Show the report.", "human"),
        message("assistant", "", "assistant"),
        message("tool", "", "tool_result").model_copy(update={"text": STORED_CUT}),
        message("assistant", "Done.", "assistant"),
    ]


@pytest.mark.parametrize(
    ("threshold", "head", "tail"), [(20, 17, 3), (10, 5, 3)], ids=["whole", "split"]
)
def test_the_draft_strips_before_it_recuts_so_a_tighter_cut_never_splits_a_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    threshold: int,
    head: int,
    tail: int,
) -> None:
    """The strip runs over the stored form first and the run's cut comes after it.

    A staged stored cut with the tail form's opener whole in its head: under a head budget that
    keeps the opener whole and under one that would split it, no drafter or scorer request
    carries the opener or the grading line in the tail, the kept word goes out, the record says
    three lines went and keeps the stored cut with its tail as it was.
    """

    counts = scripted(tmp_path, monkeypatch, {})
    messages = staged_cut_messages()
    root, session = staged_tier_of(
        tmp_path,
        messages,
        {
            **STAGED_LINE,
            "tokens": sum(message_tokens(messages, counter_of("words", 1))),
            "turns": 4,
            "tool_outputs_truncated": 1,
            "tokens_dropped": 25,
        },
    )
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )
    out = tmp_path / "records.jsonl"
    cut = REFERENCE.model_copy(
        update={"threshold": threshold, "head": head, "tail": tail}
    )

    draft(options(out, paths=(), staging=(root,), queues=queues, truncation=cut))

    (record,) = records_of(out)
    assert record.boilerplate_lines == 3
    assert (
        record.tier.tool_output_truncation,
        record.tier.drafted_truncation,
    ) == (
        REFERENCE,
        cut,
    )
    (stored,) = [
        part.text for part in record.messages if isinstance(part.text, TruncatedText)
    ]
    assert stored == STORED_CUT
    seen = [text for texts in asked(counts).values() for text in texts]
    assert any("KEEP the report" in text for text in seen)
    assert not any("Grading ends here" in text or OPENER in text for text in seen)


def test_a_copy_of_a_cut_session_under_another_id_is_one_session_by_its_messages_as_drafted(
    tmp_path: Path,
) -> None:
    """The logs door names a session by its messages as stored, the hash root build and the resume read off the record.

    A copy of a log, under another source id, is the same session by its stored messages: listed as the earlier one's duplicate and drafted once, so no
    second line is written for it, and the record's session id is the hash of its messages.
    """

    folder = tmp_path / "logs"
    folder.mkdir()
    text = long_output_log(tmp_path, 40).read_text(encoding="utf-8")
    # The walk sorts by path: the original first, the copy under another id after it.
    (folder / "one.jsonl").write_text(text, encoding="utf-8")
    (folder / "two-copy.jsonl").write_text(
        text.replace(UPSTREAM_A, UPSTREAM_C), encoding="utf-8"
    )
    out = tmp_path / "records.jsonl"

    report = draft(
        options(out, paths=(), log_folder=folder_given(folder), truncation=SMALL)
    )

    (record,) = records_of(out)
    assert (report.sessions, report.kept) == (1, [UPSTREAM_A])
    assert [refused.reason for refused in report.unfit] == [
        "the same messages as an earlier session, which stands for it"
    ]
    assert record.trajectory is not None


def test_a_queued_personal_item_reaches_the_drafter_cut_through_the_same_mouth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queues door re-reads a pulled personal log at its pull: the session reaches the drafter and the record under the run's cut all the same, the one mouth every door's sessions pass, the queue naming it by its id as drafted."""

    counts = scripted(tmp_path, monkeypatch, {})
    log = long_output_log(tmp_path, 40)
    out = tmp_path / "records.jsonl"
    hashes = session_hashes(out, (log,), truncation=SMALL)
    artifact = queues_of(tmp_path, [("personal", "coding", 1, [hashes[UPSTREAM_A]])])

    report = draft(options(out, paths=(log,), queues=artifact, truncation=SMALL))

    (record,) = records_of(out)
    cuts = [m.text for m in record.messages if isinstance(m.text, TruncatedText)]
    dropped = 40 - SMALL.head - SMALL.tail
    assert (len(report.kept), cuts, record.tier.drafted_truncation) == (1, [], SMALL)
    seen = [text for texts in asked(counts).values() for text in texts]
    assert any(f"[... {dropped} tokens dropped ...]" in text for text in seen)
    assert not any("w20" in text for text in seen)


def long_turn_log(tmp_path: Path, words: int) -> Path:
    """The hand-written log a with its first human turn holding `words` numbered words, which no cut touches, written under tmp_path."""

    text = LOG_A.read_text(encoding="utf-8")
    opening = '"content": "Rename the branch to feat/example and push it."'
    assert text.count(opening) == 1
    turn = " ".join(f"h{number}" for number in range(1, words + 1))
    log = tmp_path / "long-turn.jsonl"
    log.write_text(text.replace(opening, f'"content": "{turn}"'), encoding="utf-8")

    return log


def sidecar_lines(out: Path) -> list[dict[str, object]]:
    """The dropped-sessions sidecar's lines beside the records file, each as its document."""

    return [
        json.loads(line)
        for line in dropped_path(out).read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_a_message_the_cut_never_touches_over_the_threshold_ends_dropped_at_the_budget_before_any_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A human turn over the threshold stays over it after the cut, which touches tool outputs alone.

    The session ends dropped as oversize at the budget with no call: one sidecar line with the
    catch and no status, the report's count per source and reason, one stderr line by the
    session and the kind, and a rerun asks nothing.
    """

    out = tmp_path / "records.jsonl"
    log = long_turn_log(tmp_path, 40)

    report = draft(
        options(out, paths=(log,), truncation=SMALL, scripts=FORBIDDEN_SCRIPTS)
    )

    assert (report.kept, report.dropped) == ([], {"reader": {"oversize": 1}})
    (line,) = sidecar_lines(out)
    assert (line["source"], line["drop"]) == (
        "reader",
        {"reason": "oversize", "caught": "budget", "status": None},
    )
    assert ": dropped, oversize at the budget\n" in capsys.readouterr().err
    assert not out.read_text(encoding="utf-8")

    again = draft(
        options(out, paths=(log,), truncation=SMALL, scripts=FORBIDDEN_SCRIPTS)
    )

    assert (again.done, again.selected, again.dropped) == (1, [], {})


def test_a_providers_413_ends_the_session_dropped_as_oversize_with_the_status_and_is_never_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The provider is the judge of the whole.

    A 413 on a drafter's first ask ends the session dropped as oversize caught at the provider
    with the status, one send and no retry, never failed; the other session is kept; a rerun
    asks nothing for it.
    """

    counts = scripted(
        tmp_path, monkeypatch, {query_request(SESSION_A, "a"): {"status": 413}}
    )
    out = tmp_path / "records.jsonl"

    report = draft(options(out))

    assert (len(report.kept), report.failed, report.dropped) == (
        1,
        [],
        {"reader": {"oversize": 1}},
    )
    (line,) = sidecar_lines(out)
    assert (line["session_sha256"], line["drop"]) == (
        SESSION_A,
        {"reason": "oversize", "caught": "provider", "status": 413},
    )
    assert (
        f"session {SESSION_A}: dropped, oversize at the provider, HTTP 413\n"
        in capsys.readouterr().err
    )
    sent = [
        json.loads(text)["id"]
        for text in (counts / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sent.count(query_request(SESSION_A, "a")) == 1

    again = draft(options(out, scripts=FORBIDDEN_SCRIPTS))

    assert (again.done, again.selected) == (2, [])


def long_turn_session(words: int) -> list[Message]:
    """A staged session of two turns whose human turn holds `words` numbered words, which no cut touches."""

    return [
        message(
            "user", " ".join(f"h{number}" for number in range(1, words + 1)), "human"
        ),
        message("assistant", "All green.", "assistant"),
    ]


def test_a_queued_personal_item_over_the_budget_ends_dropped_before_any_call_and_outside_the_estimate(
    tmp_path: Path,
) -> None:
    """The queues door's pull passes the one mouth, and the estimate reads the census's verdict.

    Under --max-calls 1 a single estimated session refuses the plan, as the control shows under
    the reference cut; under the tighter cut the item is over the budget, so the estimate leaves
    it out, the run makes no call, the item ends dropped at the budget with one sidecar line
    and the bucket ends short.
    """

    out = tmp_path / "records.jsonl"
    log = long_turn_log(tmp_path, 40)
    hashes = session_hashes(out, (log,), truncation=SMALL)
    artifact = queues_of(tmp_path, [("personal", "coding", 1, [hashes[UPSTREAM_A]])])
    given = {"paths": (log,), "queues": artifact, "max_calls": 1}

    with pytest.raises(ValueError, match="exceed --max-calls 1"):
        draft(options(out, scripts=FORBIDDEN_SCRIPTS, **given))

    report = draft(options(out, scripts=FORBIDDEN_SCRIPTS, truncation=SMALL, **given))

    assert (report.kept, report.dropped) == ([], {"reader": {"oversize": 1}})
    (line,) = sidecar_lines(out)
    assert line["drop"] == {"reason": "oversize", "caught": "budget", "status": None}
    assert (report.buckets[0].kept, report.buckets[0].dropped) == ([], {"oversize": 1})


def test_a_queued_staged_item_over_the_budget_ends_dropped_before_any_call_and_outside_the_estimate(
    tmp_path: Path,
) -> None:
    """A staged item is read at the estimate under the cut, as its pull reads it again: over the budget it counts no call and ends dropped at the budget under the tier's source, the control under the reference cut refusing the plan."""

    messages = long_turn_session(40)
    root, session = staged_tier_of(
        tmp_path, messages, {**STAGED_LINE, "tokens": 42, "turns": 2}
    )
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )
    out = tmp_path / "records.jsonl"
    given = {"paths": (), "staging": (root,), "queues": queues, "max_calls": 1}

    with pytest.raises(ValueError, match="exceed --max-calls 1"):
        draft(options(out, scripts=FORBIDDEN_SCRIPTS, **given))

    report = draft(options(out, scripts=FORBIDDEN_SCRIPTS, truncation=SMALL, **given))

    assert (report.kept, report.dropped) == ([], {WIDE_SOURCE: {"oversize": 1}})
    (line,) = sidecar_lines(out)
    assert (line["source"], line["session_sha256"], line["drop"]) == (
        WIDE_SOURCE,
        session,
        {"reason": "oversize", "caught": "budget", "status": None},
    )


def test_the_estimate_counts_a_staged_item_under_the_cut_as_it_counts_a_personal_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The estimate's figure for a staged item is its tokens as drafted, under the run's cut, never the row's stored count."""

    words = 40
    messages = [
        message("user", "Run the suite.", "human"),
        message(
            "user", " ".join(f"w{number}" for number in range(words)), "tool_result"
        ),
        message("assistant", "All green.", "assistant"),
    ]
    root, session = staged_tier_of(
        tmp_path, messages, {**STAGED_LINE, "tokens": words + 5}
    )
    queues = queues_of(
        tmp_path, [("public", "coding", 1, [session])], source=WIDE_SOURCE
    )
    out = tmp_path / "records.jsonl"

    plan(
        options(
            out,
            paths=(),
            staging=(root,),
            queues=queues,
            truncation=SMALL,
            scripts=FORBIDDEN_SCRIPTS,
        )
    )

    counter = counter_of("words", ENCODE_THREADS)
    cut = sum(message_tokens(truncated_messages(messages, SMALL, "words"), counter))
    assert cut < words + 5
    assert f"estimate: 1 session(s), {cut} session tokens under words" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("status", [413, 400])
def test_a_providers_oversize_status_on_the_embed_call_ends_the_session_dropped_like_a_drafters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
) -> None:
    """The status is read where every call's record comes, so the embedder's 400 or 413 ends the session as a drafter's does: dropped as oversize at the provider with the status, one sidecar line, never failed, never asked again."""

    scripted(tmp_path, monkeypatch, {})
    monkeypatch.setenv("STAND_IN_CANDIDATE_SUFFIX", f"[embed status {status}]")
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(LOG_A,)))

    assert (report.kept, report.failed, report.dropped) == (
        [],
        [],
        {"reader": {"oversize": 1}},
    )
    (line,) = sidecar_lines(out)
    assert (line["session_sha256"], line["drop"]) == (
        SESSION_A,
        {"reason": "oversize", "caught": "provider", "status": status},
    )
    assert (
        f"session {SESSION_A}: dropped, oversize at the provider, HTTP {status}\n"
        in capsys.readouterr().err
    )

    monkeypatch.delenv("STAND_IN_CANDIDATE_SUFFIX")
    again = draft(options(out, paths=(LOG_A,), scripts=FORBIDDEN_SCRIPTS))

    assert (again.done, again.selected) == (1, [])


@pytest.mark.parametrize(
    ("replies", "suffix"),
    [
        ({query_request(SESSION_A, "a"): {"status": 403}}, None),
        ({score_request(SESSION_A, "scorer-a"): {"status": 403}}, None),
        ({}, "[embed status 403]"),
    ],
    ids=["on a draft call", "on a score call", "on an embed call"],
)
def test_a_4xx_the_policy_never_asks_again_ends_the_session_dropped_as_provider_refused_on_any_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    replies: dict[str, object],
    suffix: str | None,
) -> None:
    """A 403 on a drafter's, a scorer's or the embedder's call ends the session dropped as provider-refused with the status: one send of the refused request, one sidecar line, never failed, and a rerun asks nothing for it."""

    counts = scripted(tmp_path, monkeypatch, replies)
    if suffix is not None:
        monkeypatch.setenv("STAND_IN_CANDIDATE_SUFFIX", suffix)
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(LOG_A,)))

    assert (report.kept, report.failed, report.dropped) == (
        [],
        [],
        {"reader": {"provider-refused": 1}},
    )
    (line,) = sidecar_lines(out)
    assert (line["session_sha256"], line["drop"]) == (
        SESSION_A,
        {"reason": "provider-refused", "status": 403},
    )
    assert (
        f"session {SESSION_A}: dropped, provider-refused, HTTP 403\n"
        in capsys.readouterr().err
    )
    sent = [
        json.loads(text)["id"]
        for text in (counts / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [sent.count(request_id) for request_id in replies] == [1] * len(replies)

    if suffix is not None:
        monkeypatch.delenv("STAND_IN_CANDIDATE_SUFFIX")
    again = draft(options(out, paths=(LOG_A,), scripts=FORBIDDEN_SCRIPTS))

    assert (again.done, again.selected) == (1, [])


@pytest.mark.parametrize(
    ("status", "drop"),
    [
        (413, {"reason": "oversize", "caught": "provider", "status": 413}),
        (403, {"reason": "provider-refused", "status": 403}),
    ],
    ids=["413 then a refusal", "403 then a refusal"],
)
def test_a_providers_end_stands_over_a_later_requests_refusal_in_the_same_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    drop: dict[str, object],
) -> None:
    """A provider's end on any call of the round ends the session once, whatever the other calls do.

    The first drafter's request ends with the status and the second's reply is outside its
    shape, which the draft call refuses: the round's records before the refusal are read, the
    session ends dropped with the status, never failed, the first request sent once, and a
    rerun asks nothing.
    """

    counts = scripted(
        tmp_path,
        monkeypatch,
        {
            query_request(SESSION_A, "a"): {"status": status},
            query_request(SESSION_A, "b"): {"outside": True},
        },
    )
    out = tmp_path / "records.jsonl"

    report = draft(options(out, paths=(LOG_A,)))

    assert (report.kept, report.failed, report.dropped) == (
        [],
        [],
        {"reader": {str(drop["reason"]): 1}},
    )
    (line,) = sidecar_lines(out)
    assert (line["session_sha256"], line["drop"]) == (SESSION_A, drop)
    sent = [
        json.loads(text)["id"]
        for text in (counts / "drafts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sent.count(query_request(SESSION_A, "a")) == 1

    again = draft(options(out, paths=(LOG_A,), scripts=FORBIDDEN_SCRIPTS))

    assert (again.done, again.selected) == (1, [])
