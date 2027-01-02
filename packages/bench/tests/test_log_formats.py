"""The format adapters and the relay patterns file across the readers of session logs: the two flags, the patterns file refused by position, the generic adapter through the scan, the two Claude Code tables apart."""

import argparse
import json
import random
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from helpers.audit import QUESTIONS_FILE
from helpers.endpoint import ENDPOINT_ARGV, GROUP
from pydantic import TypeAdapter, ValidationError

from thirdviewbench.arguments import relay_patterns_file
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.root import Timestamp
from thirdviewbench.contracts.scan import ScanReport
from thirdviewbench.contracts.sessions import (
    LOG_FORMATS,
    HarnessSessionId,
    RelayPattern,
    Turn,
    generic_session_key,
    generic_turn_id,
    uuid_text,
)
from thirdviewbench.data.scan.logs import (
    READERS,
    ReaderLine,
    neighbours_of,
    read_log,
    reader_turns,
)
from thirdviewbench.readers.relay_patterns import read_patterns
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.workers import GATEWAY, PACKAGE, ROOT, SCRIPTS

DATA = PACKAGE / "tests" / "data"
WORKER_DATA = GATEWAY / "tests" / "data"
SCAN = DATA / "scan"
WORDS = SCAN / "words"
ROOTS = ["--root", f"alpha={SCAN / 'alpha'}", "--root", f"beta={SCAN / 'beta'}"]
AUDIT_LOGS = DATA / "audit" / "sessions"
GENERIC_LOG = WORKER_DATA / "sessions" / "generic.jsonl"
GENERIC_TURNS = WORKER_DATA / "sessions" / "generic-turns.jsonl"
PATTERNS = WORKER_DATA / "sessions" / "relay-patterns.json"

# The sessions worker, run as the audit runs it, over one request on stdin.
WORKER = ["bun", "--no-env-file", str(SCRIPTS / "sessions.mts")]

# Every log the requests name read in one Bun process through the worker's own adapter, one verdict line each in request order: the turns of a log read, or the words a refused one ends on.
VERDICTS = [
    "bun",
    "--no-env-file",
    str(PACKAGE / "tests" / "helpers" / "workers" / "verdicts.mts"),
]

# A sentinel planted in a bad entry's text: no refusal may carry it.
PLANTED = "the passphrase is hunter-orange-42"

# A text that reads like a regex, taken as the literal text it is.
REGEX_LIKE = "^Relayed from .* thread:$"

# The pinned scan's figures a patterns run moves from: one sender tag, seven pairs.
PINNED = ScanReport.model_validate_json(
    (SCAN / "expected" / "report.json").read_bytes()
)


def user(moment: str, text: str, **more: object) -> dict[str, object]:
    """A user row of a hand-written generic log, timed, with any further keys."""

    return {"role": "user", "timestamp": moment, "content": text, **more}


def reply(moment: str, text: str, **more: object) -> dict[str, object]:
    """An assistant row of a hand-written generic log, timed, under one message id, with any further keys."""

    return {
        "type": "assistant",
        "timestamp": moment,
        "message": {"id": f"m-{abs(hash(text)) % 1000}", "content": text, **more},
    }


def key_of(log: Path) -> str:
    """The generic session key of a log: the adapter's uuid5 over its first record's bytes."""

    return generic_session_key(log.read_bytes().split(b"\n")[0])


def cc_user(number: int, moment: str, text: str, **more: object) -> dict[str, object]:
    """A user record of a hand-written Claude Code log, numbered and timed, with any further keys."""

    return {
        "type": "user",
        "sessionId": "9a9a9a9a-9a9a-49a9-89a9-9a9a9a9a9a9a",
        "uuid": f"0e0e{number:04x}-0000-4000-8000-000000000000",
        "timestamp": moment,
        "message": {"role": "user", "content": text},
        **more,
    }


def cc_reply(number: int, moment: str, text: str) -> dict[str, object]:
    """An assistant record of a hand-written Claude Code log, numbered and timed."""

    return {
        "type": "assistant",
        "sessionId": "9a9a9a9a-9a9a-49a9-89a9-9a9a9a9a9a9a",
        "uuid": f"0e0e{number:04x}-0000-4000-8000-000000000000",
        "timestamp": moment,
        "message": {
            "id": f"msg_{number}",
            "role": "assistant",
            "model": "example-model",
            "content": [{"type": "text", "text": text}],
        },
    }


def written(folder: Path, name: str, rows: list[dict[str, object]]) -> Path:
    """The rows as one JSON Lines log under `folder`, made as needed."""

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    return path


def scanned(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The scan run with `argv` after `audit scan`, its stderr handed back."""

    args = build_parser().parse_args(["audit", "scan", *argv])
    args.run(args)

    return capsys.readouterr().err


def refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """A command line refused at exit 2, its stderr handed back."""

    with pytest.raises(SystemExit) as refusal:
        build_parser().parse_args(argv)

    assert refusal.value.code == 2

    return capsys.readouterr().err


def worker_records(
    log: Path, log_format: str, patterns: Path | None = None, tail: bool = False
) -> list[dict]:
    """The worker's records over `log` under the adapter and the patterns file, as JSON, after its reading line, which every run opens with and which names the adapter and the patterns."""

    flags = ["--log-format", log_format]
    if tail:
        flags.append("--tail")
    if patterns is not None:
        flags.extend(["--relay-patterns", str(patterns)])
    completed = subprocess.run(
        [*WORKER, *flags, "-"],
        input=json.dumps({"path": str(log)}) + "\n",
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    assert (completed.returncode, completed.stderr) == (0, "")
    reading, *records = [json.loads(line) for line in completed.stdout.splitlines()]
    assert (reading["kind"], reading["log_format"]) == ("reading", log_format)
    assert reading["relay_patterns"]["source"] == (
        "none" if patterns is None else "file"
    )

    return records


def worker_turns(
    log: Path, log_format: str, patterns: Path | None = None
) -> list[dict]:
    """The worker's turns over `log`, its reading line checked and skipped."""

    return worker_records(log, log_format, patterns)


def report_of(out: Path) -> ScanReport:
    """The report a scan wrote under `out`."""

    return ScanReport.model_validate_json((out / "report.json").read_bytes())


@pytest.mark.parametrize(
    ("command", "argv"),
    [
        (
            "audit run",
            [
                "audit",
                "run",
                "--questions",
                str(QUESTIONS_FILE),
                str(AUDIT_LOGS),
                "--model",
                f"{GROUP}:m",
                *ENDPOINT_ARGV,
            ],
        ),
        (
            "audit scan",
            ["audit", "scan", *ROOTS, "--words", str(WORDS), "--out", "{out}"],
        ),
        (
            "root draft",
            [
                "root",
                "draft",
                str(AUDIT_LOGS),
                "--out",
                "{out}/records.jsonl",
                "--score",
                "0.5",
                "--similarity",
                "0.9",
                "--drafters",
                f"{GROUP}:d",
                "--scorers",
                f"{GROUP}:s",
                f"{GROUP}:s2",
                "--embedder",
                f"{GROUP}:e",
                *ENDPOINT_ARGV,
            ],
        ),
    ],
    ids=["audit run", "audit scan", "root draft"],
)
def test_every_reader_of_session_logs_refuses_to_start_without_log_format_and_refuses_a_name_that_is_no_adapter(
    command: str, argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run under a defaulted or sniffed format would read a log under rules the reader never chose: each command is a usage error without --log-format, naming the flag.

    root draft's refusal names --picks beside --log-format, its other input. Under cursor, no
    adapter, each names its own choices, the formats it has a reader for, and never the value.
    """

    out = tmp_path / "out"
    line = [part.replace("{out}", str(out)) for part in argv]
    choices = {
        "audit run": "'claude-code', 'generic', 'codex'",
        "audit scan": "'claude-code', 'generic'",
        "root draft": "'claude-code', 'generic', 'codex', 'staging'",
    }[command]
    required = (
        "one of the arguments --log-format --picks --queues is required"
        if command == "root draft"
        else "the following arguments are required"
    )

    absent = refused(line, capsys)
    cursor = refused([*line, "--log-format", "cursor"], capsys)

    assert LOG_FORMATS == ("claude-code", "generic", "codex", "staging")
    assert required in absent
    assert "--log-format" in absent
    assert f"argument --log-format: invalid choice (choose from {choices})" in cursor
    assert "cursor" not in cursor
    assert not out.exists()


@pytest.mark.parametrize(
    ("document", "refusal"),
    [
        (
            '[{"match": "begins", "text": "x"}]',
            "0.match: Input should be 'starts' or 'contains'",
        ),
        (
            '[{"match": "starts", "text": ""}]',
            "0.text: String should have at least 1 character",
        ),
        (
            f'[{{"match": "starts", "text": "{PLANTED}"}}, {{"match": "starts", "text": "{PLANTED.upper()}"}}]',
            "1: the same match and text as an earlier entry",
        ),
        ('{"match": "starts", "text": "x"}', "Input should be a valid list"),
        (
            f'[{{"match": "starts", "text": "{PLANTED}", "regex": true}}]',
            "0: key 3 of 3: Extra inputs are not permitted",
        ),
        (
            f'[{{"match": "starts", "text": "{PLANTED}"}}, 5]',
            "1: Input should be a valid dictionary or instance of RelayPattern",
        ),
        (f"starts: {PLANTED}", "json_invalid"),
    ],
    ids=[
        "a third match word",
        "an empty text",
        "a duplicate entry, case apart",
        "a mapping where the list should be",
        "a key beyond the two",
        "an entry that is no mapping",
        "no JSON",
    ],
)
def test_the_patterns_file_is_refused_whole_by_position_and_kind_with_no_entry_text_said(
    document: str, refusal: str, tmp_path: Path
) -> None:
    """A patterns file outside its contract is refused before any log is read, at the flag, by the entry's position and the renderer's fixed words: a planted text in a bad entry reaches no line."""

    path = tmp_path / "patterns.json"
    path.write_text(document, encoding="utf-8")

    with pytest.raises(argparse.ArgumentTypeError) as refused_file:
        relay_patterns_file(str(path))

    assert str(refused_file.value) == refusal
    assert PLANTED not in str(refused_file.value)


def test_a_regex_looking_text_is_the_literal_it_spells_and_an_empty_list_is_a_file_matching_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The file holds literal texts and never a regex: a text that reads like one matches only itself, so the pinned scan under it is the pinned scan; and an empty list is accepted as a file whose hash is recorded and which drops nothing."""

    regex_like = tmp_path / "regex.json"
    regex_like.write_text(
        json.dumps([{"match": "starts", "text": REGEX_LIKE}]), encoding="utf-8"
    )
    empty = tmp_path / "empty.json"
    empty.write_text("[]\n", encoding="utf-8")
    plain = tmp_path / "plain"
    under_regex = tmp_path / "regex"
    under_empty = tmp_path / "empty"
    argv = [*ROOTS, "--words", str(WORDS), "--log-format", "claude-code"]

    scanned([*argv, "--out", str(plain)], capsys)
    scanned(
        [*argv, "--relay-patterns", str(regex_like), "--out", str(under_regex)], capsys
    )
    scanned([*argv, "--relay-patterns", str(empty), "--out", str(under_empty)], capsys)

    assert read_patterns(regex_like).entries == (
        RelayPattern(match="starts", text=REGEX_LIKE),
    )
    assert read_patterns(empty).entries == ()
    for out in (under_regex, under_empty):
        for name in ("hits.tsv", "pairs.tsv", "report.json"):
            assert (out / name).read_bytes() == (plain / name).read_bytes()


def test_a_pattern_met_in_a_hits_marked_prefix_drops_the_pair_under_sender_tag_case_apart_and_a_starts_entry_mid_prefix_does_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scan matches the patterns on the hit's marked prefix, lowercased: a contains entry in upper case over words inside one pinned pair's prefix drops that pair under sender_tag; a starts entry over the same mid-prefix words drops nothing."""

    contains = tmp_path / "contains.json"
    contains.write_text(
        json.dumps([{"match": "contains", "text": "TRIM THE SUMMARY"}]),
        encoding="utf-8",
    )
    starts = tmp_path / "starts.json"
    starts.write_text(
        json.dumps([{"match": "starts", "text": "TRIM THE SUMMARY"}]), encoding="utf-8"
    )
    argv = [*ROOTS, "--words", str(WORDS), "--log-format", "claude-code"]

    scanned(
        [*argv, "--relay-patterns", str(contains), "--out", str(tmp_path / "c")], capsys
    )
    scanned(
        [*argv, "--relay-patterns", str(starts), "--out", str(tmp_path / "s")], capsys
    )
    dropped = report_of(tmp_path / "c").counts
    kept = report_of(tmp_path / "s").counts

    assert (dropped.relay.sender_tag, dropped.pairs) == (
        PINNED.counts.relay.sender_tag + 1,
        PINNED.counts.pairs - 1,
    )
    assert (kept.relay, kept.pairs) == (PINNED.counts.relay, PINNED.counts.pairs)
    assert "trim the summary" not in (tmp_path / "c" / "pairs.tsv").read_text().lower()
    assert "Trim the summary" in (tmp_path / "c" / "hits.tsv").read_text()


def test_a_generic_log_reads_through_the_scan_with_the_uuid_the_worker_derives_a_zoned_timestamp_required_and_usage_absent_as_zero_context(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A generic root scans by its adapter's rules: the uuid prefix is the worker's uuid5, a user row without a timestamp or a zone is refused at its line, a tag-wrapped row is a hit, a reply without usage counts zero context."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the release notes."),
            reply(
                "2026-02-03T10:00:05.000Z",
                "Here is a long draft of the notes.",
                usage={"input_tokens": 400000},
            ),
            user(
                "2026-02-03T10:01:00.000Z",
                "<user_query>Too long. Give me the short list.</user_query>",
            ),
            reply("2026-02-03T10:01:05.000Z", "Short list: one, two."),
            {"role": "user", "content": "Too long again, no timestamp here."},
            user("2026-02-03T10:03:00", "Too long again, no zone here."),
            user("2026-02-03T10:04:00.000Z", "Too long still, one line."),
            reply("2026-02-03T10:04:05.000Z", "One line."),
        ],
    )
    key = key_of(log)
    out = tmp_path / "out"

    err = scanned(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--log-format",
            "generic",
            "--out",
            str(out),
        ],
        capsys,
    )
    report = report_of(out)
    pairs = (out / "pairs.tsv").read_text(encoding="utf-8").splitlines()[1:]
    expected = [
        generic_turn_id(
            key, 3, "<user_query>Too long. Give me the short list.</user_query>"
        )[:8],
        generic_turn_id(key, 7, "Too long still, one line.")[:8],
    ]

    assert err.splitlines() == [
        "refused: gamma: folder 2 file 1:5: user.timestamp: Field required",
        "refused: gamma: folder 2 file 1:6: user.timestamp: carries no time zone",
        "scan: 1 logs, 3 reader turns, 2 hits, 2 phrase rows, 2 pairs, 0 logs refused, 2 lines refused",
    ]
    assert [row.split("\t")[4] for row in pairs] == expected
    assert {row.split("\t")[2] for row in pairs} == {key}
    assert "<user_query>Too long." in (out / "hits.tsv").read_text(encoding="utf-8")
    assert report.counts.relay.model_dump() == {
        "subagent_transcript": 0,
        "sender_tag": 0,
        "role_opener": 0,
        "first_turn": 0,
    }
    assert (report.context.failing.least, report.context.failing.most) == (0, 400000)
    assert log.exists()


def test_the_scan_derives_the_uuid_the_pinned_worker_output_carries_for_every_generic_turn_it_reads() -> (
    None
):
    """The two readers meet on one id per turn, or the audit's records and the scan's pairs never match: each pinned generic uuid whose row the scan reads is the one its reader derives; the row without a timestamp the scan refuses."""

    read = read_log(GENERIC_LOG, READERS["generic"])
    turns = [json.loads(line) for line in GENERIC_TURNS.read_text().splitlines()]
    pinned = [turn["uuid"] for turn in turns]

    assert [line.uuid for line in read.lines if isinstance(line, ReaderLine)] == pinned[
        :2
    ]
    assert read.key == key_of(GENERIC_LOG)
    assert {turn["session_id"] for turn in turns} == {read.key}
    assert read.refused == ["8: user.timestamp: Field required"]
    assert len(pinned) == len({*pinned}) == 3


def test_the_worker_drops_the_sidechain_turn_and_the_compaction_summary_that_the_scan_keeps_in_the_hit_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two Claude Code tables differ on purpose: the worker yields neither the sidechain turn nor the compaction summary, the scan's hits.tsv holds both and drops the summary alone; a tag-wrapped turn is the worker's, not the scan's."""

    log = written(
        tmp_path / "root" / "proj",
        "9a9a9a9a-9a9a-49a9-89a9-9a9a9a9a9a9a.jsonl",
        [
            cc_user(1, "2026-02-03T10:00:00.000Z", "Too long, write the notes again."),
            cc_reply(2, "2026-02-03T10:00:05.000Z", "A shorter draft."),
            cc_user(
                3,
                "2026-02-03T10:01:00.000Z",
                "Too long for a subagent too.",
                isSidechain=True,
                agentId="agent-01",
            ),
            cc_reply(4, "2026-02-03T10:01:05.000Z", "Noted."),
            cc_user(
                5,
                "2026-02-03T10:02:00.000Z",
                "This session is being continued from a previous conversation. The notes were too long.",
                isCompactSummary=True,
            ),
            cc_reply(6, "2026-02-03T10:02:05.000Z", "Resuming."),
            cc_user(
                7,
                "2026-02-03T10:03:00.000Z",
                "My teammate says this is too long; keep the file read-only.",
            ),
            cc_reply(8, "2026-02-03T10:03:05.000Z", "Done."),
            cc_user(
                9,
                "2026-02-03T10:04:00.000Z",
                "<user_query>Too long, wrapped.</user_query>",
            ),
            cc_reply(10, "2026-02-03T10:04:05.000Z", "Unwrapped."),
        ],
    )
    out = tmp_path / "out"

    turns = worker_turns(log, "claude-code")
    scanned(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--log-format",
            "claude-code",
            "--out",
            str(out),
        ],
        capsys,
    )
    hits = (out / "hits.tsv").read_text(encoding="utf-8")
    pairs = (out / "pairs.tsv").read_text(encoding="utf-8").splitlines()[1:]
    report = report_of(out)

    assert [turn["text"] for turn in turns] == [
        "Too long, write the notes again.",
        "My teammate says this is too long; keep the file read-only.",
        "<user_query>Too long, wrapped.</user_query>",
    ]
    assert "Too long for a subagent too." in hits
    assert "This session is being continued" in hits
    assert "wrapped" not in hits
    assert report.counts.hits == 4
    assert report.counts.relay.model_dump() == {
        "subagent_transcript": 0,
        "sender_tag": 1,
        "role_opener": 0,
        "first_turn": 1,
    }
    assert [row.split("\t")[4] for row in pairs] == ["0e0e0003", "0e0e0007"]


def test_the_worker_under_the_pinned_patterns_file_drops_what_the_scan_drops_and_under_none_both_keep_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One patterns file feeds both readers alike: a turn opening with an entry's text is no turn of the worker's and a sender_tag relay of the scan's under the file, and the reader's turn in both under no file."""

    relayed = "Relayed from another thread: the notes are too long, cut them."
    log = written(
        tmp_path / "root" / "proj",
        "9a9a9a9a-9a9a-49a9-89a9-9a9a9a9a9a9a.jsonl",
        [
            cc_user(1, "2026-02-03T10:00:00.000Z", "Write the notes."),
            cc_reply(2, "2026-02-03T10:00:05.000Z", "A draft."),
            cc_user(3, "2026-02-03T10:01:00.000Z", relayed),
            cc_reply(4, "2026-02-03T10:01:05.000Z", "Cut."),
            cc_user(5, "2026-02-03T10:02:00.000Z", "Too long still."),
            cc_reply(6, "2026-02-03T10:02:05.000Z", "Shorter."),
        ],
    )
    argv = [
        "--root",
        f"gamma={tmp_path / 'root'}",
        "--words",
        str(WORDS),
        "--log-format",
        "claude-code",
    ]

    scanned(
        [*argv, "--relay-patterns", str(PATTERNS), "--out", str(tmp_path / "f")], capsys
    )
    scanned([*argv, "--out", str(tmp_path / "n")], capsys)
    under_file = worker_turns(log, "claude-code", PATTERNS)
    under_none = worker_turns(log, "claude-code")

    assert [turn["text"] for turn in under_file] == [
        "Write the notes.",
        "Too long still.",
    ]
    assert [turn["text"] for turn in under_none] == [
        "Write the notes.",
        relayed,
        "Too long still.",
    ]
    assert {turn["relay_patterns"]["source"] for turn in under_file} == {"file"}
    assert {turn["relay_patterns"]["source"] for turn in under_none} == {"none"}
    assert report_of(tmp_path / "f").counts.relay.sender_tag == 1
    assert report_of(tmp_path / "n").counts.relay.sender_tag == 0
    assert report_of(tmp_path / "f").counts.pairs == 1
    assert report_of(tmp_path / "n").counts.pairs == 2


@pytest.mark.parametrize(
    "command", [["audit", "run"], ["audit", "scan"], ["root", "draft"]]
)
def test_the_help_of_every_reader_names_the_two_flags(
    command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """The flags are discoverable where the README sends a reader: each command's help lists --log-format NAME and --relay-patterns FILE."""

    with pytest.raises(SystemExit):
        build_parser().parse_args([*command, "--help"])
    out = capsys.readouterr().out

    assert "--log-format NAME" in out
    assert "--relay-patterns FILE" in out


def test_two_generic_logs_with_one_first_record_and_other_bodies_are_refused_by_position_and_a_copy_under_another_name_is_one_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Generic logs often open with one settings or system line, so two sessions can share a key: within one scan the second log with other content is refused by its place and the first's ordinal, never merged; a byte-identical copy dedupes by uuid."""

    opening: dict[str, object] = {
        "type": "system",
        "timestamp": "2026-02-03T09:00:00.000Z",
        "text": "settings: example",
    }
    first = written(
        tmp_path / "root" / "proj",
        "a.jsonl",
        [
            opening,
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            reply("2026-02-03T10:00:05.000Z", "A draft."),
            user("2026-02-03T10:01:00.000Z", "Too long, halve it."),
        ],
    )
    written(
        tmp_path / "root" / "proj",
        "b.jsonl",
        [
            opening,
            user("2026-02-03T11:00:00.000Z", "Write the plan."),
            reply("2026-02-03T11:00:05.000Z", "A plan."),
            user("2026-02-03T11:01:00.000Z", "Too long, cut the plan."),
        ],
    )
    (tmp_path / "root" / "proj" / "c.jsonl").write_bytes(first.read_bytes())
    out = tmp_path / "out"

    err = scanned(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--log-format",
            "generic",
            "--out",
            str(out),
        ],
        capsys,
    )

    assert err.splitlines() == [
        "refused: gamma: folder 2 file 2: the session key of log 1 of the walk again, with other content",
        "scan: 3 logs, 2 reader turns, 1 hits, 1 phrase rows, 1 pairs, 1 logs refused, 0 lines refused",
    ]
    assert str(tmp_path) not in err
    assert "cut the plan" not in (out / "hits.tsv").read_text(encoding="utf-8")


def test_the_two_generic_readers_agree_on_a_null_type_a_null_text_block_the_line_break_join_and_the_split_reply(
    tmp_path: Path,
) -> None:
    """One rule for both readers, or the records and the pairs name different turns: a null type falls back to the role, a text block without text is no text, blocks join by one line break, and rows sharing a message id are one reply, in both."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            {
                "type": None,
                "role": "user",
                "timestamp": "2026-02-03T10:00:00.000Z",
                "content": ["Too long,", {"type": "text", "text": None}, "halve it."],
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "id": "m1",
                "content": ["Halved:"],
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:06.000Z",
                "id": "m1",
                "content": [{"type": "text", "text": "one line."}],
            },
            user("2026-02-03T10:01:00.000Z", "Thanks."),
        ],
    )

    turns = worker_turns(log, "generic")
    read = read_log(log, READERS["generic"])
    reader = reader_turns(read.lines, READERS["generic"])
    around = neighbours_of(read.lines, reader[0].index, READERS["generic"])

    assert [turn["text"] for turn in turns] == ["Too long,\nhalve it.", "Thanks."]
    assert turns[0]["ai_after"] == [{"kind": "text", "text": "Halved:\none line."}]
    assert [turn.text for turn in reader] == ["Too long,\nhalve it.", "Thanks."]
    assert around.after is not None and around.after.text == "Halved:\none line."
    assert len(read.lines) == 3
    assert read.refused == []


def test_the_scan_requires_a_zoned_timestamp_on_every_generic_row_it_reads_assistant_rows_included(
    tmp_path: Path,
) -> None:
    """The fold and the weeks read every kept row's time: an assistant row without a timestamp, or with a zoneless one, is refused at its line by position as a user row is."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            {"type": "assistant", "content": "No time here."},
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05",
                "content": "No zone here.",
            },
            reply("2026-02-03T10:00:06.000Z", "A draft."),
        ],
    )

    read = read_log(log, READERS["generic"])

    assert read.refused == [
        "2: assistant.timestamp: Field required",
        "3: assistant.timestamp: carries no time zone",
    ]
    assert len(read.lines) == 2


def test_a_generic_message_that_is_a_list_is_refused_by_both_readers_at_its_line(
    tmp_path: Path,
) -> None:
    """A message under its key that is neither text nor an object is outside the shape both readers parse: the scan refuses the row at its line by position, the worker the log at the same line by the field, neither reading it as wordless."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            {
                "role": "user",
                "timestamp": "2026-02-03T10:01:00.000Z",
                "message": ["Too long."],
            },
        ],
    )
    completed = subprocess.run(
        [*WORKER, "--log-format", "generic", "-"],
        input=json.dumps({"path": str(log)}) + "\n",
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    read = read_log(log, READERS["generic"])

    assert read.refused == [
        "2: user.message.GenericMessage: Input should be a valid dictionary or instance of GenericMessage"
    ]
    assert completed.returncode == 1
    assert (
        json.loads(completed.stderr)["error"]
        == "line 2: message is neither a string nor an object"
    )


def test_the_stand_in_worker_refuses_an_adapter_name_the_worker_refuses(
    tmp_path: Path,
) -> None:
    """The stand-in takes the worker's command line: a --log-format value outside the three adapters is a usage exit, 2, before any request, as the worker's own."""

    stand_in = PACKAGE / "tests" / "helpers" / "workers" / "sessions.mts"
    requests = tmp_path / "requests.jsonl"
    requests.write_text("", encoding="utf-8")

    completed = subprocess.run(
        [
            "bun",
            "--no-env-file",
            str(stand_in),
            "--log-format",
            "cursor",
            str(requests),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    assert (completed.returncode, completed.stdout) == (2, "")
    assert "--log-format" in completed.stderr
    assert "cursor" not in completed.stderr


def test_a_grown_copy_of_a_generic_log_is_a_version_of_its_session_in_the_scan_and_a_divergent_one_a_collision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Growth is a prefix by record bytes in order: a log opening with another's every line and going on is that session's later state, its new turns counted; one diverging after the shared first record is refused by the earlier log's ordinal."""

    rows: list[dict[str, object]] = [
        {
            "type": "system",
            "timestamp": "2026-02-03T09:00:00.000Z",
            "text": "settings: example",
        },
        user("2026-02-03T10:00:00.000Z", "Write the notes."),
        reply("2026-02-03T10:00:05.000Z", "A draft."),
        user("2026-02-03T10:01:00.000Z", "Too long, halve it."),
    ]
    written(tmp_path / "root" / "proj", "a.jsonl", rows)
    written(
        tmp_path / "root" / "proj",
        "b.jsonl",
        [
            *rows,
            reply("2026-02-03T10:01:05.000Z", "Halved."),
            user("2026-02-03T10:02:00.000Z", "Too long still."),
        ],
    )
    written(
        tmp_path / "root" / "proj",
        "c.jsonl",
        [*rows[:3], user("2026-02-03T10:01:00.000Z", "Too long, cut it.")],
    )
    out = tmp_path / "out"

    err = scanned(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--log-format",
            "generic",
            "--out",
            str(out),
        ],
        capsys,
    )

    assert err.splitlines() == [
        "refused: gamma: folder 2 file 3: the session key of log 1 of the walk again, with other content",
        "scan: 3 logs, 3 reader turns, 2 hits, 2 phrase rows, 2 pairs, 1 logs refused, 0 lines refused",
    ]
    assert "Too long still." in (out / "hits.tsv").read_text(encoding="utf-8")


def test_a_tool_block_without_a_name_is_refused_by_the_worker_at_its_line_and_block(
    tmp_path: Path,
) -> None:
    """A generic tool block whose name is null is outside the shape the adapter reads: the worker refuses the log at the line and the block's position, through its failure line, never a crash outside the refusal protocol."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "List the files."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "content": [
                    {"type": "text", "text": "Listing."},
                    {"type": "tool_use", "name": None},
                ],
            },
        ],
    )

    completed = subprocess.run(
        [*WORKER, "--log-format", "generic", "-"],
        input=json.dumps({"path": str(log)}) + "\n",
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    assert completed.returncode == 1
    assert (
        json.loads(completed.stderr)["error"]
        == "line 2: block 2: a tool block without a name"
    )


def test_a_null_message_id_is_an_absent_id_in_both_readers_and_a_model_beside_top_level_content_is_read(
    tmp_path: Path,
) -> None:
    """Two assistant rows with an explicit null id are two replies in the worker and two lines in the scan, as rows without an id are; and a reply spelled with content and model on the row names its model in the session's tail."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "id": None,
                "content": "First.",
                "model": "example-model",
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:06.000Z",
                "id": None,
                "content": "Second.",
                "model": "example-model",
            },
            user("2026-02-03T10:01:00.000Z", "Thanks."),
        ],
    )

    records = worker_records(log, "generic", tail=True)
    read = read_log(log, READERS["generic"])

    assert records[0]["ai_after"] == [
        {"kind": "text", "text": "First."},
        {"kind": "text", "text": "Second."},
    ]
    assert records[-1]["kind"] == "tail"
    assert records[-1]["model"] == "example-model"
    assert [line.text for line in read.lines if not isinstance(line, ReaderLine)] == [
        "First.",
        "Second.",
    ]


def test_a_split_reply_with_an_empty_part_or_a_tool_row_between_reads_the_same_in_both_readers(
    tmp_path: Path,
) -> None:
    """An empty part adds nothing to a split reply, and a tool row sharing the id closes the reply so the next part opens another, in the worker's blocks and the scan's lines alike."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "id": "m1",
                "content": "",
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:06.000Z",
                "id": "m1",
                "content": "Only part.",
            },
            user("2026-02-03T10:01:00.000Z", "Check it."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:01:05.000Z",
                "id": "m2",
                "content": "Checking.",
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:01:06.000Z",
                "id": "m2",
                "content": [{"type": "tool_use", "name": "ls", "input": {}}],
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:01:07.000Z",
                "id": "m2",
                "content": "Done.",
            },
            user("2026-02-03T10:02:00.000Z", "Thanks."),
        ],
    )

    turns = worker_turns(log, "generic")
    read = read_log(log, READERS["generic"])
    replies = [line.text for line in read.lines if not isinstance(line, ReaderLine)]

    assert turns[0]["ai_after"] == [{"kind": "text", "text": "Only part."}]
    assert turns[1]["ai_after"] == [
        {"kind": "text", "text": "Checking."},
        {"kind": "tools", "calls": [{"name": "ls", "arguments": {}}]},
        {"kind": "text", "text": "Done."},
    ]
    assert replies == ["Only part.", "Checking.", "Done."]


def test_a_generic_log_with_a_blank_first_line_keys_its_session_on_the_first_record_that_parses_in_the_scan_and_is_refused_whole_by_the_worker(
    tmp_path: Path,
) -> None:
    """The session key comes from the first record that parses, never a refused line: the scan refuses the blank first line at its number and keys the log on the second; the worker refuses the whole log, as any non-JSON line before the last."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            reply("2026-02-03T10:00:05.000Z", "A draft."),
        ],
    )
    log.write_bytes(b"\n" + log.read_bytes())
    completed = subprocess.run(
        [*WORKER, "--log-format", "generic", "-"],
        input=json.dumps({"path": str(log)}) + "\n",
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    read = read_log(log, READERS["generic"])

    assert read.refused == ["1: json_invalid"]
    assert read.key == generic_session_key(log.read_bytes().split(b"\n")[1])
    assert (completed.returncode, json.loads(completed.stderr)["error"]) == (
        1,
        "line 1 is not JSON",
    )


def test_the_scan_refuses_a_tool_block_without_a_name_at_its_position_as_the_worker_does(
    tmp_path: Path,
) -> None:
    """The control on the scan's side: a generic tool block whose name is null is refused at its line by the block's position, as the worker refuses it, neither reader passing it as a nameless call."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "List the files."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "content": [
                    {"type": "text", "text": "Listing."},
                    {"type": "tool_use", "name": None},
                ],
            },
        ],
    )

    read = read_log(log, READERS["generic"])

    assert read.refused == [
        "2: assistant.content: block 2 is a tool block without a name"
    ]
    assert len(read.lines) == 1


def test_a_row_of_text_tool_text_followed_by_a_row_sharing_its_id_reads_the_same_in_both_readers(
    tmp_path: Path,
) -> None:
    """One rule for both readers: a tool call closes the reply the parts before it form, and the parts after it open another, which the next row sharing the id joins; the worker's blocks and the scan's lines agree."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "List the files."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "id": "m1",
                "content": [
                    {"type": "text", "text": "before"},
                    {"type": "tool_use", "name": "ls", "input": {}},
                    {"type": "text", "text": "after"},
                ],
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:06.000Z",
                "id": "m1",
                "content": "more",
            },
            user("2026-02-03T10:01:00.000Z", "Thanks."),
        ],
    )

    turns = worker_turns(log, "generic")
    read = read_log(log, READERS["generic"])
    replies = [line.text for line in read.lines if not isinstance(line, ReaderLine)]

    assert turns[0]["ai_after"] == [
        {"kind": "text", "text": "before"},
        {"kind": "tools", "calls": [{"name": "ls", "arguments": {}}]},
        {"kind": "text", "text": "after\nmore"},
    ]
    assert replies == ["before", "after\nmore"]


def test_the_session_key_comes_from_the_first_row_that_parses_and_passes_each_readers_contract(
    tmp_path: Path,
) -> None:
    """A refused line never supplies the key: a first user row without a timestamp is refused by the scan, which keys the log on the next row that passes; the worker, whose contract takes a user row without a timestamp, keys on that first row."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            {"role": "user", "content": "Write the notes."},
            user("2026-02-03T10:01:00.000Z", "Too long, halve it."),
            reply("2026-02-03T10:01:05.000Z", "Halved."),
        ],
    )
    lines = log.read_bytes().split(b"\n")

    read = read_log(log, READERS["generic"])
    turns = worker_turns(log, "generic")

    assert read.refused == ["1: user.timestamp: Field required"]
    assert read.key == generic_session_key(lines[1])
    assert {turn["session_id"] for turn in turns} == {generic_session_key(lines[0])}


def test_a_tool_call_before_the_text_of_a_row_closes_the_open_reply_and_the_text_after_it_opens_another_in_both_readers(
    tmp_path: Path,
) -> None:
    """The worker's rule in the scan too: a tool call closes the reply open before it, in the row or an earlier row sharing the id, and the text after it opens a reply the next row sharing the id joins; the scan's part before the call has no text."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            user("2026-02-03T10:00:00.000Z", "List the files."),
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:05.000Z",
                "id": "m1",
                "content": [
                    {"type": "tool_use", "name": "ls", "input": {}},
                    {"type": "text", "text": "after"},
                ],
            },
            {
                "type": "assistant",
                "timestamp": "2026-02-03T10:00:06.000Z",
                "id": "m1",
                "content": "more",
            },
            user("2026-02-03T10:01:00.000Z", "Thanks."),
        ],
    )

    turns = worker_turns(log, "generic")
    read = read_log(log, READERS["generic"])
    replies = [line.text for line in read.lines if not isinstance(line, ReaderLine)]

    assert turns[0]["ai_after"] == [
        {"kind": "tools", "calls": [{"name": "ls", "arguments": {}}]},
        {"kind": "text", "text": "after\nmore"},
    ]
    assert replies == ["", "after\nmore"]


def test_two_logs_of_no_record_derive_no_key_and_never_collide(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log none of whose lines parses has no record and so no key: each line is refused at its place, the log is no session, and two such logs are never one key met twice."""

    (tmp_path / "root" / "proj").mkdir(parents=True)
    (tmp_path / "root" / "proj" / "a.jsonl").write_text(
        "not json\nnor this\n", encoding="utf-8"
    )
    (tmp_path / "root" / "proj" / "b.jsonl").write_text(
        "not json either\nnor this one\n", encoding="utf-8"
    )

    err = scanned(
        [
            "--root",
            f"gamma={tmp_path / 'root'}",
            "--words",
            str(WORDS),
            "--log-format",
            "generic",
            "--out",
            str(tmp_path / "out"),
        ],
        capsys,
    )

    assert err.splitlines() == [
        "refused: gamma: folder 2 file 1:1: json_invalid",
        "refused: gamma: folder 2 file 1:2: json_invalid",
        "refused: gamma: folder 2 file 2:1: json_invalid",
        "refused: gamma: folder 2 file 2:2: json_invalid",
        "scan: 2 logs, 0 reader turns, 0 hits, 0 phrase rows, 0 pairs, 0 logs refused, 4 lines refused",
    ]
    assert (
        read_log(tmp_path / "root" / "proj" / "a.jsonl", READERS["generic"]).key is None
    )


def test_a_generic_row_of_another_kind_passes_unread_whatever_its_content(
    tmp_path: Path,
) -> None:
    """The scan skips a row of another kind without holding its content to the rows' typing or the block rule, as the worker passes every row that is neither the user's nor the assistant's."""

    log = written(
        tmp_path / "root" / "proj",
        "notes.jsonl",
        [
            {"type": "system", "content": 123},
            {"type": "system", "content": [{"type": "tool_use", "name": None}]},
            user("2026-02-03T10:00:00.000Z", "Write the notes."),
            reply("2026-02-03T10:00:05.000Z", "A draft."),
        ],
    )

    read = read_log(log, READERS["generic"])

    assert read.refused == []
    assert len(read.lines) == 2


# The fixed spellings of a stamp, read beside the generated ones: the earlier holds, fourteen and fifteen fractional nines among
# them, which ajv-formats' own date-time read as a float and rounded past 59, and the 29th of February in a leap year and a
# common one, which the generated stamps pair with another field outside the grammar.
FIXED_STAMPS = [
    "2026-01-01T00:00:00.123Z",
    "2026-01-01T00:00:00+05:30",
    "2026-01-01T00:00:59." + "9" * 14 + "Z",
    "2026-01-01T00:00:59." + "9" * 15 + "Z",
    "2024-02-29T00:00:00Z",
    "2023-02-29T00:00:00Z",
    "2026-01-01t00:00:00z",
    "2026-01-01T23:59:60Z",
    "0000-01-01T00:00:00Z",
    "2026-02-30T00:00:00Z",
    "2026-01-01T24:00:00Z",
    "20260101T000000Z",
    "2026-W01-4T00:00:00Z",
    "2026-01-01T00:00:00,123Z",
    "2026-01-01 00:00:00Z",
    "2026-01-01T00:00:00+0000",
    "2026-01-01T00:00:00+00",
    "2026-01-01T00:00:00",
]

# The fixed spellings of an id, read beside the generated ones, no two of one id, since the worker reads a repeated id once.
FIXED_IDS = [
    "00000000-0000-4000-8000-00000000000A",
    "urn:uuid:00000000-0000-4000-8000-00000000000B",
    "{00000000-0000-4000-8000-00000000000a}",
    "000000000000400080000000000000a0",
    "the quick brown fox",
]

# The parts a generated stamp is put together from, each list holding what the contract admits and what it refuses: years at
# both bounds and past them, the 29th of leap and common Februaries and a 31st of April, a lowercase and a spaced
# separator, the 24th hour and the leap second, offsets at the bound and past it and without a colon.
YEARS = ["0000", "0001", "1999", "2000", "2023", "2024", "2026", "2100", "9999"]
MONTH_DAYS = [
    "01-01",
    "02-28",
    "02-29",
    "04-30",
    "04-31",
    "12-31",
    "13-01",
    "00-10",
    "06-00",
]
SEPARATORS = ["T", "T", "T", "t", " "]
TIMES = ["00:00:00", "23:59:59", "12:30:45", "24:00:00", "12:30:60", "12:60:00"]
OFFSETS = [
    "Z",
    "Z",
    "z",
    "+00:00",
    "-00:00",
    "+05:30",
    "+23:59",
    "-23:59",
    "+24:00",
    "+0530",
    "+05",
    "",
]

# How many stamps and ids a run generates, beside the fixed ones, from a seeded generator, so a run is the same on every machine.
GENERATED_STAMPS = 80
GENERATED_IDS = 40
SEED = 2026


def generated_stamps(rng: random.Random) -> list[str]:
    """GENERATED_STAMPS stamps put together from the parts, the fraction's length generated from 0 to 20, a comma for the point now and then."""

    stamps = []
    for _ in range(GENERATED_STAMPS):
        length = rng.randint(0, 20)
        point = rng.choice([".", ".", ".", ","])
        digits = "".join(rng.choice("0123456789") for _ in range(length))
        fraction = f"{point}{digits}" if length else ""
        stamps.append(
            rng.choice(YEARS)
            + "-"
            + rng.choice(MONTH_DAYS)
            + rng.choice(SEPARATORS)
            + rng.choice(TIMES)
            + fraction
            + rng.choice(OFFSETS)
        )

    return stamps


def generated_ids(rng: random.Random) -> list[str]:
    """GENERATED_IDS ids, each over a hex run of its own so no two normalize to one id: in every case, in braces, as a URN, bare, a digit short or long, a letter past f or a space put in."""

    ids = []
    for number in range(1, GENERATED_IDS + 1):
        run = f"{number:08x}" + "".join(
            rng.choice("0123456789abcdef") for _ in range(24)
        )
        plain = f"{run[:8]}-{run[8:12]}-{run[12:16]}-{run[16:20]}-{run[20:]}"
        spelled = rng.choice([plain, plain.upper(), plain[:18] + plain[18:].upper()])
        form = rng.choice(
            [
                "plain",
                "plain",
                "braces",
                "urn",
                "bare",
                "short",
                "long",
                "past f",
                "space",
            ]
        )
        if form == "braces":
            spelled = "{" + spelled + "}"
        elif form == "urn":
            spelled = rng.choice(["urn:uuid:", "URN:UUID:"]) + spelled
        elif form == "bare":
            spelled = spelled.replace("-", "")
        elif form == "short":
            spelled = spelled[:-1]
        elif form == "long":
            spelled = spelled + "0"
        elif form == "past f":
            spelled = spelled[:-1] + "g"
        elif form == "space":
            spelled = " " + spelled
        ids.append(spelled)

    return ids


def oracle(form: TypeAdapter[str], text: str) -> bool:
    """The contract's verdict on a text, read strictly: the one reading both runtimes are held to."""

    try:
        form.validate_python(text, strict=True)
    except ValidationError:
        return False

    return True


def verdicts_of(
    logs: Mapping[str, Path], log_format: str, folder: Path
) -> dict[str, dict[str, object]]:
    """The adapter's verdict on each named log, one process over them all, by name: `turns` for a log read, `refused` with the worker's words for one it refuses."""

    requests = folder / "requests.jsonl"
    requests.write_text(
        "".join(
            json.dumps({"name": name, "path": str(path)}) + "\n"
            for name, path in logs.items()
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [*VERDICTS, "--log-format", log_format, str(requests)],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )

    assert (completed.returncode, completed.stderr) == (0, "")
    verdicts = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [verdict["name"] for verdict in verdicts] == list(logs)

    return {verdict["name"]: verdict for verdict in verdicts}


# The key a user record's identity field is written under in its turn, None for a field the worker writes nowhere.
WRITTEN_AS = {
    "uuid": "uuid",
    "sessionId": "session_id",
    "parentUuid": None,
    "timestamp": "timestamp",
}

# The message of a record of each kind the spellings are planted on.
MESSAGES = {
    "user": {"role": "user", "content": "hi"},
    "assistant": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
}


def record_with(kind: str, field: str, spelling: str, number: int) -> str:
    """A claude-code record of `kind` carrying the spelling under `field`, its other identities sound and distinct per `number`."""

    sound = {
        "sessionId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "uuid": f"{number:08x}-0000-4000-8000-000000000000",
        "parentUuid": f"{number:08x}-0000-4000-8000-000000000001",
        "timestamp": "2026-01-01T00:00:00Z",
    }

    return json.dumps(
        {"type": kind, **sound, field: spelling, "message": MESSAGES[kind]}
    )


@pytest.mark.parametrize(
    ("kind", "field", "fixed", "generated"),
    [
        ("user", "timestamp", FIXED_STAMPS, generated_stamps),
        ("user", "uuid", FIXED_IDS, generated_ids),
        ("user", "sessionId", FIXED_IDS, generated_ids),
        ("user", "parentUuid", FIXED_IDS, generated_ids),
        ("assistant", "uuid", FIXED_IDS, generated_ids),
        ("assistant", "sessionId", FIXED_IDS, generated_ids),
        ("assistant", "parentUuid", FIXED_IDS, generated_ids),
    ],
    ids=[
        "stamps",
        "ids",
        "session ids",
        "parent ids",
        "assistant ids",
        "assistant session ids",
        "assistant parent ids",
    ],
)
def test_the_worker_and_the_contract_decide_alike_over_generated_spellings(
    kind: str,
    field: str,
    fixed: list[str],
    generated: Callable[[random.Random], list[str]],
    tmp_path: Path,
) -> None:
    """Over the fixed and the generated spellings, the worker reads a record exactly when the contract admits its text, an assistant record's identity as a user record's, and refuses the log by position otherwise, so the two runtimes decide alike.

    No record the worker writes is one the audit refuses, and no log the contract takes is lost.
    The contract's reading is the oracle: both runtimes decide by the schema's pattern, the
    contract's grammar, and the calendar behind it, which the worker reads on the date part
    alone, never as a float; the worker's one normalization, the lowercase id without the URN
    prefix, is uuid_text's text, held here to what the worker writes of a user record. Each
    spelling is one log of one record, every log read by one run of the worker's adapter and its
    verdict asserted by the spelling; an id is refused by its line and field before any turn, a
    stamp by the turn it would be.
    """

    spellings = [*fixed, *generated(random.Random(SEED))]
    form = TypeAdapter(Timestamp if field == "timestamp" else HarnessSessionId)
    read = str if field == "timestamp" else uuid_text
    admitted = {spelling: oracle(form, read(spelling)) for spelling in spellings}
    assert set(admitted.values()) == {True, False}
    logs = {}
    for number, spelling in enumerate(spellings):
        log = tmp_path / f"{number}.jsonl"
        log.write_text(
            record_with(kind, field, spelling, number) + "\n", encoding="utf-8"
        )
        logs[spelling] = log

    verdicts = verdicts_of(logs, "claude-code", tmp_path)

    written = WRITTEN_AS[field]
    place = (
        "turn 0 of session 1"
        if field == "timestamp"
        else f"line 1: {field} is not a uuid"
    )
    for spelling, admits in admitted.items():
        verdict = verdicts[spelling]
        if not admits:
            refused = str(verdict.get("refused"))
            assert "turns" not in verdict, (
                f"the worker admitted a refused spelling: {spelling!r}"
            )
            assert place in refused and spelling not in refused
            continue

        assert "refused" not in verdict, (
            f"the worker refused an admitted spelling: {spelling!r}: {verdict['refused']}"
        )
        turns = verdict["turns"]
        assert isinstance(turns, list)
        if kind == "assistant":
            assert turns == []
        elif written is None:
            assert len(turns) == 1
        else:
            assert [turn[written] for turn in turns] == [read(spelling)]
        for turn in turns:
            validated(turn, Turn)


def test_the_verdicts_helper_refuses_a_log_it_cannot_read_by_kind_and_answers_the_logs_after_it(
    tmp_path: Path,
) -> None:
    """The one-process reader behind the spellings test refuses a log it cannot read as the worker does, by the OS error's kind and never the path, and goes on to the next request, so an unreadable log costs one verdict and not the run's."""

    missing = tmp_path / "missing.jsonl"
    present = tmp_path / "present.jsonl"
    uuid = "0000000a-0000-4000-8000-000000000000"
    present.write_text(record_with("user", "uuid", uuid, 1) + "\n", encoding="utf-8")

    verdicts = verdicts_of({"gone": missing, "there": present}, "claude-code", tmp_path)

    assert verdicts["gone"] == {
        "name": "gone",
        "refused": "cannot read the log: No such file or directory",
    }
    turns = verdicts["there"]["turns"]
    assert isinstance(turns, list)
    assert [turn["uuid"] for turn in turns] == [uuid]
