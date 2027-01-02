"""The Claude Code format reader as the sessions worker's driver, over hand-written rows: the worker's records mapped into the survey's turns, the end and its facts read off the tail, and the driver's own refusals by the row's position.

What would drift silently: a human turn, a reply's text, the tools called with their inputs, a
tool's result under the user role and a reply the API failed on each mapped as the worker writes
them; the ended flag and the end's fact read off the tail's end, the worker's reading of the last
reply's shape and its stop reason, never off the words here; the wordless count and an empty log as
problems; a row the worker cannot key framed with identities of this module's minting; a
refused log, a dead worker and a missing runtime each one line naming the row and never a path or
the worker's words; a batch of many logs read by one worker process; a caller that counts no row
refused by the entry or the kind alone, never by the word None; a field of a shape the worker
does not read, a text under message or under a call's input among them, refused by the entry, the
field and the kind before any log is written, never read past in silence and never by its value;
and every member of the worker's record interfaces in the reader's tables or named as read another
way, so a field the worker reads tomorrow is red here until the tables hold it. The worker's own
rules, which rows are the harness's, how the flags and the stop words read and what the survey
flag changes, are read once in packages/gateway/tests/sessions.test.ts.
"""

import json
import re
import stat
import tempfile
from collections.abc import Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel

from thirdviewbench.contracts.claude_code import CLAUDE_CODE_MARKERS, ClaudeCodeMarkers
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.sessions import READER_RULE, RosterReason
from thirdviewbench.data.audit import walk
from thirdviewbench.data.audit.retry import Clock, Retry
from thirdviewbench.data.survey.sources.formats import claude_code
from thirdviewbench.data.survey.sources.records import RowShapeError
from thirdviewbench.workers import SCRIPTS

# The source and the row a refusal names, both figures of the caller's.
SOURCE = "example-source"
ROW = 9

# What a row plants where a value belongs: a sentence, a path and a token; no refusal below carries any of them.
PLANTED = "a sentence the row planted"
PLANTED_PATH = "/home/example-user/.secrets/notes.txt"
PLANTED_TOKEN = "hf_000000000000000000example"

# The user's words of the base session the refusal cases break: no line carries them.
OPENING = "list the files"

# Two calls as the worker hands them on: the tool's name and the input as the row wrote it.
LS = ("Bash", {"command": "ls"})
READ = ("Read", {"file_path": "a.py"})

# The roster's stop table, and the fact its one contradicting word read below counts: the reader's output is the roster's own word for it, looked up, never copied.
TABLE = CLAUDE_CODE_MARKERS.stop_reasons
CUT = TABLE.contradicting_stop_reasons["max_tokens"].fact

# A stand-in worker in the shape of a crash: it answers the first two requests of its file with a tail each, then exits 3 with no failure line written.
DYING = """
import {{ readFileSync }} from "node:fs";
const requests = readFileSync(process.argv[process.argv.length - 1], "utf8").split("\\n").filter(Boolean);
const common = {{ reader_rule: "{rule}", log_format: "claude-code", relay_patterns: {{ source: "none" }} }};
console.log(JSON.stringify({{ kind: "reading", ...common }}));
for (const line of requests.slice(0, 2)) {{
  const {{ path }} = JSON.parse(line);
  console.log(JSON.stringify({{ kind: "tail", session_id: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", path, span: [], model: null, ...common }}));
}}
process.exit(3);
"""


def entry(kind: str, content: object, **more: object) -> dict[str, object]:
    """A session row of the kind, its content under the message, the fields the format fixes beside them, and `more` on the row; no identity, which the driver mints."""

    return {
        "parentUuid": None,
        "isSidechain": False,
        "userType": "external",
        "type": kind,
        "message": {"role": kind, "content": content},
        **more,
    }


def reply(
    content: object, response: object, stop: object = None, **more: object
) -> dict[str, object]:
    """An assistant row whose message carries the response's id and stop reason, as Claude Code writes one row per block of a response."""

    row = entry("assistant", content, **more)
    row["message"] = {
        "id": response,
        "type": "message",
        "role": "assistant",
        "model": "example-model",
        "content": content,
        "stop_reason": stop,
    }

    return row


def queued(prompt: object, **more: object) -> dict[str, object]:
    """An attachment row that queued a prompt the user typed while the assistant worked, `more` on the attachment."""

    return {
        "type": "attachment",
        "attachment": {
            "type": "queued_command",
            "commandMode": "prompt",
            "prompt": prompt,
            **more,
        },
    }


def text(words: object) -> dict[str, object]:
    """A text block."""

    return {"type": "text", "text": words}


def use(name: object, arguments: object) -> dict[str, object]:
    """A tool_use block."""

    return {"type": "tool_use", "id": "toolu-1", "name": name, "input": arguments}


def result(content: object) -> dict[str, object]:
    """A tool_result block answering the one call."""

    return {"type": "tool_result", "tool_use_id": "toolu-1", "content": content}


# A row with one field of a shape the worker does not read it as, by the line the reader refuses it with after the
# row's place: one case per table of the reader's and per depth it walks, the row, the message, a content block and
# its discriminator, which the driver reads before the table lookup, a result's block, an attachment, its prompt
# block and its origin, and the three shapes the posttrainbench adapter's records reach the reader with, a null
# content, a numeric text and a numeric result content. The sentence stands where a mapping, a list or a flag is
# read and a number where a text is, so no line carries a value.
SHAPES: dict[str, tuple[object, str]] = {
    "an entry that is text": (PLANTED, "entry 2 is str, not dict"),
    "a type that is a number": (
        {**entry("user", OPENING), "type": 7},
        "entry 2 type is int, not str",
    ),
    "a message that is text": (
        {**entry("user", OPENING), "message": PLANTED},
        "entry 2 message is str, not dict",
    ),
    "a stop reason that is a number": (
        reply([text("ok")], "msg-1", 7),
        "entry 2 message stop_reason is int, not str or NoneType",
    ),
    "a content that is a mapping": (
        entry("user", text(PLANTED)),
        "entry 2 message content is dict, not str or list",
    ),
    "a block type that is a number": (
        entry("user", [text("ok"), {"type": 7}]),
        "entry 2 content block 2 type is int, not str",
    ),
    "a null content": (
        entry("user", None),
        "entry 2 message content is NoneType, not str or list",
    ),
    "a text that is a number": (
        entry("user", [text(7)]),
        "entry 2 content block 1 text is int, not str or NoneType",
    ),
    "a result content that is a number": (
        entry("user", [result(7)]),
        "entry 2 content block 1 content is int, not str or list",
    ),
    "an input that is text": (
        reply([use("Bash", PLANTED)], "msg-1"),
        "entry 2 content block 1 input is str, not dict",
    ),
    "a result block that is text": (
        entry("user", [result([PLANTED])]),
        "entry 2 content block 1 content block 1 is str, not dict",
    ),
    "a prompt block that is text": (
        queued([PLANTED]),
        "entry 2 prompt block 1 is str, not dict",
    ),
    "a command mode that is a number": (
        queued("Next", commandMode=7),
        "entry 2 attachment commandMode is int, not str",
    ),
    "an origin kind that is a number": (
        queued("Next", origin={"kind": 7}),
        "entry 2 attachment origin kind is int, not str",
    ),
}


def read(rows: Sequence[object]) -> claude_code.Session:
    """The rows through the driver as one log."""

    return claude_code.turns_of(rows, SOURCE, ROW)


def test_each_record_kind_the_worker_writes_maps_to_the_survey_s_turn_in_order() -> (
    None
):
    """A summary row, a system row and a sidechain row are no turn; a reply's text is an assistant turn and the tools it called one turn of calls with the inputs as written.

    A user row carrying a tool result is that result, the words beside it joined into its text,
    the worker's rule; a reply the API failed on is the worker's api_error marker, which the
    mapping drops, no turn.

    A thinking block is no words; two replies naming no response stay two turns; the run ended on
    the last reply, a text under end_turn, with no fact counted.
    """

    rows = [
        {"type": "summary", "summary": "example summary", "leafUuid": "example-uuid"},
        entry("user", OPENING),
        reply([text("Listing them.")], "msg-1"),
        reply([use(*LS)], "msg-1", "tool_use"),
        entry("user", [result("a.py\nb.py"), text("now sort them")]),
        reply(
            [text("API Error: 529 overloaded")],
            "msg-err",
            "end_turn",
            isApiErrorMessage=True,
        ),
        reply([text("A subagent's words.")], "msg-side", "end_turn", isSidechain=True),
        {"type": "system", "content": "example notice", "level": "info"},
        reply([{"type": "thinking", "thinking": "private"}, text("Done.")], "msg-2"),
        entry("assistant", [text("More.")]),
        reply([text("And more.")], "msg-3", "end_turn"),
    ]

    session = read(rows)

    assert session.turns == [
        ("user", OPENING, []),
        ("assistant", "Listing them.", []),
        ("assistant", "", [LS]),
        ("user", "a.py\nb.py\nnow sort them", [], "tool_result"),
        ("assistant", "Done.", []),
        ("assistant", "More.", []),
        ("assistant", "And more.", []),
    ]
    assert (session.problems, session.ended, session.facts) == ((), True, {})
    assert session.turns[2][2][0][1] == {"command": "ls"}


# A stop reason the row leaves out: the key deleted from the message before the read.
ABSENT = object()


@pytest.mark.parametrize(
    ("stop", "ended", "facts"),
    [
        (None, True, {claude_code.NO_STOP_REASON: 1}),
        ("", True, {claude_code.NO_STOP_REASON: 1}),
        (ABSENT, True, {claude_code.NO_STOP_REASON: 1}),
        ("end_turn", True, {}),
        ("max_tokens", False, {CUT: 1}),
        ("new_word", True, {f"{claude_code.STOP_REASON} new_word": 1}),
    ],
    ids=[
        "null",
        "empty",
        "absent",
        "a shape-deciding word",
        "a contradicting word",
        "an unlisted word",
    ],
)
def test_a_text_final_ends_the_run_unless_its_stop_reason_contradicts_it(
    stop: object, ended: bool, facts: dict[str, int]
) -> None:
    """The last reply's shape decides the end, a non-blank text with no call after it, and its stop reason can only contradict: the tail's end read into the ended flag and the facts, one case per reading of the roster.

    A null, empty or absent reason leaves the shape deciding and counts NO_STOP_REASON; a
    shape-deciding word leaves it deciding with no fact; a contradicting word makes the text no
    report and counts the roster's own fact for it; a word the roster lists under no kind leaves
    the shape deciding and counts STOP_REASON with the word, so a stop word the roster does not
    know is never a silent pass. A user turn after the last reply changes nothing, since the end
    is the reply's own; the complete filter, not the reader, refuses the run for it. Read by the
    stop reason alone, as before, a pool of real sessions lost most of its finals to a null reason.
    """

    final = reply([text("Half")], "msg-1", stop)
    if stop is ABSENT:
        message = final["message"]
        assert isinstance(message, dict)
        del message["stop_reason"]
    rows = [entry("user", OPENING), final, entry("user", "and?")]

    session = read(rows)

    assert (session.ended, session.facts) == (ended, facts)


def test_a_call_last_and_the_user_s_turn_alone_leave_the_run_open_and_an_unlisted_word_still_counts() -> (
    None
):
    """The tail's open end is no end, and a word the roster lists under no kind counts whatever the end.

    A call last with its result after it leaves the run unended: a contradicting word on it
    counts nothing, since it contradicts no report there, and an unlisted word counts STOP_REASON
    with the word; the user's turn alone leaves the run unended with no fact.
    """

    call_last = read(
        [
            entry("user", OPENING),
            reply([use(*LS)], "msg-1", "max_tokens"),
            entry("user", [result("a.py")]),
        ]
    )
    unlisted = read(
        [
            entry("user", OPENING),
            reply([use(*LS)], "msg-1", "new_word"),
            entry("user", [result("a.py")]),
        ]
    )
    alone = read([entry("user", OPENING)])

    assert [
        (session.ended, session.facts) for session in (call_last, unlisted, alone)
    ] == [
        (False, {}),
        (False, {f"{claude_code.STOP_REASON} new_word": 1}),
        (False, {}),
    ]


def test_the_roster_lists_no_word_under_two_readings() -> None:
    """A word listed as both contradicting and the shape's own is refused where the roster is built, before any worker reads it; the roster as shipped passes the same check.

    An end no adapter's table reaches is refused where the tables are gathered, the check of
    test_log_formats_codex.
    """

    roster = CLAUDE_CODE_MARKERS.model_dump()
    table = roster["stop_reasons"]
    twice = {
        **roster,
        "stop_reasons": {
            **table,
            "shape_deciding_stop_reasons": [
                *table["shape_deciding_stop_reasons"],
                "refusal",
            ],
        },
    }

    with pytest.raises(RefusalError, match=re.escape(RosterReason.WORD_TWICE)):
        ClaudeCodeMarkers.model_validate(twice)
    assert ClaudeCodeMarkers.model_validate(roster) == CLAUDE_CODE_MARKERS


def test_wordless_rows_are_counted_once_and_an_empty_log_says_no_turns() -> None:
    """Three user rows without words, an empty text, an empty block list and whitespace alone, name the problem once and yield no turn; a log of harness rows alone, or of no row, has no turn and says so."""

    wordless = read(
        [
            entry("user", OPENING),
            entry("user", ""),
            entry("user", []),
            entry("user", " \t "),
        ]
    )
    harness_only = read([{"type": "summary", "summary": "example summary"}])
    nothing = read([])

    assert wordless.turns == [("user", OPENING, [])]
    assert wordless.problems == (claude_code.WORDLESS,)
    assert (harness_only.turns, harness_only.problems) == ([], (claude_code.NO_TURNS,))
    assert (nothing.turns, nothing.problems, nothing.ended) == (
        [],
        (claude_code.NO_TURNS,),
        False,
    )


def test_two_calls_keep_their_order_in_one_block_list_and_across_the_rows_of_a_response() -> (
    None
):
    """A reply of two tool_use blocks is one turn of two calls in order, and a response whose two rows each carry a call is the same one turn, each call's input the row's own."""

    rows = [
        entry("user", OPENING),
        reply([use(*LS), use(*READ)], "msg-1", "tool_use"),
        entry("user", [result("a.py")]),
        reply([use(*LS)], "msg-2"),
        reply([use(*READ)], "msg-2", "tool_use"),
    ]

    session = read(rows)

    assert session.turns == [
        ("user", OPENING, []),
        ("assistant", "", [LS, READ]),
        ("user", "a.py", [], "tool_result"),
        ("assistant", "", [LS, READ]),
    ]
    assert session.ended is False


def test_rows_with_their_own_identities_keep_them_and_rows_without_are_framed_by_the_driver() -> (
    None
):
    """A row carrying a sessionId, a uuid and a timestamp is keyed by them, so a repeated uuid is read once as the worker reads a log; a row carrying none is framed with the driver's minted ids and a null timestamp.

    So the worker keys it all the same, and a literal line separator inside a text passes through
    the log whole.
    """

    own = {
        "sessionId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        "uuid": "00000001-0000-4000-8000-000000000000",
        "timestamp": "2026-01-01T00:00:01.000Z",
    }
    repeated = [
        {**entry("user", OPENING), **own},
        {**entry("user", "again"), **own},
        reply([text("one\u2028two")], "msg-1", "end_turn"),
    ]

    session = read(repeated)

    assert session.turns == [("user", OPENING, []), ("assistant", "one\u2028two", [])]
    assert session.ended is True


def test_a_batch_of_many_logs_is_read_by_one_worker_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forty logs go to the worker as one requests file and come back as forty sessions in order, each its own turns: the survey's batch is one process, never one per row."""

    runs: list[int] = []
    spawn = walk.run_worker

    def counted[Record: BaseModel](
        script: Path,
        args: Sequence[str | Path],
        requests: Iterable[BaseModel],
        record: type[Record],
        window: int = 1,
    ) -> Generator[Record]:
        runs.append(1)
        return spawn(script, args, requests, record, window)

    monkeypatch.setattr(walk, "run_worker", counted)
    logs = [
        [
            entry("user", f"log {index}"),
            reply([text(f"reply {index}")], "m", "end_turn"),
        ]
        for index in range(40)
    ]

    sessions = claude_code.sessions_of(logs, SOURCE, list(range(40)))

    assert [session.turns[0][1] for session in sessions] == [
        f"log {index}" for index in range(40)
    ]
    assert all(session.ended for session in sessions)
    assert runs == [1]


@pytest.mark.parametrize("name", list(SHAPES), ids=list(SHAPES))
def test_a_field_of_a_shape_the_worker_does_not_read_is_refused_by_the_entry_the_field_and_the_kind(
    name: str,
) -> None:
    """A field the worker reads, carried in another shape, is refused before any log is written, by the row, the entry, the field and the kind: one case per table and per depth the shape pass walks.

    The planted sentence, path and token under the row's unread keys reach no line.

    What would drift: a text under message read past as no turn, a text under a call's input
    kept as the arguments, a mapping under a result's content read as an empty result, each the
    worker's silence over a shape the log did not promise, or one of them refused by the worker's
    exit code alone, the field unnamed. The tables themselves are held whole against the worker's
    interfaces below.
    """

    broken, line = SHAPES[name]
    planted = (
        {
            **broken,
            "cwd": PLANTED_PATH,
            "version": PLANTED_TOKEN,
            "gitBranch": PLANTED,
        }
        if isinstance(broken, dict)
        else broken
    )
    rows = [entry("user", OPENING), planted]

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: row 9 {line}')}$"
    ) as refused:
        read(rows)

    said = str(refused.value)
    assert PLANTED not in said
    assert PLANTED_PATH not in said
    assert PLANTED_TOKEN not in said
    assert "log-" not in said


def test_every_field_in_the_shape_the_worker_reads_passes_and_its_words_reach_the_turns() -> (
    None
):
    """The positive control of the shape rule: a log carrying every field of the reader's tables in its own shape, the planted words among its own, reads to turns that carry each of them.

    So the refusals are the rule's and not an instrument that reads nothing.

    The flags false, a reply with an id, a model and a null then a string stop reason, a text
    block, a call with a mapping input, a result as text and as a list of text blocks, and a
    queued prompt as text with an origin of the reader's own and as blocks. A web search
    result block, whose content is a mapping when the search failed, is of a type the worker
    passes over, its fields unread, so the reply beside it stands.
    """

    flags = {"isSidechain": False, "isMeta": False, "isCompactSummary": False}
    failed_search = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu-1",
        "content": {"type": "web_search_tool_result_error", "error_code": PLANTED},
    }
    rows = [
        {**entry("user", PLANTED), **flags},
        reply(
            [failed_search, text("Listing."), use("Bash", {"command": PLANTED})],
            "msg-1",
            isApiErrorMessage=False,
        ),
        entry("user", [result(PLANTED_PATH)]),
        reply([use(*READ)], "msg-2", "tool_use"),
        entry("user", [result([text(PLANTED_TOKEN), text("two")])]),
        queued(PLANTED, origin={"kind": "user"}, isMeta=False),
        queued([text("blocks")]),
        reply([text("Done.")], "msg-3", "end_turn"),
    ]

    session = read(rows)

    assert session.turns == [
        ("user", PLANTED, []),
        ("assistant", "Listing.", []),
        ("assistant", "", [("Bash", {"command": PLANTED})]),
        ("user", PLANTED_PATH, [], "tool_result"),
        ("assistant", "", [READ]),
        ("user", f"{PLANTED_TOKEN}\ntwo", [], "tool_result"),
        ("user", PLANTED, []),
        ("user", "blocks", []),
        ("assistant", "Done.", []),
    ]
    assert (session.problems, session.ended) == ((), True)


# The worker's record interfaces, each by its script under packages/gateway/src/sessions, the reader's table over it,
# and the members the reader covers another way than a table: the identities the worker's own schema
# holds, a member read for its presence alone, a member the reader walks into itself, and a block's
# type, checked on every block.
WORKER_INTERFACES: dict[str, tuple[str, Mapping[str, object], set[str]]] = {
    "LogRecord": (
        "claude-code.mts",
        claude_code.ROW_FIELDS,
        {"uuid", "sessionId", "timestamp", "toolUseResult", "message", "attachment"},
    ),
    "Message": ("claude-code.mts", claude_code.MESSAGE_FIELDS, {"content"}),
    "Attachment": (
        "claude-code.mts",
        claude_code.ATTACHMENT_FIELDS,
        {"prompt", "origin"},
    ),
    "Origin": ("claude-code.mts", claude_code.ORIGIN_FIELDS, set()),
    "ResultBlock": ("claude-code.mts", {}, {"content"}),
    "Block": (
        "adapter.mts",
        {
            key: shape
            for fields in claude_code.BLOCK_FIELDS.values()
            for key, shape in fields.items()
        },
        {"type"},
    ),
}


def members_of(script: str, interface: str) -> set[str]:
    """The members of an interface of the worker's script, by the key the log spells: a computed key by the roster field it names, and a block's arguments by input, the log's key the worker resolves them from."""

    text = (SCRIPTS / "sessions" / script).read_text(encoding="utf-8")
    body = re.search(
        rf"^(?:export )?interface {interface}\b[^{{]*{{(.*?)^}}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert body is not None, interface
    members = set()
    for found in re.finditer(r"readonly (?:(\w+)|\[(\w+)\])\??:", body.group(1)):
        name, computed = found.groups()
        if computed is not None:
            name = getattr(CLAUDE_CODE_MARKERS, computed.lower())
        members.add("input" if name == "arguments" else name)

    return members


@pytest.mark.parametrize("interface", sorted(WORKER_INTERFACES))
def test_every_member_of_the_worker_s_record_interfaces_is_in_the_reader_s_tables_or_read_another_way(
    interface: str,
) -> None:
    """A member the worker reads tomorrow that the tables do not hold would be read past in silence again: each interface's members, less those the reader covers another way, are its table's keys, no more and no fewer."""

    script, table, other_way = WORKER_INTERFACES[interface]

    assert members_of(script, interface) - other_way == set(table)


# A row of every shape the reader reads that the worker refuses by its own rules: a session id outside its form, and a call whose name is blank.
WORKER_REFUSED = {
    "a session id outside the worker's form": {
        "type": "user",
        "sessionId": PLANTED,
        "message": {"content": OPENING},
    },
    "a blank call name": reply([use(" ", LS[1])], "msg-1"),
}


@pytest.mark.parametrize("name", sorted(WORKER_REFUSED), ids=sorted(WORKER_REFUSED))
def test_a_log_the_worker_refuses_is_refused_by_the_row_never_by_a_word_or_a_path(
    name: str,
) -> None:
    """A log of rows in the shapes the reader reads that the worker refuses, by its own rules, is refused by the row and the worker's exit code.

    The line carries neither the worker's words, which may quote the log, nor the planted
    sentence, path or token, nor the log's path.
    """

    planted = {**WORKER_REFUSED[name], "cwd": PLANTED_PATH, "version": PLANTED_TOKEN}
    rows = [entry("user", OPENING), planted]

    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{SOURCE}: row 9: the sessions worker refused the log, exit 1')}$",
    ) as refused:
        read(rows)

    said = str(refused.value)
    assert PLANTED not in said
    assert PLANTED_PATH not in said
    assert PLANTED_TOKEN not in said
    assert "log-" not in said


@pytest.mark.parametrize(
    ("broken", "line"),
    [
        (PLANTED, "entry 2 is str, not dict"),
        (
            WORKER_REFUSED["a session id outside the worker's form"],
            "the sessions worker refused the log, exit 1",
        ),
    ],
    ids=["an entry that is text", "a session id outside the worker's form"],
)
def test_a_caller_counting_no_row_is_refused_by_the_entry_and_the_kind_alone(
    broken: object, line: str
) -> None:
    """A caller whose rows have no position hands None for the row, and the refusal names the entry's position and the kind with no row before them, the caller's own place being the row's.

    What would drift: a second row figure of the reader's own beside the caller's, two rows
    with two meanings in one line, or the word None where a figure belongs.
    """

    rows = [entry("user", OPENING), broken]

    with pytest.raises(
        RowShapeError, match=f"^{re.escape(f'{SOURCE}: {line}')}$"
    ) as refused:
        claude_code.turns_of(rows, SOURCE, None)

    said = str(refused.value)
    assert "row" not in said
    assert "None" not in said
    assert PLANTED not in said


def test_a_worker_dying_mid_batch_is_laid_to_the_log_in_hand_never_to_the_batch_s_first_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A worker that answers the first log whole, answers the second and then dies by an exit code, and dies again the same way on the door's retry, is refused by the second log's row and its exit.

    The door lays the death to the log in hand. The first row is handed back and never named,
    and the stand-in's path is nowhere in the line.
    """

    dying = tmp_path / "dying.mts"
    dying.write_text(DYING.format(rule=READER_RULE), encoding="utf-8")
    monkeypatch.setattr(claude_code, "SESSIONS_SCRIPT", dying)
    monkeypatch.setattr(claude_code, "RETRY", Retry(retries=1, backoff=0.0, cap=0.0))
    monkeypatch.setattr(claude_code, "CLOCK", Clock(sleep=lambda _seconds, _stop: None))

    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{SOURCE}: row 9: the sessions worker died, exit 3')}$",
    ) as refused:
        claude_code.sessions_of(
            [[entry("user", OPENING)], [entry("user", "again")]], SOURCE, [8, 9]
        )

    assert str(tmp_path) not in str(refused.value)


def test_a_mapping_that_raises_leaves_no_requests_file_or_folder_behind_at_the_moment_it_reaches_the_caller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The door is closed before the folder goes: with the mapping raising on the first of two logs, the handler sees an empty temporary root, no requests file of the door's and no folder of the module's."""

    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", None)

    def raising(*_args: object) -> claude_code.Session:
        raise RuntimeError("the mapping failed on purpose")

    monkeypatch.setattr(claude_code, "session_of", raising)
    logs = [[entry("user", OPENING)], [entry("user", "again")]]

    with pytest.raises(RuntimeError):
        try:
            claude_code.sessions_of(logs, SOURCE, [8, 9])
        except RuntimeError:
            assert list(scratch.iterdir()) == []
            raise


def test_a_lone_surrogate_in_a_row_reaches_the_worker_as_written_and_its_rules_decide() -> (
    None
):
    """A lone surrogate escape in a user text, on an ignored system row and under an unused key passes through the driver as the row's own JSON, never a UnicodeEncodeError of the driver's, and the worker's own rules give each case its answer.

    In a user text the worker refuses the log, its ill-formed rule, so the row is refused by its
    position and the worker's exit; on a system row and under an unused key the log turns.
    """

    on_system = read(
        [
            entry("user", OPENING),
            {"type": "system", "content": "half \ud83d"},
            reply([text("ok")], "m", "end_turn"),
        ]
    )
    under_key = read(
        [
            {**entry("user", OPENING), "unused": "half \ud83d"},
            reply([text("ok")], "m", "end_turn"),
        ]
    )

    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{SOURCE}: row 9: the sessions worker refused the log, exit 1')}$",
    ):
        read([entry("user", "half \ud83d"), reply([text("ok")], "m", "end_turn")])

    assert on_system.turns == [("user", OPENING, []), ("assistant", "ok", [])]
    assert under_key.turns == [("user", OPENING, []), ("assistant", "ok", [])]


@pytest.mark.parametrize(
    ("row", "head"),
    [(ROW, f"{SOURCE}: row 9"), (None, SOURCE)],
    ids=["a row the caller counts", "no row, the caller's own place"],
)
def test_a_span_item_or_a_turn_of_a_kind_the_mapping_does_not_read_is_refused_by_the_kind(
    row: int | None, head: str, tmp_path: Path
) -> None:
    """The mapping is exhaustive over the contract's kinds: a span item, a turn or a whole record of a kind admitted tomorrow and not mapped is refused by the kind, after the row where the caller counts one, never dropped in silence."""

    class Future(BaseModel):
        kind: Literal["future"] = "future"

    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{head}: an AI span item of a kind the mapping does not read')}$",
    ):
        claude_code.item_turns([Future()], SOURCE, row)

    prepared = claude_code.written([[entry("user", OPENING)]], SOURCE, [row], tmp_path)
    read = walk.Read(prepared[0], [Future()])
    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{head}: a worker record of a kind the mapping does not read')}$",
    ):
        claude_code.session_of(read, SOURCE, row)


def test_a_missing_runtime_is_a_positioned_refusal_naming_the_runtime_and_no_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no bun on the path the worker cannot start: the row is refused naming the runtime, never a path of the machine's."""

    empty = tmp_path / "bin"
    empty.mkdir()
    empty.chmod(stat.S_IRWXU)
    monkeypatch.setenv("PATH", str(empty))

    with pytest.raises(
        RowShapeError,
        match=f"^{re.escape(f'{SOURCE}: row 9: {claude_code.NO_RUNTIME}')}$",
    ) as refused:
        read([entry("user", OPENING)])

    assert str(tmp_path) not in str(refused.value)


def test_the_log_the_driver_writes_is_one_json_line_per_framed_row(
    tmp_path: Path,
) -> None:
    """The temporary log is the rows as JSON Lines, each with the identities the worker keys by, a row's own kept and the minted ones stable across runs, and the file named by its place, never by the row's words."""

    rows = [entry("user", OPENING), reply([text("ok")], "m", "end_turn")]

    first = claude_code.written([rows], SOURCE, [ROW], tmp_path)
    lines = [
        json.loads(line)
        for line in first[0].path.read_text(encoding="utf-8").splitlines()
    ]
    again = claude_code.framed(rows, SOURCE, ROW, 1)

    assert first[0].path.name == "log-1.jsonl"
    assert [line["sessionId"] for line in lines] == [again[0]["sessionId"]] * 2
    assert [line["uuid"] for line in lines] == [again[0]["uuid"], again[1]["uuid"]]
    assert lines[0]["uuid"] != lines[1]["uuid"]
    assert all(line["timestamp"] is None for line in lines)
