"""The configured credentials at root continue's boundary: no held record, no row and no printed line carries one, by value or by the variable's name, whatever made the text.

The pins of integration read 54's fix-forward, a module of their own by theme beside
test_root_continue.py, their scratch-tier helpers helpers/continuation.py's: the
makers withholding a route's line and a stop word carrying the key or its variable's name,
through the production asker; the set credentials_of() reads; and the boundary itself, the
row's maker, the record's writer and the command's printer, on a text a model echoed.
"""

import signal
import sys
from collections.abc import Mapping
from itertools import cycle
from pathlib import Path

import pytest
from helpers.chat_route import (
    Route,
)
from helpers.continuation import (
    CLAUDE,
    FAILED_AFTER_ONE,
    PLANTED_HANDLE,
    SOURCE,
    StandIn,
    asked_over,
    chat_answer,
    declined,
    held_at,
    options_of,
    prompts_at,
    rows_at,
    run,
    session,
    table_row,
    tier_at,
)
from helpers.endpoint import (
    BASE_URL,
    ENDPOINT_ARGV,
    ENDPOINTS,
    KEY_VARIABLE,
    TOKEN,
)
from helpers.pack_store import needle_file

from thirdviewbench import cli
from thirdviewbench.arguments import CREDENTIAL_HEADERS, NEEDLE_FILE, GivenFolder
from thirdviewbench.client import (
    HEADERS_ENV_FLAG,
    client_of,
    credentials_of,
    headers_of_variable,
)
from thirdviewbench.contracts.continuations import (
    ContinuePrompts,
    ContinueReport,
    HeldContinuation,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.store import (
    Checkpoint,
)
from thirdviewbench.data.audit.call.chat import NO_TEXT, withheld
from thirdviewbench.data.build.continuations import continuations as fill
from thirdviewbench.data.build.continuations.continuations import (
    ContinueOptions,
    continue_tier,
)
from thirdviewbench.data.build.folder.listing import Listed
from thirdviewbench.readers.needles import STORE_KINDS, needle_id, read_needles
from thirdviewbench.readers.question_sets import read_set
from thirdviewbench.stopping import StoppedError
from thirdviewbench.workers import Endpoint, GroupedModel

HANDLE_NEEDLE = f"the needle handle {needle_id('handle', PLANTED_HANDLE)}"
CREDENTIAL_SAID = "a line carrying the endpoint's credential"
CREDENTIAL_CARRIED = "carries the endpoint's credential"


def test_a_text_carrying_a_configured_credential_is_held_at_the_row_the_record_and_the_line(
    tmp_path: Path,
) -> None:
    """A session whose summary echoes the configured key lands no row under no needle file: the row's maker holds it by the renderer's place and `carries the endpoint's credential`, the record and the problem line say the same and keep no text.

    A clean session lands beside it.

    The boundary's guarantee, read at its three places on the record the run wrote: the one
    writer cuts a checkpoint carrying the key variable's name, drops a refused text carrying it,
    and refuses a record whose reason carries the key, naming the place and never the value;
    the one printer withholds a line carrying the key, keeping its place when the place is
    clean and nothing of it otherwise, and prints a clean line as it is; a needle is said the
    same way by kind and id. The credentials are the set credentials_of() reads from the flags
    and the environment, as the command reads it once.

    What would drift silently: a writer or a printer that checks the needle file alone would
    keep, under no file, a credential a model echoes; a check that read the reason's maker
    rather than the record would miss a text no maker produced.
    """

    keyed = session([("user", "[key] Fix the pager."), ("assistant", "Fixed.")])
    clean = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")], upstream="session-0002"
    )
    sessions = [keyed, clean]
    tier = tier_at(tmp_path / "public", sessions)
    prompts, path = prompts_at(tmp_path / "prompts.yaml")
    work = tmp_path / "work"
    credentials = credentials_of(ENDPOINTS.values(), {KEY_VARIABLE: TOKEN})
    assert credentials == frozenset({TOKEN, KEY_VARIABLE})

    filled = continue_tier(
        options_of(tier, path, StandIn(prompts), work, credentials=credentials)
    )

    assert set(rows_at(tier)) == {clean.session_sha256}
    record = held_at(work, tier, keyed)
    assert record is not None
    assert (record.reason, record.checkpoints, record.rejected) == (
        f"checkpoints.0.text: {CREDENTIAL_CARRIED}",
        [],
        None,
    )
    assert held_at(work, tier, clean) is None
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, keyed)}: checkpoints.0.text: {CREDENTIAL_CARRIED}"
    ]
    written = "".join(
        found.read_text(encoding="utf-8")
        for found in sorted((work / tier.path.name).rglob("*.json"))
    )
    assert TOKEN not in written
    assert TOKEN not in "\n".join(filled.outcomes[0].problems)

    point = Checkpoint(
        up_to_turn=2,
        up_to_tokens=30,
        text=f"Summary: the key is {KEY_VARIABLE}.",
        tokens=6,
    )
    cut = fill.clean_record(
        record.model_copy(update={"checkpoints": [point], "rejected": f"x {TOKEN} y"}),
        needles=None,
        credentials=credentials,
        at=fill.RowPlace(Listed(SOURCE), 1, 1),
    )
    assert (cut.checkpoints, cut.rejected) == ([], None)
    with pytest.raises(ValueError, match=r"at reason$") as refused:
        fill.clean_record(
            record.model_copy(update={"reason": f"stage 1: {TOKEN}"}),
            needles=None,
            credentials=credentials,
            at=fill.RowPlace(Listed(SOURCE), 1, 1),
        )
    assert str(refused.value) == (
        f"source 1 row 1: the held record {CREDENTIAL_CARRIED} at reason"
    )
    assert TOKEN not in str(refused.value)

    needles = read_needles(needle_file(tmp_path), STORE_KINDS)
    withheld = f"a line withheld, it {CREDENTIAL_CARRIED}"
    assert (
        fill.clean_line("row 1: clean words", None, credentials) == "row 1: clean words"
    )
    assert (
        fill.clean_line(f"row 1: bad {TOKEN}", None, credentials)
        == f"row 1: {withheld}"
    )
    assert fill.clean_line(f"{KEY_VARIABLE}: x", None, credentials) == withheld
    assert fill.clean_line(f"row 1: {PLANTED_HANDLE} posted", needles, frozenset()) == (
        f"row 1: a line withheld, it carries {HANDLE_NEEDLE}"
    )


def test_a_credential_the_route_echoes_never_leaves_in_a_line_and_a_needle_stop_word_is_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 401 whose body echoes the configured key, through the production asker over a route transport and the real record writer: the record's reason and the problem line say `a line carrying the endpoint's credential` and never the value.

    The same key on line two of a 400 is out of the first line already; the planted handle in a
    400 message and as a no-text reply's finish_reason is withheld by kind and id in both
    places; the key as a finish_reason is withheld as the credential; the key variable's NAME in
    a 401 and as a finish_reason is withheld the same, a gateway's message spelling it as
    readily as the value; and under no credentials the line keeps its text, the positive control.

    What would drift silently: a maker that checks the needle file alone, or a stop word
    published without the check, would write the key a provider echoes into the work folder and
    onto stderr, found by integration read 54 on the landed #274.
    """

    first = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    second = session(
        [("user", "Fix the reader."), ("assistant", "Fixed.")], upstream="session-0002"
    )
    third = session(
        [("user", "Fix the cache."), ("assistant", "Fixed.")], upstream="session-0003"
    )
    fourth = session(
        [("user", "Fix the index."), ("assistant", "Fixed.")], upstream="session-0004"
    )
    fifth = session(
        [("user", "Fix the linter."), ("assistant", "Fixed.")], upstream="session-0005"
    )
    sixth = session(
        [("user", "Fix the build."), ("assistant", "Fixed.")], upstream="session-0006"
    )
    seventh = session(
        [("user", "Fix the docs."), ("assistant", "Fixed.")], upstream="session-0007"
    )
    sessions = [first, second, third, fourth, fifth, sixth, seventh]
    tier = tier_at(tmp_path / "public", sessions)
    _, path = prompts_at(tmp_path / "prompts.yaml")
    sentence = "The prompt is too long for this route."
    route = Route(
        [
            declined(401, f"Invalid key {TOKEN} for this route."),
            declined(400, f"{sentence}\n{TOKEN} is the key."),
            declined(400, f"{PLANTED_HANDLE} may not post here."),
            chat_answer({"content": None}, PLANTED_HANDLE),
            chat_answer({"content": ""}, TOKEN),
            declined(401, f"The gateway found no {KEY_VARIABLE} for this route."),
            chat_answer({"content": ""}, KEY_VARIABLE),
        ],
        tmp_path,
    )
    monkeypatch.setattr(
        fill,
        "client_of",
        lambda endpoint, env: client_of(endpoint, env, http_client=route.client()),
    )
    work = tmp_path / "work"
    options = ContinueOptions(
        root=tier,
        compactors=[CLAUDE],
        reviewers=[GroupedModel(CLAUDE.endpoint, CLAUDE.id)],
        endpoints=ENDPOINTS,
        prompts=read_set(path, ContinuePrompts),
        work=GivenFolder(Given(str(work)), work),
        parallel=1,
        needles=read_needles(needle_file(tmp_path), STORE_KINDS),
        credentials=credentials_of(ENDPOINTS.values(), {KEY_VARIABLE: TOKEN}),
    )

    filled = continue_tier(options)

    held = [held_at(work, tier, row) for row in sessions]
    reasons = [record.reason for record in held if record is not None]
    opening = f"stage 1, checkpoint 1: {FAILED_AFTER_ONE}"
    assert reasons == [
        f"{opening}: status 401: {CREDENTIAL_SAID}",
        f"{opening}: status 400: {sentence}",
        f"{opening}: status 400: a line carrying {HANDLE_NEEDLE}",
        f"stage 1, checkpoint 1: {NO_TEXT} (stop withheld for {HANDLE_NEEDLE}; blocks: none)",
        f"stage 1, checkpoint 1: {NO_TEXT} (stop withheld for the endpoint's credential; blocks: none)",
        f"{opening}: status 401: {CREDENTIAL_SAID}",
        f"stage 1, checkpoint 1: {NO_TEXT} (stop withheld for the endpoint's credential; blocks: none)",
    ]
    assert filled.outcomes[0].problems == [
        f"{SOURCE}/{table_row(sessions, row)}: {reason}"
        for row, reason in zip(sessions, reasons, strict=True)
    ]
    records = "".join(
        record.read_text(encoding="utf-8")
        for record in sorted((work / tier.path.name).rglob("*.json"))
    )
    printed = "\n".join(filled.outcomes[0].problems)
    report = ContinueReport.model_validate_json(
        (work / tier.path.name / filled.report).read_bytes()
    )
    # The three replies the route returned with no text are posts of the report, the provider's count on each; the failed statuses are none.
    assert [(post.session_sha256, post.provider) for post in report.posts] == [
        (row.session_sha256, 3) for row in (fourth, fifth, seventh)
    ]
    assert records.count("session_sha256") == len(sessions) + len(report.posts)
    for value in (TOKEN, KEY_VARIABLE, PLANTED_HANDLE, "is the key"):
        assert value not in records
        assert value not in printed

    (kept,) = asked_over(Route([declined(401, f"Invalid key {TOKEN}.")], tmp_path))
    (withheld,) = asked_over(
        Route([declined(401, f"Invalid key {TOKEN}.")], tmp_path),
        credentials=frozenset({TOKEN}),
    )
    assert kept == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 401: Invalid key {TOKEN}.", 1, {}
    )
    assert withheld == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 401: {CREDENTIAL_SAID}", 1, {}
    )


HEADERS_VARIABLE = "EXAMPLE_HEADERS"

# The header pins' extra headers as the variable holds them: a short Proxy-Authorization payload, a six-character key, a cookie, an eighteen-character product constant and a language tag under unlisted names, and an empty credential header.
HEADERS_TEXT = (
    '{"Proxy-Authorization": "Basic YTpi", "x-api-key": "k-7f3a", '
    '"Cookie": "session=sample-token-sample-token-; Path=/", '
    '"X-Example-Intent": "an-example-purpose", "Accept-Language": "en", "Set-Cookie": ""}'
)
EXTRA_HEADERS = headers_of_variable(HEADERS_ENV_FLAG, HEADERS_TEXT)

# The values the per-name pins plant under each listed name in turn, shapes the retired run rule read as text or only in part: a payload with a space, a six-character key and a cookie line.
LISTED_VALUES = ("Basic YTpi", "k-7f3a", "session=sample-token-sample-token-; Path=/")

# The headers outside the set the same pins plant beside the listed one: an eighteen-character product constant and a language tag, text under the rule whatever the shape.
UNLISTED = {"X-Example-Intent": "an-example-purpose", "Accept-Language": "en"}


def headers_text_of(headers: Mapping[str, str]) -> str:
    """The headers variable's JSON object over `headers`, names and values without a quote or a backslash."""

    return (
        "{" + ", ".join(f'"{name}": "{value}"' for name, value in headers.items()) + "}"
    )


def test_the_credential_set_is_the_key_the_two_names_and_the_listed_headers_whole_values(
    tmp_path: Path,
) -> None:
    """credentials_of() over a group with extra headers is the key value, the two variables' names and the whole value of each header in CREDENTIAL_HEADERS; a header outside the set and an empty value under a listed header add nothing, whatever the shape.

    Through the stand-in route under that set, a 400 naming the headers variable is withheld
    and a tool_calls stop stands; a credential spelled like the check's own words leaves
    nothing printed and an empty maker text.

    What would drift silently: an eighteen-character product constant read into the set by its
    shape held every session carrying it as text; a short credential left out by its shape
    reached a line; an empty value in the set would meet every text.
    """

    with_headers = Endpoint(
        base_url=BASE_URL, api_key_env=KEY_VARIABLE, headers_env=HEADERS_VARIABLE
    )

    credentials = credentials_of(
        [with_headers], {KEY_VARIABLE: TOKEN, HEADERS_VARIABLE: HEADERS_TEXT}
    )

    assert credentials == frozenset(
        {
            TOKEN,
            KEY_VARIABLE,
            HEADERS_VARIABLE,
            EXTRA_HEADERS["Proxy-Authorization"],
            EXTRA_HEADERS["x-api-key"],
            EXTRA_HEADERS["Cookie"],
        }
    )
    route = Route(
        [
            declined(400, f"The value under {HEADERS_VARIABLE} is not JSON."),
            chat_answer({"content": None}, "tool_calls"),
        ],
        tmp_path,
    )
    named, stopped = asked_over(route, 2, credentials=credentials)
    assert named == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {CREDENTIAL_SAID}", 1, {}
    )
    assert stopped == fill.NoAnswer(
        f"{NO_TEXT} (stop tool_calls; blocks: none)",
        1,
        {},
        input_tokens=3,
        answered=True,
    )
    assert fill.clean_line("row 1: one line", None, frozenset({"line"})) is None
    assert (
        withheld(
            None,
            frozenset({"carrying"}),
            "carrying x",
            ("carrying x",),
            "a line carrying",
        )
        == ""
    )


@pytest.mark.parametrize(
    ("header", "value", "credential"),
    [
        *(
            (name.title(), value, True)
            for name, value in zip(
                sorted(CREDENTIAL_HEADERS), cycle(LISTED_VALUES), strict=False
            )
        ),
        *((name, value, False) for name, value in UNLISTED.items()),
    ],
    ids=[*sorted(CREDENTIAL_HEADERS), *UNLISTED],
)
def test_a_header_value_is_a_credential_by_its_header_name_never_by_its_shape(
    header: str, value: str, credential: bool, tmp_path: Path
) -> None:
    """Under every name of CREDENTIAL_HEADERS in turn, spelled in title case, a header's value is withheld from a printed line, a held record and the stand-in route's line; under a name outside the set it is text in all three, whatever the value's shape.

    The listed names take the payload with a space, the six-character key and the cookie line
    in turn, whole; the eighteen-character product constant and the language tag are text; the
    key value is withheld under every case, the control.

    What would drift silently: a rule reading a header value by its shape held sessions
    carrying a product header's constant as text and let a short credential through; a name
    joining the set without this pin would be matched by its spelling alone.
    """

    with_headers = Endpoint(
        base_url=BASE_URL, api_key_env=KEY_VARIABLE, headers_env=HEADERS_VARIABLE
    )
    env = {
        KEY_VARIABLE: TOKEN,
        HEADERS_VARIABLE: headers_text_of({header: value, **UNLISTED}),
    }

    credentials = credentials_of([with_headers], env)

    assert (value in credentials) is credential
    assert credentials >= {TOKEN, KEY_VARIABLE, HEADERS_VARIABLE}
    line = f"row 1: sent {value}"
    said = f"row 1: a line withheld, it {CREDENTIAL_CARRIED}"
    assert fill.clean_line(line, None, credentials) == (said if credential else line)
    assert fill.clean_line(f"row 1: sent {TOKEN}", None, credentials) == said

    row = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    point = Checkpoint(
        up_to_turn=2,
        up_to_tokens=30,
        text=f"Summary: sent {value}.",
        tokens=6,
    )
    held = HeldContinuation(
        source=row.source,
        session_sha256=row.session_sha256,
        style="claude-code",
        compactor_model=CLAUDE.id,
        reviewer_model=CLAUDE.id,
        reason="stage 1, checkpoint 1: the check refused the text",
        checkpoints=[point],
        rejected=f"Draft: sent {value}.",
    )
    cut = fill.clean_record(
        held,
        needles=None,
        credentials=credentials,
        at=fill.RowPlace(Listed(SOURCE), 1, 1),
    )
    assert (cut.checkpoints, cut.rejected) == (
        ([], None) if credential else ([point], held.rejected)
    )

    sentence = f"The header value {value} is not known here."
    (answer,) = asked_over(
        Route([declined(400, sentence)], tmp_path), credentials=credentials
    )
    assert answer == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {CREDENTIAL_SAID if credential else sentence}",
        1,
        {},
    )


def test_a_line_no_replacement_clears_is_not_printed_and_the_maker_text_is_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command with a key spelled like the check's own words, `line`, over a tier whose given path carries it: the count line is not printed, the held reason's route text is empty, and no printed line and no record carries the key.

    The count line's place is the path, so no replacement clears it; the 401's body carries
    the key, so the maker's replacement clears nothing either.

    The key is the collision the fixed wordings could not escape: `a line withheld` and
    `a line carrying` both spell it. What would drift silently: a fallback wording returned
    without the check would print the key in the count line and write it in the record.
    """

    session_one = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "line-tier" / "public", [session_one])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")
    route = Route([declined(401, "Invalid key line.")], tmp_path)
    monkeypatch.setattr(
        fill,
        "client_of",
        lambda endpoint, env: client_of(endpoint, env, http_client=route.client()),
    )
    monkeypatch.setenv(KEY_VARIABLE, "line")
    work = tmp_path / "work"

    code, out, err = run(
        [
            str(tier.path),
            "--compactors",
            str(CLAUDE),
            "--prompts",
            str(prompts),
            "--work",
            str(work),
            "--parallel",
            "1",
            *ENDPOINT_ARGV,
        ],
        capsys,
    )

    assert code == 1
    assert [line for line in [*out, *err] if "line" in line] == []
    held = f"{SOURCE}/{table_row([session_one], session_one)}: stage 1, checkpoint 1"
    assert err == [f"{held}: {FAILED_AFTER_ONE}: status 401: "]
    record = held_at(work, tier, session_one)
    assert record is not None
    assert record.reason.endswith("status 401: ")
    assert "line" not in record.model_dump_json()


def test_a_needle_file_refusal_is_held_to_the_credentials_read_before_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed needle file is refused before any post, and the refusal is printed through the check with the credentials already read: under a key spelled like the refusal's own words, `entry`, the line is withheld and the key prints nowhere.

    What would drift silently: the credentials read after the needle file left the printer an
    empty set for this refusal, and the key printed in it (codex's round-1 row on this
    fix-forward).
    """

    session_one = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "public", [session_one])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")
    malformed = tmp_path / "needles.jsonl"
    malformed.write_text('{"id": "no entry"\n', encoding="utf-8")
    monkeypatch.setenv(NEEDLE_FILE, str(malformed))
    monkeypatch.setenv(KEY_VARIABLE, "entry")

    code, out, err = run(
        [
            str(tier.path),
            "--compactors",
            str(CLAUDE),
            "--prompts",
            str(prompts),
            "--work",
            str(tmp_path / "work"),
            *ENDPOINT_ARGV,
        ],
        capsys,
    )

    assert (code, out) == (1, [])
    assert err == [
        "root continue: a line withheld, it carries the endpoint's credential"
    ]


def test_a_needle_file_that_is_absent_is_refused_through_the_checked_printer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEEDLE_FILE naming no file is refused by the command's own printer after the credentials are read, exit 1 and one line, never by the parser's error path.

    Under a key spelled like the refusal's words, `file`, the line is withheld; under an
    ordinary key it is the refusal in fixed words.

    What would drift silently: the parser's error path printed the usage and the refusal
    unchecked, exit 2, before any print of the command could be held to the credentials
    (codex's round-2 row on this fix-forward).
    """

    session_one = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "public", [session_one])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")
    monkeypatch.setenv(NEEDLE_FILE, str(tmp_path / "absent.jsonl"))
    argv = [
        str(tier.path),
        "--compactors",
        str(CLAUDE),
        "--prompts",
        str(prompts),
        "--work",
        str(tmp_path / "work"),
        *ENDPOINT_ARGV,
    ]

    monkeypatch.setenv(KEY_VARIABLE, "file")
    code, out, err = run(argv, capsys)
    assert (code, out) == (1, [])
    assert err == [
        "root continue: a line withheld, it carries the endpoint's credential"
    ]

    monkeypatch.setenv(KEY_VARIABLE, TOKEN)
    code, out, err = run(argv, capsys)
    assert (code, out) == (1, [])
    assert err == [f"root continue: {NEEDLE_FILE}: not a file"]


@pytest.mark.parametrize(
    ("key", "line"),
    [
        (TOKEN, "root continue: interrupted"),
        (
            "interrupted",
            "root continue: a line withheld, it carries the endpoint's credential",
        ),
    ],
    ids=["an ordinary key", "a key spelled like the notice"],
)
def test_the_interruption_notice_passes_the_commands_printer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    line: str,
) -> None:
    """A stop after the credentials are read ends the command through main() on one stderr line that passed the command's printer: the fixed notice under an ordinary key, the withheld line under a key spelled like its words.

    Exit 130 either way, nothing on stdout.

    The stop is raised where the fill runs, after the reads, as the stop convention raises it
    once a drained call ends. What would drift silently: main() printing the notice directly
    wrote the key to stderr after every other line of the command was held (codex's round-3
    row on this fix-forward).
    """

    session_one = session([("user", "Fix the pager."), ("assistant", "Fixed.")])
    tier = tier_at(tmp_path / "public", [session_one])
    _, prompts = prompts_at(tmp_path / "prompts.yaml")

    def stopped(_: object) -> None:
        raise StoppedError(signal.SIGINT, drained=True)

    monkeypatch.setattr("thirdviewbench.data.build.cli.continue_tier", stopped)
    monkeypatch.setenv(KEY_VARIABLE, key)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thirdviewbench",
            "root",
            "continue",
            str(tier.path),
            "--compactors",
            str(CLAUDE),
            "--prompts",
            str(prompts),
            "--work",
            str(tmp_path / "work"),
            *ENDPOINT_ARGV,
        ],
    )

    with pytest.raises(SystemExit) as stop:
        cli.main()

    captured = capsys.readouterr()
    assert (stop.value.code, captured.out, captured.err.splitlines()) == (
        130,
        "",
        [line],
    )
