"""The configured credentials at root continue's boundary: no held record, no row and no printed line carries one, by value or by the variable's name, whatever made the text.

The pins of integration read 54's fix-forward, beside test_root_continue.py's (that module is
over the repository's warn line, so these live here and read its scratch-tier helpers): the
makers withholding a route's line and a stop word carrying the key or its variable's name,
through the production asker; the set credentials_of() reads; and the boundary itself, the
row's maker, the record's writer and the command's printer, on a text a model echoed.
"""

import threading
from pathlib import Path

import pytest
from helpers.chat_route import (
    RETRY,
    Route,
    StillClock,
)
from helpers.continuation import (
    StandIn,
)
from helpers.endpoint import (
    BASE_URL,
    ENDPOINTS,
    KEY_VARIABLE,
    TOKEN,
)
from helpers.pack_store import needle_file
from test_root_continue import (
    CLAUDE,
    FAILED_AFTER_ONE,
    PLANTED_HANDLE,
    SOURCE,
    asked_over,
    chat_answer,
    declined,
    held_at,
    options_of,
    prompts_at,
    rows_at,
    session,
    table_row,
    tier_at,
)

from thirdviewbench.arguments import GivenFolder
from thirdviewbench.client import client_of, credentials_of
from thirdviewbench.contracts.continuations import (
    ContinuePrompts,
)
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.store import (
    Checkpoint,
)
from thirdviewbench.data.audit.chat import NO_TEXT, Posting, withheld
from thirdviewbench.data.build import continuations as fill
from thirdviewbench.data.build.continuations import (
    ContinueOptions,
    continue_tier,
)
from thirdviewbench.data.build.listing import Listed
from thirdviewbench.readers.needles import STORE_KINDS, needle_id, read_needles
from thirdviewbench.readers.question_sets import read_set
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
    assert records.count("session_sha256") == 7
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


def test_the_credential_set_carries_the_values_and_the_names_and_never_an_empty_header(
    tmp_path: Path,
) -> None:
    """credentials_of() reads every group's key value, the two variables' names and each token-shaped run of a header value, sixteen characters or more, and leaves a short header value out; a Posting without the credentials keyword cannot be made.

    So a benign 400 keeps its text and a tool_calls stop stands under a set made beside an empty
    header, a two-letter language tag and a short team name, and a 400 naming the headers
    variable is withheld; a line carrying the language tag's letters prints as it is, a line
    carrying the session token is withheld, and a credential spelled like the check's own words
    leaves `a line withheld` and nothing else.

    What would drift silently: a short header value in the set matches ordinary text by
    substring, the check's own replacement included, withholding every provider sentence and
    refusing every record; a set of values alone lets a gateway's message naming the variable
    through.
    """

    headers_variable = "EXAMPLE_HEADERS"
    with_headers = Endpoint(
        base_url=BASE_URL, api_key_env=KEY_VARIABLE, headers_env=headers_variable
    )
    session_token = "s-0123456789abcdef"
    env = {
        KEY_VARIABLE: TOKEN,
        headers_variable: (
            '{"X-Example": "", "Accept-Language": "en", "X-Team": "t-7f3a", '
            f'"Cookie": "session={session_token}; Path=/"}}'
        ),
    }

    credentials = credentials_of([with_headers], env)

    assert credentials == frozenset(
        {TOKEN, KEY_VARIABLE, headers_variable, session_token}
    )
    assert fill.clean_line("row 1: an English reply ended", None, credentials) == (
        "row 1: an English reply ended"
    )
    assert fill.clean_line(f"row 1: sent {session_token}", None, credentials) == (
        "row 1: a line withheld, it carries the endpoint's credential"
    )
    assert fill.clean_line("row 1: one line", None, frozenset({"line"})) == (
        "a line withheld"
    )
    assert (
        withheld(
            None,
            frozenset({"carrying"}),
            "carrying x",
            ("carrying x",),
            "a line carrying",
        )
        == "withheld"
    )
    with pytest.raises(TypeError):
        Posting(
            "stand-in-model",
            with_headers,
            RETRY,
            StillClock().clock(),
            threading.Event(),
        )  # ty: ignore[missing-argument]
    route = Route(
        [
            declined(400, "The prompt is too long for this route."),
            chat_answer({"content": None}, "tool_calls"),
            declined(400, f"The value under {headers_variable} is not JSON."),
        ],
        tmp_path,
    )
    benign, stopped, named = asked_over(route, 3, credentials=credentials)
    assert benign == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: The prompt is too long for this route.", 1, {}
    )
    assert stopped == fill.NoAnswer(f"{NO_TEXT} (stop tool_calls; blocks: none)", 1, {})
    assert named == fill.NoAnswer(
        f"{FAILED_AFTER_ONE}: status 400: {CREDENTIAL_SAID}", 1, {}
    )
