"""The sibling record read: a run's key and the first user message its own record carries, under the sibling-hosted opener part's declaration.

The part declares the record fields a run is keyed by, the record field holding the body whose
first user message is the opener, and the body's form. The key is the fields' values rendered as
canonical JSON, so any JSON value keys and none is printed. Under the request-body form the text
is read through the house's reader of the provider request forms, provider_bodies, which tells the
body's dialect by its markers; under the session-rows form through the house's reader of a Claude
Code session log, the sessions worker, over the rows the record holds. A record without the
field, with a null, or with no user turn carries none, and so does a session log opening on a
tool's result, a resumed session whose human turns are replies; a body of the other form is
refused by position and kind, never read as the declared one. The index the pass gathers these
into is records.Siblings; the opening by it is companion.py's.
"""

from collections.abc import Iterable, Sequence
from typing import assert_never

from thirdviewbench.contracts.refusal import refuse
from thirdviewbench.contracts.survey.companion import OpenerFromSiblings
from thirdviewbench.data.survey.sources.declared import MISSING, value_at
from thirdviewbench.data.survey.sources.formats import claude_code, provider_bodies
from thirdviewbench.data.survey.sources.records import (
    Key,
    Row,
    RowShapeError,
    Turn,
    parsed_json,
    typed,
)
from thirdviewbench.readers.json_text import dumps

# The companion kind word: the declaration's host word and the provenance's kind.
SIBLING = "sibling"

# The fact a waiting run counts when no sibling of its key carries a first user message: it stands without an opener, served from no other key.
NO_SIBLING = "no sibling opener"

# The problem a waiting run records when its key's siblings carry two or more distinct first messages, by their count: it stands as under NO_SIBLING, the one run's problem and never the source's refusal.
OPENERS_DIFFER = "sibling openers differ"

# The refusal of the sibling kind, by the run's position and the kind: a key field the record lacks, by its position among the declared fields.
NO_KEY_FIELD = "a key field absent from the record"

# The role and the kind the opener is told by: the first user turn that is no tool result.
USER = "user"
TOOL_RESULT = "tool_result"

# What a refusal of the opener field's read names beside the position: the field by its role, never by its value.
OPENER_FIELD = "opener field"


def rendered(value: object) -> str:
    """The value as canonical JSON, keys sorted and no spaces, so equal values render alike whatever their spelling in the record; written through the house's one JSON module, as every JSON text is."""

    return dumps(value, sort_keys=True, separators=(",", ":"))


def absent_key_field(row: Row, fields: Sequence[str]) -> int | None:
    """The 1-based position of the first declared key field the record lacks, each a dotted name reaching into a nested mapping; None when it holds every one."""

    for position, name in enumerate(fields, 1):
        if value_at(row, name) is MISSING:
            return position

    return None


def key_of(row: Row, fields: Sequence[str]) -> Key:
    """The run's key: the declared key fields' values in order, each rendered as canonical JSON."""

    return tuple(rendered(value_at(row, name)) for name in fields)


def is_tool_result(turn: Turn) -> bool:
    """Whether the turn is a tool's result under the user role, as the readers mark one."""

    return len(turn) == 4 and turn[3] == TOOL_RESULT


def first_user(turns: Iterable[Turn], what: str, source: str) -> str | None:
    """The text of the first user turn that is no tool result, a request body's rule: a tool result is passed over; None when there is none."""

    for turn in turns:
        if turn[0] != USER or is_tool_result(turn):
            continue

        return typed(turn[1], str, f"{what}'s text", source)

    return None


def first_human(turns: Iterable[Turn], what: str, source: str) -> str | None:
    """The text of the first user turn when no tool result comes before it, a session log's rule: a log opening on a tool's result was resumed, and a human turn after it is a reply, never the opener; None for that log and for one without a user turn."""

    for turn in turns:
        if turn[0] != USER:
            continue

        if is_tool_result(turn):
            return None

        return typed(turn[1], str, f"{what}'s text", source)

    return None


def request_text(body: object, what: str, source: str) -> str | None:
    """The first user message of a request body, a mapping or the JSON text of one, through the house's reader of the provider request forms; None for a body without a user turn.

    The reader tells the body's dialect by its markers and places every item by position; what
    it records of a kept run beside its turns, the form and the problems, is no concern of the
    opener's.

    Raises:
        RowShapeError: the body is no mapping, is outside the three dialects or of two, or an item is outside its reader's shape, said by the position and the kind.
    """

    if isinstance(body, str):
        body = parsed_json(body, what, source)

    request = provider_bodies.request_turns(body, what, source)

    return first_user(request.turns, what, source)


def session_text(body: object, what: str, source: str) -> str | None:
    """The first user message of a Claude Code session log held as a list of rows, through the house's reader of that log: the first human turn when no tool result comes before it, first_human's rule.

    None for a log opening on a tool's result, and for one without a human turn.

    Raises:
        RowShapeError: the body is no list, or the log fails the reader's rules, said by the position and the reader's kind, never the log's words.
    """

    rows = typed(body, list, what, source)
    try:
        session = claude_code.turns_of(rows, source, None)
    except RowShapeError as error:
        kind = str(error).removeprefix(f"{source}: ")
        refuse(RowShapeError(f"{source}: {what}: {kind}"))

    return first_human(session.turns, what, source)


def opener_text(
    row: Row, part: OpenerFromSiblings, source: str, where: str
) -> str | None:
    """The first user message of the body under the record's declared field, in the part's declared form, None where the record carries none: the field absent or null, or the body without a user turn.

    Raises:
        RowShapeError: the body is not of the declared form, or is outside its reader's shape, said by the position and the kind.
    """

    what = f"{where}: {OPENER_FIELD}"
    body = value_at(row, part.opener_field)
    if body is MISSING or body is None:
        return None

    match part.body_form:
        case "request_body":
            return request_text(body, what, source)

        case "session_rows":
            return session_text(body, what, source)

        case _:
            assert_never(part.body_form)
