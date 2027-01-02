"""The sessions gate: every session row against its source's record and the rows beside it, the session model against the setting, the domain against the pillar, the session, the source id and the raw session hash once per source.

facts_of_messages, the row fields a session's messages alone determine, stays here for the
build's tier reader, which derives them as the check once read them off a stored log.
"""

from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel

from thirdviewbench.contracts.root import AgenticSource, ChatSource, Source
from thirdviewbench.contracts.store import SESSIONS_FILE, SOURCE_YAML, SOURCES_FOLDER
from thirdviewbench.contracts.survey.run import Message
from thirdviewbench.data.build.check.records import (
    IdentityLines,
    Outcome,
    Tables,
    earlier_row,
)
from thirdviewbench.data.build.folder.listing import Relative
from thirdviewbench.data.build.text.truncation import cuts_of
from thirdviewbench.data.survey.rules.filters import signals_of, tags_of


def source_record(
    records: dict[Relative, BaseModel], source: str
) -> ChatSource | AgenticSource | None:
    """The named source's source.yaml record, None when it is missing or refused."""

    record = records.get(Relative(Path(SOURCES_FOLDER) / source / SOURCE_YAML))
    if isinstance(record, Source):
        return record.root

    return None


class MessageFacts(TypedDict):
    """The row fields a session's messages alone determine, by name and type: what the build's derivation spreads into its Derived record."""

    tool_outputs_truncated: int
    tokens_dropped: int
    turns: int
    human_turns: int
    dictated_format: bool
    own_format_instruction: bool


def facts_of_messages(messages: list[Message]) -> MessageFacts:
    """Every row field a session's messages alone determine, which the build's tier reader derives: the two cut figures off the stored parts, the turns and the human turns among them by kind, and the two format booleans by the survey's rule."""

    tags = tags_of(signals_of(messages))
    cuts = cuts_of(messages)

    return MessageFacts(
        tool_outputs_truncated=cuts.outputs,
        tokens_dropped=cuts.tokens,
        turns=len(messages),
        human_turns=sum(1 for message in messages if message.kind == "human"),
        dictated_format=tags.dictated_format,
        own_format_instruction=tags.own_format_instruction,
    )


def setting_problems(
    place: str, record: ChatSource | AgenticSource, session_model: str | None
) -> list[str]:
    """The line for a row whose session model disagrees with its source's setting: None under an agentic source, present under a chat one; none when they agree."""

    if record.setting == "agentic" and session_model is None:
        return [f"{place}: session_model missing, the source is agentic"]

    if record.setting == "chat" and session_model is not None:
        return [f"{place}: session_model present, the source is chat"]

    return []


def sessions(records: dict[Relative, BaseModel], tables: Tables) -> Outcome:
    """Every session row against its source and the rows beside it.

    The row's contract held its id to its content and its counts to its messages when the file was
    read, and a file refused is the layout's line. Here: a session stored twice in one file, a
    source id or a raw session hash two rows of one source carry, by both rows; the session model against
    the setting the source's pillar derives; and a domain under a source of another pillar than
    research. A source whose source.yaml is missing or refused sets no rule.
    """

    problems = []
    identities = IdentityLines()
    count = 0
    sources = 0
    for source, held in tables.by_source.items():
        if held.sessions is None:
            continue

        sources += 1
        count += len(held.sessions)
        relative = tables.table_path(source, SESSIONS_FILE)
        record = source_record(records, source)
        first_row: dict[str, int] = {}
        for fact in held.sessions:
            place = f"{relative}: row {fact.number}"
            earlier = earlier_row(first_row, fact.session_sha256, fact.number)
            if earlier is not None:
                problems.append(f"{place}: repeats the session of row {earlier}")
                continue

            repeat = identities.repeat_of((source,), fact, f"row {fact.number}")
            if repeat is not None:
                problems.append(f"{place}: {repeat}")

            if record is None:
                continue

            problems.extend(setting_problems(place, record, fact.session_model))
            if record.pillar != "research" and fact.domain is not None:
                problems.append(f"{place}: domain present, the source is not research")

    return Outcome(
        "sessions", f"{count} session(s) under {sources} source(s)", problems
    )
