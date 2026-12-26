"""The records of the sessions script: a session log's path in, one record per accepted human turn of it out."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

# The reader-turn rule's version, bumped when the rule changes: which user records are the reader's
# own turns, and which assistant texts a reply span holds.
ReaderRule = Literal["2026-12-26.1"]
READER_RULE: ReaderRule = get_args(ReaderRule)[0]


class SessionsRequest(BaseModel):
    """One Claude Code session log to read."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="The log's path.")


class Turn(BaseModel):
    """One accepted human turn, with the assistant text replies that preceded it."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(
        description="The sessionId field of the records, never the file name."
    )
    path: str = Field(description="The log's path, as the request named it.")
    turn_index: int = Field(
        description="0-based count of accepted human turns in the session."
    )
    uuid: str = Field(description="The user record's uuid.")
    timestamp: str = Field(description="The user record's ISO 8601 timestamp.")
    text: str = Field(
        description="The turn's text, every system-reminder span stripped, trimmed."
    )
    assistant_texts: list[str] = Field(
        description="Every assistant text reply since the previous human turn, oldest first, a text the API failed on left out; empty when none came."
    )
    reader_rule: ReaderRule = Field(
        description="The version of the reader-turn rule the log was read under. One per records.jsonl of the audit, which a run under another refuses to extend."
    )
