"""The records of the sessions script: a session log's path in, one record per accepted human turn of it out."""

from pydantic import BaseModel, ConfigDict, Field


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
        description="Every assistant text reply since the previous human turn, oldest first; empty when none came."
    )
