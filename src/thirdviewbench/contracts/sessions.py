"""The record the sessions script writes: one per accepted human turn of a Claude Code session log."""

from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    """One accepted human turn, with the assistant text replies that preceded it."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(
        description="The sessionId field of the records, never the file name."
    )
    path: str = Field(
        description="The session file as given to the script, '-' for stdin."
    )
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
