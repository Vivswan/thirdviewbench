"""The record the sessions script writes: one per accepted human turn of a Claude Code session log."""

from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    """One accepted human turn, with the assistant text that preceded it."""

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
    last_assistant_text: str | None = Field(
        description="The assistant text before this turn, None before the first."
    )
