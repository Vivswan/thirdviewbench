"""The records the audit writes: one per human turn in records.jsonl, the counts over them in counts.json, a dry run's plan."""

from pydantic import BaseModel, ConfigDict, Field


class Call(BaseModel):
    """One classify call of a turn: the route that answered, its usage, and the probability of yes per question."""

    model_config = ConfigDict(extra="forbid")

    requested_model: str = Field(description="The --model flag as given.")
    model: str = Field(description="The model as the response reports it.")
    backend: str = Field(description="The route that answered, as classify reports it.")
    question_version: str = Field(
        description="The version of the question wording the call was asked under."
    )
    input_tokens: int | None = Field(
        description="The response's input token count, None when it reports none."
    )
    output_tokens: int | None = Field(
        description="The response's output token count, None when it reports none."
    )
    answers: dict[str, float | None] = Field(
        description="The probability of yes per question name, None where the route refused the question."
    )


class Rendered(BaseModel):
    """What the third view saw of the reply, by the render's identifiers and numbers."""

    model_config = ConfigDict(extra="forbid")

    text_hash: str = Field(
        description="The render's text_hash: sha256 hex of the reply."
    )
    settings_hash: str = Field(description="The render's settings_hash.")
    page_height: int = Field(description="The full page's height in CSS px.")
    full_page_sent: bool = Field(
        description="True when the full page went with the first screen: taller than it and within the cutoff."
    )


class ThirdView(Call):
    """The call that saw the reply rendered, with what it saw."""

    rendered: Rendered = Field(description="The render the call's images came from.")


class AuditRecord(BaseModel):
    """One human turn with the reply the reader last saw, asked the eleven questions in up to three calls. Identifiers and numbers, never text."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(description="The sessions record's session_id.")
    path: str = Field(description="The session log's absolute path.")
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: str = Field(description="The sessions record's uuid.")
    timestamp: str = Field(description="The sessions record's timestamp.")
    reply_tokens: int = Field(description="The reply's length under `tokenizer`.")
    tokenizer: str = Field(
        description="The tokenizer behind reply_tokens. One per records.jsonl, which a run under another refuses to extend."
    )
    reply_turns_back: int = Field(
        description="How many human turns back the reply sat: 0 when it came right before this turn."
    )
    find: Call = Field(description="The call that saw the reply as text and the turn.")
    second_view: Call = Field(description="The call that saw the reply as text alone.")
    third_view: ThirdView | None = Field(
        description="The call that saw the reply rendered, None under --views text."
    )
    threshold: float = Field(
        description="The threshold `positive` was read under. One per records.jsonl, which a run under another refuses to extend."
    )
    positive: bool = Field(
        description="True when the find call's overall probability reached the threshold."
    )


class Recall(BaseModel):
    """How many of the known pairs the audit saw and flagged."""

    model_config = ConfigDict(extra="forbid")

    known: int = Field(description="The pairs read from --known.")
    seen: int = Field(description="Of them, the pairs some record matches.")
    positive: int = Field(description="Of those, the pairs a positive record matches.")


class Counts(BaseModel):
    """The counts over every record in records.jsonl."""

    model_config = ConfigDict(extra="forbid")

    sessions: int = Field(description="Session ids with a record.")
    turns: int = Field(description="Records, one per audited turn.")
    calls: int = Field(description="Classify calls over every record.")
    input_tokens: int = Field(
        description="Input tokens over every call that reported them."
    )
    output_tokens: int = Field(
        description="Output tokens over every call that reported them."
    )
    positives: int = Field(description="Turns whose find call reached the threshold.")
    leaves: dict[str, int] = Field(
        description="Per leaf, the positives whose find call reached the threshold on it too."
    )
    restated_rule: int = Field(
        description="The positives whose find call reached the threshold on the restated rule."
    )
    recall: Recall | None = Field(description="The recall check, None without --known.")
    tokenizer: str = Field(description="The tokenizer behind every reply_tokens.")
    threshold: float = Field(description="The threshold every positive was read under.")
    uncovered: list[str] = Field(
        description="The uuids of positive turns no saved copy under sessions/ holds: their log went away before a copy was made. Empty when the run ends sound."
    )


class Plan(BaseModel):
    """What a run over the paths would do, counted by a dry run that sends nothing."""

    model_config = ConfigDict(extra="forbid")

    sessions: int = Field(description="Session ids found under the paths.")
    done: int = Field(
        description="Of them, the sessions with nothing left to audit: every turn with a reply already recorded."
    )
    selected: int = Field(
        description="The sessions a run would audit: the rest, capped by --limit."
    )
    turns: int = Field(description="Human turns in the selected sessions.")
    units: int = Field(
        description="Of them, the turns with a reply and no record yet: the ones a run would send."
    )
    calls: int = Field(
        description="The classify calls a run would make: units times views."
    )
