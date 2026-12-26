"""The records the audit writes: one per human turn in records.jsonl, the counts over them in counts.json, a dry run's plan."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.sessions import ReaderRule

# The three classify calls of a turn, in the order asked.
View = Literal["find", "second_view", "third_view"]

# How a worker failed on a turn, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind.
WorkerFailureKind = Literal["death", "timeout", "refusal"]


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
    attempts: int = Field(
        ge=1,
        description="The calls classify made to the route for this answer: 1 when the first was answered.",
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
    reader_rule: str = Field(
        description="The version of the reader-turn rule the turn was read under, as the sessions record carries it. One per records.jsonl, which a run under another refuses to extend."
    )
    reply_turns_back: int = Field(
        description="How many human turns back the reply sat: 0 when it came right before this turn."
    )
    find: Call = Field(description="The call that saw the reply as text and the turn.")
    second_view: Call | None = Field(
        description="The call that saw the reply as text alone, None under --views find."
    )
    third_view: ThirdView | None = Field(
        description="The call that saw the reply rendered, None under --views text or find."
    )
    threshold: float = Field(
        description="The threshold `positive` was read under. One per records.jsonl, which a run under another refuses to extend."
    )
    positive: bool = Field(
        description="True when the find call's overall probability reached the threshold."
    )

    @model_validator(mode="after")
    def views_as_a_ladder(self) -> Self:
        """Refuse a third view without the second, which no --views asks: the views are find, then text, then both."""

        if self.second_view is None and self.third_view is not None:
            raise ValueError("a third view comes with the second")

        return self


class Recall(BaseModel):
    """How many of the known pairs the audit saw and flagged."""

    model_config = ConfigDict(extra="forbid")

    known: int = Field(description="The pairs read from --known.")
    seen: int = Field(description="Of them, the pairs some record matches.")
    positive: int = Field(description="Of those, the pairs a positive record matches.")


class RouteFailure(BaseModel):
    """One call of a turn the route never answered, as the worker's record carries it."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["route"]
    call: View = Field(description="The view whose call failed.")
    status: int | None = Field(
        description="The HTTP status the route last answered, None for a connection error or a timeout."
    )
    error: str = Field(description="The failure as the worker worded it.")


class WorkerFailure(BaseModel):
    """A worker that died or timed out on the turn's request group past the audit's retries, or refused one of its requests."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["worker"]
    call: Literal["classify", "render"] = Field(
        description="The worker that died, timed out or refused."
    )
    failure: WorkerFailureKind = Field(
        description="How the worker failed, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind."
    )
    error: str = Field(description="The failure as the worker's exit worded it.")
    run: int = Field(
        ge=1,
        description="The worker run the death, timeout or refusal came on, counted per request group from 1 over every run that sent it, a run that died on a group ahead of it in the window included.",
    )


CallFailure = Annotated[RouteFailure | WorkerFailure, Field(discriminator="kind")]


class FailedTurn(BaseModel):
    """A turn the run could not record: a call failed past its retries, or a worker died, timed out or refused. It has no record, so a rerun audits it again."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(description="The sessions record's session_id.")
    path: str = Field(description="The session log's absolute path.")
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: str = Field(description="The sessions record's uuid.")
    attempts: int = Field(
        ge=0,
        description="The route calls the turn cost, as the worker reported them: retries included, none for a request the worker refused outright or died on before answering.",
    )
    failures: list[CallFailure] = Field(
        min_length=1,
        description="Every call of the turn that failed, in the order asked.",
    )


class RefusedLog(BaseModel):
    """A log the sessions worker could not read, which the walk went past. No turn of it has a record, so a rerun reads it again."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="The log's path under the folder walked for it, or the name of a log named outright, never an absolute path."
    )
    under: int = Field(
        ge=1,
        description="The 1-based place, among the paths the run was given, of the folder the log was walked under or of the log named outright, which tells two logs of one relative path apart.",
    )
    error: str = Field(description="The failure as the worker's line worded it.")


class ListedUnits(BaseModel):
    """The --units file whose turns alone the run covered."""

    model_config = ConfigDict(extra="forbid")

    sha256: str = Field(description="The file's sha256, lowercase hex.")
    count: int = Field(ge=0, description="The units it lists.")


class Run(BaseModel):
    """What one run of the audit did: its settings, the sessions in flight, its throughput, the turns it could not record, the logs it could not read, and the holds it waited out."""

    model_config = ConfigDict(extra="forbid")

    reader_rule: ReaderRule = Field(
        description="The version of the reader-turn rule the run read every log under."
    )
    parallel: int = Field(
        ge=1, description="--parallel: the sessions in flight at the start."
    )
    parallel_cap: int = Field(
        ge=1, description="--parallel-cap: the most sessions in flight at once."
    )
    parallel_peak: int = Field(
        ge=0, description="The most sessions in flight at once, never past the cap."
    )
    parallel_end: int = Field(
        ge=1,
        description="The sessions the ramp would have in flight when the run ended, from 1 to the cap.",
    )
    classify_window: int = Field(
        ge=1,
        description="--classify-window: the classify requests in flight at once within one session.",
    )
    render_window: int = Field(
        ge=1,
        description="--render-window: the replies rendering at once within one session.",
    )
    retries: int = Field(
        ge=0,
        description="--retries: classify's retries after the first attempt of a call.",
    )
    backoff: float = Field(
        ge=0,
        description="--backoff: classify's first wait before a retry, in seconds, doubled per retry.",
    )
    backoff_cap: float = Field(
        ge=0, description="--backoff-cap: the cap on any one wait, in seconds."
    )
    calls: int = Field(
        ge=0,
        description="The classify requests answered this run, the failed turns' answered calls and those a worker answered before it died included.",
    )
    attempts: int = Field(
        ge=0,
        description="The route calls the worker reported this run: every recorded call's attempts, retries included, the failed turns' and the spent calls' too. A request the worker refused outright, a 4xx it never retries, reports none.",
    )
    seconds: float = Field(ge=0, description="The run's wall time.")
    calls_per_minute: float = Field(ge=0, description="calls over the run's minutes.")
    failed: list[FailedTurn] = Field(
        description="The turns this run could not record, in the order they failed. A rerun audits them again."
    )
    refused: list[RefusedLog] = Field(
        description="The logs the sessions worker could not read this run, in walk order. A rerun reads them again."
    )
    holds: list[Hold] = Field(
        description="The budget holds this run waited out, in order: each a Retry-After past --backoff-cap as the instant the budget resets, which paused every session until then, the held call asked again after and charged to no attempt."
    )
    units: ListedUnits | None = Field(
        description="The --units file whose turns alone this run covered, None without --units."
    )

    @model_validator(mode="after")
    def within_the_cap(self) -> "Run":
        """Hold the ramp's numbers to its cap, which the schema cannot say across fields: the start, the peak and the end never past it."""

        if (
            max(self.parallel, self.parallel_peak, self.parallel_end)
            > self.parallel_cap
        ):
            raise ValueError(
                "parallel, parallel_peak and parallel_end never pass parallel_cap"
            )

        return self


class Counts(BaseModel):
    """The counts over every record in records.jsonl, and the run that wrote the last of them."""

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
    run: Run = Field(description="The run that wrote these counts.")


class Plan(BaseModel):
    """What a run over the paths would do, counted by a dry run that sends nothing."""

    model_config = ConfigDict(extra="forbid")

    sessions: int = Field(description="Session ids found under the paths.")
    done: int = Field(
        description="Of them, the sessions with nothing left to audit: every turn with a reply already recorded, or under --units no listed turn with a reply left."
    )
    selected: int = Field(
        description="The sessions a run would audit: the rest, capped by --limit."
    )
    turns: int = Field(description="Human turns in the selected sessions.")
    units: int = Field(
        description="Of them, the turns with a reply and no record yet, under --units the listed ones among those: the ones a run would send."
    )
    calls: int = Field(
        description="The classify calls a run would make: units times views."
    )
