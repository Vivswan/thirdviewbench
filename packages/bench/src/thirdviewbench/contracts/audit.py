"""The records the audit writes: one per reader turn in records.jsonl, a line that voids a turn's records beside them, the counts over them in counts.json, the store's index line per copy of a flagged log, a dry run's plan."""

from typing import Annotated, Literal, Self

from pydantic import (
    ConfigDict,
    Field,
    model_validator,
)

from thirdviewbench.contracts.classify import Failure, Hold
from thirdviewbench.contracts.code import Code
from thirdviewbench.contracts.questions import (
    BLOCK_ANSWER,
    FIX_AI,
    NONE_CLASS,
    TARGET,
    TARGET_SPAN,
    ClassName,
    Measured,
    Name,
    Section,
)
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Given,
    Reason,
    RuleError,
    listed,
)
from thirdviewbench.contracts.root import GroupName, Timestamp
from thirdviewbench.contracts.sessions import (
    SHA256,
    HarnessSessionId,
    ModelId,
    ReaderRuleForm,
    RelayPatterns,
    TokenizerName,
    WorkerFormat,
)

# How a worker failed on a turn, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind.
WorkerFailureKind = Literal["death", "timeout", "refusal"]


class ChosenReason(Reason):
    """Every reason a choice question's answer is refused for by a rule of its own, each one fixed sentence."""

    NO_PROBABILITY = "chooses a class that has no probability"


listed(ChosenReason)


class CallReason(Reason):
    """Every reason a classify call is refused for by a rule across its fields, each one fixed sentence."""

    FEWER_ATTEMPTS = "attempts are fewer than requests"


listed(CallReason)


class AnswerReason(Reason):
    """Every reason a record's find answers are refused for by a rule across its fields, each one fixed sentence: the block answers against the turn's blocks, an answer against its question's shape, the requests against the answers held."""

    NOT_THE_TURNS = "the block answers are not the turn's"
    CLASS_FOR_YES_OR_NO = "a yes-or-no question answered with a class"
    OTHER_CLASSES = "answered over classes that are not the question's"
    PROBABILITY_FOR_CHOICE = "a choice question answered with a probability"
    REQUESTS_BY_BLOCKS = "is two when the block answers are held, one otherwise"


listed(AnswerReason)


class RunReason(Reason):
    """Every reason the run record is refused for by a rule across its fields, each one fixed sentence."""

    NOT_FIND_ALONE = "names a section other than find, or none"
    PAST_THE_CAP = "parallel, parallel_peak and parallel_end never pass parallel_cap"


listed(RunReason)


class Chosen(Contract):
    """A choice question's answer as the record keeps it: the class chosen, and the probability per class."""

    model_config = ConfigDict(extra="forbid")

    choice: ClassName = Field(description="The class chosen.")
    probabilities: dict[ClassName, Annotated[float, Field(ge=0, le=1)]] = Field(
        description="One probability per class of the question, each in [0, 1]."
    )

    @model_validator(mode="after")
    def choice_among_the_classes(self) -> Self:
        """Refuse a chosen class with no probability, which the schema cannot say across fields."""

        if self.choice not in self.probabilities:
            raise RuleError(("choice",), ChosenReason.NO_PROBABILITY)

        return self


# A probability as the record keeps one, in [0, 1].
Probability = Annotated[float, Field(ge=0, le=1)]


# One question's answer as the record keeps it: a yes-or-no question's probability of yes, a choice question's chosen class with its probabilities, or None where the route refused the question.
Answered = Probability | Chosen | None


class AfterSpan(Contract):
    """The fingerprint of what follows a turn, as a record carries it: the text blocks of the span after the turn counted, whether the reader's next own turn had closed it, and both hashed, never the text."""

    model_config = ConfigDict(extra="forbid")

    blocks_after: int = Field(
        ge=0,
        description="The AI's text blocks in the span, as the record's blocks_after.",
    )
    after_closed: bool = Field(
        description="Whether the reader's next own turn had come, as the record's after_closed."
    )
    after_hash: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="sha256 over the span and the next reader turn, as the record's after_hash."
    )


class Call(Contract):
    """One classify call of a turn: the recorded backend, its usage, and one answer per question."""

    model_config = ConfigDict(extra="forbid")

    requested_model: ModelId = Field(description="The --model flag as given.")
    model: ModelId = Field(description="The model as the response reports it.")
    backend: Literal["chat"] = Field(
        description="The recorded backend as the classify record carries it: chat for both chat completions and the Responses API, regardless of --api."
    )
    endpoint: GroupName = Field(
        description="The endpoint group the call went through, by the name --endpoint gave it, in its shape, never its URL or key."
    )
    input_tokens: int | None = Field(
        description="The response's input token count, None when it reports none."
    )
    output_tokens: int | None = Field(
        description="The response's output token count, None when it reports none."
    )
    attempts: int = Field(
        ge=1,
        description="The calls classify made to the route for this answer, over every request merged here: 1 when one request was answered first time.",
    )
    requests: int = Field(
        ge=1,
        description="The classify requests merged into this call: the find call's first request and its block request when one was made, one otherwise.",
    )
    answers: dict[Name, Answered] = Field(
        description=(
            "One answer per question, by the record's readable name: the probability of "
            "yes, a choice's chosen class with its probabilities, or None where the route "
            "refused the question. The find call's first request holds every question of "
            "its section but the block questions."
        )
    )

    @model_validator(mode="after")
    def each_request_cost_an_attempt(self) -> Self:
        """Refuse fewer attempts than requests, which the schema cannot say across fields: every request merged here was answered, at one route call at least."""

        if self.attempts < self.requests:
            raise RuleError((), CallReason.FEWER_ATTEMPTS)

        return self


class AuditRecord(Contract):
    """One reader turn with the AI's work on both sides of it, asked the find call's questions. Identifiers and numbers, never text."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["record"] = Field(
        description="What the line is: a turn's record, as against a line that voids one."
    )
    session_id: HarnessSessionId = Field(
        description="The sessions record's session_id."
    )
    path: Given = Field(
        description="The session log's path as the run was given it: the path argument as typed, and under a folder the file's path beneath it, never resolved."
    )
    log_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the log's bytes as the sessions worker read them, the sessions record's log_sha256, by which the record names its log among the store's copies."
    )
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: HarnessSessionId = Field(description="The sessions record's uuid.")
    timestamp: Timestamp | None = Field(
        description="The sessions record's timestamp, None for a generic row without one."
    )
    reply_tokens: int = Field(description="The reply's length under `tokenizer`.")
    tokenizer: TokenizerName = Field(
        description="The tokenizer behind reply_tokens. One per records.jsonl, which a run under another refuses to extend."
    )
    reader_rule: ReaderRuleForm = Field(
        description="The version of the reader-turn rule the turn was read under, as the sessions record carries it, any rule that shipped. One per records.jsonl, which a run under another refuses to extend."
    )
    log_format: WorkerFormat = Field(
        description="The format adapter the turn's log was read through, as the sessions record carries it. One per records.jsonl, which a run under another refuses to extend."
    )
    relay_patterns: RelayPatterns = Field(
        description="The relay patterns the turn was kept under, as the sessions record carries it: the --relay-patterns file by its sha256, none when no file was given. One per records.jsonl."
    )
    questions_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the questions file the turn's calls were asked under, the set of record's or a candidate's. One per records.jsonl, which a run under another refuses to extend."
    )
    prompts_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the prompts file the turn's calls put around the questions and the state, the audit's shipped lines. One per records.jsonl, which a run under another refuses to extend."
    )
    reply_turns_back: int = Field(
        description="How many reader turns back the reply sat: 0 when it came right before this turn."
    )
    blocks_before: int = Field(
        ge=1,
        description="The AI's text blocks in the span before the turn, numbered from 1 in the find call's window.",
    )
    blocks_after: int = Field(
        ge=0,
        description="The AI's text blocks in the span after the turn, numbered on from the span before, so a block number in an answer reads later.",
    )
    after_closed: bool = Field(
        description="True when the reader's next own turn had come, which closes the span after the turn: with blocks_after, what a rerun compares against the log as it stands, auditing the turn again when the log's window strictly extends the record's."
    )
    after_hash: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description=(
            "sha256 over what follows the turn: the span after it as the sessions record "
            "carries it, text blocks and markers alike, and the reader's next own turn, never "
            "the text. Equal exactly when the window after the turn is the same."
        )
    )
    find: Call = Field(
        description="The call that saw the window, the AI's span before the turn, the turn and the span after it: its first request, and its block request when the overall reached the block gate, merged."
    )
    threshold: Probability = Field(
        description="The threshold `positive` was read under. One per records.jsonl, which a run under another refuses to extend."
    )
    block_gate: Probability = Field(
        description="The probability of the find call's overall at which its block request was made. One per records.jsonl, which a run under another refuses to extend."
    )
    positive: bool = Field(
        description="True when the find call's overall, read as the question set declares it, is at or above the threshold: the raw probability, whatever class a choice question chose."
    )
    code: Code = Field(
        description=(
            "The code the run that wrote the record ran under: a clean clone by its tree id, "
            "an installed distribution by its version and hash. One per records.jsonl, which a run "
            "under another refuses to extend."
        )
    )

    @model_validator(mode="after")
    def the_answers_are_the_questions_asked(self) -> Self:
        """Refuse answers the audit never writes.

        The find call's block answers come whole or not at all, the whole-span question, one per
        block before the turn and the fix question when a block follows, and the find call makes
        two requests exactly when it holds them; each block answer has its question's shape, the
        fix question's classes the blocks after the turn and none. The first request's questions
        are the set's, which the run record beside the records names.
        """

        answers = self.find.answers
        expected = block_keys(self.blocks_before, self.blocks_after)
        held = {name for name in answers if is_block_answer(name)}
        if held and held != expected:
            raise RuleError(("find", "answers"), AnswerReason.NOT_THE_TURNS)

        for name in held:
            block_answer_as_asked(
                name, answers[name], self.blocks_before, self.blocks_after
            )

        if self.find.requests != (2 if held else 1):
            raise RuleError(("find", "requests"), AnswerReason.REQUESTS_BY_BLOCKS)

        return self


class Recall(Contract):
    """How many of the known pairs the audit saw and flagged."""

    model_config = ConfigDict(extra="forbid")

    known: int = Field(description="The pairs read from --known.")
    seen: int = Field(description="Of them, the pairs some record matches.")
    positive: int = Field(description="Of those, the pairs a positive record matches.")


class RouteFailure(Contract):
    """A request of the turn's find call the route never answered, or answered with a reply the worker could not use, as the worker's record carries it."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["route"]
    failure: Failure = Field(
        description="The failure as the worker recorded it: its kind, the HTTP status beside a status kind, and its fixed words, one of the closed set the Failure contract lists."
    )


class WorkerFailure(Contract):
    """The classify worker died or timed out on the turn's request group past the audit's retries, or refused one of its requests as one it could not read: the kind and its exit code, never its stderr, which may quote a reply."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["worker"]
    failure: WorkerFailureKind = Field(
        description="How the worker failed, as its exit said: a death wrote no failure line, a timeout or a refusal named its kind."
    )
    exit_code: int = Field(description="The worker's exit code.")
    run: int = Field(
        ge=1,
        description="The worker run the death, timeout or refusal came on, counted per request group from 1 over every run that sent it, a run that died on a group ahead of it in the window included.",
    )


CallFailure = Annotated[RouteFailure | WorkerFailure, Field(discriminator="kind")]


class FailedTurn(Contract):
    """A turn the run could not record: a request the route failed or answered with a reply the worker could not use, or the worker died, timed out or refused a request it could not read.

    The turn has no record from this audit; a rerun audits it again unless a record stands whose
    window the log's does not strictly extend, from an earlier run or from another copy of the
    log this run.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: HarnessSessionId = Field(
        description="The sessions record's session_id."
    )
    path: Given = Field(
        description="The session log's path as the run was given it: the path argument as typed, and under a folder the file's path beneath it, never resolved."
    )
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: HarnessSessionId = Field(description="The sessions record's uuid.")
    attempts: int = Field(
        ge=0,
        description="The route calls the turn cost, as the worker reported them: retries included, none for a request the worker could not read or died on before answering, or never sent.",
    )
    failures: list[CallFailure] = Field(
        min_length=1,
        description="Every request of the turn that failed, in the order asked, a worker's own failure last.",
    )
    voided: list[AfterSpan] = Field(
        description=(
            "The windows of the turn's records this failure retired, by a voiding line after it "
            "in records.jsonl: those its own window strictly extends, recorded before or written "
            "this run. Empty when it retired none, a record of another window standing or none."
        )
    )


class Voided(Contract):
    """A line of records.jsonl that retires the records of one turn written before it whose windows it names.

    The turn's window grew, its audit of the grown window failed, and the records scored on
    windows the failed one strictly extends no longer stand; a record of another window stands.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["voided"] = Field(
        description="What the line is: a voiding, as against a turn's record."
    )
    session_id: HarnessSessionId = Field(
        description="The sessions record's session_id."
    )
    path: Given = Field(
        description="The session log's path as the run was given it: the path argument as typed, and under a folder the file's path beneath it, never resolved."
    )
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: HarnessSessionId = Field(description="The sessions record's uuid.")
    questions_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the questions file the failed audit asked under: one per records.jsonl."
    )
    prompts_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the prompts file the failed audit asked under: one per records.jsonl."
    )
    retired: list[AfterSpan] = Field(
        min_length=1,
        description="The windows of the records this line retires, as they carried them: a record of the turn before this line stands unless its window is among them.",
    )
    code: Code = Field(
        description="The code the run that wrote the line ran under, as the records' carry it. One per records.jsonl."
    )


# One line of records.jsonl: a turn's record, or a line that voids the turn's records before it.
RecordLine = Annotated[AuditRecord | Voided, Field(discriminator="kind")]


class SupersededTurn(Contract):
    """A turn audited again because the log's window after it strictly extends the one its record carries, more blocks after it or the reader's next turn come since. The new record stands for the turn, the earlier one superseded."""

    model_config = ConfigDict(extra="forbid")

    session_id: HarnessSessionId = Field(
        description="The sessions record's session_id."
    )
    path: Given = Field(
        description="The session log's path as the run was given it: the path argument as typed, and under a folder the file's path beneath it, never resolved."
    )
    turn_index: int = Field(description="The sessions record's turn_index.")
    uuid: HarnessSessionId = Field(description="The sessions record's uuid.")
    recorded: AfterSpan = Field(
        description="The span after the turn as the superseded record carried it."
    )
    current: AfterSpan = Field(
        description="The span after the turn as the log carries it now, and the new record with it."
    )


class RefusedLog(Contract):
    """A log the sessions worker refused, which the walk went past, by its position among the logs walked and the worker's exit code.

    Never the worker's words, which may quote the log, and never its name, which a listing may
    have stored. No turn of it has a record, so a rerun reads it again.
    """

    model_config = ConfigDict(extra="forbid")

    log: int = Field(
        ge=1,
        description="The 1-based position of the log among the logs the run walked, in walk order, which the worker's refusal names by its request.",
    )
    under: int = Field(
        ge=1,
        description="The 1-based place, among the paths the run was given, of the folder the log was walked under or of the log named outright, which tells two logs of one relative path apart.",
    )
    exit_code: int = Field(
        description="The sessions worker's exit code on the refusal."
    )


class ListedUnits(Contract):
    """The --units file whose turns alone the run covered."""

    model_config = ConfigDict(extra="forbid")

    sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The file's sha256, lowercase hex."
    )
    count: int = Field(ge=0, description="The units it lists.")


class QuestionTexts(Contract):
    """The characters of the question texts as sent: every question's instructions and class descriptions.

    The find call's whole-span question is in; its per-block questions and the fix question's
    per-block classes, which are a unit's own, are out.
    """

    model_config = ConfigDict(extra="forbid")

    find: int = Field(
        ge=0,
        description="The find call's: its first request, and the block request of a unit with no block, the whole-span question, with the fix question's own text and its class for no block.",
    )


class Run(Contract):
    """What one run of the audit did: its settings, the sessions in flight, its throughput, the turns it could not record, the logs it could not read, and the holds it waited out."""

    model_config = ConfigDict(extra="forbid")

    reader_rule: ReaderRuleForm = Field(
        description="The version of the reader-turn rule the run read every log under, any rule that shipped: the report reads every recorded rule, the resume refuses to extend under another than the current."
    )
    log_format: WorkerFormat = Field(
        description="--log-format: the format adapter the run read every log through."
    )
    relay_patterns: RelayPatterns = Field(
        description="--relay-patterns: the file by its sha256, none when no file was given."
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
    questions_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the questions file the run asked under, --questions, the set of record's or a candidate's."
    )
    prompts_sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the prompts file the run put around the questions and the state, the audit's shipped lines."
    )
    question_texts: QuestionTexts = Field(
        description="The characters of the question texts the run asked under."
    )
    measured: dict[Section, Measured] = Field(
        description="What the evaluator reads of the find section of the set the run asked under, keyed by the section: the overall and the measured leaves, by which the records' answers are scored."
    )
    block_gate: float = Field(
        ge=0,
        le=1,
        description="--block-gate: the probability of the find call's overall at which its block request was made.",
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
        description="The classify requests answered this run, the failed turns' answered requests and those a worker answered before it died included.",
    )
    attempts: int = Field(
        ge=0,
        description="The route calls the worker reported this run: every recorded call's attempts, retries included, the failed turns' and the spent calls' too; a request the worker could not read reports none.",
    )
    seconds: float = Field(ge=0, description="The run's wall time.")
    interrupted: bool = Field(
        description="True when the run ended on the user's interrupt after its sessions in flight drained: the records hold the turns audited before it, and the sessions not among them were not reached; a rerun audits them."
    )
    calls_per_minute: float = Field(
        ge=0,
        description="calls over the run's minutes.",
    )
    failed: list[FailedTurn] = Field(
        description="The turns this run could not record, in the order they failed. A rerun audits each again unless a record stands for it whose window the log's does not strictly extend."
    )
    superseded: list[SupersededTurn] = Field(
        description="The turns this run audited again, in the order recorded, because the log's window after each strictly extends the one its record carried: the new record stands, the earlier one superseded."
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
    code: Code = Field(
        description="The code the run ran under: a clean clone by its tree id over the code paths, or an installed distribution by its version and hash."
    )

    @model_validator(mode="after")
    def measured_for_the_find_section(self) -> Run:
        """Refuse a measured table that does not name the find section alone, which the report reads its rows by; the schema cannot say which keys a dict holds."""

        if set(self.measured) != {"find"}:
            raise RuleError(("measured",), RunReason.NOT_FIND_ALONE)

        return self

    @model_validator(mode="after")
    def within_the_cap(self) -> Run:
        """Hold the ramp's numbers to its cap, which the schema cannot say across fields: the start, the peak and the end never past it."""

        if (
            max(self.parallel, self.parallel_peak, self.parallel_end)
            > self.parallel_cap
        ):
            raise RuleError((), RunReason.PAST_THE_CAP)

        return self


class Copy(Contract):
    """One copy of a flagged log in the store, named by its content: a line of the store's index, sessions.jsonl, and an entry of counts.json's copies."""

    model_config = ConfigDict(extra="forbid")

    session_id: HarnessSessionId = Field(
        description="The session id the copy's records carry."
    )
    sha256: Annotated[str, Field(pattern=SHA256), TEXT_RULE] = Field(
        description="The sha256 of the copy's bytes, the stem of its file in the store: identical copies are one file, and a grown log is a new copy beside its earlier snapshot."
    )
    bytes: int = Field(ge=0, description="The copy's length in bytes.")


class CountsReason(Reason):
    """Every reason counts.json is refused for by a rule of its own, each one fixed sentence."""

    LEAF_UNCOUNTED = "names a measured leaf the run never counted"


listed(CountsReason)


class Counts(Contract):
    """The counts over every record in records.jsonl, and the run that wrote the last of them."""

    model_config = ConfigDict(extra="forbid")

    sessions: int = Field(description="Session ids with a record.")
    turns: int = Field(description="Records, one per audited turn.")
    calls: int = Field(description="Classify requests over every record's find call.")
    input_tokens: int = Field(
        description="Input tokens over every call that reported them."
    )
    output_tokens: int = Field(
        description="Output tokens over every call that reported them."
    )
    positives: int = Field(
        description="Turns whose find call's overall, as the set declares it, reached the threshold."
    )
    leaves: dict[Name, int] = Field(
        description="Per measured leaf of the find section, the positives whose find call reached the threshold on it too."
    )
    choices: dict[Name, dict[ClassName, int]] = Field(
        description="Per choice question the find call asks every turn, per class offered, the turns whose find call chose it at the threshold; a refusal or a choice below it counts nowhere."
    )
    recall: Recall | None = Field(description="The recall check, None without --known.")
    tokenizer: TokenizerName = Field(
        description="The tokenizer behind every reply_tokens."
    )
    threshold: float = Field(description="The threshold every positive was read under.")
    uncovered: list[HarnessSessionId] = Field(
        description="The uuids of positive turns no copy in the store holds: their log went away, or changed since the audit read it, before a copy was made. Empty when the run ends sound."
    )
    copies: list[Copy] = Field(
        description="The copies in the store the run's positives rest on at its end, sorted by session id and hash: a rerun after a log rotated names the new hash."
    )
    store: Given = Field(
        description=(
            "Where the copies sit: the store as --store, THIRDVIEWBENCH_STORE or the default "
            "gave it, one folder every run shares, <sha256>.jsonl per copy and sessions.jsonl "
            "indexing them."
        )
    )
    run: Run = Field(description="The run that wrote these counts.")

    @model_validator(mode="after")
    def measured_leaves_are_counted(self) -> Self:
        """Refuse a run record whose measured leaves name a leaf the counts never counted: the report would build a row from a name no count stands behind."""

        for section, measured in self.run.measured.items():
            for number, leaf in enumerate(measured.leaves):
                if leaf not in self.leaves:
                    raise RuleError(
                        ("run", "measured", section, "leaves", number),
                        CountsReason.LEAF_UNCOUNTED,
                    )

        return self


class Plan(Contract):
    """What a run over the paths would do, counted by a dry run that sends nothing."""

    model_config = ConfigDict(extra="forbid")

    sessions: int = Field(description="Session ids found under the paths.")
    done: int = Field(
        description="Of them, the sessions with nothing left to audit: every turn with a reply recorded under a window the log does not extend, or under --units no listed turn with a reply left."
    )
    selected: int = Field(
        description="The sessions a run would audit: the rest, capped by --limit."
    )
    turns: int = Field(description="Human turns in the selected sessions.")
    units: int = Field(
        description=(
            "The windows a run would send at the least, over the turns to audit of the "
            "selected sessions: one per turn per window no other copy's extends, so two copies "
            "with divergent follow-ups make two; the same whatever order the copies are walked in."
        )
    )
    grown: int = Field(
        description="Of the turns to audit, those with a record whose window after the turn some copy's log now strictly extends: audited again, the record superseded."
    )
    growth: int = Field(
        description=(
            "Of the turns to audit, those with no record that sit after the session's last "
            "recorded turn in some copy carrying one of the uuids recorded there: the log grew "
            "after the audit read it, and the dry run says per session the latest time a log "
            "holding one was modified."
        )
    )
    gaps: int = Field(
        description="Of the turns to audit, the rest with no record: before the session's first recorded turn or between recorded turns in every copy, and every such turn of a session with no record: the count to watch across rule versions."
    )
    log_refused: int = Field(
        default=0,
        description=(
            "Of the listed units, those whose session no log under the paths holds: a run "
            "refuses them, the dry run counts them."
        ),
    )
    turn_missing: int = Field(
        default=0,
        description=(
            "Of the listed units, those whose session is under the paths with the uuid in no "
            "copy of it: a run refuses them, the dry run counts them."
        ),
    )
    calls: int = Field(
        description=(
            "The classify requests a run makes when no find call's overall reaches the block "
            "gate: one per unit. A unit whose overall reaches it costs a block request more."
        )
    )

    @model_validator(mode="after")
    def every_turn_has_a_unit(self) -> Self:
        """Refuse more turns to audit than units: every turn to audit has a window to send at least."""

        if self.grown + self.growth + self.gaps > self.units:
            raise ValueError(
                f"{self.grown} grown, {self.growth} growth and {self.gaps} gaps exceed {self.units} units"
            )

        return self


def is_block_answer(name: str) -> bool:
    """Whether a find call's answer is a block question's: the whole-span question, a block's own, or the fix question."""

    return name in (TARGET_SPAN, FIX_AI) or BLOCK_ANSWER.fullmatch(name) is not None


def block_keys(blocks_before: int, blocks_after: int) -> set[str]:
    """The keys of a find call's block answers for a turn with these block counts: the whole-span question, one per block before the turn, and the fix question when a block follows it."""

    keys = {
        TARGET_SPAN,
        *(f"{TARGET}_{number}" for number in range(1, blocks_before + 1)),
    }
    if blocks_after > 0:
        keys.add(FIX_AI)

    return keys


def fix_classes(blocks_before: int, blocks_after: int) -> set[str]:
    """The classes the fix question offers a turn with these block counts: the blocks after the turn, numbered on from the blocks before it, and none."""

    first = blocks_before + 1
    numbers = range(first, first + blocks_after)

    return {str(number) for number in numbers} | {NONE_CLASS}


def block_answer_as_asked(
    name: str, answer: Answered, blocks_before: int, blocks_after: int
) -> None:
    """Refuse a block answer of another shape than its question's: a class where the whole-span or a block's yes-or-no question was asked, a probability where the fix question was, or a fix over other classes than the turn's blocks.

    Raises:
        RuleError: the answer is not one the question could have been given, at the answer's place among the find answers, so the question's name, a key of them, prints by position.
    """

    place = ("find", "answers", name)
    if name != FIX_AI:
        if isinstance(answer, Chosen):
            raise RuleError(place, AnswerReason.CLASS_FOR_YES_OR_NO)

        return

    if answer is None:
        return

    if isinstance(answer, Chosen):
        if set(answer.probabilities) != fix_classes(blocks_before, blocks_after):
            raise RuleError(place, AnswerReason.OTHER_CLASSES)

        return

    raise RuleError(place, AnswerReason.PROBABILITY_FOR_CHOICE)
