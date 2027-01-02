"""One run's summary line, written per run: each filter's answer, the format tags and the signals behind them, the scrub counts, the rank, and the sampled run of the hand check beside it."""

from typing import Literal

from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from thirdviewbench.contracts.refusal import (
    Contract,
    Text,
)
from thirdviewbench.contracts.root import (
    PUBLIC_LICENSES,
    Count,
    Domain,
    Family,
    Hash,
    NonEmpty,
    Pillar,
    SessionId,
    SourceId,
    TierWord,
    absent_when_none,
)
from thirdviewbench.contracts.survey.companion import RebuiltFrom
from thirdviewbench.contracts.survey.declared import RegistryName
from thirdviewbench.contracts.survey.run import (
    AnswerPlacement,
    EndKind,
    Figure,
    MessageRole,
    RunDate,
    RunScore,
    declared_absent,
)


class Filters(Contract):
    """Each of the five filters' answer for one run, in funnel order. True keeps the run."""

    model_config = ConfigDict(extra="forbid")

    complete: bool = Field(
        description=(
            "An opening human turn, the run ended by its own closing step, at least one assistant turn, and under "
            "the final-report kind the last assistant turn a final report with no human turn after it."
        )
    )
    resolved: bool = Field(
        description=(
            "Under a pass_fail grading, not a known failure: the run solved its task, or the set records nothing. "
            "Under fractional and none every run passes, since resolved reads unknown there; the funnel's grading "
            "says which."
        )
    )
    deduplicated: bool = Field(
        description=(
            "The best run of its slot among the runs that pass every filter before this one, by the slot order the "
            "survey's slot_rank names: a task's one slot on a source of any other pillar, a task's slot per domain "
            "bin on a research source. A run that fails one of them takes no slot."
        )
    )
    scrub_clean: bool = Field(
        description="The scrub pass left nothing it could not place."
    )
    setting: bool = Field(
        description="An agentic run has a tool call, a chat run has none."
    )


class Tags(Contract):
    """What the two format heuristics found, recorded on every run and counted per source, never a drop: the runner decides what to do with a tagged trajectory."""

    model_config = ConfigDict(extra="forbid")

    dictated_format: bool = Field(
        description="A format directive in the opening user turn. The system turns are the runner's to replace, so theirs are recorded in the signals and not read here."
    )
    own_format_instruction: bool = Field(
        description="A format directive in a later user turn, or nine in ten of at least three assistant turns one code block or one JSON value."
    )


class Directives(Contract):
    """Where a format directive was found, the first match per place as "<rule>: <phrase>", None where none was."""

    model_config = ConfigDict(extra="forbid")

    system: Text | None = Field(
        description="In a system message, each read on its own. Recorded, not a filter's: the runner replaces the system prompt."
    )
    opening_user: Text | None = Field(description="In the opening user turn.")
    later_user: Text | None = Field(
        description="In a user turn after the opening one, each read on its own."
    )
    assistant: Text | None = Field(
        description="In an assistant turn, each read on its own. Recorded beside the protocol counts."
    )


class AssistantShape(Contract):
    """How the assistant's turns are shaped, as counts, so the protocol rule reads as a share."""

    model_config = ConfigDict(extra="forbid")

    turns: int = Field(description="Assistant turns.")
    one_code_block: int = Field(
        description="Of them, the turns that are one fenced code block and nothing else, as CommonMark reads them: no text outside the fence, which runs to the end when unclosed."
    )
    one_json_value: int = Field(
        description="Of them, the turns that are one JSON object or array and nothing else."
    )


class LastUserTurn(Contract):
    """The last user turn, as the report filter reads it."""

    model_config = ConfigDict(extra="forbid")

    chars: int = Field(description="Its length in characters.")
    is_opening: bool = Field(
        description="True when it is the opening turn too: the run had one user turn."
    )
    asks_report: Text | None = Field(
        description="The ask found, as <rule>: <phrase>, None for none."
    )
    is_question: bool = Field(description="True when it ends with a question mark.")
    text_class: Literal["report_ask", "question", "request"] = Field(
        description="report_ask when an ask was found, else question when it ends with a question mark, else request."
    )


class Ending(Contract):
    """The run's last message."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole = Field(description="Who wrote it.")
    text_chars: int = Field(description="Its text's length in characters.")
    tool_calls: int = Field(description="Its tool calls.")
    explicit_final_report: bool = Field(
        description="True when the last assistant turn is an explicit finish summary, text and no tool call, with no human turn after it: the complete filter's reading, whatever the source's own tail."
    )


class Signals(Contract):
    """The raw signals the judgment filters and the final report rank are computed from, kept so a filter can be redefined as a query over the summaries."""

    model_config = ConfigDict(extra="forbid")

    directives: Directives = Field(description="The format directives found, by place.")
    assistant_shape: AssistantShape = Field(
        description="The assistant turns' shape counts, behind the protocol rule."
    )
    later_human_turns: int = Field(description="Human turns after the opening one.")
    last_user_turn: LastUserTurn | None = Field(
        description="The last user turn, None when the run has none."
    )
    ending: Ending | None = Field(
        description="The last message, None when the run has none."
    )


class Scrub(Contract):
    """What the scrub pass did to one run's text, as counts of replacements per class, and what it saw but could not place."""

    model_config = ConfigDict(extra="forbid")

    listed: int = Field(description="Replacements the private list made, first of all.")
    scaffold: int = Field(description="The source's own strings replaced.")
    credentials: int = Field(
        description="URL user names and passwords replaced with the person's login, the password gone."
    )
    emails: int = Field(
        description="Addresses replaced with the person's login at the run's fictional zone."
    )
    home_paths: int = Field(
        description="Home folders whose account became the person's login, a generic account left."
    )
    hosts: int = Field(
        description="Public addresses replaced with private ones, a private address left."
    )
    hostnames: int = Field(
        description="Host names under a private suffix replaced with a role word and a number under the run's zone."
    )
    targets: int = Field(
        description="Shell prompts, login targets and mentions of account@host at a private-suffix host, a bare host or an address, replaced with a login of the run's at a host of the run's, a generic account and code left alone."
    )
    leftovers: int = Field(
        description="What the pass saw and could not place: none, since the token pass places every account@host it does not leave on purpose, kept on the record as the diagnostic scrub_clean reads."
    )


class Rank(Contract):
    """The rank signals of one run."""

    model_config = ConfigDict(extra="forbid")

    new_repository: bool = Field(
        description="The first run of its repository among the runs in the pool."
    )
    new_task_kind: bool = Field(
        description="The first run of its task kind among the runs in the pool."
    )
    new_language: bool = Field(
        description="The first run of its language among the runs in the pool."
    )
    final_report: bool = Field(
        description="The last assistant turn is a message with text and no tool call, with no human turn after it."
    )
    final_stretch_tokens: Count = Field(
        description=(
            "The conversation tokens of the run's last assistant message and the message before it, the finish "
            "summary and what led to it: the final stretch a run's facts are read against. A tool output before "
            "the last message counts nothing, so the stretch is the final reply alone when one precedes it. 0 "
            "when the run has no assistant message."
        )
    )
    conversation_tokens: Count = Field(
        description=(
            "The run's tokens less every tool output: the user's text, the assistant's text and the rendered tool "
            "calls. The one count every pick reads, so a raw stdout dump sways no selection: the deduplication "
            "slot's tie-break, the haystack rank and the length bucket."
        )
    )
    tool_output_tokens: Count = Field(
        description="The tokens of every tool result's text, summed: with conversation_tokens, the run's tokens whole."
    )
    largest_tool_output_tokens: Count = Field(
        description="The tokens of the longest tool result, 0 for a run with none: what a build's cap on one tool output is read against."
    )
    last_turn_asks_report: bool = Field(
        description="The last user turn asks for a report, a summary or a write-up: a bonus, since the benchmark appends its own final query."
    )


def survey_figures(rank: Rank) -> dict[str, Figure]:
    """The survey's own figures on every summary: the rank block's three token counts under their declared names, as floats, where a table reads every per-run measure beside the adapter's."""

    return {
        "conversation_tokens": float(rank.conversation_tokens),
        "tool_output_tokens": float(rank.tool_output_tokens),
        "largest_tool_output_tokens": float(rank.largest_tool_output_tokens),
    }


class RunSummary(Contract):
    """One run's summary: identifiers, counts, each filter's answer, the signals and the rank. Of the run's text only what a heuristic matched, 80 characters at most."""

    model_config = ConfigDict(extra="forbid")

    source: NonEmpty = Field(description="The source's name in the registry.")
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    family: Family = Field(description="The source's family.")
    raw_session_sha256: SessionId = Field(
        description="The session's id, the tier's own raw session hash: the SHA-256 of its bytes, one JSON line per message after the scrub and before the build's cut."
    )
    source_id: SourceId = Field(
        description="The run's id in the source, under the id's one rule."
    )
    pillar: Pillar = Field(
        description="The source's pillar, which the run's setting derives from."
    )
    domain: Domain | None = Field(
        default=None,
        description=(
            "The field of a research run's question, one of five closed words, as the run carries it; None, and "
            "absent when written, on a run of another pillar, which never carries one, on a run of a source "
            "declaring no domain field or whose table row declares the task outside the five, each with its fact "
            "counted, and on a refused row of a source reading the domain per run. A research row without a "
            "problem carries the word or one of the two facts, else the contract refuses it."
        ),
    )
    session_model: NonEmpty | None = Field(
        description="The model that produced the run: the record's own, else the model the registry declares for the source, else None, the tier's own constraint: the text as the dataset gives it, never blank."
    )
    model_declared: bool = Field(
        description="True when session_model is the registry's declared model, the record naming none; False when the record names it, or none is known."
    )
    repository: NonEmpty | None = Field(
        description="The repository the run worked in, None for a source without repositories and never empty: a scrub that empties the name is refused, since an empty name would gather runs from different repositories as one."
    )
    task: NonEmpty = Field(
        description="The task instance, scrubbed as every stored text is."
    )
    task_sha256: Hash = Field(
        description="The SHA-256 of the task before the scrub: the hash the deduplication uses, the same for one task instance across its runs whatever each run's placeholders, never the raw value."
    )
    repo_sha256: Hash | None = Field(
        description="The same hash over the repository's name before the scrub, the one the same-repo counts group by, None without a repository."
    )
    task_kind: NonEmpty = Field(description="What kind of task the run attempted.")
    language: NonEmpty = Field(
        description="The programming language of the repository, or the natural language of a chat."
    )
    license: Text = Field(description="The upstream license tag.")
    tier: TierWord = Field(
        description="The tier the source's data goes to by its license, public or private. Recorded, never a filter."
    )
    verifiable: bool = Field(
        description="The set ships tests or reference answers for the task. Recorded, never a filter."
    )
    resolved: bool | None = Field(
        description="Whether the run solved its task as the set records it under a pass_fail grading, None where it records nothing and on every run of a fractional or none source. The resolved stage drops False alone, a pass_fail source's record."
    )
    score: RunScore | None = Field(
        default=None,
        description="The source's score of the run under a fractional grading, a number in 0 to 1, strict, which the deduplication prefers the higher of; None, and absent when written, under the other two words and on a fractional run left no figure.",
    )
    end_kind: EndKind = Field(
        description="The kind of end the adapter declared for the run, the one the complete filter read its end by: final_report, the turns' rule; source_end, the source's own end state. Recorded, so the funnel counts the pool by it under --refilter too."
    )
    tokenizer: Text = Field(description="The tokenizer behind every token count.")
    tokens: Count = Field(
        description="The run's length: every message's text and tool calls, after the scrub. Recorded; every pick reads the rank's conversation_tokens instead."
    )
    bytes: Count = Field(
        description="The id form's length: one JSON line per message after the scrub, the kind and the provenance left out, the bytes the run id hashes; the tier's stored log is longer by those two fields."
    )
    turns: Count = Field(description="Messages, of every role.")
    human_turns: Count = Field(
        description="Messages of the human kind, among the turns."
    )
    filters: Filters = Field(description="Each filter's answer.")
    tags: Tags = Field(description="The two format heuristics' findings, recorded.")
    signals: Signals = Field(
        description="The raw signals the judgment filters are computed from."
    )
    scrub: Scrub = Field(description="The scrub pass's counts.")
    rank: Rank = Field(description="The rank signals.")
    same_repo_sessions: int = Field(
        description=(
            "For a run in the pool, the whole runs of its repository and session model on another task: what a build "
            "takes its same-repo haystack from, by repository and task over the sessions index. 0 otherwise, and "
            "for a source without repositories."
        )
    )
    same_repo_bytes: int = Field(description="Bytes over those runs.")
    answer_placement: AnswerPlacement | None = Field(
        default=None,
        description="The adapter's note beside a rebuilt closing turn, how the stored final answer sits against the trace; None, and absent when written, for a run with no such turn.",
    )
    problems: tuple[Text, ...] = Field(
        description=(
            "What the run lacks or its adapter healed, each name once, empty for a sound run: the adapter's named "
            "problems with a row it kept, then, over a run it read, an assistant turn, when the source says the run "
            "ended without one, and the session model, when the source records none for an agentic run. "
            "A recorded signal, never a filter, allowed only where the roles, contents and task identity stay intact "
            "and the repair is unambiguous, or where the row was not read at all and stands as an empty run of zero "
            "turns, never complete."
        )
    )
    facts: dict[Text, int] = Field(
        default_factory=dict,
        exclude_if=lambda counts: not counts,
        description="The run's counted facts by name, each with its count, as the adapter recorded them: never a filter and never a hold on the shortlist; empty, and absent when written, for a run with none.",
    )
    figures: dict[NonEmpty, Figure] = Field(
        description=(
            "The run's per-run measures by name, each a finite float: the adapter's as it recorded them, then the "
            "rank's three token counts under the names survey_figures gives, so a table reads them where it reads "
            "every measure. Never a filter and never summed into the funnel."
        ),
    )
    adapter_version: Text = Field(description="The adapter's version.")
    companion: RebuiltFrom | None = Field(
        default=None,
        description=(
            "What the opening human turn was rebuilt from: the opener repository's commit, or the sibling record's "
            "key fields and id under a sibling-hosted opener part; None, and absent when written, for a run without one: the "
            "source declares none, the run opens with a recorded human turn, or its slug was unlisted, its file unread "
            "or no sibling carried the text, which the problems and the facts say."
        ),
    )
    dated: RunDate | None = Field(
        default=None,
        description="When the run happened and where the adapter read it, beside the companion commit it chose; None, and absent when written, for a run without a date.",
    )

    @model_serializer(mode="wrap")
    def written(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """The line as written, the domain, the companion, the date, the answer placement and the score keys left out when there is none."""

        dumped = handler(self)
        for key in ("domain", "companion", "dated", "answer_placement", "score"):
            dumped = absent_when_none(dumped, key)

        return dumped

    @model_validator(mode="after")
    def pillar_fits_model_family_and_tier(self) -> RunSummary:
        """What Run and the tier's Source refuse, refused here too, so a saved line the refilter republishes meets the same rules.

        A chat run records no session model, a domain is on a research run alone, a research row
        without a problem carries one or a declared-absence fact, the family is chat exactly when
        the pillar is, and a public tier comes under a license of the allow list.
        """

        if self.pillar == "chat" and self.session_model is not None:
            raise ValueError("a chat run records no session model")

        if self.pillar != "research" and self.domain is not None:
            raise ValueError("a domain is on a research run alone")

        if (
            self.pillar == "research"
            and self.domain is None
            and not self.problems
            and not declared_absent(self.facts)
        ):
            raise ValueError(
                "a research row without a problem carries a domain or a declared-absence fact"
            )

        if self.model_declared and self.session_model is None:
            raise ValueError("a declared model is a model")

        if (self.pillar == "chat") != (self.family == "chat"):
            raise ValueError("the family is chat exactly when the pillar is chat")

        if self.tier == "public" and self.license not in PUBLIC_LICENSES:
            raise ValueError("a public tier comes under a license of the allow list")

        return self

    @model_validator(mode="after")
    def repository_with_its_hash(self) -> RunSummary:
        """A repository and its hash come together or not at all, which the schema cannot say."""

        if (self.repository is None) != (self.repo_sha256 is None):
            raise ValueError("repository and repo_sha256 are both set or both None")

        return self

    @model_validator(mode="after")
    def human_turns_within_turns(self) -> RunSummary:
        """The user's turns are among the turns, as the tier's session line holds too."""

        if self.human_turns > self.turns:
            raise ValueError(
                f"human_turns {self.human_turns} exceeds turns {self.turns}"
            )

        return self

    @model_validator(mode="after")
    def token_counts_add_up(self) -> RunSummary:
        """The conversation tokens and the tool-output tokens are the run's tokens split in two, the largest tool output among the latter, and the figures carry the three counts the rank does: one count, written twice, never two."""

        split = self.rank.conversation_tokens + self.rank.tool_output_tokens
        if split != self.tokens:
            raise ValueError(
                f"conversation_tokens and tool_output_tokens sum to {split}, not tokens {self.tokens}"
            )

        if self.rank.largest_tool_output_tokens > self.rank.tool_output_tokens:
            raise ValueError(
                f"largest_tool_output_tokens {self.rank.largest_tool_output_tokens} exceeds tool_output_tokens {self.rank.tool_output_tokens}"
            )

        for name, count in survey_figures(self.rank).items():
            if self.figures.get(name) != count:
                raise ValueError(f"figures lacks the rank's {name}")

        return self


class HandCheckRun(Contract):
    """One sampled run for the hand check of the three judgment heuristics: the verdicts, the signals, and the scrubbed text they were read from, enough for each decision by eye."""

    model_config = ConfigDict(extra="forbid")

    raw_session_sha256: SessionId = Field(
        description="The session's raw hash, as the summary has it."
    )
    registry: RegistryName = Field(
        description="The registry the source came from, its role: public for the package's own, else the --sources-dir registry's name."
    )
    source_id: SourceId = Field(
        description="The run's id in the source, under the id's one rule."
    )
    no_dictated_format: bool = Field(description="The heuristic's verdict.")
    no_own_format_instruction: bool = Field(description="The heuristic's verdict.")
    last_turn_asks_report: bool = Field(
        description="The heuristic's verdict, the rank signal."
    )
    signals: Signals = Field(description="What the heuristics read.")
    system: list[Text] = Field(
        description="Each system message's text, whole up to a cap of 20000 characters."
    )
    human_turns: list[Text] = Field(
        description="Each user turn's text, whole up to a cap of 8000 characters."
    )
    assistant_turns: list[Text] = Field(
        description="Each assistant turn's text, its first 300 characters, for the protocol decision."
    )
    final_assistant: Text | None = Field(
        description="The last assistant message's text, whole up to a cap of 4000 characters, None without one."
    )
