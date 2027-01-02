"""The rules a summary answers, for a read run in the worker and again for a saved line under --refilter: the filters, the facts the survey names, the token counts and the rank."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from thirdviewbench.contracts.survey.run import Grading, Message, Run
from thirdviewbench.contracts.survey.summary import (
    Filters,
    Rank,
    RunSummary,
    Scrub,
    Signals,
)
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.survey.rules.filters import has_assistant_turn, tags_of
from thirdviewbench.data.survey.sources.records import rendered_call, rendered_text

# The filters in the order the funnel applies them.
FUNNEL_ORDER = tuple(Filters.model_fields)


# The filters a run passes before the deduplication takes its slot.
AHEAD_OF_DEDUPLICATION = FUNNEL_ORDER[: FUNNEL_ORDER.index("deduplicated")]


# A problem the survey itself names on a summary, beside the ones an adapter names for a row it healed and kept: an agentic run whose source records no model.
MODEL_NOT_RECORDED = "session model not recorded by the source"


# The other: a run the source says ended that holds no assistant turn, a record the harness closed before the model spoke, which complete refuses under every end kind.
NO_ASSISTANT_TURN = "ended with no assistant turn"


# The fact the survey counts on a read run of a fractional source that carries no score, the hub's word for it: an errored run the source left no figure for, read as any other, its score absent and resolved unknown.
NO_SCORE = "no score: errored run"


type ModelKey = tuple[str, str | None]


type RepositoryKey = tuple[str, str | None, str]


@dataclass(frozen=True)
class Keys:
    """The grouping keys of one run, from its task and repository before the scrub, hashed and never stored raw: identical raw values match across runs whatever each run's placeholders."""

    task: str
    repository: str | None


def key_of(value: str) -> str:
    """The SHA-256 hex of the value, whole: the task and repository hashes a summary carries."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def keys_of(run: Run) -> Keys:
    """The run's grouping keys, read before the scrub."""

    return Keys(
        key_of(run.task), None if run.repository is None else key_of(run.repository)
    )


def message_tokens(messages: Sequence[Message], counter: Counter) -> list[int]:
    """Per message, the tokens of its text and its tool calls as a reader shows them, a cut tool output with the marker the renderer adds, counted in one batch."""

    texts = [rendered_text(message) for message in messages]
    calls = [rendered_call(call) for message in messages for call in message.tool_calls]
    counts = counter([*texts, *calls])

    per_message = counts[: len(texts)]
    position = len(texts)
    for index, message in enumerate(messages):
        width = len(message.tool_calls)
        per_message[index] += sum(counts[position : position + width])
        position += width

    return per_message


def conversation_tokens(
    messages: Sequence[Message], per_message: Sequence[int]
) -> list[int]:
    """Per message, the tokens the picks read: the message's own count, 0 for a tool result, whose text is a tool's output and none of the conversation's.

    The one count behind every selection step, so a raw stdout dump sways none: the deduplication
    slot's tie-break, the haystack rank, the length bucket and the final stretch.
    """

    return [
        0 if message.kind == "tool_result" else count
        for message, count in zip(messages, per_message, strict=True)
    ]


def tool_output_tokens(
    messages: Sequence[Message], per_message: Sequence[int]
) -> list[int]:
    """Per tool result, its tokens, in message order: what conversation_tokens leaves out, recorded whole and at its largest."""

    return [
        count
        for message, count in zip(messages, per_message, strict=True)
        if message.kind == "tool_result"
    ]


def final_stretch(messages: Sequence[Message], per_message: Sequence[int]) -> int:
    """The tokens of the final stretch, over the per-message counts given: the last assistant message and the message before it, 0 without an assistant message.

    Over the conversation tokens a tool output before the last message counts nothing, so the
    stretch is the final reply alone when one precedes it.
    """

    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role != "assistant":
            continue

        return sum(per_message[max(index - 1, 0) : index + 1])

    return 0


def counted_rank(messages: Sequence[Message], per_message: Sequence[int]) -> Rank:
    """The rank's four counts from the messages' tokens, every answer False until rank_of reads the signals: the conversation tokens, the tool-output tokens, the largest tool output and the final stretch over the conversation tokens."""

    conversation = conversation_tokens(messages, per_message)
    outputs = tool_output_tokens(messages, per_message)

    return Rank(
        new_repository=False,
        new_task_kind=False,
        new_language=False,
        final_report=False,
        final_stretch_tokens=final_stretch(messages, conversation),
        conversation_tokens=sum(conversation),
        tool_output_tokens=sum(outputs),
        largest_tool_output_tokens=max(outputs, default=0),
        last_turn_asks_report=False,
    )


def problems_of(run: Run, session_model: str | None) -> tuple[str, ...]:
    """What the run's adapter healed and reported, then what a run it read lacks, an assistant turn where the source says the run ended and an agentic run's session model when the source records none, each name once."""

    names = list(run.problems)

    # A run of no turns was never read: its adapter's problem says why, and nothing is said of a model it never showed.
    if not run.messages:
        return tuple(dict.fromkeys(names))

    if run.ended and not has_assistant_turn(run.messages):
        names.append(NO_ASSISTANT_TURN)
    if run.setting == "agentic" and session_model is None:
        names.append(MODEL_NOT_RECORDED)

    return tuple(dict.fromkeys(names))


def not_failed(resolved: bool | None, grading: Grading) -> bool:
    """The resolved stage's answer under the source's grading: under pass_fail the run is no known failure, solved or recorded as nothing; under fractional and none every run passes, since resolved reads unknown there.

    funnel.json names the word beside the stage.
    """

    match grading:
        case "pass_fail":
            return resolved is not False
        case "fractional" | "none":
            return True
        case _:
            assert_never(grading)


def facts_under(
    facts: Mapping[str, int], grading: Grading, score: float | None, read: bool
) -> dict[str, int]:
    """The counted facts as the summary stores them under the grading declared now: the adapter's, the survey's own NO_SCORE left out, then NO_SCORE once on a read run of a fractional source that carries no score.

    The one rule the worker answers for a read run and the refilter answers again for a saved
    line, so the fact follows the word declared now and never the word the line was saved under.
    Read is the record's own kind, never its turn count: the worker's placeholder for a row it
    could not read, of the unread kind, carries no outcome and gains none, while a record read
    whole with no turns is read all the same.
    """

    kept = {name: count for name, count in facts.items() if name != NO_SCORE}
    if grading == "fractional" and score is None and read:
        kept[NO_SCORE] = 1

    return kept


def filters_of(
    complete_run: bool,
    fits: bool,
    resolved: bool | None,
    scrub: Scrub,
    grading: Grading,
) -> Filters:
    """Every filter's answer from what the summary records under the source's grading, deduplicated left True for the first pass, which gives each task's slot to its best run. The one function the worker and --refilter both answer with."""

    return Filters(
        complete=complete_run,
        resolved=not_failed(resolved, grading),
        deduplicated=True,
        scrub_clean=scrub.leftovers == 0,
        setting=fits,
    )


def rank_of(signals: Signals, counted: Rank) -> Rank:
    """The rank from what the summary records: the counts as counted, the final report and the report ask read from the signals, the diversity ones left False for the pass in stream order. The one function the worker and --refilter both answer with."""

    asks_report = False
    if signals.last_user_turn is not None:
        asks_report = signals.last_user_turn.asks_report is not None

    final_report = False
    if signals.ending is not None:
        final_report = signals.ending.explicit_final_report

    return counted.model_copy(
        update={
            "new_repository": False,
            "new_task_kind": False,
            "new_language": False,
            "final_report": final_report,
            "last_turn_asks_report": asks_report,
        }
    )


# The task kind of a row the adapter refused, which stands as an empty run: no kind of the set's own was read.
UNREAD_KIND = "unread"


def passes(summary: RunSummary, names: Sequence[str]) -> bool:
    """Whether the run passes every filter named."""

    return all(getattr(summary.filters, name) for name in names)


def refiltered(summary: RunSummary, grading: Grading) -> RunSummary:
    """The summary with every rule-dependent answer taken again from what it records under the grading declared now, so a saved summary answers the current rules: the filters, the survey's own fact, the tags, the final report and the report ask.

    complete and setting were read from the text and stay, as do the adapter's facts.
    """

    return summary.model_copy(
        update={
            "filters": filters_of(
                summary.filters.complete,
                summary.filters.setting,
                summary.resolved,
                summary.scrub,
                grading,
            ),
            "facts": facts_under(
                summary.facts, grading, summary.score, summary.task_kind != UNREAD_KIND
            ),
            "tags": tags_of(summary.signals),
            "rank": rank_of(summary.signals, summary.rank),
            "same_repo_sessions": 0,
            "same_repo_bytes": 0,
        }
    )


def whole(summary: RunSummary) -> bool:
    """Whether the run is what a haystack episode must be: complete, scrub clean, and of its setting."""

    return passes(summary, ("complete", "scrub_clean", "setting"))


def model_key(summary: RunSummary) -> ModelKey:
    """The pillar and session model a haystack comes from."""

    return summary.pillar, summary.session_model


def repository_group(summary: RunSummary) -> RepositoryKey | None:
    """The pillar, session model and repository same-repo candidates come from, None without a repository."""

    if summary.repo_sha256 is None:
        return None

    return (*model_key(summary), summary.repo_sha256)
