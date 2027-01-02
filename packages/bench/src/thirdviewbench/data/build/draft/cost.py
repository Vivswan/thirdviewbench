"""The cost model: the estimate from the counts, the tally that adds it up before the first paid call, and the lines that say the estimate or what the ledger counted.

The words around the session in each call are counted from the loaded prompts file, rendered over
an empty session under the run's tokenizer, so the estimate follows the words a run sends and no
constant drifts from them when the prompts file changes.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from thirdviewbench.contracts.draft import DraftPrompts
from thirdviewbench.data.audit.call.tokens import Counter
from thirdviewbench.data.build.draft.prompts import (
    fact_messages,
    fact_score_messages,
    query_messages,
    query_score_messages,
)
from thirdviewbench.data.build.draft.records import Cost, ModelCost, Settings

# One candidate query, wherever it goes: a drafter's reply, the scorer's state, the embedder's text.
QUERY_TOKENS = 40

# One candidate fact, the same way.
FACT_TOKENS = 30

# What a scorer answers per candidate, three probabilities under their names.
SCORE_OUTPUT_TOKENS = 20


@dataclass(frozen=True)
class Overheads:
    """The tokens of the words around the session in each kind of call, under the run's tokenizer.

    The drafter's queries call and facts call are rendered with an empty session and query, the
    scorer's query call and fact call with one empty candidate as well.
    """

    query_call: int
    fact_call: int
    query_score: int
    fact_score: int


def overheads_of(
    texts: DraftPrompts,
    candidates: int,
    counter: Counter,
) -> Overheads:
    """Each kind of call rendered from the loaded prompts file over an empty session, its messages counted under the run's tokenizer and summed.

    The session's own tokens add to these counts in the estimate.
    """

    conversations = [
        query_messages(texts, "", candidates, []),
        fact_messages(texts, "", "", candidates, []),
        query_score_messages(texts, "", [""]),
        fact_score_messages(texts, "", "", [""]),
    ]
    counts = counter(
        [message.content for conversation in conversations for message in conversation]
    )
    totals = []
    at = 0
    for conversation in conversations:
        totals.append(sum(counts[at : at + len(conversation)]))
        at += len(conversation)

    return Overheads(*totals)


@dataclass(frozen=True)
class Charge:
    """One lot charged to a model: the calls, and each token count with the calls whose reply reported it, so an unreported side adds nothing and never a zero."""

    calls: int
    input_tokens: int = 0
    output_tokens: int = 0
    input_reported: int = 0
    output_reported: int = 0


@dataclass
class Totals:
    """One model's running totals: the calls, and each token count with the calls that reported it when measured."""

    measured: bool
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_reported: int = 0
    output_reported: int = 0

    def add(self, charge: Charge) -> None:
        """One more lot."""

        self.calls += charge.calls
        self.input_tokens += charge.input_tokens
        self.output_tokens += charge.output_tokens
        self.input_reported += charge.input_reported
        self.output_reported += charge.output_reported

    def cost(self) -> ModelCost:
        """The totals as the report carries them, the reported counts None in the estimate, which loses nothing: the measured cost is the ledger's."""

        return ModelCost(
            calls=self.calls,
            lost=None,
            input_tokens=self.input_tokens,
            input_reported=self.input_reported if self.measured else None,
            output_tokens=self.output_tokens,
            output_reported=self.output_reported if self.measured else None,
        )


@dataclass
class Tally:
    """Every model's totals, in the order the models were first charged: the estimate's, which report nothing, or the measured ones."""

    measured: bool = True
    models: dict[str, Totals] = field(default_factory=dict)

    def charge(self, model: str, charge: Charge) -> None:
        """Charge one model one lot."""

        self.models.setdefault(model, Totals(self.measured)).add(charge)

    def cost(self) -> Cost:
        """The totals as the report carries them."""

        return Cost(
            models={model: totals.cost() for model, totals in self.models.items()}
        )


def estimate(
    settings: Settings, session_tokens: Iterable[int], overheads: Overheads
) -> Cost:
    """The cost of drafting the sessions, from the counts and the rendered prompt words alone.

    Every drafter makes one queries call and one facts call per kept query; every scorer, the
    pilot ones too, one call over the candidate queries and one over each kept query's candidate
    facts; the embedder one call per list, the candidate queries and each kept query's candidate
    facts.
    """

    drafters = len(settings.drafters)
    candidates = settings.candidates
    queries = settings.queries
    judges = [*settings.scorers, *settings.pilot_scorers]
    tally = Tally(measured=False)
    for tokens in session_tokens:
        for drafter in settings.drafters:
            tally.charge(
                drafter,
                Charge(
                    1, tokens + overheads.query_call, (candidates + 1) * QUERY_TOKENS
                ),
            )
            tally.charge(
                drafter,
                Charge(
                    queries,
                    queries * (tokens + overheads.fact_call + QUERY_TOKENS),
                    queries * candidates * FACT_TOKENS,
                ),
            )

        query_candidates = drafters * (candidates + 1)
        fact_candidates = drafters * candidates
        for judge in judges:
            tally.charge(
                judge,
                Charge(
                    1,
                    tokens + overheads.query_score + query_candidates * QUERY_TOKENS,
                    query_candidates * SCORE_OUTPUT_TOKENS,
                ),
            )
            tally.charge(
                judge,
                Charge(
                    queries,
                    queries
                    * (
                        tokens
                        + overheads.fact_score
                        + QUERY_TOKENS
                        + fact_candidates * FACT_TOKENS
                    ),
                    queries * fact_candidates * SCORE_OUTPUT_TOKENS,
                ),
            )

        tally.charge(settings.embedder, Charge(1, query_candidates * QUERY_TOKENS, 0))
        tally.charge(
            settings.embedder,
            Charge(queries, queries * fact_candidates * FACT_TOKENS, 0),
        )

    return tally.cost()


def over_calls(reported: int | None, calls: int) -> str:
    """The clause saying over how many of the calls a count was reported, empty for the estimate, which reports nothing."""

    return "" if reported is None else f" over {reported} of {calls} calls"


def lost_words(lost: int | None) -> str:
    """The clause saying how many calls were lost, a record never read for them, empty for the estimate and for none."""

    if not lost:
        return ""

    return f" {lost} lost,"


def cost_words(totals: ModelCost) -> str:
    """The calls, the lost ones when any, and the tokens in and out, each count once measured with the calls that reported it."""

    return (
        f"{totals.calls} calls,{lost_words(totals.lost)} {totals.input_tokens} input tokens"
        f"{over_calls(totals.input_reported, totals.calls)}, {totals.output_tokens} output "
        f"tokens{over_calls(totals.output_reported, totals.calls)}"
    )


def summed(costs: Sequence[ModelCost]) -> ModelCost:
    """Every model's cost in one, a reported count None when the costs are the estimate's."""

    reported = [c.input_reported for c in costs if c.input_reported is not None]
    output_reported = [
        c.output_reported for c in costs if c.output_reported is not None
    ]
    lost = [c.lost for c in costs if c.lost is not None]

    return ModelCost(
        calls=sum(c.calls for c in costs),
        lost=sum(lost) if lost else None,
        input_tokens=sum(c.input_tokens for c in costs),
        input_reported=sum(reported) if reported else None,
        output_tokens=sum(c.output_tokens for c in costs),
        output_reported=sum(output_reported) if output_reported else None,
    )


def cost_lines(opening: str, cost: Cost) -> list[str]:
    """One line per model and one over all of them, each opening with the word given: the calls and the tokens in and out, each count once measured with the calls that reported it."""

    lines = [
        f"{opening}: {model}: {cost_words(totals)}"
        for model, totals in cost.models.items()
    ]
    lines.append(
        f"{opening}: all models: {cost_words(summed(list(cost.models.values())))}"
    )

    return lines


def session_tokens_of(settings: Settings, counts: Sequence[int]) -> str:
    """The line before the estimate's: how many sessions, their tokens, and that no redraft round is counted."""

    return (
        f"estimate: {len(counts)} session(s), {sum(counts)} session tokens under "
        f"{settings.tokenizer}, the base path with no redraft round"
    )
