"""The survey's other mode: the outputs rebuilt from the summaries already under --out, under the current rules and the tier table the run recorded, without the hub."""

import sys
from pathlib import Path

from thirdviewbench.code import PUBLIC_SIDE, SOURCES_SIDE
from thirdviewbench.contracts.survey.funnel import Funnel, Tagged
from thirdviewbench.contracts.survey.summary import HandCheckRun
from thirdviewbench.contracts.survey.tiers import FileTiers, ShippedTiers, TiersRan
from thirdviewbench.data.audit.call.tokens import tokenizer_name
from thirdviewbench.data.survey.outputs.outputs import (
    FUNNEL,
    HAND_CHECK,
    OUTPUTS,
    SUMMARIES,
    held_to_grading,
    placed_lines,
    publish,
    read_funnel,
    staged,
    write_json,
)
from thirdviewbench.data.survey.passes.settle import Labels, Placed, disk_line, settle
from thirdviewbench.data.survey.passes.slots import Rules
from thirdviewbench.data.survey.rules.rules import FUNNEL_ORDER
from thirdviewbench.data.survey.rules.tiers import TierTable
from thirdviewbench.data.survey.run import Options, sides_pinned
from thirdviewbench.readers.unread import stat_of

# Why a refilter without --tiers refuses, by the source funnel.json recorded: it is held to the shipped table that ran, by the same bytes, and a --tiers file ranks any record.
TIERS_REFUSED = {
    "shipped": "the shipped table changed since this survey; pass --tiers with the table that ran",
    "file": "this survey ran under a --tiers file; pass --tiers with the table that ran",
}


# A record's table in a line, by its source; the shipped file's or a --tiers file's hash follows, an opaque figure.
TABLE_WORDS = {
    "shipped": "the shipped table",
    "file": "the --tiers file",
}


def refilter_table(given: TierTable, earlier: Funnel) -> TierTable:
    """The table a refilter ranks by: a --tiers file as given, whatever funnel.json recorded, else the shipped table where the record names it by the same bytes.

    A --tiers file of the shipped bytes stays a file record: the shipped default never stands in
    for a file the operator passed.

    Raises:
        ValueError: no --tiers file was given and the record names another table than the shipped one, named with funnel.json, the field and what to pass, by TIERS_REFUSED.
    """

    if given.ran.source == "file":
        return given

    recorded = earlier.tiers
    if isinstance(recorded, ShippedTiers) and given.ran.ref == recorded.ref:
        return given

    raise ValueError(f"{FUNNEL}: tiers: {TIERS_REFUSED[recorded.source]}")


def table_named(ran: TiersRan) -> str:
    """The record's table in a line: its kind by TABLE_WORDS, the hash after it."""

    return f"{TABLE_WORDS[ran.source]} {ran.ref}"


def replaced_table(
    recorded: TiersRan, ran: ShippedTiers | FileTiers
) -> TiersRan | None:
    """The recorded table where the refilter ranks by other bytes, None where it ranks by the bytes recorded."""

    if recorded.ref == ran.ref:
        return None

    return recorded


def refilter_under(
    options: Options,
    earlier: Funnel,
    sampled: list[Placed],
    staging: Path,
    tiers: TierTable,
) -> Funnel:
    """The refilter's work under its staging folder: the two passes over the saved summaries under the table and the grading declared now, the publish, funnel.json naming that grading, the table replaced where one was, and the refilter's own code.

    No worker spawns, so the sides are read once. A table replaced is said on stderr too, after the
    publish, so the line stands for a move that happened.
    """

    out = options.out
    replaced = replaced_table(earlier.tiers, tiers.ran)
    sides = sides_pinned(options)
    settling, reach = settle(
        out / SUMMARIES,
        staging,
        sampled,
        Labels(earlier.source, earlier.registry, options.source.pillar),
        tokenizer_name(earlier.settings.tokenizer),
        earlier.settings.reach_tokens,
        options.shortlist,
        Rules(tiers, options.source.grading),
    )
    funnel = earlier.model_copy(
        update={
            "tiers": tiers.ran,
            "tiers_before": replaced,
            "runs_in": len(settling.tokens),
            "grading": options.source.grading,
            "after": settling.after,
            "runs_out": settling.after[FUNNEL_ORDER[-1]],
            "end_kinds": settling.end_kinds,
            "tagged": Tagged(**settling.tagged),
            "problems": settling.problems,
            "answer_placements": settling.answer_placements,
            "facts": settling.facts,
            "refiltered": True,
            "code": sides[PUBLIC_SIDE],
            "sources_code": sides[SOURCES_SIDE],
        }
    )
    write_json(staging / FUNNEL, funnel)
    publish(out, staging, OUTPUTS)
    if replaced is not None:
        print(
            f"tiers: ranked by {table_named(tiers.ran)} in place of {table_named(replaced)}",
            file=sys.stderr,
        )
    print(disk_line(reach), file=sys.stderr)

    return funnel


def refilter(options: Options) -> Funnel:
    """Rebuild the outputs under --out from the summaries.jsonl already there, under the current rules and the --tiers file given, else the shipped table the run recorded, without the hub.

    The same two passes under the source's grading as declared now, the hand check's verdicts
    refreshed, the shortlist under the command's own caps, and funnel.json last with the earlier
    run's settings and cost, the table ranked by, that grading, and the refilter's own code in
    place of the run's, whatever the saved funnel named: the refilter exists to apply the current
    rules to an older survey, so it refuses no code.

    Returns:
        The funnel, as written to funnel.json.

    Raises:
        ValueError: a saved output cannot be read or stat, named by its name and the kind; one is no JSON or outside its contract, named by its name, the line and the problem's place and kind;
            funnel.json names another source, or recorded another table than the shipped one with no --tiers given; a saved summary's outcome is outside the source's grading as declared now, named by the line, the field and the word;
            or hand-check.jsonl names a run the summaries do not hold. Never a folder.
    """

    out = options.out
    earlier = read_funnel(out)
    if earlier.source != options.source.name:
        raise ValueError(f"{FUNNEL}: source: is not the source given")

    tiers = refilter_table(options.tiers, earlier)
    held_to_grading(out / SUMMARIES, options.source.grading)
    sampled: list[Placed] = []
    if stat_of(out / HAND_CHECK) is not None:
        sampled = list(placed_lines(out / HAND_CHECK, HandCheckRun))

    with staged(out) as staging:
        return refilter_under(options, earlier, sampled, staging, tiers)
