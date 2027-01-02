"""Each trajectory's row, the record's queries under its own session, held to the row's contract and to the input's other records."""

from dataclasses import dataclass

from thirdviewbench.contracts.build import Problem
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.root import Author as RootAuthor
from thirdviewbench.contracts.root import Model
from thirdviewbench.contracts.root import Query as RootQuery
from thirdviewbench.contracts.store import (
    Author,
    Fact,
    ModelAuthor,
    ModelScore,
    Query,
    TaskRow,
)
from thirdviewbench.data.build.build.records import Kept, detail_of
from thirdviewbench.readers.strict_yaml import validated


@dataclass(frozen=True)
class Built:
    """One trajectory the run holds: the record it belongs to and its row."""

    item: Kept
    row: TaskRow


def stored_author(author: RootAuthor) -> Author:
    """The author in the store's form: the kind, and under the kind model the model record with its scores as a list, since a struct column holds no union and no open map."""

    if not isinstance(author, Model):
        return Author(kind=author.kind, model=None)

    return Author(
        kind="model",
        model=ModelAuthor(
            id=author.id,
            reasoning=author.reasoning,
            scores=[
                ModelScore(scorer=scorer, score=score)
                for scorer, score in author.scores.items()
            ],
        ),
    )


def stored_query(query: RootQuery) -> Query:
    """The query in the store's form: its prompt and kind as given, its author and each fact's in the store's author form."""

    return Query(
        prompt=query.prompt,
        kind=query.kind,
        author=stored_author(query.author),
        facts=[
            Fact(text=fact.text, author=stored_author(fact.author))
            for fact in query.facts
        ],
    )


def resolved(item: Kept) -> tuple[TaskRow | None, list[Problem]]:
    """The record's trajectory row, its queries under the record's own session, or why there is none: a row the TaskRow contract refuses."""

    facts = item.record.trajectory
    if facts is None:
        return None, []

    fields: dict[str, object] = {
        "source": item.source,
        "session_sha256": item.session_sha256,
        "queries": [stored_query(query) for query in facts.queries],
    }

    try:
        return validated(fields, TaskRow), []
    except RefusalError as error:
        return None, [item.problem("trajectory_refused", detail_of(error))]


def resolved_trajectories(kept: list[Kept]) -> tuple[list[Built], list[Problem]]:
    """Every record's trajectory as the row its table holds, and the problems of the records whose row cannot be."""

    built = []
    problems = []
    for item in kept:
        row, refused = resolved(item)
        problems.extend(refused)
        if row is not None:
            built.append(Built(item, row))

    return built, problems


def trajectory_problems(built: list[Built]) -> list[Problem]:
    """One line per record whose session an earlier record of the input already carries a trajectory for with other queries: one trajectory per session, the first line's.

    The session is unsaid, a figure of the record's own; the earlier record is named by its
    line. A record repeating the earlier one's queries says nothing here: one row either way,
    and the source it names is the session holds' own question.
    """

    problems = []
    first: dict[str, Built] = {}
    for one in built:
        earlier = first.setdefault(one.row.session_sha256, one)
        if earlier is one or earlier.row.queries == one.row.queries:
            continue

        problems.append(
            one.item.problem(
                "index_disagrees",
                f"line {earlier.item.line} holds this session with other queries than the record",
            )
        )

    return problems
