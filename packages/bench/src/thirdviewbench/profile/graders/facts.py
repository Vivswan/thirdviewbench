"""Facts, a default grader for every profile: whether each of the query's facts is present, placed and reachable in the reply, asked with the query, every question of its section per fact, each its own request.

The pointer to where the judge looked is not asked: the classify contract carries no text answer.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.classify import ClassifyRequest
from thirdviewbench.contracts.votes import FactQuestion
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.checklist import one_state
from thirdviewbench.profile.graders.questions import GraderSet, wire_names
from thirdviewbench.profile.graders.records import Ask, Given
from thirdviewbench.readers.question_sets import question_of


def asks(
    reply: Given, facts: Sequence[str], reader: str, query: str, texts: GraderSet
) -> list[Ask]:
    """The facts grader's asks: per fact in the query's order, every question of its section, each over the reply as given, its first screen and, when it goes, its full page attached under the image modality."""

    images = reply.images
    state = one_state(reply, reader, texts, query)
    wires = wire_names(texts)["facts"]

    return [
        Ask(
            FactQuestion(
                grader="facts",
                name=name,
                fact=index,
                fact_hash=text_hash(fact),
                reply=reply.text_hash,
                query=text_hash(query),
                full_page=len(images) == 2,
            ),
            ClassifyRequest(
                state=state,
                images=images,
                questions=[question_of(name, wires[name], texts.facts, fact=fact)],
            ),
        )
        for index, fact in enumerate(facts)
        for name in texts.facts.questions
    ]
