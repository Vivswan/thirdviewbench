"""Skim, a default grader for every profile: which of the sample reply and the no-rule reply this reader gets faster, asked of the pair in both orders with the query, every question of its section per order, each its own request.

The set's choice between A and B is read against the side the sample held, which the vote carries,
so an identical pair is graded like any other and its tie is the finding. The set's other
questions, the yes-or-no and the choice of where the answer sits, are about reply A, which each
reply is once across the two orders. The one line why is not asked: the classify contract carries
no text answer.
"""

from thirdviewbench.contracts.classify import ClassifyRequest
from thirdviewbench.contracts.votes import Side, SkimQuestion
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.questions import (
    GraderSet,
    query_line,
    reader_line,
    wire_names,
)
from thirdviewbench.profile.graders.records import Ask, Given, laid_out
from thirdviewbench.readers.question_sets import question_of


def asks_in_order(
    a: Given, b: Given, sample: Side, reader: str, query: str, texts: GraderSet
) -> list[Ask]:
    """Every skim question under one order, reply A then reply B, each over both as given, part by part as the frame entry lists them: A's images then B's attached under the image modality, A's text then B's after the list under the text modality."""

    images = [*a.images, *b.images]
    state = {
        "reader": reader_line(texts, reader),
        "query": query_line(texts, query),
        "replies": laid_out(texts.template.pair, [("reply A", a), ("reply B", b)]),
    }
    wires = wire_names(texts)["skim"]

    return [
        Ask(
            SkimQuestion(
                grader="skim",
                name=name,
                replies=[a.text_hash, b.text_hash],
                sample=sample,
                query=text_hash(query),
                full_pages=[len(a.images) == 2, len(b.images) == 2],
            ),
            ClassifyRequest(
                state=state,
                images=images,
                questions=[question_of(name, wires[name], texts.skim)],
            ),
        )
        for name in texts.skim.questions
    ]


def asks(
    sample: Given, baseline: Given, reader: str, query: str, texts: GraderSet
) -> list[Ask]:
    """Skim's asks for one pair: the sample as reply A, then the baseline as reply A."""

    return [
        *asks_in_order(sample, baseline, "A", reader, query, texts),
        *asks_in_order(baseline, sample, "B", reader, query, texts),
    ]
