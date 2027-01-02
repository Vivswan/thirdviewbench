"""The checklist, the specific grader: each check line of the resolved profile asked of the reply, every question of its section per line in the profile's order, each its own request. A profile with no check lines asks nothing.

The query line goes before the reply when the run has a query, so a check line that refers to
the question, the depth it calls for, can be answered; the vote names the query's hash as skim's
and the facts grader's do, so two runs under two queries publish two votes.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.classify import ClassifyRequest
from thirdviewbench.contracts.votes import CheckQuestion
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.questions import (
    GraderSet,
    query_line,
    reader_line,
    wire_names,
)
from thirdviewbench.profile.graders.records import Ask, Given, laid_out
from thirdviewbench.readers.question_sets import question_of


def one_state(
    reply: Given, reader: str, texts: GraderSet, query: str | None = None
) -> dict[str, str]:
    """The state of a request about one reply, in the prompt's order: the reader line, the query line when the run has a query, and last the frame line the reply follows with the list of its parts, its text after them under the text modality.

    The query precedes the reply under either modality: after the frame entry the text follows
    in the state, and the images follow the prompt.
    """

    state = {"reader": reader_line(texts, reader)}
    if query is not None:
        state["query"] = query_line(texts, query)
    state["reply"] = laid_out(texts.template.one, [("the reply", reply)])

    return state


def asks(
    reply: Given,
    lines: Sequence[str],
    reader: str,
    texts: GraderSet,
    query: str | None = None,
) -> list[Ask]:
    """The checklist's asks: per check line in order, every question of its section, each over the reply as given, its first screen and, when it goes, its full page attached under the image modality.

    When the run has a query, the query line goes before the reply and the query's hash on the
    vote.
    """

    images = reply.images
    state = one_state(reply, reader, texts, query)
    wires = wire_names(texts)["checklist"]
    query_hash = None if query is None else text_hash(query)

    return [
        Ask(
            CheckQuestion(
                grader="checklist",
                name=name,
                line=index,
                reply=reply.text_hash,
                query=query_hash,
                full_page=len(images) == 2,
            ),
            ClassifyRequest(
                state=state,
                images=images,
                questions=[question_of(name, wires[name], texts.checklist, line=line)],
            ),
        )
        for index, line in enumerate(lines)
        for name in texts.checklist.questions
    ]
