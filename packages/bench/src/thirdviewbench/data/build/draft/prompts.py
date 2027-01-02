"""The words the pipeline puts to the models, prompts/draft.yaml at the repository root read through the shared loader, and in Python the reply schemas, which are no words.

The file is the owner's approved text in the owner's keys, DraftPrompts' shape: under drafter the
system message, the full-detail phrase, the two user templates and the frame the renderer puts
around them (the transcript's heading per message kind, the redraft paragraph with its item line
and the reply-shape line after each template); under scorer the batched scorer's words, each
kind's nouns and the yes-or-no questions per kind. A run drafts under that file without
--prompts; --prompts FILE gives a file of the same shape. The report names the file by the
sha256 of its bytes, so a resume holds the words equal and a reformatted file is another source.
A template is filled in one pass, so a session's or a candidate's own text is never read for a
placeholder.
"""

from collections.abc import Sequence
from typing import Final

from thirdviewbench.contracts.classify import PredicateQuestion
from thirdviewbench.contracts.draft import (
    CandidateKind,
    DraftFrame,
    DraftPrompts,
    DraftQuestion,
    Message,
    ScorerPrompts,
)
from thirdviewbench.data.build.text.boilerplate import Seen
from thirdviewbench.data.survey.sources.records import rendered_call, rendered_text
from thirdviewbench.readers import question_sets
from thirdviewbench.readers.question_sets import SetSource

# The repository's draft prompts file, by its name under prompts/.
FILE: Final = "draft.yaml"

# A string that says something: one character outside Python's whitespace class, as the jsonschema library reads the pattern, which refuses U+0085 as the contracts' NonEmpty does; the pipeline holds every candidate to NonEmpty as well.
NON_BLANK_TEXT = {"type": "string", "minLength": 1, "pattern": "\\S"}

# A probability of yes, as a scorer's reply spells one.
PROBABILITY = {"type": "number", "minimum": 0, "maximum": 1}

# The words a run drafts under, as the shared loader read them: the texts, the file and the sha256 of its bytes.
type Prompts = SetSource[DraftPrompts]


def shipped() -> Prompts:
    """The repository's draft prompts file, the one a run drafts under without --prompts, read through the shared loader.

    Raises:
        ValueError: the file is missing, refused by the loader or outside the contract, named by its place under the repository.
    """

    return question_sets.shipped(FILE, DraftPrompts)


def transcript(frame: DraftFrame, seen: Seen) -> str:
    """The session as every model reads it, from the messages the strip handed out: one block per message, two newlines between blocks.

    A block is the frame's heading for the message's kind, the text as a reader shows it, a cut
    tool output with the gap marker rendered, and the tools called named after the text.
    """

    blocks = []
    for message in seen.turns:
        lines = [f"{frame.headings[message.kind]}:"]
        text = rendered_text(message)
        if text:
            lines.append(text)
        if message.tool_calls:
            calls = ", ".join(rendered_call(call) for call in message.tool_calls)
            lines.append(frame.tool_calls.format_map({"calls": calls}))

        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def text_list(count: int) -> dict[str, object]:
    """The schema of a list of exactly `count` non-blank strings."""

    return {
        "type": "array",
        "items": NON_BLANK_TEXT,
        "minItems": count,
        "maxItems": count,
    }


def query_schema(candidates: int) -> dict[str, object]:
    """What a drafter's queries reply must be: `candidates` queries, and the one asking for full detail."""

    return {
        "type": "object",
        "properties": {
            "queries": text_list(candidates),
            "full_detail": NON_BLANK_TEXT,
        },
        "required": ["queries", "full_detail"],
        "additionalProperties": False,
    }


def fact_schema(candidates: int) -> dict[str, object]:
    """What a drafter's facts reply must be: `candidates` facts."""

    return {
        "type": "object",
        "properties": {"facts": text_list(candidates)},
        "required": ["facts"],
        "additionalProperties": False,
    }


def score_schema(
    count: int, questions: Sequence[PredicateQuestion]
) -> dict[str, object]:
    """What a scorer's reply to a list of `count` candidates must be: an object keyed by candidate id, "1" to `count` as the ask numbers them and no other.

    Each entry holds the probability of yes per question name, null under a question of a
    candidate the scorer declines to judge. A reply with null under some of a candidate's
    questions reads as that candidate declined by that scorer, never as a malformed reply.
    """

    entry = {
        "type": "object",
        "properties": {
            question.name: {"anyOf": [PROBABILITY, {"type": "null"}]}
            for question in questions
        },
        "required": [question.name for question in questions],
        "additionalProperties": False,
    }
    ids = [str(number) for number in range(1, count + 1)]

    return {
        "type": "object",
        "properties": dict.fromkeys(ids, entry),
        "required": ids,
        "additionalProperties": False,
    }


def scorer_questions(questions: Sequence[DraftQuestion]) -> list[PredicateQuestion]:
    """The scorer's questions for one kind's candidate, each answered with the probability of yes, in the file's order."""

    return [
        PredicateQuestion(
            type="predicate", name=question.name, instructions=question.instructions
        )
        for question in questions
    ]


def kept_lines(texts: DraftPrompts, kind: CandidateKind, kept: Sequence[str]) -> str:
    """The paragraph naming what is kept already, for a redraft round, nothing for the first: the frame's paragraph over the kind's plural noun, the scorer's, and the kept ones, one item line each."""

    if not kept:
        return ""

    frame = texts.drafter.frame
    listed = "\n".join(frame.item.format_map({"text": text}) for text in kept)

    return frame.kept.format_map(
        {"what": texts.scorer.kinds[kind].many, "listed": listed}
    )


def query_messages(
    texts: DraftPrompts, session: str, candidates: int, kept: Sequence[str]
) -> list[Message]:
    """The drafter's conversation for queries: the owner's template over the session, the count, the full-detail phrase and the kept paragraph, then the frame's reply-shape line."""

    drafter = texts.drafter
    ask = drafter.query_prompt.format_map(
        {
            "session": session,
            "candidates": candidates,
            "full_detail_phrase": drafter.full_detail_phrase,
            "kept_block": kept_lines(texts, "query", kept),
        }
    ) + drafter.frame.query_hint.format_map({"candidates": candidates})

    return [
        Message(role="system", content=drafter.system),
        Message(role="user", content=ask),
    ]


def fact_messages(
    texts: DraftPrompts,
    session: str,
    query: str,
    candidates: int,
    kept: Sequence[str],
) -> list[Message]:
    """The drafter's conversation for facts: the owner's template over the session, the query, the count and the kept paragraph, then the frame's reply-shape line."""

    drafter = texts.drafter
    ask = drafter.fact_prompt.format_map(
        {
            "session": session,
            "query": query,
            "candidates": candidates,
            "kept_block": kept_lines(texts, "fact", kept),
        }
    ) + drafter.frame.fact_hint.format_map({"candidates": candidates})

    return [
        Message(role="system", content=drafter.system),
        Message(role="user", content=ask),
    ]


def score_ask(
    scorer: ScorerPrompts,
    kind: CandidateKind,
    questions: Sequence[DraftQuestion],
    session: str,
    about: str,
    candidates: Sequence[str],
) -> str:
    """The batched scorer's user message for one of a kind's batches: the opening over the session first, then `about` and the ask.

    `about` is the facts' query line, or nothing; the ask covers the kind's nouns, the question
    lines, the candidates numbered from one and the reply's fields.
    """

    nouns = scorer.kinds[kind]
    question_lines = "\n".join(
        scorer.question_item.format_map(
            {"name": question.name, "instructions": question.instructions}
        )
        for question in questions
    )
    candidate_lines = "\n".join(
        scorer.candidate_item.format_map({"id": str(number), "text": text})
        for number, text in enumerate(candidates, 1)
    )
    fields = ", ".join(
        scorer.field.format_map({"name": question.name}) for question in questions
    )

    return (
        scorer.opening.format_map({"session": session})
        + about
        + scorer.ask.format_map(
            {
                "one": nouns.one,
                "count": len(questions),
                "questions": question_lines,
                "many": nouns.many,
                "candidates": candidate_lines,
                "fields": fields,
            }
        )
    )


def query_score_messages(
    texts: DraftPrompts, session: str, candidates: Sequence[str]
) -> list[Message]:
    """The scorer's conversation for one batch of candidate queries: the session, the query questions, and the candidates numbered."""

    scorer = texts.scorer
    ask = score_ask(scorer, "query", scorer.questions.query, session, "", candidates)

    return [
        Message(role="system", content=scorer.system),
        Message(role="user", content=ask),
    ]


def fact_score_messages(
    texts: DraftPrompts, session: str, query: str, candidates: Sequence[str]
) -> list[Message]:
    """The scorer's conversation for one batch of candidate facts of a query: the session, the query, the fact questions, and the candidates numbered."""

    scorer = texts.scorer
    about = scorer.about.format_map({"query": query})
    ask = score_ask(scorer, "fact", scorer.questions.fact, session, about, candidates)

    return [
        Message(role="system", content=scorer.system),
        Message(role="user", content=ask),
    ]
