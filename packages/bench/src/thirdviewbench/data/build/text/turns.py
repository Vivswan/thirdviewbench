"""A stored session's lean messages in two readings, shown as a reader sees one and seen as a model reads one through the boilerplate strip, and the turns each door reads that way, trimmed.

The staging door reads the survey's messages as the strip hands them out (first_user_text over
a Seen), the embedder a stored row's messages in the lean form (human_and_assistant_turns, the
strip run inside it), and the compactor both readings of every message (shown for the token
count, seen for the text it sends). The strip comes first so a harness line reaches no embedding
request, no staged task and no compactor, as it reaches no drafter and no replayed context. A
turn is read by its stored kind, so a tool output returned under the user role, which a harness
logs there, is no human turn; a cut output is walked as its head, its gap and its tail, and shows
as the head, the gap marker naming the dropped tokens, and the tail.
"""

from collections.abc import Sequence

from thirdviewbench.contracts.store import Message
from thirdviewbench.contracts.survey.run import MessageText, TruncatedText, TurnKind
from thirdviewbench.data.build.text.boilerplate import FORMS, Seen, stripped_part
from thirdviewbench.data.survey.sources.records import GAP_MARKER, rendered_text

# The kinds of turn the embedder reads, the two sides' own words: a system prompt and a tool result are neither, and on a benchmark whose runs share one prompt the assistant's words are what tells two runs apart.
EMBEDDED_KINDS: frozenset[TurnKind] = frozenset({"human", "assistant"})


def first_user_text(seen: Seen) -> str | None:
    """The text of the first human message with text among the messages the strip handed out, trimmed; None when no human message carries any."""

    for message in seen.turns:
        text = rendered_text(message).strip()
        if message.kind == "human" and text != "":
            return text

    return None


def part_of(message: Message) -> MessageText:
    """The lean message's text in the form the strip walks: the words whole, or a cut output as its head, its tail and the dropped count."""

    if message.cut is None:
        return message.text

    return TruncatedText(
        kind="truncated",
        head=message.text,
        tail=message.cut.tail,
        dropped_tokens=message.cut.dropped_tokens,
    )


def shown(part: MessageText) -> str:
    """The text as a reader shows it: the words whole, or for a cut output its head, the gap marker naming the dropped tokens, and its tail."""

    if isinstance(part, str):
        return part

    return part.head + GAP_MARKER.format(dropped=part.dropped_tokens) + part.tail


def seen_text(message: Message) -> str:
    """The message's text as a model reads it: the boilerplate strip over the stored form, a cut output's head and tail walked as one, then shown as a reader shows the stored form; a text the strip empties is no words, never a dropped turn."""

    part, _ = stripped_part(part_of(message), FORMS)

    return shown(part)


def human_and_assistant_turns(messages: Sequence[Message]) -> str | None:
    """The text of every human and assistant message of a stored row the strip leaves with words, each as a reader shows it and trimmed, in order, joined by one blank line; None when no such message carries any."""

    turns = []
    for message in messages:
        if message.kind not in EMBEDDED_KINDS:
            continue

        text = seen_text(message).strip()
        if text != "":
            turns.append(text)

    if not turns:
        return None

    return "\n\n".join(turns)
