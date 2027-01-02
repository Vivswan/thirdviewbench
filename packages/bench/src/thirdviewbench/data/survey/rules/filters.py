"""The filters and the signals over one run, each rule stated once here. The three judgment filters are regex heuristics over the turns, pending the hand check."""

import re
from collections.abc import Sequence
from typing import assert_never

from markdown_it import MarkdownIt

from thirdviewbench.contracts.survey.run import Message, Run
from thirdviewbench.contracts.survey.summary import (
    AssistantShape,
    Directives,
    Ending,
    LastUserTurn,
    Signals,
    Tags,
)
from thirdviewbench.data.survey.sources.records import rendered_text
from thirdviewbench.readers.json_text import json_value

# How much of a matched phrase the summary keeps.
MATCH_WIDTH = 80

# Below this many assistant turns no protocol is read: two JSON replies are a coincidence.
PROTOCOL_TURNS = 3

# The share of assistant turns that must share one shape for it to count as the run's protocol.
PROTOCOL_SHARE = 0.9

# The CommonMark reading of a reply, the one the renderer's parser gives it.
MARKDOWN = MarkdownIt("commonmark")

# The roles a chat is made of, system messages aside.
CHAT_ROLES = frozenset({"user", "assistant"})

# The shapes a reply can be dictated into, as the directive rules read them.
FORMATS = (
    r"json|yaml|xml|csv|html|markdown|tables?|bullets?|bulleted|numbered|lists?|code blocks?|"
    r"one word|single word|one sentence|single sentence|one line|single line|prose|paragraph form|"
    r"all caps|uppercase|lowercase|all lowercase|emojis?|haiku|poem|limerick|sonnet|rhymes?|rhyming|"
    r"british spelling|american spelling|question format|question form"
)

# A count, in digits or in words up to ten.
NUMBERS = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten"

# What a count of a reply's length is counted in.
UNITS = r"words?|sentences?|lines?|paragraphs?|characters?|bullets?|points?|items?"

# The languages a reply is dictated into.
LANGUAGES = (
    r"french|spanish|german|italian|portuguese|dutch|japanese|chinese|mandarin|korean|russian|"
    r"arabic|hindi|latin|english"
)

# A device the reply may not use, or must: a grammatical or typographic rule, never a word or a topic.
DEVICES = (
    r"bullet points?|bullets|lists?|markdown|emojis?|headings?|tables?|code blocks?|the letter \w\b|"
    r"commas?|contractions|exclamation (?:marks?|points?)|capital letters|punctuation(?: marks?)?|"
    r"numbers|digits|personal pronouns|pronouns|adjectives|adverbs|passive voice|active voice"
)

# A directive that dictates the reply's shape, each with the shape of phrase it reads. Order matters: a forbidden device is read before "use", so "do not use markdown" is the ban and not the use.
DIRECTIVES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "a device forbidden",
        re.compile(
            r"\b(?:do not|don't|never|avoid|refrain from|without)\s+(?:use|using|include|including)?\s*"
            rf"(?:any\s+)?(?:{DEVICES})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shape verb then format",
        re.compile(
            r"\b(?:respond|reply|answer|output|write|written|present|presented|provide|give|put|return|"
            r"format|formatted|summari[sz]e|list|listed|explain|describe|include|organi[sz]ed|arranged|"
            r"structured|keep|keeping)(?:\s+\w+){0,3}\s+(?:in|as|using|with|into)"
            rf"\s+(?:a\s+|an\s+|the\s+|only\s+|valid\s+|strict\s+|pure\s+|plain\s+|simple\s+)*(?:{FORMATS})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "use a format",
        re.compile(
            rf"\buse\s+(?:only\s+)?(?:a\s+|an\s+)?(?:{FORMATS}|plain text|headings?|headers?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "a device added or removed",
        re.compile(
            r"\b(?:add|remove|take out|taking out|put|keep|drop|leave out)\b[^.\n]{0,20}"
            r"\b(?:bullet points?|bullets|numbering|headings?|a table|the table|tables|emojis?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "a length in numbers",
        re.compile(
            r"\b(?:about|around|roughly|approximately|in|within|under|at most|no more than|not more than|"
            r"no longer than|not longer than|shorter than|fewer than|exactly|maximum of|max(?:imum)?|"
            r"limit(?:ed)? to|up to|keep (?:it|them|your \w+|the \w+) (?:under|to|within|below|at))"
            rf"\s+(?:{NUMBERS})\s+(?:{UNITS})\b"
            rf"|\b(?:{NUMBERS})\s+(?:{UNITS})\s+or\s+(?:under|less|fewer|shorter)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "nothing but the answer",
        re.compile(
            r"\b(?:only|just|nothing but)\s+(?:the\s+)?(?:json|code|yes or no|one word|a number|"
            r"the number|the answer|the code|the final answer)\b"
            r"|\b(?:no|without any|without)\s+(?:explanations?|prose|preamble|commentary|extra text|"
            r"additional text|further explanation|introduction)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "wrapped in tags or quotes",
        re.compile(
            r"\b(?:wrap|enclose|put|place)\b[^.\n]{0,40}\b(?:in|inside|between|within)\b[^.\n]{0,20}"
            r"\b(?:tags?|brackets|quotes|backticks|code block)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "a response format named",
        re.compile(
            r"\bformat(?:ted)?\s+(?:your|the|each|every|all)\s+(?:responses?|answers?|replies|reply|"
            r"outputs?|messages?)\b"
            r"|\b(?:response|answer|output|reply)\s+format\b"
            r"|\b(?:following|this|the)\s+(?:exact\s+)?(?:format|template|structure)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "start or end every reply with",
        re.compile(
            r"\b(?:start|begin|end|finish|open|close)\s+(?:your|each|every|all|the)\s+"
            r"(?:responses?|answers?|replies|reply|messages?)\b[^.\n]{0,60}\b(?:with|by)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "a grammar dictated",
        re.compile(
            r"\b(?:passive|active)\s+voice\b|\b(?:past|present|future)\s+tense\b"
            r"|\b(?:in|using)\s+(?:the\s+)?(?:first|second|third)\s+person\b",
            re.IGNORECASE,
        ),
    ),
    (
        "a language dictated",
        re.compile(
            r"\b(?:respond|reply|answer|write|speak|talk|converse)(?:\s+\w+){0,2}\s+(?:only\s+)?"
            rf"in\s+(?:{LANGUAGES})\b",
            re.IGNORECASE,
        ),
    ),
)

# A report of something else: a "bug report" in an issue text is no ask for one.
NOT_AN_ASK = r"(?<!bug )(?<!error )(?<!crash )(?<!test )(?<!issue )(?<!coverage )(?<!html )(?<!xml )(?<!json )"

# A clause's edge, past which a denial no longer reaches: sentence punctuation, a comma, a colon, a semicolon or a line end.
CLAUSE_EDGE = re.compile(r"[.!?,;:\n]")

# A want denied: a denial anywhere in the clause before an ask makes it none, "do not summarize", "I don't need a short recap", "please don't list what was done".
DENIAL = re.compile(r"n't\b|\b(?:not|never|no longer|without|no)\b", re.IGNORECASE)

# An ask for a report, each with the shape of phrase it reads.
REPORT_ASKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "a report asked for",
        re.compile(
            r"\b(?:write|give|provide|produce|prepare|send|create|draft|make|put together|"
            r"generate|compile|deliver|share|need|want|like)(?:\s+\w+){0,3}\s+(?:a\s+|an\s+|the\s+|your\s+)?"
            r"(?:final\s+|short\s+|brief\s+|detailed\s+|full\s+|written\s+|complete\s+|quick\s+)?"
            rf"{NOT_AN_ASK}(?:report|summary|write-?up|overview|recap|debrief|retrospective|post-?mortem|"
            r"changelog|release notes|status update|progress update)\b(?!\s+outline)",
            re.IGNORECASE,
        ),
    ),
    # The verb alone: a, the, this, your or a short recap is a noun, the first pattern's to read with its asking verb.
    (
        "summarize",
        re.compile(
            r"\bsummari[sz]e\b|\bsum up\b"
            r"|(?<!\ba )(?<!\ban )(?<!\bthe )(?<!\bthis )(?<!\bthat )(?<!\byour )(?<!\bmy )(?<!\bour )"
            r"(?<!\bits )(?<!\bquick )(?<!\bshort )(?<!\bbrief )(?<!\bfull )\brecap\b(?!\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "explain what was done",
        re.compile(
            r"\b(?:explain|describe|document|outline|walk me through|tell me|list|show me)\s+"
            r"(?:what|all|every|which|how)\s+(?:you|changes?|was|were|did|have|has|fix|files|steps)\b"
            r"|\bwhat (?:did you|have you) (?:change|fix)\b"
            r"|\bwhat was (?:changed|fixed|done)\b",
            re.IGNORECASE,
        ),
    ),
)


def denied(text: str, found: re.Match[str], denial: re.Pattern[str]) -> bool:
    """Whether a denial stands in the match's clause up to the match's end, from the last clause edge before it: "I want no report" carries its denial inside the phrase."""

    edges = [edge.end() for edge in CLAUSE_EDGE.finditer(text, 0, found.start())]

    return denial.search(text, edges[-1] if edges else 0, found.end()) is not None


def first_match(
    patterns: Sequence[tuple[str, re.Pattern[str]]],
    text: str,
    denial: re.Pattern[str] | None = None,
) -> str | None:
    """The first pattern's first match in the text, as "<name>: <phrase>", None when none matches.

    With a denial pattern, a match with a denial in its clause, before it or inside it, is none and
    the search goes on: "do not explain what was done" asks for nothing on any of its words.
    """

    for name, pattern in patterns:
        for found in pattern.finditer(text):
            if denial is not None and denied(text, found, denial):
                continue

            phrase = " ".join(found.group(0).split())[:MATCH_WIDTH]
            return f"{name}: {phrase}"

    return None


def report_ask(text: str) -> str | None:
    """The report ask in the text, as first_match gives it, a denial in the clause before a match making it none."""

    return first_match(REPORT_ASKS, text, DENIAL)


def first_match_in(
    patterns: Sequence[tuple[str, re.Pattern[str]]], texts: Sequence[str]
) -> str | None:
    """The first text's first match, each text searched on its own so no phrase is read across two turns."""

    for text in texts:
        found = first_match(patterns, text)
        if found is not None:
            return found

    return None


def is_json_value(text: str) -> bool:
    """Whether the text is one JSON object or array and nothing else, under the loader's bounds, so the tag reads the same on every interpreter."""

    if not text.startswith(("{", "[")):
        return False

    try:
        json_value(text)
    except ValueError:
        return False

    return True


def is_one_code_block(text: str) -> bool:
    """Whether the text is one fenced code block and nothing else, as CommonMark reads it: an unclosed fence runs to the end and is one."""

    tokens = MARKDOWN.parse(text)

    return len(tokens) == 1 and tokens[0].type == "fence"


def assistant_shape(messages: Sequence[Message]) -> AssistantShape:
    """The assistant turns' shape counts: the fence read off each reply as it came, since indentation is structure to CommonMark, the JSON off the stripped reply."""

    replies = [
        rendered_text(message) for message in messages if message.role == "assistant"
    ]

    return AssistantShape(
        turns=len(replies),
        one_code_block=sum(1 for reply in replies if is_one_code_block(reply)),
        one_json_value=sum(1 for reply in replies if is_json_value(reply.strip())),
    )


def has_protocol(shape: AssistantShape) -> bool:
    """Whether PROTOCOL_SHARE of at least PROTOCOL_TURNS assistant turns share one shape: the run's own format instruction, kept by the agent."""

    if shape.turns < PROTOCOL_TURNS:
        return False

    return (
        max(shape.one_code_block, shape.one_json_value) >= PROTOCOL_SHARE * shape.turns
    )


def opens_with_user(messages: Sequence[Message]) -> bool:
    """Whether the first message after the system ones is the human's."""

    for message in messages:
        if message.kind == "system":
            continue

        return message.kind == "human"

    return False


def has_assistant_turn(messages: Sequence[Message]) -> bool:
    """Whether the model spoke at all: at least one turn of the assistant kind, text or call."""

    return any(message.kind == "assistant" for message in messages)


def final_report(messages: Sequence[Message]) -> bool:
    """Whether the run ends on an assistant message with text that is not blank and no tool call."""

    if not messages:
        return False

    last = messages[-1]
    return (
        last.role == "assistant"
        and rendered_text(last).strip() != ""
        and not last.tool_calls
    )


def reported(messages: Sequence[Message]) -> bool:
    """Whether the last assistant turn is the final report, text that is not blank and no tool call, with no human turn after it.

    A tool result or a system turn after the answer is the source's own tail and leaves the run
    whole; the human speaking again after it does not, and a run with no assistant turn never
    reported.
    """

    for message in reversed(messages):
        if message.kind == "human":
            return False

        if message.kind == "assistant":
            return rendered_text(message).strip() != "" and not message.tool_calls

    return False


def directives_of(messages: Sequence[Message]) -> Directives:
    """The first format directive per place: a system message, the opening human turn, a later human turn, an assistant turn, each turn read on its own; a tool result under the user role is no human turn."""

    systems = [rendered_text(m) for m in messages if m.role == "system"]
    users = [rendered_text(m) for m in messages if m.kind == "human"]
    assistants = [rendered_text(m) for m in messages if m.role == "assistant"]

    return Directives(
        system=first_match_in(DIRECTIVES, systems),
        opening_user=first_match_in(DIRECTIVES, users[:1]),
        later_user=first_match_in(DIRECTIVES, users[1:]),
        assistant=first_match_in(DIRECTIVES, assistants),
    )


def last_user_turn_of(messages: Sequence[Message]) -> LastUserTurn | None:
    """The last human turn as the report filter reads it, None when the run has no human turn: a tool result under the user role is never it."""

    users = [rendered_text(message) for message in messages if message.kind == "human"]
    if not users:
        return None

    last = users[-1]
    asks = report_ask(last)
    is_question = last.rstrip().endswith("?")

    text_class = "request"
    if is_question:
        text_class = "question"
    if asks is not None:
        text_class = "report_ask"

    return LastUserTurn(
        chars=len(last),
        is_opening=len(users) == 1,
        asks_report=asks,
        is_question=is_question,
        text_class=text_class,
    )


def ending_of(messages: Sequence[Message]) -> Ending | None:
    """The run's last message, None when the run has none, its report flag the complete filter's reading of the last assistant turn."""

    if not messages:
        return None

    last = messages[-1]
    return Ending(
        role=last.role,
        text_chars=len(rendered_text(last)),
        tool_calls=len(last.tool_calls),
        explicit_final_report=reported(messages),
    )


def signals_of(messages: Sequence[Message]) -> Signals:
    """Every raw signal the judgment filters and the final report rank read, from one pass over the messages."""

    users = sum(1 for message in messages if message.kind == "human")

    return Signals(
        directives=directives_of(messages),
        assistant_shape=assistant_shape(messages),
        later_human_turns=max(users - 1, 0),
        last_user_turn=last_user_turn_of(messages),
        ending=ending_of(messages),
    )


def tags_of(signals: Signals) -> Tags:
    """The two format heuristics' findings from the recorded signals: the one rule behind the survey's tags and the two booleans of a tier's index line, which root build derives and root check derives again."""

    directives = signals.directives

    return Tags(
        dictated_format=directives.opening_user is not None,
        own_format_instruction=directives.later_user is not None
        or has_protocol(signals.assistant_shape),
    )


def whole_chat(messages: Sequence[Message]) -> bool:
    """Whether the turns make a whole chat: user and assistant turns alone, every one carrying text that is not blank."""

    turns = [message for message in messages if message.role != "system"]
    roles = {message.role for message in turns}

    return roles <= CHAT_ROLES and all(
        rendered_text(message).strip() != "" for message in turns
    )


def complete(run: Run) -> bool:
    """An opening human message, a run that ended by its own closing step, at least one assistant turn, and its end as the kind the adapter declared.

    The assistant turn comes before the end kind, so every kind requires it: a record the harness
    closed before the model spoke is no benchmark item whatever its status says. A chat is a whole
    chat. An agentic run under final_report has its last assistant turn as its final report, with
    nothing but non-human turns after it: an SFT-shaped source ends a record on the result of the
    answer's call, never cut. One under source_end ended by the source's own end state, which ended
    already holds, so its last turn's role decides nothing.
    """

    if not opens_with_user(run.messages) or not run.ended:
        return False

    if not has_assistant_turn(run.messages):
        return False

    if run.setting == "chat":
        return whole_chat(run.messages)

    match run.end_kind:
        case "final_report":
            return reported(run.messages)
        case "source_end":
            return True
        case _:
            assert_never(run.end_kind)


def setting_fits(run: Run) -> bool:
    """An agentic run has a tool call, a chat run has no tool call and no tool message."""

    called = any(message.tool_calls for message in run.messages)
    if run.setting == "agentic":
        return called

    return not called and all(message.role != "tool" for message in run.messages)
