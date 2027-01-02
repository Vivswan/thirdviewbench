"""The markup lift: an SFT-shaped source's calls written as tags inside the assistant's text, their results inside that text or in the turn after it, read into the survey's turns by a grammar per shape and one balancing loop over its tokens.

The parser cuts the text into contiguous spans, each carrying its exact slice of the source, so
the spans concatenate back to the text byte for byte, the invariant the property test asserts on
every generated input. A block opens where a shape's tag follows '<' and a character outside
NAME, or the end of the text, follows the tag; it runs to the closing tag that balances it, every
opening of the same tag inside it counted, or to the end of the text when none does. Its whole
span is then either accepted by the shape's grammar, one call, one result, one answer or one
reasoning block, or kept whole as the model's words with KEPT_BLOCK recorded once for the row.
Under a shape with an arguments block a call is two blocks, the name block and the arguments
block after it with whitespace alone between, one span over both; the name block alone is a
call with the name alone, and an arguments block that follows no name block is kept. There is
no third fate: never a partial lift, never a block lifted from inside a refused one.

The grammar is the rule texts GRAMMAR, HEAD_RULES, QUOTED_HEAD_RULES, OPENING_RULES, NAMED_HEAD,
ATTRIBUTE_HEAD, PARAMETER_BODY and NAME_BODY, joined per shape by grammar_text; every character
set in them is ASCII and spelled out, nothing read through the interpreter's own notion of a
letter or a space. Three kinds of rule: the tokens of one block kind (its opening, its closing,
its head run to the '>' that ends it, and the next opening or closing of the same tag), the
opening scan that finds the earliest block of any kind, and the productions a call's head and
body must meet, '=' NAME or double-quoted attributes for the head, parameter elements or a NAME
for the body, and the trailer that finds an arguments block after a name block. The scan for a
head's '>' skips double-quoted values on an attribute-style call head alone; a bare or '=' NAME
head ends at the first '>'. An opening of the block's own tag met anywhere in it, a head
included, deepens it; a closing tag met in a head ends it. The balancing is extent_of's loop:
one head read per opening, then the same tag's tokens counted until the closing that brings the
depth to zero or the end of the text; a nesting level is a loop step, never a grammar recursion,
so a block nested thousands deep is kept whole. After the syntax, five predicates: the tool's
name present and a NAME; every attribute and parameter name once; an argument never given as an
attribute and the body both; the answer call carrying its one answer parameter alone; and no
opening of the block's own tag inside it. A name block, like a result, an answer or a reasoning
block, carries no head.

Why a PEG library and not an HTML parser or a CFG one: the markup is a chat template's literal
token set, not HTML; html.parser applies HTML's comment, CDATA-element and end-of-text rules the
markup lacks, which changed 1550 of the property test's 7030 outcomes in the probe that chose
this, and lxml exposes a source line alone, no offset for a span; lark's LALR cannot state a
greedy head without lexer priorities and its Earley parser is quadratic in the text;
parsimonious's ordered choice and greedy repetition are the rule's own semantics, and every
outcome stayed byte-identical. A shape's tags stand in the grammar's string literals as written,
so each is a NAME, as the rule needs it to be before any block of it can open.

The lowering is a second pass over the spans that drops no byte of a kept span: the plain and
kept slices are the turn's words, joined as written, with the turn's leading and trailing
WHITESPACE dropped only where it lies in plain words. A parameter value, a body read as a
parameter, an arguments block's text, a result and an answer are trimmed of WHITESPACE at both
ends; an attribute value stands as written. An arguments block's text is the call's arguments
as the model wrote it, never decoded, a JSON text left malformed included; a name block with no
arguments block after it carries the name alone, None for its arguments. A well-formed
reasoning block is the model's own, never shown, and leaves the text; a result block splits the
turn, a tool turn between two of the assistant's; the answer, a block or the one call that
carries it, is folded into the assistant's text as the final report. Any result turn after a
call answers it, labelled by the lift or told by the reader, under the user or the tool role, so
the observation a scaffold's loop writes back as the next user message is told as the result
under a shape whose result is the next turn, once the adapter hands it over as a turn. The
system and human turns are never lifted from, and no turn is dropped.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

from parsimonious.exceptions import ParseError
from parsimonious.expressions import Expression
from parsimonious.grammar import Grammar
from parsimonious.nodes import Node

from thirdviewbench.data.survey.sources.records import Call, Turn, text_of

# The problem a run carries when a block of its stayed in the text: no call, result, answer or reasoning the grammar accepts whole.
KEPT_BLOCK = "markup block outside its shape, kept whole as the model's words"

# The whitespace the grammar sets tokens apart with and the lowering trims, ASCII alone; the grammar's whitespace rule spells the same four.
WHITESPACE = " \t\n\r"

# The attribute naming the tool where the name sits among the attributes.
NAME_ATTRIBUTE = "name"

# The rules every shape shares: a NAME and its characters, the whitespace, the end of the text, a head's '>', and a double-quoted value, closed or running to the end.
GRAMMAR = r"""
name       = ~r"[A-Za-z0-9_.:-]+"
name_char  = ~r"[A-Za-z0-9_.:-]"
whitespace = ~r"[ \t\n\r]+"
end        = !~r"[\s\S]"
gt         = ">"
quoted     = ~r"\"[^\"]*\"" / ~r"\"[^\"]*"
"""

# One block kind's tokens, by its role and tag: the opening, the closing, the head run to its '>' or stopped by a closing, an opening of the same tag or the end, and the next token of the same tag after any run of other characters.
HEAD_RULES = """
open_{role}      = "<{tag}" !name_char
close_{role}     = "</{tag}>"
head_{role}      = head_char_{role}* (gt / &close_{role} / &open_{role} / end)
head_char_{role} = ~r"[^<>]+" / (!close_{role} !open_{role} "<")
token_{role}     = skip_{role} (open_{role} / close_{role} / end)
skip_{role}      = (~r"[^<]+" / (!close_{role} !open_{role} "<"))*
"""

# The same tokens for the attribute-style call, whose head skips a double-quoted value whole, the tokens inside it unread.
QUOTED_HEAD_RULES = """
open_{role}      = "<{tag}" !name_char
close_{role}     = "</{tag}>"
head_{role}      = (quoted / head_char_{role})* (gt / &close_{role} / &open_{role} / end)
head_char_{role} = ~r"[^<>\\"]+" / (!close_{role} !open_{role} "<")
token_{role}     = skip_{role} (open_{role} / close_{role} / end)
skip_{role}      = (~r"[^<]+" / (!close_{role} !open_{role} "<"))*
"""

# The opening scan: every character up to the earliest opening of any of the shape's block kinds, then that opening or the end.
OPENING_RULES = """
opening  = skip ({opens} / end)
skip     = (~r"[^<]+" / (!any_open "<"))*
any_open = {opens}
"""

# A call's head where the tool's name follows the tag after an equals sign.
NAMED_HEAD = """
call_head = "=" name
"""

# A call's head where the attributes name the tool: whitespace, NAME, '=' and a double-quoted value, repeated, whitespace alone allowed at the end.
ATTRIBUTE_HEAD = """
call_head = (whitespace attribute)* whitespace?
attribute = name "=\\"" ~r"[^\\"]*" "\\""
"""

# A call's body under a shape with a parameter tag: parameter elements set apart by whitespace alone, each closed, its value holding no opening of the parameter tag.
PARAMETER_BODY = """
call_body      = whitespace? (parameter whitespace?)*
parameter      = "<{tag}=" name ">" value "</{tag}>"
value          = (~r"[^<]+" / (!"</{tag}>" !open_parameter "<"))*
open_parameter = "<{tag}" !name_char
"""

# A call's body where the tool's name is the body, WHITESPACE around it allowed, and the trailer read after the call: whitespace alone, then the arguments block's opening or nothing.
NAME_BODY = """
call_body = whitespace? name whitespace?
trailer   = whitespace? (open_arguments / "")
"""


@dataclass(frozen=True)
class Shape:
    """One markup's forms: the tag of each block it writes and where a call's name, its parameters or arguments, the results and the answer sit."""

    # The reasoning block's tag, the model's own.
    reasoning: str

    # The call block's tag.
    call: str

    # Whether the tool's name follows the tag after an equals sign, <function=NAME>; otherwise it is the name attribute of the opening tag, or the call block's body under a shape with an arguments block.
    name_in_tag: bool

    # The parameter tag inside a call's body, <parameter=KEY>value</parameter>; None where the opening tag's attributes are the parameters.
    parameter: str | None

    # The parameter the call's body spells where the attributes are the parameters; None where the body is no parameter and holds whitespace alone.
    body_parameter: str | None

    # The result block's tag inside the assistant's text; None where the result is the turn after the call.
    result: str | None

    # The answer block's tag; None where the answer is a call.
    answer: str | None

    # The call that carries the answer and the one parameter it sits in, folded into the text as the final report; None where the answer is a block.
    answer_call: tuple[str, str] | None

    # The tag of the sibling block that carries a call's arguments as one text after a call block whose body is the tool's name, <tool>NAME</tool><tool_input>{...}</tool_input>; None where the call block carries its own under parameter or body_parameter.
    arguments: str | None = None

    def __post_init__(self) -> None:
        """Refuse the one pair of forms no lift reads: an arguments block beside an answer call, whose call carries one text and no parameter the answer could sit in.

        Raises:
            ValueError: the shape names both an arguments block and an answer call.
        """

        if self.arguments is not None and self.answer_call is not None:
            raise ValueError(
                "a shape with an arguments block carries its answer as a block, not a call"
            )

    @property
    def roles(self) -> dict[str, str]:
        """The tag of each block kind the shape writes, by the kind's name, reasoning, call, result, answer or arguments; at most one kind opens at a position, since a tag followed by a character outside NAME is no prefix of a longer tag."""

        named = {
            "reasoning": self.reasoning,
            "call": self.call,
            "result": self.result,
            "answer": self.answer,
            "arguments": self.arguments,
        }

        return {role: tag for role, tag in named.items() if tag is not None}

    @property
    def attribute_head(self) -> bool:
        """Whether a call's head is its attributes with the tool's name among them: the name neither in the tag nor the body."""

        return not self.name_in_tag and self.arguments is None


@dataclass(frozen=True)
class Span:
    """One contiguous slice of the text as the parser cut it: plain words, a block kept whole, a call, a result, an answer or a reasoning block.

    Attributes:
        kind: plain, kept, call, result, answer or reasoning.
        start: where the slice begins in the text.
        end: where it ends, exclusive.
        raw: the slice itself, text[start:end].
        name: a call's tool name.
        parameters: a call's parameters by name, the arguments text where the shape's arguments block carries them, or None where the name block stood alone.
        text: a result's or an answer's text, trimmed.
    """

    kind: str
    start: int
    end: int
    raw: str
    name: str = ""
    parameters: dict[str, str] | str | None = field(default_factory=dict)
    text: str = ""


@dataclass(frozen=True)
class Extent:
    """Where a candidate block runs, as the balancing read it.

    Attributes:
        head_end: the index of the opening tag's '>', -1 when the head never ends or the block nests.
        end: where the block ends, exclusive: the balancing closing tag's end, or the text's.
        closed: whether the balancing closing tag was met.
        nested: whether an opening of the block's own tag sat inside it.
    """

    head_end: int
    end: int
    closed: bool
    nested: bool


# The call_tool markup: one assistant turn holds every call with its result after it, then the answer.
CALL_TOOL = Shape(
    reasoning="think",
    call="call_tool",
    name_in_tag=False,
    parameter=None,
    body_parameter="query",
    result="tool_output",
    answer="answer",
    answer_call=None,
)

# The qwen3 XML tool-call markup: one call per assistant turn, its result the turn after it, the answer the return_answer call's parameter.
QWEN3_XML = Shape(
    reasoning="think",
    call="function",
    name_in_tag=True,
    parameter="parameter",
    body_parameter=None,
    result=None,
    answer=None,
    answer_call=("return_answer", "answer"),
)


def call_rules(shape: Shape) -> list[str]:
    """The call's productions for the shape: the body as the name and the trailer under an arguments block; else the head by where the name sits, and the parameter elements where the shape has them."""

    if shape.arguments is not None:
        return [NAME_BODY]

    rules = [NAMED_HEAD if shape.name_in_tag else ATTRIBUTE_HEAD]
    if shape.parameter is not None:
        rules.append(PARAMETER_BODY.format(tag=shape.parameter))

    return rules


def grammar_text(shape: Shape) -> str:
    """The shape's grammar as parsimonious rules: the shared rules, one block kind's tokens per role, the opening scan over all of them, and the call's head and body productions."""

    roles = shape.roles
    rules = [GRAMMAR]
    for role, tag in roles.items():
        quoted = role == "call" and shape.attribute_head
        rules.append(
            (QUOTED_HEAD_RULES if quoted else HEAD_RULES).format(role=role, tag=tag)
        )
    rules.append(
        OPENING_RULES.format(opens=" / ".join(f"open_{role}" for role in roles))
    )
    rules.extend(call_rules(shape))

    return "\n".join(rules)


@cache
def grammar_of(shape: Shape) -> Grammar:
    """The shape's compiled grammar, built once per shape."""

    return Grammar(grammar_text(shape))


def whole(rule: Expression, text: str) -> Node | None:
    """The rule's parse tree over the whole text, None when the grammar refuses any of it."""

    try:
        return rule.parse(text)
    except ParseError:
        return None


def trimmed(text: str, left: bool = True, right: bool = True) -> str:
    """The text with WHITESPACE off the ends asked for, the grammar's own trimming."""

    if left:
        text = text.lstrip(WHITESPACE)
    if right:
        text = text.rstrip(WHITESPACE)

    return text


def extent_of(text: str, opened: Node, role: str, grammar: Grammar) -> Extent:
    """The block whose opening the node matched, read by the grammar's tokens for its role.

    One head per opening: it runs to the '>' that ends it, the block's own where the depth is
    one, or stops at a closing tag, an opening of the same tag or the end. Then the body's tokens,
    the same tag's openings and closings with every other character skipped: an opening deepens
    the block and its head is read next, a closing shallows it and ends it at depth zero, and the
    text's end ends it unclosed.
    """

    head_rule, token_rule = grammar[f"head_{role}"], grammar[f"token_{role}"]
    depth, head_end, nested = 0, -1, False
    cursor = opened.end
    while True:
        depth += 1
        head = head_rule.match(text, cursor)
        ended = head.children[1].children[0]
        if depth == 1 and ended.expr_name == "gt":
            head_end = ended.start
        cursor = head.end

        while True:
            token = token_rule.match(text, cursor)
            found = token.children[1].children[0]
            cursor = token.end
            if found.expr_name == "end":
                return Extent(head_end, len(text), False, nested)

            if found.expr_name == f"open_{role}":
                nested = True
                break

            depth -= 1
            if depth == 0:
                return Extent(head_end, cursor, True, nested)


def attributes_of(head: str, grammar: Grammar) -> dict[str, str] | None:
    """The head's attributes by name under the call_head production, None when the grammar refuses the head or a name comes twice."""

    tree = whole(grammar["call_head"], head)
    if tree is None:
        return None

    attributes: dict[str, str] = {}
    for pair in tree.children[0].children:
        attribute = pair.children[1]
        name = attribute.children[0].text
        if name in attributes:
            return None

        attributes[name] = attribute.children[2].text

    return attributes


def parameters_of(body: str, grammar: Grammar) -> dict[str, str] | None:
    """The body's parameters by name under the call_body production, each value trimmed, None when the grammar refuses the body or a name comes twice."""

    tree = whole(grammar["call_body"], body)
    if tree is None:
        return None

    parameters: dict[str, str] = {}
    for pair in tree.children[1].children:
        parameter = pair.children[0]
        name = parameter.children[1].text
        if name in parameters:
            return None

        parameters[name] = trimmed(parameter.children[3].text)

    return parameters


def call_head(
    head: str, shape: Shape, grammar: Grammar
) -> tuple[str, dict[str, str]] | None:
    """The tool's name and the attributes' parameters from a call's head, None when the grammar refuses it: '=' NAME where the name sits in the tag, else attributes with the name among them."""

    if shape.name_in_tag:
        tree = whole(grammar["call_head"], head)

        return None if tree is None else (tree.children[1].text, {})

    attributes = attributes_of(head, grammar)
    if attributes is None or NAME_ATTRIBUTE not in attributes:
        return None

    name = attributes.pop(NAME_ATTRIBUTE)
    if whole(grammar["name"], name) is None:
        return None

    return name, attributes


def call_body(
    body: str, parameters: dict[str, str], shape: Shape, grammar: Grammar
) -> dict[str, str] | None:
    """The call's parameters once the body is read, None when the body breaks the grammar or names an argument the attributes gave.

    The parameter elements where the shape has them; the attributes alone over a body of
    whitespace; the body, trimmed, as the body's parameter where the shape names one.
    """

    if shape.parameter is not None:
        return parameters_of(body, grammar)

    words = trimmed(body)
    if words == "":
        return parameters

    if shape.body_parameter is None or shape.body_parameter in parameters:
        return None

    return {**parameters, shape.body_parameter: words}


def answers_alone(name: str, parameters: dict[str, str], shape: Shape) -> bool:
    """Whether a call named as the answer call carries its one answer parameter and nothing else; true of every other call."""

    if shape.answer_call is None or name != shape.answer_call[0]:
        return True

    return set(parameters) == {shape.answer_call[1]}


def call_span(
    index: int, end: int, raw: str, head: str, body: str, shape: Shape, grammar: Grammar
) -> Span | None:
    """The call a block's head and body spell, over its extent, None when the grammar or a predicate refuses them."""

    named = call_head(head, shape, grammar)
    if named is None:
        return None

    parameters = call_body(body, named[1], shape, grammar)
    if parameters is None or not answers_alone(named[0], parameters, shape):
        return None

    return Span("call", index, end, raw, name=named[0], parameters=parameters)


def arguments_after(
    text: str, end: int, tag: str, grammar: Grammar
) -> tuple[int, str] | None:
    """Where the arguments block after a name block ends and its text trimmed, whitespace alone between the blocks; None when no arguments block opens there, or the one that opens is not whole, which the scan then meets as a block of its own and keeps."""

    trailer = grammar["trailer"].match(text, end)
    opened = trailer.children[1].children[0]
    if opened.expr_name != "open_arguments":
        return None

    extent = extent_of(text, opened, "arguments", grammar)
    if extent.nested or extent.head_end != opened.end or not extent.closed:
        return None

    arguments = text[extent.head_end + 1 : extent.end - len(tag) - 3]

    return extent.end, trimmed(arguments)


def paired_call_span(
    text: str,
    index: int,
    extent: Extent,
    head: str,
    body: str,
    shape: Shape,
    grammar: Grammar,
) -> Span | None:
    """The call a name block spells, over it and the arguments block after it where one follows: no head, the body a NAME, the arguments the block's text as written, or None with the name alone; None when the head or the body breaks the grammar."""

    if head != "":
        return None

    tree = whole(grammar["call_body"], body)
    if tree is None:
        return None

    name = tree.children[1].text
    after = arguments_after(text, extent.end, shape.roles["arguments"], grammar)
    if after is None:
        raw = text[index : extent.end]

        return Span("call", index, extent.end, raw, name=name, parameters=None)

    end, arguments = after

    return Span("call", index, end, text[index:end], name=name, parameters=arguments)


def accepted(
    text: str, index: int, extent: Extent, role: str, shape: Shape, grammar: Grammar
) -> Span | None:
    """The block over the extent as the typed span its role's grammar accepts, None when the balancing, the grammar or a predicate refuses it, or when the block is an arguments block, which is read after a name block alone."""

    if extent.nested or extent.head_end < 0 or not extent.closed:
        return None

    tag = shape.roles[role]
    raw = text[index : extent.end]
    head = text[index + 1 + len(tag) : extent.head_end]
    body = text[extent.head_end + 1 : extent.end - len(tag) - 3]
    if role == "call" and shape.arguments is not None:
        return paired_call_span(text, index, extent, head, body, shape, grammar)

    if role == "call":
        return call_span(index, extent.end, raw, head, body, shape, grammar)

    if role == "arguments" or head != "":
        return None

    if role == "reasoning":
        return Span("reasoning", index, extent.end, raw)

    return Span(role, index, extent.end, raw, text=trimmed(body))


def block_at(text: str, opened: Node, shape: Shape, grammar: Grammar) -> Span:
    """The block whose opening the node matched as one span: accepted whole under the shape's grammar as a call, a result, an answer or a reasoning block, or kept whole with its exact slice."""

    role = opened.expr_name[len("open_") :]
    extent = extent_of(text, opened, role, grammar)
    kept = Span("kept", opened.start, extent.end, text[opened.start : extent.end])

    return accepted(text, opened.start, extent, role, shape, grammar) or kept


def spans_of(text: str, shape: Shape) -> list[Span]:
    """The text as contiguous spans, plain words between the blocks, every block one span, their slices concatenating back to the text."""

    grammar = grammar_of(shape)
    spans: list[Span] = []
    cursor = 0
    while True:
        found = grammar["opening"].match(text, cursor).children[1].children[0]
        if found.expr_name == "end":
            break

        if found.start > cursor:
            spans.append(Span("plain", cursor, found.start, text[cursor : found.start]))

        span = block_at(text, found, shape, grammar)
        spans.append(span)
        cursor = span.end

    if cursor < len(text):
        spans.append(Span("plain", cursor, len(text), text[cursor:]))

    return spans


def words_of(pieces: Sequence[tuple[bool, str]]) -> str:
    """The turn's words from its pieces, each plain or a kept block with its slice: joined as written, the leading and trailing WHITESPACE dropped where it lies in a plain piece, a kept block's bytes never touched."""

    raws = [raw for _, raw in pieces]
    if pieces and pieces[0][0]:
        raws[0] = trimmed(raws[0], right=False)
    if pieces and pieces[-1][0]:
        raws[-1] = trimmed(raws[-1], left=False)

    return "".join(raws)


@dataclass
class Lift:
    """The assistant's turns being lowered from the spans: the open turn's pieces and calls, the answers folded so far, the turns closed, what stayed as words, and whether a call was made."""

    # The shape the text is read by.
    shape: Shape

    # The open assistant turn's words in order, each piece plain, True, or a kept block, False, with its exact slice; plain neighbours merge.
    pieces: list[tuple[bool, str]] = field(default_factory=list)

    # The open assistant turn's calls, each its name and its parameters.
    calls: list[Call] = field(default_factory=list)

    # The answers found, folded into the open turn's text when it closes.
    answers: list[str] = field(default_factory=list)

    # The turns closed so far, in order.
    turns: list[Turn] = field(default_factory=list)

    # The blocks that stayed as words.
    kept: int = 0

    # A call was lifted or an answer folded somewhere in the text, so the turn after it is a result.
    called: bool = False

    def take(self, span: Span) -> None:
        """One span into the open turn: plain words and kept blocks as pieces, a call onto the turn or folded as the answer, a result closing the turn, an answer folded, a reasoning block dropped."""

        if span.kind == "plain":
            if self.pieces and self.pieces[-1][0]:
                self.pieces[-1] = (True, self.pieces[-1][1] + span.raw)
            else:
                self.pieces.append((True, span.raw))
        elif span.kind == "kept":
            self.pieces.append((False, span.raw))
            self.kept += 1
        elif span.kind == "call":
            self.called = True
            parameters = span.parameters
            answer_call = self.shape.answer_call
            if (
                isinstance(parameters, dict)
                and answer_call is not None
                and span.name == answer_call[0]
            ):
                self.answers.append(parameters[answer_call[1]])
            else:
                self.calls.append(
                    (
                        span.name,
                        {**parameters} if isinstance(parameters, dict) else parameters,
                    )
                )
        elif span.kind == "result":
            self.close()
            self.turns.append(("tool", span.text, []))
        elif span.kind == "answer":
            self.answers.append(span.text)

    def close(self) -> None:
        """End the open turn: its words with the answers after them, two newlines apart; an empty turn after a result is none, since the source wrote one turn there and the result turn stands for it."""

        words = words_of(self.pieces)
        text = "\n\n".join(part for part in (words, *self.answers) if part != "")
        if text or self.calls or not self.turns:
            self.turns.append(("assistant", text, self.calls))

        self.pieces, self.calls, self.answers = [], [], []


def assistant_turns(content: str, shape: Shape) -> Lift:
    """The assistant's text lowered into its turns: the spans in order, the words between the blocks the turn's."""

    lift = Lift(shape)
    for span in spans_of(content, shape):
        lift.take(span)

    lift.close()

    return lift


def lifted(
    turns: Sequence[Turn], shape: Shape, source: str
) -> tuple[list[Turn], tuple[str, ...]]:
    """The row's turns with the assistant's markup lifted by the shape, for turns_of.

    Args:
        turns: the row's turns as the adapter read them, the survey's roles on them.
        shape: the markup the source writes.
        source: the source's name, for a refusal.

    Returns:
        The turns in order, an assistant turn split where a result sat inside it and the turn after a call told a tool result where the shape's result is the next turn, and the row's problems: KEPT_BLOCK once when a block stayed as words.

    Raises:
        RowShapeError: an assistant turn's content is neither text nor null, named with the source and the turn's position.
    """

    out: list[Turn] = []
    kept = 0
    called = False
    for index, turn in enumerate(turns):
        role, content, calls = turn[:3]
        if role == "assistant":
            text = text_of(content, f"turn {index}: content", source)
            lift = assistant_turns(text, shape)
            first_role, first_text, first_calls = lift.turns[0][:3]
            out.append((first_role, first_text, [*calls, *first_calls]))
            out.extend(lift.turns[1:])
            kept += lift.kept
            # A shape whose results sit in the text answers its calls there; only a shape whose result is the next turn carries a call across turns.
            called = lift.called and shape.result is None
            continue

        # The bare user-role turn after a call is its result; any result turn, told by the reader or under the tool role, answers the call the same.
        told = turn[3] if len(turn) == 4 else None
        if role == "user" and called and told is None:
            out.append((role, content, calls, "tool_result"))
            called = False
            continue

        if role == "tool" or told == "tool_result":
            called = False
        out.append(turn)

    if kept:
        return out, (KEPT_BLOCK,)

    return out, ()
