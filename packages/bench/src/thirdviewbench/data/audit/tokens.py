"""The reference tokenizer behind every token count: tiktoken's o200k_base, loaded on the first count.

A text is encoded whole, which is exact by construction. tiktoken's regex engine overflows its stack
on one run of about a million spaces, so a run of whitespace of RUN_CAP characters or more is
encoded in RUN_CAP slices, its last character left to the text after it, and the text on either side
whole: the count is the whole text's except for the slice boundaries at the run, each costing a few
tokens.
"""

import re
from collections.abc import Callable, Sequence
from functools import cache
from typing import NamedTuple

import tiktoken
import tiktoken_ext.openai_public as public

from thirdviewbench.contracts.sessions import TOKENIZERS, TokenizerName

# A run of whitespace this long is sliced: tiktoken overflows at a million spaces or no-break spaces and encodes nine hundred thousand, and a slice of this length encodes whole with room to spare.
RUN_CAP = 524_288

# The one counter that is no tiktoken encoding: whitespace words, for a pass that needs no encoding file.
WORDS = "words"

# The encoding every record of a corpus run is counted with unless a flag says another.
REFERENCE = "o200k_base"

# Every name a counter answers to: the contract's closed set, words first; the registry behind each tiktoken name is asked on the first count.
__all__ = ["TOKENIZERS", "TokenizerName"]

type Counter = Callable[[Sequence[str]], list[int]]


class Tokenizer(NamedTuple):
    """The tokenizer reply_tokens is counted with, by the name counts.json carries. `count` loads what it needs on its first call."""

    name: TokenizerName
    count: Callable[[str], int]

    def load(self) -> None:
        """Load what `count` needs now, before the first paid call, so a load failure costs no classification."""

        self.count("")


@cache
def encoding_of(name: str) -> tiktoken.Encoding:
    """The encoding of the name from tiktoken's own registry of constructors, loaded once per process, on the first count and never on a dry run.

    Raises:
        ValueError: the name is no encoding tiktoken knows.
    """

    if name not in public.ENCODING_CONSTRUCTORS:
        raise ValueError(f"{name} is no encoding tiktoken knows")

    return tiktoken.Encoding(**public.ENCODING_CONSTRUCTORS[name]())


@cache
def long_run(cap: int) -> re.Pattern[str]:
    """What finds a run of whitespace of `cap` characters or more in one linear scan: the lookbehind lets the engine try a run from its first character alone, never again from each one inside it."""

    return re.compile(rf"(?<!\s)\s{{{cap},}}")


def slices(text: str, cap: int) -> list[str]:
    """The text in slices of at most `cap` characters, in order."""

    return [text[start : start + cap] for start in range(0, len(text), cap)]


def pieces(text: str, cap: int) -> list[str]:
    """The text cut for the encoder: whole without a run of whitespace of `cap` characters or more, else each such run in slices of `cap`, its last character left to the text after it, and the text between runs whole. An empty text is one piece."""

    if len(text) < cap:
        return [text]

    cut: list[str] = []
    position = 0
    for found in long_run(cap).finditer(text):
        start, end = found.start(), found.end() - 1
        if start > position:
            cut.append(text[position:start])

        cut.extend(slices(text[start:end], cap))
        position = end

    if position < len(text) or not cut:
        cut.append(text[position:])

    return cut


def piecewise_count(encoding: tiktoken.Encoding, text: str, cap: int = RUN_CAP) -> int:
    """The encoding's tokens of the text read as literal text: a special token's spelling counts as its characters.

    The count is the whole text's, except for the slice boundaries at a run of whitespace `cap`
    characters long or more, where the reference ranks cost at most two tokens over a run of one
    character and seven over a run mixing spaces and newlines, as the tests pin.
    """

    return sum(len(encoding.encode_ordinary(piece)) for piece in pieces(text, cap))


def piecewise_counts(
    encoding: tiktoken.Encoding, texts: Sequence[str], threads: int
) -> list[int]:
    """The encoding's tokens of each text, every piece of every text encoded in one batch over `threads` threads, each text's pieces summed."""

    cut = [pieces(text, RUN_CAP) for text in texts]
    encoded = encoding.encode_ordinary_batch(
        [piece for text in cut for piece in text], num_threads=threads
    )

    counts = []
    position = 0
    for text in cut:
        counts.append(sum(len(ids) for ids in encoded[position : position + len(text)]))
        position += len(text)

    return counts


def o200k_count(text: str) -> int:
    """The reference encoding's tokens of the text."""

    return piecewise_count(encoding_of(REFERENCE), text)


def word_counts(texts: Sequence[str]) -> list[int]:
    """The whitespace-separated words of each text."""

    return [len(text.split()) for text in texts]


def tokenizer_name(name: str) -> str:
    """The name a record carries for the counter: words, or tiktoken and the encoding, the one spelling the audit's records use."""

    if name == WORDS:
        return WORDS

    return f"tiktoken {name}"


def counter_of(name: str, threads: int) -> Counter:
    """The batch counter the name selects: WORDS, or a tiktoken encoding loaded now, each text counted over `threads` threads.

    Raises:
        ValueError: the name is no encoding tiktoken knows.
    """

    if name == WORDS:
        return word_counts

    encoding = encoding_of(name)
    return lambda texts: piecewise_counts(encoding, texts, threads)


def reference_tokenizer() -> Tokenizer:
    """The tokenizer behind reply_tokens: o200k_base by the closed set's own name, the one every record of a corpus run is counted with."""

    return Tokenizer(REFERENCE, o200k_count)
