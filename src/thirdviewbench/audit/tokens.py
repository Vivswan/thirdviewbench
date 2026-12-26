"""The reference tokenizer behind reply_tokens: tiktoken's o200k_base, loaded on the first count."""

from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import tiktoken


class Tokenizer(NamedTuple):
    """The tokenizer reply_tokens is counted with, by the name counts.json carries. `count` loads what it needs on its first call."""

    name: str
    count: Callable[[str], int]

    def load(self) -> None:
        """Load what `count` needs now, before the first paid call, so a load failure costs no classification."""

        self.count("")


@cache
def o200k_base() -> tiktoken.Encoding:
    """The o200k_base encoding of tiktoken, loaded once, on the first count and never on a dry run."""

    return tiktoken.get_encoding("o200k_base")


def o200k_count(text: str) -> int:
    """The o200k_base tokens of the text read as literal text: a special token's spelling in a reply counts as its characters."""

    return len(o200k_base().encode_ordinary(text))


def reference_tokenizer() -> Tokenizer:
    """The tokenizer behind reply_tokens: tiktoken's o200k_base, the one every record of a corpus run is counted with."""

    return Tokenizer("tiktoken o200k_base", o200k_count)
