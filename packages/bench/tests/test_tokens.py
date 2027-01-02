"""The shared tokens module against the reference encoding itself, which tiktoken fetches once into its cache when a machine lacks it, so the pins run on the real ranks in CI and skip nowhere."""

import time

import pytest

from thirdviewbench.data.audit.call.tokens import (
    REFERENCE,
    RUN_CAP,
    WORDS,
    counter_of,
    encoding_of,
    pieces,
    piecewise_count,
    piecewise_counts,
    tokenizer_name,
)

# The width of a cut rule that splits tokens on the texts below: a fixed-width cut, wherever it falls.
OLD_CUT = 65_536

# Texts a fixed-width cut at OLD_CUT miscounts: each has a token the cut falls inside.
MISCOUNTED_BY_A_CUT = [
    "x\n" * 32767 + "\n demonstration",
    "!\n" * 32767 + "\n demonstration",
    " " * 65535 + "demonstration",
    "\n" * 65535 + " acknowledgment",
    "." * 65535 + " demonstration",
]

# A run long enough for the engine to overflow on, encoded whole.
OVERFLOW = 1_000_000

# A run the whole encode still handles, long enough for several slices at the small cap below.
MEASURED_RUN = 300_000

# A cap small enough to put slice boundaries inside MEASURED_RUN, so the bound is measured where whole is known.
SMALL_CAP = 65_536

# A long whitespace run beside a long letter run: a fallback that slices every oversized piece counts the letters one over. Whole, tiktoken still encodes it.
RUN_THEN_LETTERS = " " * RUN_CAP + "\n" + "a" * (RUN_CAP - 1) + "demonstration"


@pytest.mark.parametrize(
    "text",
    MISCOUNTED_BY_A_CUT,
    ids=["x-newline", "bang-newline", "spaces", "newlines", "dots"],
)
def test_texts_a_cut_miscounts_count_as_whole_on_the_real_ranks(text: str) -> None:
    """Each text a fixed-width cut miscounts must count as the whole text does, and that cut must still differ on it, so the pin is no tautology."""

    encoding = encoding_of(REFERENCE)

    whole = len(encoding.encode_ordinary(text))
    old_cut = sum(
        len(encoding.encode_ordinary(piece))
        for piece in (text[:OLD_CUT], text[OLD_CUT:])
    )

    assert piecewise_count(encoding, text) == whole
    assert old_cut != whole


@pytest.mark.parametrize("space", [" ", "\u00a0"], ids=["space", "no-break-space"])
def test_a_million_space_run_counts_without_the_engine_overflowing(space: str) -> None:
    """One text with a run of a million spaces overflows tiktoken's regex stack when encoded whole and once ended a run: cut at the pre-tokenizer's boundaries and in slices inside the run, it counts."""

    encoding = encoding_of(REFERENCE)
    text = "before " + space * OVERFLOW + " after"

    count = piecewise_count(encoding, text)

    assert count > 0
    assert "".join(pieces(text, RUN_CAP)) == text


@pytest.mark.parametrize(
    ("run", "bound"),
    [(" ", 2), ("\n", 2), ("\u00a0", 2), (" \n", 7)],
    ids=["spaces", "newlines", "no-break-spaces", "space-newline"],
)
def test_a_slice_inside_a_long_run_costs_at_most_the_pinned_tokens(
    run: str, bound: int
) -> None:
    """The only place the count may leave the whole text's is a slice boundary inside a run: on the real ranks that costs at most two tokens over a run of one character and seven over a mixed one, never fewer than the whole."""

    encoding = encoding_of(REFERENCE)
    text = "ab" + (run * MEASURED_RUN)[:MEASURED_RUN] + "cd"

    whole = len(encoding.encode_ordinary(text))
    sliced = piecewise_count(encoding, text, cap=SMALL_CAP)

    assert whole <= sliced <= whole + bound


def test_a_text_without_a_long_run_is_one_piece() -> None:
    """The whole-text encode is the rule, exact by construction: a text under the cap, or over it with no long run, is one piece."""

    assert pieces("a" * (RUN_CAP + 10), RUN_CAP) == ["a" * (RUN_CAP + 10)]
    assert pieces("", RUN_CAP) == [""]


def test_only_the_whitespace_run_is_sliced_and_the_rest_counts_whole() -> None:
    """A long whitespace run beside a long letter run must count as the whole text does on the real ranks: the run alone is sliced, its last character left to the text after it, the rest whole, where slicing every oversized piece counts one over."""

    encoding = encoding_of(REFERENCE)

    cut = pieces(RUN_THEN_LETTERS, RUN_CAP)

    assert cut == [" " * RUN_CAP, "\n" + "a" * (RUN_CAP - 1) + "demonstration"]
    assert piecewise_count(encoding, RUN_THEN_LETTERS) == len(
        encoding.encode_ordinary(RUN_THEN_LETTERS)
    )


def test_a_near_cap_run_is_decided_in_one_pass() -> None:
    """A run one short of the cap must be decided by one scan of it, not one from each of its characters: the pieces of a text with such a run are one, found well within the time the whole encode takes."""

    text = " " * (RUN_CAP - 1) + "a" * 4_001

    started = time.monotonic()
    cut = pieces(text, RUN_CAP)
    elapsed = time.monotonic() - started

    assert cut == [text]
    assert elapsed < 1.0


def test_the_batch_counter_sums_each_text_over_its_pieces() -> None:
    """The batch form must give each text its own count, the empty text included, and in order: a shift by one piece would charge a text its neighbour's tokens."""

    encoding = encoding_of(REFERENCE)
    texts = ["abc", "", "before " + " " * OVERFLOW + " after", "de"]

    counts = piecewise_counts(encoding, texts, threads=1)

    assert counts == [piecewise_count(encoding, text) for text in texts]
    assert counts[1] == 0


def test_the_names_are_the_audit_records_own() -> None:
    """The survey's summaries and the audit's records name one tokenizer one way: words, or tiktoken and the encoding, and the words counter needs no encoding at all."""

    assert tokenizer_name(WORDS) == "words"
    assert tokenizer_name(REFERENCE) == "tiktoken o200k_base"
    assert counter_of(WORDS, 1)(["one two", "", "three"]) == [2, 0, 1]

    with pytest.raises(ValueError, match="no encoding tiktoken knows"):
        encoding_of("no-such-encoding")
