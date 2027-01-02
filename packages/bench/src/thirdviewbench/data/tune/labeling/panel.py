"""The labeling panel: the families are whatever names the caller gives, PANEL_FLOOR or more and odd, distinct, each a short identifier, the one rule chunk reads --families by and merge reads the family files' stems by."""

from thirdviewbench.data.tune.labeling.util import InputRefusalError

# The fewest families a panel has: one alone has nothing to agree or split on, so its merge would copy its file.
PANEL_FLOOR = 2

# Why the count is odd, in the words every refusal and help line quotes: the adjudication row's pick is a positive's leaves, so a tie would have one way out.
ODD_RULE = "odd (an even panel could tie, and a tie could only be settled positive)"

# The most characters a family name has, since it opens every brief's and every family file's name.
NAME_CAP = 32

# The name rule in the words every refusal and help line quotes.
NAME_RULE = f"ASCII letters, digits and underscores, no digit first, at most {NAME_CAP} characters"


def is_family_name(text: str) -> bool:
    """Whether `text` is a family name under NAME_RULE."""

    return text.isascii() and text.isidentifier() and len(text) <= NAME_CAP


def check_panel_size(count: int) -> None:
    """Refuse `count` families as no panel, naming the flag and the count: fewer than PANEL_FLOOR, or an even count.

    Raises:
        InputRefusalError: the count is under PANEL_FLOOR or even.
    """

    if count < PANEL_FLOOR:
        raise InputRefusalError.under(
            "--families", f"{count} given, a panel is {PANEL_FLOOR} or more families"
        )

    if count % 2 == 0:
        raise InputRefusalError.under(
            "--families", f"{count} given, a panel is {ODD_RULE}"
        )
