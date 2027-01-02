"""The tier table the survey ranks by: the families of a tiers file, the token patterns a model string carries, and the record of which table a run ranked by."""

import re
import warnings
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from thirdviewbench.contracts.refusal import (
    CONVERSION_FAULTS,
    TEXT_RULE,
    Contract,
    Ordinal,
    Reason,
    RuleError,
    listed,
    ordinals,
    refuse,
)
from thirdviewbench.contracts.root import Hash, NonEmpty

# A family's name in a tiers file: a short identifier, as the shortlist's bucket labels carry it.
FAMILY_NAME = r"[a-z][a-z0-9_-]{0,39}"


# A token's bounds: a non-alphanumeric or the string's edge on both sides, the token in a group of its own, so no token is read inside another word and no alternation inside one escapes the bounds.
BOUNDED = r"(?<![a-z0-9])(?:{})(?![a-z0-9])"


# What stands between two tokens of a row in the model string: anything, as little as fits.
BETWEEN = ".*?"


# A model's tier as survey/rules/tiers.py answers it from the tier table: 1 frontier, 2 strong open or mid, 3 every other name and the None a chat records.
Tier = Literal[1, 2, 3]


FamilyName = Annotated[str, Field(pattern=rf"^{FAMILY_NAME}$"), TEXT_RULE]


class TiersReason(Reason):
    """Every reason a tiers file is refused for by a rule of its contract, each one fixed sentence, a slot taking a position alone."""

    NO_PATTERN = "is no pattern inside the token bounds"
    NOT_AN_INTEGER = "is no integer"
    NAME_AGAIN = "names the family entry {0} names"
    MATCHES_AGAIN = "has the tokens and unless of entry {0}"


listed(TiersReason)


class TierRow(Contract):
    """One family of a tiers file: its name, its tier, the token patterns a model string carries in their order, and the patterns that take a model out of it wherever one stands.

    The name is a record value, the label the shortlist carries as it carries kimi, glm and qwen3
    from the shipped file; the token patterns reach no record and no refusal.
    """

    model_config = ConfigDict(extra="forbid")

    name: FamilyName = Field(
        description="The family's name, once in the file: the bucket the shortlist spreads its picks over."
    )
    tier: Literal[1, 2] = Field(
        description="1 frontier, 2 strong open or mid. Every model in no row is tier 3, so no row says 3."
    )
    tokens: list[NonEmpty] = Field(
        min_length=1,
        description="The patterns found in the session model string in this order, each as a whole token in any case, anything between two: a version ends at a non-digit and a provider prefix or suffix lands where its tokens say.",
    )
    unless: list[NonEmpty] = Field(
        default_factory=list,
        exclude_if=lambda unless: not unless,
        description="The patterns none of which may stand anywhere in the string, each as a whole token: a variant the family leaves out, left out of a written row when empty.",
    )

    @field_validator("tier", mode="before")
    @classmethod
    def an_integer(cls, value: object) -> object:
        """The tier as given when it is an integer by type: true and 1.0 equal 1 and would pass the Literal.

        Raises:
            RuleError: it is no integer.
        """

        if type(value) is not int:
            raise RuleError((), TiersReason.NOT_AN_INTEGER)

        return value

    @model_validator(mode="after")
    def patterns_compile(self) -> TierRow:
        """Each pattern compiles as a whole expression on its own, then inside the bounds, and the tokens compile joined, exactly as the survey matches them: the one check a pattern can fail, whatever the compiler raises or warns.

        A token that is no complete expression, model-a)|(?:model-b, would close the group around
        it and put an alternative outside the bounds; a pattern that compiles alone can fail joined,
        two tokens naming one group among them; a repeat count or a nesting past the engine's bounds
        raises outside re.error, and a nested set only warns.

        Raises:
            RuleError: a pattern at its index, or the tokens as one, do not compile.
        """

        for field_name, patterns in (("tokens", self.tokens), ("unless", self.unless)):
            for index, pattern in enumerate(patterns):
                try:
                    compiled_pattern(pattern)
                    bounded(pattern)
                except (re.error, Warning, *CONVERSION_FAULTS):
                    refuse(RuleError((field_name, index), TiersReason.NO_PATTERN))

        try:
            bounded(*self.tokens)
        except (re.error, Warning, *CONVERSION_FAULTS):
            refuse(RuleError(("tokens",), TiersReason.NO_PATTERN))

        return self


class TiersFile(Contract):
    """The tier table as its YAML file holds it, tiers.yaml beside survey/rules/tiers.py or a --tiers file: the families in precedence order."""

    model_config = ConfigDict(extra="forbid")

    families: list[TierRow] = Field(
        min_length=1,
        description="The families in precedence order: the first row whose tokens a model string carries, and none of whose unless patterns it holds, places the model, so a broader row shadows a narrower one after it.",
    )

    @model_validator(mode="after")
    def each_family_once(self) -> TiersFile:
        """A name and a (tokens, unless) pair each stand once: two rows of one name would be one bucket under two tiers, and a row matching what an earlier one matches never places a model.

        Raises:
            RuleError: at the later row's name, or at the later row, naming the earlier row's position.
        """

        names: dict[str, Ordinal] = {}
        matches: dict[tuple[tuple[str, ...], tuple[str, ...]], Ordinal] = {}
        for position, row in ordinals(self.families):
            match = (tuple(row.tokens), tuple(row.unless))
            if row.name in names:
                raise RuleError(
                    ("families", position - 1, "name"),
                    TiersReason.NAME_AGAIN,
                    names[row.name],
                )

            if match in matches:
                raise RuleError(
                    ("families", position - 1),
                    TiersReason.MATCHES_AGAIN,
                    matches[match],
                )

            names[row.name] = position
            matches[match] = position

        return self


class ShippedTiers(Contract):
    """The table that ran: the tiers.yaml shipped beside survey/rules/tiers.py, which --refilter holds to the same bytes."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["shipped"] = Field(
        default="shipped", description="The shipped file."
    )
    ref: Hash = Field(description="The sha256 of the shipped file's bytes.")


class FileTiers(Contract):
    """The table that ran: a --tiers file, which a refilter ranks by again, or replaces by the --tiers file it is given."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["file"] = Field(default="file", description="A --tiers file.")
    ref: Hash = Field(description="The sha256 of the file's bytes.")


# The tier table a record ranked by: the shipped table or a --tiers file, which a run writes and nothing else does.
TiersRan = Annotated[ShippedTiers | FileTiers, Field(discriminator="source")]


def compiled_pattern(pattern: str) -> re.Pattern[str]:
    """The pattern compiled in any case, the one compile site, every warning of the compiler raised as an error: a nested set would otherwise print this module's path on stderr and pass.

    Raises:
        re.error: no pattern, a group named twice or a nested set.
        ValueError: a repeat count of more digits than int converts.
        OverflowError: a repeat count past its bound.
        RecursionError: a nesting past the interpreter's limit.
        Warning: a warning of the compiler, raised as an error.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return re.compile(pattern, re.IGNORECASE)


def bounded(*tokens: str) -> re.Pattern[str]:
    """The tokens as one pattern, each inside BOUNDED, BETWEEN two, through compiled_pattern: how the survey finds a row's tokens in a model string in their order, and the check a tiers file's pattern passes at load.

    Raises:
        re.error: as compiled_pattern raises, ValueError, OverflowError, RecursionError and Warning with it.
    """

    return compiled_pattern(BETWEEN.join(BOUNDED.format(token) for token in tokens))
