"""The three model tiers the survey ranks a task's runs by, read from the families of tiers.yaml beside this module or of a --tiers file, and matched on the session model string a summary carries.

A family row names its tier, 1 or 2, its tokens, found in the model string in their order with
anything between, and the unless patterns that take a model out of it wherever one stands. Every
pattern is matched as a whole token, delimited by non-alphanumerics or the string's edges and in any
case, so a version ends at a non-digit and a provider prefix, suffix or spelling of tomorrow lands
where its tokens say: org_qwen3 is qwen3, qwen30b is not. The file's order is the precedence: the
first row a model string fits places it, so a broader row shadows a narrower one after it. A model in
no row, and the None a chat records, is tier 3, the raw string its own family.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.survey.tiers import (
    FileTiers,
    ShippedTiers,
    Tier,
    TiersFile,
    bounded,
)
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.strict_yaml import loaded_yaml, refusal, validated
from thirdviewbench.readers.unread import unread_kind

# The tier table shipped beside this module, the one a survey ranks by without --tiers.
SHIPPED = Path(__file__).with_name("tiers.yaml")

# The tier of a model in no family, and of None.
OTHER_TIER: Tier = 3


@dataclass(frozen=True)
class Family:
    """One row of the table compiled: its name, its tier, its tokens as one pattern in their order, and each unless pattern on its own."""

    name: str
    tier: Tier
    tokens: re.Pattern[str]
    unless: tuple[re.Pattern[str], ...]

    def holds(self, session_model: str) -> bool:
        """Whether the model string carries the tokens in their order and none of the unless patterns."""

        if self.tokens.search(session_model) is None:
            return False

        return not any(pattern.search(session_model) for pattern in self.unless)


@dataclass(frozen=True)
class TierTable:
    """The table a survey ranks by: its families in precedence order, what the outputs record of it, and its own cache of placings, so two tables in one process never share one.

    Attributes:
        families: the rows compiled, in the file's order.
        ran: what funnel.json and shortlist.json record: the shipped file or a --tiers file, by the sha256 of its bytes.
        placed: each model string asked so far to its family, None for a name in no family.
    """

    families: tuple[Family, ...]
    ran: ShippedTiers | FileTiers
    placed: dict[str, Family | None] = field(
        default_factory=dict, repr=False, compare=False
    )

    def family_in(self, session_model: str) -> Family | None:
        """The first family the model string fits, None for a name in no family; cached, since a source has few models and the survey asks per run."""

        if session_model in self.placed:
            return self.placed[session_model]

        found = None
        for family in self.families:
            if family.holds(session_model):
                found = family
                break
        self.placed[session_model] = found

        return found

    def tier_of(self, session_model: str | None) -> Tier:
        """The tier of the model string: its family's, OTHER_TIER for a name in no family and for None."""

        if session_model is None:
            return OTHER_TIER

        family = self.family_in(session_model)
        if family is None:
            return OTHER_TIER

        return family.tier

    def family_of(self, session_model: str | None) -> str | None:
        """The family's name for a model string in a family, the string itself for a name in no family, None for None: the bucket the shortlist spreads its picks over, so a family's versions and dates count as one."""

        if session_model is None:
            return None

        family = self.family_in(session_model)
        if family is None:
            return session_model

        return family.name


def compiled(file: TiersFile, ran: ShippedTiers | FileTiers) -> TierTable:
    """The file's rows compiled into the table the outputs record as `ran`."""

    return TierTable(
        families=tuple(
            Family(
                name=row.name,
                tier=row.tier,
                tokens=bounded(*row.tokens),
                unless=tuple(bounded(token) for token in row.unless),
            )
            for row in file.families
        ),
        ran=ran,
    )


def labelled(path: Path, line: str) -> str:
    """The refusal line after the file's name, or alone where the path has none, /, . or nothing, since the flag the path came by is named already."""

    if path.name == "":
        return line

    return f"{path.name}: {line}"


def read_table(path: Path, record: type[ShippedTiers | FileTiers]) -> TierTable:
    """The table of the tiers file at `path`, read whole through the strict loader under its contract, recorded as `record` by the sha256 of the file's bytes.

    Raises:
        ValueError: the file cannot be read, is refused by the loader or is outside the contract under strict validation, named by the file's name and the kind, a problem's place too, never the path or a text of the file.
    """

    try:
        content = path.read_bytes()
    except OSError as error:
        refuse(FileRefusalError(labelled(path, unread_kind(error))))

    try:
        file = validated(loaded_yaml(content), TiersFile, strict=True)
    except (yaml.YAMLError, RefusalError) as error:
        refuse(FileRefusalError(labelled(path, refusal(error))))

    return compiled(file, record(ref=hashlib.sha256(content).hexdigest()))


def shipped_tiers() -> TierTable:
    """The table of the shipped file, SHIPPED, recorded as shipped: what a survey ranks by without --tiers.

    Raises:
        ValueError: the shipped file cannot be read or is refused, as read_table names it.
    """

    return read_table(SHIPPED, ShippedTiers)
