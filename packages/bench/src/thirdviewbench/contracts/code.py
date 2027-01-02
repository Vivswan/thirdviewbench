"""The code a run ran under, as every run record names it: a closed union on `kind`.

A clean clone by the tree id over its code paths, or an installed distribution by its version and
content hash, read once at the run's start.
"""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from thirdviewbench.contracts.refusal import TEXT_RULE, Contract
from thirdviewbench.contracts.root import Hash

# A distribution's version as importlib.metadata reports it: a digit first, then the characters a version takes, at most 64, so a record names a release and never a text.
DistributionVersion = Annotated[
    str, Field(pattern=r"^[0-9][0-9A-Za-z.!+-]{0,63}$"), TEXT_RULE
]


class TreeCode(Contract):
    """The code ran from a clone with nothing uncommitted under its code paths: the sha256 over the code paths' object ids at HEAD, so a commit outside them, a page or a test, leaves it as it is; a --sources-dir directory the same over its own tree."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["tree"] = Field(default="tree", description="A clean clone.")
    id: Hash = Field(
        description="sha256 hex over one line per code path, in the list's order: the path, a space, its object id at HEAD and a newline; a --sources-dir directory's one code path is itself, ./, resolved from inside it."
    )


class WheelCode(Contract):
    """The code ran from an installed distribution, whose RECORD lists the package's files: its version, and the content hash of the package folder as installed, the question sets, the templates and the pages in it, the bytecode caches out."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["wheel"] = Field(
        default="wheel", description="An installed distribution."
    )
    version: DistributionVersion = Field(
        description="The distribution's version, as importlib.metadata reports it."
    )
    hash: Hash = Field(
        description="sha256 hex over the package folder's files in sorted relative-path order, each as its path, a NUL, its length, a NUL and its bytes, __pycache__ left out."
    )


# What a run writes and every record carries: the clone or the distribution it ran from, read once at the run's start.
RunCode = TreeCode | WheelCode

# The same two members as a record's field, told apart by kind.
Code = Annotated[RunCode, Field(discriminator="kind")]
