"""The upstream a run read: the hub commit the registry pins or files on disk, a repository's tree at a commit as GitHub's tree API answers it, and the sidecar of a hub file's copy under the cache."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    JsonObject,
    Reason,
    RuleError,
    Text,
    listed,
)
from thirdviewbench.contracts.root import NonEmpty

# A commit as the hub spells one, forty hex digits: the one revision that never moves.
Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$"), TEXT_RULE]


class HubCommit(Contract):
    """The upstream a hub run read: the commit every location of the source carries in the registry, so the run resolved nothing and the record names the commit alone."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["commit"] = Field(default="commit", description="A hub commit.")
    commit: Commit = Field(description="The commit the source's locations carry.")


class DiskFiles(Contract):
    """No upstream: the run read files on disk, as every test does, so there is no commit to name."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["files"] = Field(default="files", description="Files on disk.")


# The upstream a record read: a commit or files on disk, which a run writes and nothing else does.
Revision = Annotated[HubCommit | DiskFiles, Field(discriminator="kind")]


# The tree API's entry types: a file, a folder, and a submodule, which is neither and no companion candidate.
TreeKind = Literal["blob", "tree", "commit"]


class TreeReason(Reason):
    """Every reason a tree entry is refused for by a rule of its contract, each one fixed sentence."""

    PATH_SPELLING = "has a path that is not its own one spelling"


listed(TreeReason)


class TreeEntry(Contract):
    """One entry of a repository's tree at a commit, as GitHub's tree API answers it: the read's contract, so an entry outside it is refused by its position and the field's kind before any id counts over the listing.

    The answer is the hub's record and not ours: the fields read are validated, and a key the API
    adds is kept unread and refuses nothing.
    """

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: JsonObject = Field(init=False)

    path: NonEmpty = Field(
        description="The entry's path in the repository: components joined by slashes, no dot, parent or empty segment, no leading slash."
    )
    mode: NonEmpty = Field(
        description="git's mode of the entry as text, 120000 for a symbolic link."
    )
    type: TreeKind = Field(
        description="A file (blob), a folder (tree) or a submodule (commit); a file alone is a companion candidate."
    )
    sha: Commit = Field(
        description="The entry's object id, the forty hex digits of git's hash, which a fetched file is verified against before it is kept."
    )
    size: int | None = Field(
        default=None,
        description="A file's size in bytes as the API lists it; a folder lists none.",
    )
    url: Text | None = Field(
        default=None, description="The API's own URL of the object, never fetched."
    )

    @field_validator("path")
    @classmethod
    def one_spelling(cls, path: str) -> str:
        """The path is its own one spelling: no NUL byte, no dot, parent or empty segment, no leading or trailing slash, so it leads nowhere but under the repository.

        Raises:
            RuleError: a path outside that spelling.
        """

        if "\0" in path or any(part in ("", ".", "..") for part in path.split("/")):
            raise RuleError((), TreeReason.PATH_SPELLING)

        return path


class Tree(Contract):
    """A repository's tree at a commit as GitHub's tree API answers it: the answer's contract, read whole before any entry counts, so a field read that is outside it is refused by place and kind.

    The answer is the hub's record and not ours: a key the API adds is kept unread and refuses
    nothing. Read in Python alone: no bun script writes a tree.
    """

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: JsonObject = Field(init=False)

    sha: Commit = Field(description="The tree's own object id.")
    url: Text | None = Field(
        default=None, description="The API's own URL of the tree, never fetched."
    )
    tree: list[TreeEntry] = Field(
        description="The entries, files and folders, in the API's order."
    )
    truncated: bool = Field(
        description="Whether the API cut the listing at its cap; a cut listing is refused."
    )


class HubCopy(Contract):
    """What a hub file's copy under the cache was fetched as: the listing's oid and size at the resolved commit, written beside the copy before its first byte and matched against the listing before the copy is trusted or a part resumed."""

    model_config = ConfigDict(extra="forbid")

    oid: Text = Field(
        description="The content's id as the tree API lists it: the LFS object's oid for a file under LFS, else the git oid."
    )
    size: int = Field(description="The file's size in bytes, as the tree API lists it.")
