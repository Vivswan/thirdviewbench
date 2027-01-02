"""One run of the survey over a tree's pinned data: the boundary a reader is called through outside a survey, the run's options over the staged files and companion, and its outputs read back as the pins compare them."""

import re
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import get_args

from thirdviewbench.contracts.survey.companion import (
    Companion,
    CompanionHost,
    RepositoryPart,
    same_repository,
)
from thirdviewbench.contracts.survey.declared import FileEntry, FolderEntry, GlobEntry
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.audit.call.tokens import WORDS
from thirdviewbench.data.survey.run import Options
from thirdviewbench.data.survey.sources.declared import Boundary
from thirdviewbench.data.survey.sources.records import declared
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.readers.unread import is_folder_at
from thirdviewbench.testing.staging import Pinned, rows_files

# The six files a run publishes, in the order the publish moves the new set in, funnel.json last.
OUTPUTS = (
    "summaries.jsonl",
    "lengths.json",
    "reach.json",
    "hand-check.jsonl",
    "shortlist.json",
    "funnel.json",
)

# The test rows' scaffold address and its placeholder: the adapter keeps the real scaffold's in production.
SCAFFOLD = (("scaffold@scaffold.test", "<scaffold-email>"),)

# The funnel values no pin can hold, blanked in the text so the comparison stays on the writer's bytes and a reflowed
# array or key cannot hide behind a reparse: the wall time, which differs per machine and per run, and the sources
# code, a flat record, which changes with every edit of a --sources-dir tree. The top-level fields alone, at the
# writer's two-space indent, so a count under facts keyed alike stays compared.
UNPINNED = re.compile(
    r'^(  )"(wall_seconds|sources_code)": (?:\{[^{}]*\}|[^,\n]+)', re.MULTILINE
)

# The staged companion folder's path in a funnel, a path of the run's own, blanked so the pin holds on every machine; a part staged under its own subfolder keeps the subfolder's name.
STAGED_COMPANION = re.compile(r'"repository": "[^"]*-companion(/opener|/field)?"')

# The workers given, the test's choice and not the writer's, inside the settings object alone, since facts, problems and
# excluded count workers of their own at the same indent: blanked so a pin written under the pool holds for a read in this
# process. The object's lines all sit at the writer's four-space indent, so the match cannot run past its closing brace.
WORKERS_GIVEN = re.compile(
    r'^(  "settings": \{\n(?:    [^\n]*\n)*?    "workers": )[0-9]+', re.MULTILINE
)


def reading(
    pinned: Pinned,
    *files: str,
    folders: Sequence[str] = (),
    globs: Sequence[str] = (),
    **declared_parts: object,
) -> Boundary:
    """A boundary over the locations, each typed as the caller says, with nothing declared beyond `declared_parts`: what a reader or a door called outside a survey reads through, as the planner's or a worker's boundary would."""

    entries = (
        *(FileEntry(path=path) for path in files),
        *(FolderEntry(path=path) for path in folders),
        *(GlobEntry(path=path) for path in globs),
    )
    source = replace(pinned.boundary_source, entries=entries)

    return Boundary.of(declared(source, **declared_parts))


def disk_companion(pinned: Pinned, source: str, folder: Path) -> Companion | None:
    """The source's companion as a run under the folder declares it: the registry's own parts, each repository-hosted one moved onto its hand-written repository staged under the folder, a sibling-hosted one as declared.

    The staged repository is one subfolder per revision commit with the table in revisions.json
    beside them; its folder's name ends in -companion, which written() blanks in the funnel. Two
    parts on one repository, or one hosted part, read the hand-written folder companion/ and
    share one staged folder; two parts on two repositories read companion/opener and
    companion/field and are staged under those names, each with its own revisions. A
    repository-hosted part of a source without its hand-written repository is left out, and
    None stands for a source without a companion or a declaration left with no part.
    """

    shipped = pinned.sources[source].companion
    if shipped is None:
        return None

    parts = shipped.model_dump(mode="json")
    hosted = {
        role: part
        for role in ("opener", "field")
        if isinstance(part := parts.get(role), dict)
        and part.get("host") in get_args(CompanionHost)
    }
    shared = len(hosted) < 2 or (
        isinstance(shipped.opener, RepositoryPart)
        and shipped.field is not None
        and same_repository(shipped.opener, shipped.field)
    )
    root = pinned.data / source / "companion"
    staged_root = folder / f"{source}-companion"
    for role, part in hosted.items():
        hand_written = root if shared else root / role
        if not is_folder_at(hand_written):
            del parts[role]
            continue

        staged = staged_root if shared else staged_root / role
        shutil.copytree(hand_written, staged, dirs_exist_ok=True)
        rows = json_value((hand_written / "revisions.json").read_text(encoding="utf-8"))
        parts[role] = {
            **part,
            "host": "disk",
            "repository": str(staged),
            "revisions": rows,
        }

    if not parts:
        return None

    return Companion.model_validate(parts)


def options_of(
    pinned: Pinned,
    source: str,
    folder: Path,
    location: Path | None = None,
    **overrides: object,
) -> Options:
    """One run's options over the source's files under the folder, or over a tree a case staged at the location.

    The words tokenizer, one worker (this process; a pool test gives two), two runs sampled,
    the planted code, the tree's sources dirs, and the source's hand-written companion on disk
    where it has one.
    """

    settings: dict[str, object] = {
        "limit": 0,
        "tokenizer": WORDS,
        "reach_tokens": 1000,
        "workers": 1,
        "hand_check": 2,
        "seed": 0,
        **overrides,
    }
    if location is None:
        entries = rows_files(pinned, source, folder)
    else:
        entries = (FolderEntry(path=str(location)),)

    return Options(
        source=replace(
            pinned.sources[source],
            entries=entries,
            replacements=SCAFFOLD,
            companion=disk_companion(pinned, source, folder),
        ),
        sources_dirs=pinned.sources_dirs,
        out=folder / "out",
        code=pinned.code,
        **settings,
    )


def pinnable(text: str) -> str:
    """A funnel's text with the values no pin can hold blanked in place, the top-level wall time and sources code, the staged companion folder's path and the workers given, the rest byte for byte."""

    return WORKERS_GIVEN.sub(
        r"\1null",
        STAGED_COMPANION.sub(
            r'"repository": "companion\1"', UNPINNED.sub(r'\1"\2": null', text)
        ),
    )


def written(folder: Path, name: str) -> str:
    """One output as written under the folder, byte for byte as text, funnel.json with its unpinnable values blanked."""

    text = (folder / name).read_text(encoding="utf-8")
    if name != "funnel.json":
        return text

    return pinnable(text)


def summaries_in(path: Path) -> list[RunSummary]:
    """The summaries a summaries.jsonl holds, in order."""

    return [
        RunSummary.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
