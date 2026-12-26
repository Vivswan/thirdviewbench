"""The root check: one data tier against the layout, its sessions' names and their lines, its trajectory pointers, git's ignore rules, its sibling tiers, and its release file."""

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched
from operator import attrgetter
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError
from yaml.constructor import ConstructorError

from thirdviewbench.contracts.root import (
    SESSION_ID,
    SOURCE_NAME,
    AgenticSource,
    ChatSource,
    Profile,
    Release,
    SessionMeta,
    Source,
    Trajectory,
)
from thirdviewbench.git import first_line, git, outside_any_repository
from thirdviewbench.root.hashes import file_hash, folder_hash, session_id
from thirdviewbench.root.listing import Listing, listing_of

# Where each kind of file sits under a tier, as globs over the path relative to the root.
SOURCE_FOLDERS = "sources/*"
SESSION_LOGS = "sources/*/sessions/*.jsonl"
SESSION_INDEX = "sources/*/sessions.jsonl"
POINTERS = "sources/*/trajectories/*.yaml"
RELEASES = "releases/*.yaml"
PROFILES = "profiles/*/*.yaml"
PROFILES_FOLDER = Path("profiles")
CALIBRATION = Path("calibration")

# The one tier that never holds the calibration, its replies and labels: the public one git tracks.
PUBLIC_TIER = "public"

# What may sit under a tier, each glob with the contract that reads it as one document. sessions.jsonl is read line by
# line in read_index, and calibration/ is opaque, so anything under it fits.
LAYOUT: dict[str, type[BaseModel] | None] = {
    f"{SOURCE_FOLDERS}/source.yaml": Source,
    f"{SOURCE_FOLDERS}/LICENSE.md": None,
    SESSION_LOGS: None,
    SESSION_INDEX: None,
    POINTERS: Trajectory,
    RELEASES: Release,
    PROFILES: Profile,
    "calibration/**": None,
}


# A merge key folds other mappings into this one before any key is checked, so no release file may hold one.
MERGE_TAG = "tag:yaml.org,2002:merge"

# The tag a mapping key's own text must resolve to: these files have plain string keys and nothing else.
STR_TAG = "tag:yaml.org,2002:str"


class UsageError(Exception):
    """--release does not pick one release file: a usage error, exit 2, with no check reported."""


class StrictLoader(yaml.SafeLoader):
    """yaml's SafeLoader, refusing a merge key, a key that is no plain string, and a key given twice, which the base loader would fold, read as one key, or merge with the last value winning."""

    def construct_mapping(
        self, node: yaml.Node, deep: bool = False
    ) -> dict[object, object]:
        """The node's mapping, every key a plain string given once and none a merge key. A node that is no mapping is the base loader's refusal."""

        if isinstance(node, yaml.MappingNode):
            self.refuse_unfit_keys(node)

        return super().construct_mapping(node, deep=deep)

    def plain_string(self, key_node: yaml.Node) -> bool:
        """Whether the key is a scalar whose node tag is the string tag and whose own text, under its style, resolves to it too.

        The composed node keeps a resolved tag and not whether it was explicit, so !!str over string text passes
        as that string, while !!str over true, !!binary, and a plain true, 7, ~ or = do not.
        """

        if not isinstance(key_node, yaml.ScalarNode):
            return False

        plain = key_node.style is None
        resolved = self.resolve(yaml.ScalarNode, key_node.value, (plain, not plain))

        return key_node.tag == resolved == STR_TAG

    def refuse_unfit_keys(self, node: yaml.MappingNode) -> None:
        """Raise on the first merge key, key that is no plain string, or key given twice, read from the key nodes before the base loader constructs or folds anything.

        Two spellings of one non-string key, true and True, or a tagged key beside its plain text, would read
        as two texts here and one key after construction. Every key that passes is the string of its own text,
        so the text test finds every duplicate.

        Raises:
            ConstructorError: at the offending key's mark.
        """

        seen: set[str] = set()
        for key_node, _ in node.value:
            if key_node.tag == MERGE_TAG:
                raise ConstructorError(
                    None, None, "the merge key << is not allowed", key_node.start_mark
                )

            if not self.plain_string(key_node):
                raise ConstructorError(
                    None,
                    None,
                    "a mapping key must be a plain string",
                    key_node.start_mark,
                )

            if key_node.value in seen:
                raise ConstructorError(
                    None,
                    None,
                    f"the key {key_node.value} is given twice",
                    key_node.start_mark,
                )

            seen.add(key_node.value)


@dataclass(frozen=True)
class Outcome:
    """One check's outcome, under the check's name: what it covered or why it was skipped, and one line per problem."""

    name: str
    covered: str
    problems: list[str]


@dataclass(frozen=True)
class Index:
    """Every source's sessions.jsonl read line by line: the records that parsed, by source and session id with their line number, the first line naming each id whether it parsed or not, and one problem per line refused or repeated."""

    metas: dict[tuple[str, str], tuple[int, SessionMeta]]
    named: dict[tuple[str, str], int]
    problems: list[str]


def pattern_of(relative: Path) -> str | None:
    """The LAYOUT pattern the path sits under, None for a path the layout does not name."""

    for pattern in LAYOUT:
        if relative.full_match(pattern):
            return pattern

    return None


def contract_of(relative: Path) -> type[BaseModel] | None:
    """The contract that reads the file, None for a file no contract reads or the layout does not name."""

    pattern = pattern_of(relative)
    if pattern is None:
        return None

    return LAYOUT[pattern]


def one_line(text: str) -> str:
    """The text with every run of whitespace, line breaks included, as one space."""

    return " ".join(text.split())


def loaded_yaml(data: bytes) -> object:
    """The one document of the bytes, through StrictLoader.

    Raises:
        yaml.YAMLError: the bytes do not parse, hold a merge key, give a key twice, or carry a tagged scalar its constructor refuses.
    """

    try:
        return yaml.load(data, Loader=StrictLoader)
    except yaml.YAMLError:
        raise
    # PyYAML's constructors raise assorted built-in errors on a tagged scalar whose text does not fit its tag:
    # IndexError from !!int "", AttributeError from !!timestamp bad, KeyError from !!bool maybe. This one call is
    # the boundary around that parser, so the catch is broad here and nowhere else.
    except Exception as error:
        raise yaml.YAMLError(f"a constructor refused a value: {error}") from error


def parsed[Record: BaseModel](path: Path, model: type[Record]) -> Record:
    """The file under its contract, as YAML through StrictLoader.

    Raises:
        ValidationError: the contract refuses the file.
        yaml.YAMLError: the file does not load as YAML.
    """

    return model.model_validate(loaded_yaml(path.read_bytes()))


def refusal(error: Exception) -> str:
    """Why a file was refused: pydantic's first error at its location, the YAML problem at its line, or the error whole."""

    if isinstance(error, ValidationError):
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        if where == "":
            return first["msg"]

        return f"{where}: {first['msg']}"

    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
        mark = error.problem_mark
        return (
            f"YAML: {error.problem} at line {mark.line + 1}, column {mark.column + 1}"
        )

    if isinstance(error, yaml.YAMLError):
        return f"YAML: {error}"

    return str(error)


def parsed_files(
    root: Path, listing: Listing
) -> tuple[dict[Path, BaseModel], list[str]]:
    """Every file a contract reads, parsed once: the records by relative path, and one line per file the loader or its contract refuses."""

    records: dict[Path, BaseModel] = {}
    problems = []
    for relative in listing.files:
        model = contract_of(relative)
        if model is None:
            continue

        try:
            records[relative] = parsed(root / relative, model)
        except (ValidationError, yaml.YAMLError) as error:
            problems.append(f"{relative}: {refusal(error)}")

    return records, problems


def source_of(relative: Path) -> Path:
    """The source folder a path under sources/<source>/ sits in, relative to the root."""

    return Path(*relative.parts[:2])


def name_problems(
    entries: list[Path], what: str, name_of: Callable[[Path], str]
) -> list[str]:
    """One line per entry whose name, as name_of reads it, sits outside SOURCE_NAME: a source folder, or a trajectory id in a release map and a file name."""

    return [
        f"{relative}: a {what} matches {SOURCE_NAME}"
        for relative in entries
        if re.fullmatch(SOURCE_NAME, name_of(relative)) is None
    ]


def repeated_name_problems(files: list[Path], what: str) -> list[str]:
    """One line per file whose stem an earlier source's file already carries: a trajectory id or a session id under two sources of one tier."""

    problems = []
    first_seen: dict[str, Path] = {}
    for relative in files:
        first = first_seen.setdefault(relative.stem, relative)
        if first != relative:
            problems.append(
                f"{relative}: {what} {relative.stem} also under {source_of(first)}"
            )

    return problems


def session_named(line: bytes) -> str | None:
    """The session id a line names, read without the contract, so a line the contract refuses still pairs with its log."""

    try:
        document = json.loads(line)
    except ValueError:
        return None

    if not isinstance(document, dict) or not isinstance(document.get("session"), str):
        return None

    if re.fullmatch(SESSION_ID, document["session"]) is None:
        return None

    return document["session"]


def read_index(root: Path, listing: Listing) -> Index:
    """Every sessions.jsonl under the sources, one SessionMeta per line, a line that is not JSON, no object, or refused named by file and line."""

    metas: dict[tuple[str, str], tuple[int, SessionMeta]] = {}
    named: dict[tuple[str, str], int] = {}
    problems = []
    for relative in listing.files_matching(SESSION_INDEX):
        source = source_of(relative).name
        lines = (root / relative).read_bytes().split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()

        # Split on newlines alone, as an editor counts lines: splitlines would break on a bare CR and shift the numbers.
        for number, line in enumerate(lines, 1):
            session = session_named(line)
            if session is not None and (source, session) in named:
                problems.append(f"{relative}:{number}: session {session} given twice")
                continue

            if session is not None:
                named[(source, session)] = number

            try:
                record = SessionMeta.model_validate_json(line)
            except ValidationError as error:
                problems.append(f"{relative}:{number}: {refusal(error)}")
                continue

            metas[(source, record.session)] = (number, record)

    return Index(metas, named, problems)


def index_problems(listing: Listing, index: Index) -> list[str]:
    """One line per session log without its line in its source's sessions.jsonl, and per line naming a session with no log."""

    logs = {
        (source_of(relative).name, relative.stem): relative
        for relative in listing.files_matching(SESSION_LOGS)
    }
    problems = [
        f"{log}: no line for it in sessions.jsonl"
        for key, log in logs.items()
        if key not in index.named
    ]
    problems.extend(
        f"sources/{source}/sessions.jsonl:{number}: session {session} has no log sessions/{session}.jsonl"
        for (source, session), number in index.named.items()
        if (source, session) not in logs
    )

    return problems


def own_source_problems(records: dict[Path, BaseModel]) -> list[str]:
    """One line per pointer whose session sits under another source than the pointer's own folder."""

    problems = []
    for relative, record in records.items():
        if not isinstance(record, Trajectory):
            continue

        if record.session.split("/")[0] != source_of(relative).name:
            problems.append(
                f"{relative}: its session {record.session} is not under {source_of(relative)}"
            )

    return problems


def layout(
    root: Path,
    listing: Listing,
    records: dict[Path, BaseModel],
    refusals: list[str],
    index: Index,
) -> Outcome:
    """Every entry against LAYOUT, and the shape the layout implies.

    Named: a symlink, a file the layout does not name, a file refused, a source or a trajectory id named
    outside the rule, a session log without its line in sessions.jsonl or a line without its log or given
    twice, a trajectory id under two sources, a pointer whose session is another source's, and a calibration/
    in the public tier.
    """

    problems = [
        f"{relative}: a symlink, which a tier never holds"
        for relative in listing.symlinks
    ]
    if CALIBRATION in listing.folders and root.resolve().name == PUBLIC_TIER:
        problems.append(f"{CALIBRATION}/: not in the {PUBLIC_TIER} tier")

    problems.extend(
        f"{relative}: not in the layout"
        for relative in listing.files
        if pattern_of(relative) is None
    )
    problems.extend(refusals)
    problems.extend(
        name_problems(
            listing.folders_matching(SOURCE_FOLDERS), "source name", attrgetter("name")
        )
    )
    problems.extend(
        name_problems(
            listing.files_matching(POINTERS), "trajectory id", attrgetter("stem")
        )
    )
    problems.extend(index.problems)
    problems.extend(index_problems(listing, index))
    problems.extend(repeated_name_problems(listing.files_matching(POINTERS), "id"))
    problems.extend(own_source_problems(records))

    calibration = "absent"
    if CALIBRATION in listing.folders:
        calibration = "present"

    covered = (
        f"sources {len(listing.folders_matching(SOURCE_FOLDERS))}, "
        f"sessions {len(listing.files_matching(SESSION_LOGS))}, "
        f"trajectories {len(listing.files_matching(POINTERS))}, "
        f"profiles {len(listing.files_matching(PROFILES))}, "
        f"releases {len(listing.files_matching(RELEASES))}, "
        f"calibration {calibration}"
    )

    return Outcome("layout", covered, problems)


def source_record(
    records: dict[Path, BaseModel], source: str
) -> ChatSource | AgenticSource | None:
    """The named source's source.yaml record, None when it is missing or refused."""

    record = records.get(Path("sources") / source / "source.yaml")
    if isinstance(record, Source):
        return record.root

    return None


def meta_record(index: Index, reference: str) -> SessionMeta | None:
    """The referenced session's line in its source's sessions.jsonl, None when it is missing or refused."""

    source, session = reference.split("/")
    found = index.metas.get((source, session))
    if found is None:
        return None

    return found[1]


def agent_model_problems(records: dict[Path, BaseModel], index: Index) -> list[str]:
    """One line per sessions.jsonl line whose agent_model disagrees with its source's setting: missing or null under an agentic source, the key present at all under a chat one. A source whose source.yaml is missing or refused sets no rule."""

    problems = []
    for (source, session), (number, meta) in index.metas.items():
        record = source_record(records, source)
        if record is None:
            continue

        where = f"sources/{source}/sessions.jsonl:{number}"
        if record.setting == "agentic" and meta.agent_model is None:
            problems.append(f"{where}: agent_model missing, the source is agentic")

        if record.setting == "chat" and "agent_model" in meta.model_fields_set:
            problems.append(f"{where}: agent_model present, the source is chat")

    return problems


def sessions(
    root: Path, listing: Listing, records: dict[Path, BaseModel], index: Index
) -> Outcome:
    """Every session log against its name, the first hex digits of the sha256 over its bytes, against the other sources of the tier, which may not hold the same id, and its line's agent_model against the source's setting."""

    logs = listing.files_matching(SESSION_LOGS)
    problems = []
    for relative in logs:
        digest = session_id(root / relative)
        if relative.stem != digest:
            problems.append(
                f"{relative}: named {relative.stem}, its content hashes to {digest}"
            )

    problems.extend(repeated_name_problems(logs, "id"))
    problems.extend(agent_model_problems(records, index))

    sources = {source_of(relative) for relative in logs}
    return Outcome(
        "sessions", f"{len(logs)} session(s) under {len(sources)} source(s)", problems
    )


def reference_problems(
    relative: Path, record: Trajectory, sources: set[str], held: set[str]
) -> list[str]:
    """What is wrong with one pointer's references: a source this tier lacks, or a session its source holds no log for.

    A log without its line in sessions.jsonl is the layout's line, and a repeated ref, or the pointer's own
    session among them, is the contract's refusal.
    """

    references = [("session", record.session)]
    references.extend(("haystack", entry.ref) for entry in record.haystack)

    problems = []
    for field, reference in references:
        source = reference.split("/")[0]
        if source not in sources:
            problems.append(
                f"{relative}: {field} {reference} names a source this tier lacks"
            )
        elif reference not in held:
            problems.append(
                f"{relative}: {field} {reference} names a session its source lacks"
            )

    return problems


def kinship_problems(
    relative: Path,
    record: Trajectory,
    records: dict[Path, BaseModel],
    index: Index,
    held: set[str],
) -> list[str]:
    """One line per haystack entry that is no kin of the task session: another setting, another family, or under agentic sources another agent model.

    An entry whose log the tier lacks compares nothing, its dangling line being enough. A source or a line
    missing or refused compares nothing either, being the layout's line, and an agent_model missing under an
    agentic source is the sessions check's.
    """

    own = source_record(records, record.session.split("/")[0])
    if own is None:
        return []

    own_meta = meta_record(index, record.session)
    problems = []
    for entry in record.haystack:
        if entry.ref not in held:
            continue

        theirs = source_record(records, entry.ref.split("/")[0])
        if theirs is None:
            continue

        if theirs.setting != own.setting:
            problems.append(
                f"{relative}: haystack {entry.ref} differs in setting: {theirs.setting}, the task's is {own.setting}"
            )
            continue

        if theirs.family != own.family:
            problems.append(
                f"{relative}: haystack {entry.ref} differs in family: {theirs.family}, the task's is {own.family}"
            )
            continue

        if own.setting != "agentic" or own_meta is None or own_meta.agent_model is None:
            continue

        their_meta = meta_record(index, entry.ref)
        if their_meta is None or their_meta.agent_model is None:
            continue

        if their_meta.agent_model != own_meta.agent_model:
            problems.append(
                f"{relative}: haystack {entry.ref} differs in agent_model: {their_meta.agent_model}, the task's is {own_meta.agent_model}"
            )

    return problems


def trajectories(
    listing: Listing, records: dict[Path, BaseModel], index: Index
) -> Outcome:
    """Every pointer's references against the tier: its session and each haystack entry name a log stored here, and each entry keeps the task session's setting, family and agent model."""

    sources = {relative.name for relative in listing.folders_matching(SOURCE_FOLDERS)}
    held = {
        f"{source_of(relative).name}/{relative.stem}"
        for relative in listing.files_matching(SESSION_LOGS)
    }
    pointers = [
        (relative, record)
        for relative, record in records.items()
        if isinstance(record, Trajectory)
    ]

    problems = [
        problem
        for relative, record in pointers
        for problem in reference_problems(relative, record, sources, held)
    ]
    problems.extend(
        problem
        for relative, record in pointers
        for problem in kinship_problems(relative, record, records, index, held)
    )
    references = sum(1 + len(record.haystack) for _, record in pointers)

    return Outcome(
        "trajectories",
        f"{len(pointers)} pointer(s) with {references} reference(s)",
        problems,
    )


def unanswered(result: subprocess.CompletedProcess[str]) -> Outcome:
    """The ignore check when git could not answer: never a clean skip, one problem carrying git's first stderr line."""

    return Outcome(
        "ignored",
        "not measured, git could not answer",
        [f"git could not answer: {first_line(result.stderr)}"],
    )


def ignored(root: Path, listing: Listing) -> Outcome:
    """The files under the root that git ignores, each one a tracked tier would lose silently to a rule.

    Skipped, and said, on git's own discovery failure, and when the root is ignored as a whole, as an
    ignored tier is. Any other failure of git is a problem.
    """

    resolved = root.resolve()
    toplevel = git(resolved, "rev-parse", "--show-toplevel")
    if outside_any_repository(toplevel):
        return Outcome("ignored", f"skipped, {root} is outside a git work tree", [])

    if toplevel.returncode != 0:
        return unanswered(toplevel)

    # The work tree's own top is tracked by definition, so only a root below it can be ignored as a whole.
    if resolved != Path(toplevel.stdout.strip()):
        whole = git(
            resolved.parent, "check-ignore", "-q", "--no-index", "--", resolved.name
        )
        if whole.returncode == 0:
            return Outcome("ignored", f"skipped, {root} is ignored as a whole", [])

        if whole.returncode != 1:
            return unanswered(whole)

    paths = "".join(f"{relative.as_posix()}\0" for relative in listing.files)
    found = git(
        resolved, "check-ignore", "-z", "-v", "--no-index", "--stdin", stdin=paths
    )
    if found.returncode not in (0, 1):
        return unanswered(found)

    # Under -z -v, each matched path comes as four NUL-ended fields: the rule's source, its line, the rule, the path.
    # A negated rule, shown with its leading !, includes the path, so it is no exclusion.
    fields = found.stdout.split("\0")[:-1]
    problems = [
        f"{path}: ignored by the rule {rule}"
        for _, _, rule, path in batched(fields, 4, strict=True)
        if not rule.startswith("!")
    ]

    return Outcome(
        "ignored", f"{len(listing.files)} file(s) against git's ignore rules", problems
    )


def ids_of(listing: Listing) -> dict[str, list[Path]]:
    """Every session id the listing holds, with the files carrying it, in listing order."""

    ids: dict[str, list[Path]] = {}
    for relative in listing.files_matching(SESSION_LOGS):
        ids.setdefault(relative.stem, []).append(relative)

    return ids


def overlap(root: Path, listing: Listing) -> Outcome:
    """A session id this root holds that a tier beside it holds too: public must never hold a private session.

    Names are content hashes, so the name says what the bytes would. Skipped, and said, when no folder
    sits beside the root.
    """

    resolved = root.resolve()
    siblings = sorted(
        path
        for path in resolved.parent.iterdir()
        if path.is_dir() and not path.is_symlink() and path != resolved
    )
    if not siblings:
        return Outcome("overlap", f"skipped, no tier beside {root}", [])

    mine = listing.files_matching(SESSION_LOGS)
    problems = []
    for sibling in siblings:
        theirs = ids_of(listing_of(sibling))
        for relative in mine:
            if relative.stem not in theirs:
                continue

            where = ", ".join(str(path) for path in theirs[relative.stem])
            problems.append(f"{relative}: also in {sibling.name} at {where}")

    names = ", ".join(sibling.name for sibling in siblings)
    return Outcome("overlap", f"{len(mine)} session(s) against {names}", problems)


def chosen_release(root: Path, listing: Listing, name: str | None) -> Path | None:
    """The release file to check, relative to the root: --release's file under releases/, else the one file there, else None when it holds none.

    Raises:
        UsageError: --release names no file there, or is missing while releases/ holds several.
    """

    files = listing.files_matching(RELEASES)
    if name is not None:
        relative = Path("releases") / f"{name}.yaml"
        if relative not in files:
            raise UsageError(
                f"--release {name}: no file releases/{name}.yaml under {root}"
            )

        return relative

    if len(files) > 1:
        names = ", ".join(file.stem for file in files)
        raise UsageError(f"releases/ holds {names}: pass --release")

    if not files:
        return None

    return files[0]


def trajectory_hash_problems(
    root: Path, listing: Listing, release: Release, stem: str
) -> list[str]:
    """One line per trajectory the release file names that the root lacks, or whose pointer file hashes to something else.

    A trajectory id two sources hold is the layout check's problem, and gets no second line here.
    """

    pointers: dict[str, Path] = {}
    duplicated: set[str] = set()
    for relative in listing.files_matching(POINTERS):
        if relative.stem in pointers:
            duplicated.add(relative.stem)

        pointers.setdefault(relative.stem, relative)

    problems = []
    for trajectory, recorded in release.trajectories.items():
        pointer = pointers.get(trajectory)
        if pointer is None:
            problems.append(f"{stem}: trajectory {trajectory} is not in this root")
            continue

        if trajectory in duplicated:
            continue

        if file_hash(root / pointer) != recorded:
            within_source = pointer.relative_to(source_of(pointer))
            problems.append(
                f"{stem}: trajectory {trajectory} hash differs from {within_source}"
            )

    return problems


def profile_standing(
    root: Path, listing: Listing, release: Release, stem: str
) -> tuple[str, list[str]]:
    """How the release file's profile hash stands against profiles/, as a note for the covered line and the problem when no file there has it."""

    if release.profile_hash is None:
        return "no profile hash", []

    if PROFILES_FOLDER not in listing.folders:
        return "profile not present here", []

    held = {file_hash(root / relative) for relative in listing.files_matching(PROFILES)}
    if release.profile_hash in held:
        return "profile matched", []

    return "profile unmatched", [
        f"{stem}: profile hash matches no file under profiles/"
    ]


def rewording_problems(listing: Listing, release: Release, stem: str) -> list[str]:
    """One line per profile name the rewordings use that no file under profiles/ carries, or that files of two kinds carry. Nothing when the tier has no profiles/, where the profile itself reads as not present."""

    if PROFILES_FOLDER not in listing.folders:
        return []

    by_name: dict[str, list[Path]] = {}
    for relative in listing.files_matching(PROFILES):
        by_name.setdefault(relative.stem, []).append(relative)

    problems = []
    for name in release.rewordings:
        files = by_name.get(name, [])
        if not files:
            problems.append(
                f"{stem}: rewordings name the profile {name}, which no file under profiles/ carries"
            )
            continue

        if len(files) > 1:
            where = ", ".join(str(file) for file in files)
            problems.append(
                f"{stem}: rewordings name the profile {name}, which {len(files)} files under profiles/ carry: {where}"
            )

    return problems


def calibration_standing(
    root: Path, listing: Listing, release: Release, stem: str
) -> tuple[str, list[str]]:
    """How the release file's calibration hash stands against calibration/, as a note for the covered line and the problem when the folder hashes to something else."""

    if release.calibration_hash is None:
        return "no calibration hash", []

    if root.resolve().name == PUBLIC_TIER or CALIBRATION not in listing.folders:
        return "calibration not present here", []

    files = [
        relative.relative_to(CALIBRATION)
        for relative in listing.files_matching(f"{CALIBRATION}/**")
    ]
    if folder_hash(root / CALIBRATION, files) == release.calibration_hash:
        return "calibration matched", []

    return "calibration unmatched", [
        f"{stem}: calibration hash differs from calibration/"
    ]


def release_file(
    root: Path,
    listing: Listing,
    records: dict[Path, BaseModel],
    relative: Path | None,
) -> Outcome:
    """The release file against the root: its trajectories by their pointer files' hashes, its profile hash and its rewordings' profile names under profiles/, its calibration hash against calibration/.

    Skipped, and said, with no release file to check. A release file the loader or the contract refused is the
    layout check's problem, said here and not counted again.
    """

    if relative is None:
        return Outcome("release", "skipped, no release file under releases/", [])

    release = records.get(relative)
    if not isinstance(release, Release):
        return Outcome(
            "release", f"{relative.stem} skipped, refused by the contract", []
        )

    stem = relative.stem
    problems = trajectory_hash_problems(root, listing, release, stem)
    profile, profile_problems = profile_standing(root, listing, release, stem)
    problems.extend(profile_problems)
    problems.extend(rewording_problems(listing, release, stem))
    calibration, calibration_problems = calibration_standing(
        root, listing, release, stem
    )
    problems.extend(calibration_problems)

    texts = sum(len(line_ones) for line_ones in release.rewordings.values())
    covered = (
        f"{stem} over trajectories {len(release.trajectories)}, "
        f"rewordings {texts} for {len(release.rewordings)} profile(s), {profile}, {calibration}"
    )

    return Outcome("release", covered, problems)


def on_one_line(outcome: Outcome) -> Outcome:
    """The outcome with its covered text and each problem on one line, whatever a file's text put into them."""

    return Outcome(
        outcome.name,
        one_line(outcome.covered),
        [one_line(problem) for problem in outcome.problems],
    )


def check(root: Path, release: str | None) -> list[Outcome]:
    """Every check over the root, in order: layout, sessions, trajectories, ignored, overlap, release.

    The release file is chosen from the listing before any file is parsed, so a wrong --release is a usage
    error whatever the files hold.

    Args:
        root: the tier, data/<tier>.
        release: --release as given, None to take the one release file under releases/.

    Returns:
        One Outcome per check, each with the problems it found, every line one line.

    Raises:
        UsageError: --release does not pick one release file.
        OSError: a folder under the root or beside it cannot be listed, or a file cannot be read.
    """

    listing = listing_of(root)
    chosen = chosen_release(root, listing, release)
    records, refusals = parsed_files(root, listing)
    index = read_index(root, listing)

    outcomes = [
        layout(root, listing, records, refusals, index),
        sessions(root, listing, records, index),
        trajectories(listing, records, index),
        ignored(root, listing),
        overlap(root, listing),
        release_file(root, listing, records, chosen),
    ]

    return [on_one_line(outcome) for outcome in outcomes]
