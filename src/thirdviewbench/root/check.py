"""The root check: one data tier against the layout, git's ignore rules, its sibling tiers, and its release manifest."""

import os
import subprocess
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import yaml
from pydantic import BaseModel, ValidationError
from yaml.constructor import ConstructorError

from thirdviewbench.contracts.root import Profile, Release, Source, Task
from thirdviewbench.root.hashes import file_hash, folder_hash
from thirdviewbench.root.listing import Listing, listing_of

SOURCE_FOLDERS = "sources/*"
TRAJECTORY_FOLDERS = "sources/*/trajectories/*"
SESSION = "session.jsonl"
TASK = "task.json"
LINKED = "sources/*/trajectories/*/linked/*.jsonl"
HAYSTACK = "haystack/*.jsonl"
RELEASES = "releases/*.yaml"
PROFILES = "profiles/*/*.yaml"
PROFILES_FOLDER = Path("profiles")
CALIBRATION = Path("calibration")

# The one tier that holds the calibration, replies and labels, once: data/private/. Any other tier's calibration/
# is a layout problem, and its manifest reads the calibration as not present here.
CALIBRATION_TIER = "private"

# What may sit under a tier, as globs over the path relative to the root, each with the contract that reads it.
# calibration/ is opaque, so anything under it fits.
LAYOUT: dict[str, type[BaseModel] | None] = {
    f"{SOURCE_FOLDERS}/source.yaml": Source,
    f"{SOURCE_FOLDERS}/LICENSE.md": None,
    f"{TRAJECTORY_FOLDERS}/{SESSION}": None,
    f"{TRAJECTORY_FOLDERS}/{TASK}": Task,
    LINKED: None,
    HAYSTACK: None,
    RELEASES: Release,
    PROFILES: Profile,
    "calibration/**": None,
}

# The whole sessions of a tier: each trajectory's own, the ones linked before it, and the haystack's.
SESSIONS = (f"{TRAJECTORY_FOLDERS}/{SESSION}", LINKED, HAYSTACK)

# git's discovery failure, the one answer that puts a folder outside every repository. An explicit GIT_DIR that
# names no repository fails with another wording, and any other failure is a problem, never a skip.
NOT_A_REPOSITORY = "fatal: not a git repository (or any"

# A merge key folds other mappings into this one before any key is checked, so no manifest may hold one.
MERGE_TAG = "tag:yaml.org,2002:merge"

# The tag a mapping key's own text must resolve to: these files have plain string keys and nothing else.
STR_TAG = "tag:yaml.org,2002:str"


class UsageError(Exception):
    """--release does not pick one manifest: a usage error, exit 2, with no check reported."""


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
    """The file under its contract: a .json file through pydantic's own parser, any other as YAML through StrictLoader.

    Raises:
        ValidationError: the contract refuses the file.
        yaml.YAMLError: the file does not load as YAML.
    """

    data = path.read_bytes()
    if path.suffix == ".json":
        return model.model_validate_json(data)

    return model.model_validate(loaded_yaml(data))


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


def trajectory_problems(listing: Listing) -> list[str]:
    """One line per trajectory folder without session.jsonl or task.json, and per id a second source holds too."""

    files = set(listing.files)
    problems = []
    first_seen: dict[str, Path] = {}
    for relative in listing.folders_matching(TRAJECTORY_FOLDERS):
        missing = [name for name in (SESSION, TASK) if relative / name not in files]
        problems.extend(f"{relative}: no {name}" for name in missing)

        first = first_seen.setdefault(relative.name, relative)
        if first != relative:
            problems.append(
                f"{relative}: id {relative.name} also under {first.parents[1]}"
            )

    return problems


def layout(
    root: Path, listing: Listing, records: dict[Path, BaseModel], refusals: list[str]
) -> Outcome:
    """Every entry against LAYOUT: a symlink, a file the layout does not name, a file refused, a release named unlike its file, a trajectory folder short of its two files, a calibration/ outside the private tier."""

    problems = [
        f"{relative}: a symlink, which a tier never holds"
        for relative in listing.symlinks
    ]
    if CALIBRATION in listing.folders and root.resolve().name != CALIBRATION_TIER:
        problems.append(f"{CALIBRATION}/: belongs to data/{CALIBRATION_TIER}/ alone")

    problems.extend(
        f"{relative}: not in the layout"
        for relative in listing.files
        if pattern_of(relative) is None
    )
    problems.extend(refusals)
    problems.extend(
        f"{relative}: name {record.name} differs from the file name"
        for relative, record in records.items()
        if isinstance(record, Release) and record.name != relative.stem
    )
    problems.extend(trajectory_problems(listing))

    calibration = "absent"
    if CALIBRATION in listing.folders:
        calibration = "present"

    covered = (
        f"sources {len(listing.folders_matching(SOURCE_FOLDERS))}, "
        f"trajectories {len(listing.folders_matching(TRAJECTORY_FOLDERS))}, "
        f"linked {len(listing.files_matching(LINKED))}, "
        f"haystack {len(listing.files_matching(HAYSTACK))}, "
        f"profiles {len(listing.files_matching(PROFILES))}, "
        f"releases {len(listing.files_matching(RELEASES))}, "
        f"calibration {calibration}"
    )

    return Outcome("layout", covered, problems)


def git(folder: Path, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    """One git command inside the folder, under LC_ALL=C so its messages read as documented, its exit code the caller's to read."""

    return subprocess.run(
        ["git", "-C", str(folder), *args],
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        check=False,
        env={**os.environ, "LC_ALL": "C"},
    )


def first_line(text: str) -> str:
    """The text's first line, stripped, or nothing."""

    lines = text.strip().splitlines()
    if not lines:
        return ""

    return lines[0]


def outside_any_repository(result: subprocess.CompletedProcess[str]) -> bool:
    """Whether git's answer is its discovery failure: no repository above the folder, and no GIT_DIR in the environment naming one."""

    if result.returncode == 0 or "GIT_DIR" in os.environ:
        return False

    return first_line(result.stderr).startswith(NOT_A_REPOSITORY)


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


def sessions_of(listing: Listing) -> list[Path]:
    """Every whole session the listing holds, the files SESSIONS names, in listing order."""

    return [
        relative
        for relative in listing.files
        if any(relative.full_match(pattern) for pattern in SESSIONS)
    ]


def overlap(root: Path, listing: Listing) -> Outcome:
    """A session this root holds that a tier beside it holds too, by hash: public must never hold a private session.

    Skipped, and said, when no folder sits beside the root.
    """

    resolved = root.resolve()
    siblings = sorted(
        path
        for path in resolved.parent.iterdir()
        if path.is_dir() and not path.is_symlink() and path != resolved
    )
    if not siblings:
        return Outcome("overlap", f"skipped, no tier beside {root}", [])

    mine = {relative: file_hash(root / relative) for relative in sessions_of(listing)}
    problems = []
    for sibling in siblings:
        theirs: dict[str, list[Path]] = {}
        for relative in sessions_of(listing_of(sibling)):
            theirs.setdefault(file_hash(sibling / relative), []).append(relative)

        for relative, digest in mine.items():
            if digest not in theirs:
                continue

            where = ", ".join(str(path) for path in theirs[digest])
            problems.append(f"{relative}: also in {sibling.name} at {where}")

    names = ", ".join(sibling.name for sibling in siblings)
    return Outcome("overlap", f"{len(mine)} session(s) against {names}", problems)


def chosen_release(root: Path, listing: Listing, name: str | None) -> Path | None:
    """The manifest to check, relative to the root: --release's file under releases/, else the one file there, else None when it holds none.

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
    """One line per trajectory the manifest names that the root lacks, or whose session.jsonl hashes to something else.

    A trajectory folder without session.jsonl, or an id two sources hold, is the layout check's problem,
    and gets no second line here.
    """

    files = set(listing.files)
    sessions: dict[str, Path] = {}
    duplicated: set[str] = set()
    for folder in listing.folders_matching(TRAJECTORY_FOLDERS):
        if folder.name in sessions:
            duplicated.add(folder.name)

        sessions.setdefault(folder.name, folder / SESSION)

    problems = []
    for trajectory, recorded in release.trajectories.items():
        session = sessions.get(trajectory)
        if session is None:
            problems.append(f"{stem}: trajectory {trajectory} is not in this root")
            continue

        if trajectory in duplicated or session not in files:
            continue

        if file_hash(root / session) != recorded:
            problems.append(
                f"{stem}: trajectory {trajectory} hash differs from its {SESSION}"
            )

    return problems


def profile_standing(
    root: Path, listing: Listing, release: Release, stem: str
) -> tuple[str, list[str]]:
    """How the manifest's profile hash stands against profiles/, as a note for the covered line and the problem when no file there has it."""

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
    """How the manifest's calibration hash stands against calibration/, as a note for the covered line and the problem when the folder hashes to something else."""

    if release.calibration_hash is None:
        return "no calibration hash", []

    if root.resolve().name != CALIBRATION_TIER or CALIBRATION not in listing.folders:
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


def manifest(
    root: Path,
    listing: Listing,
    records: dict[Path, BaseModel],
    relative: Path | None,
) -> Outcome:
    """The release manifest against the root: its trajectories by hash, its profile hash and its rewordings' profile names under profiles/, its calibration hash against calibration/.

    Skipped, and said, with no manifest to check. A manifest the loader or the contract refused is the
    layout check's problem, said here and not counted again.
    """

    if relative is None:
        return Outcome("release", "skipped, no manifest under releases/", [])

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
    """Every check over the root, in order: layout, ignored, overlap, release.

    The manifest is chosen from the listing before any file is parsed, so a wrong --release is a usage
    error whatever the files hold.

    Args:
        root: the tier, data/<tier>.
        release: --release as given, None to take the one manifest under releases/.

    Returns:
        One Outcome per check, each with the problems it found, every line one line.

    Raises:
        UsageError: --release does not pick one manifest.
        OSError: a folder under the root or beside it cannot be listed, or a file cannot be read.
    """

    listing = listing_of(root)
    chosen = chosen_release(root, listing, release)
    records, refusals = parsed_files(root, listing)

    outcomes = [
        layout(root, listing, records, refusals),
        ignored(root, listing),
        overlap(root, listing),
        manifest(root, listing, records, chosen),
    ]

    return [on_one_line(outcome) for outcome in outcomes]
