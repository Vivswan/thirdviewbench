"""The argument types the command tree shares.

The tree's parser, which matches no abbreviation and prints no unknown flag's value, its help
formatter, which breaks no hyphenated name across two lines, a path that is there, a number
within its bounds, an output refused where git would track it, the scratch
and the store a flag, the environment or a default names, the named endpoint groups every command
that calls a model takes with every model as NAME:model, the subparsers a branch adds its actions
to, a library step's refusal said as the command line says one, and the problem lines a
check ends on.
"""

import argparse
import math
import os
import re
import sys
import textwrap
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISDIR
from typing import Any, NamedTuple, NewType, NoReturn, Protocol

import ada_url

from thirdviewbench.contracts.refusal import Given, Place, given_place, refuse
from thirdviewbench.contracts.root import GROUP_NAME as GROUP_NAME_PATTERN
from thirdviewbench.contracts.root import MODEL_ID as MODEL_ID_PATTERN
from thirdviewbench.contracts.sessions import LOG_FORMATS, LogFormat
from thirdviewbench.data.audit.records.cover import Store
from thirdviewbench.git import GitError, exit_kind, git, toplevel
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.readers.needles import KINDS, NeedleKind
from thirdviewbench.readers.refused import FileRefusalError, PlacedError, one_line, why
from thirdviewbench.readers.relay_patterns import PatternsFile, read_patterns
from thirdviewbench.readers.unread import found_at, is_file_at, is_folder_at
from thirdviewbench.retry import Retry
from thirdviewbench.workers import API_NAMES, ROOT, Endpoint, GroupedModel

# The most retries a flag may ask for: past it a call spends hours on one request.
MOST_RETRIES = 100

# A variable's name: letters, digits and underscores, the first no digit, so a bad one is refused by shape and never printed.
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# How a name outside VARIABLE_NAME is refused, the text left out.
NO_VARIABLE_NAME = (
    "is not a variable name: letters, digits and underscores, the first no digit"
)

# The variable that names the typed needle file when --needles is not given: the one pointer every holder of the file reads.
NEEDLE_FILE = "NEEDLE_FILE"

# The schemes a worker posts under, as the URL parser writes a protocol.
HTTP_SCHEMES = frozenset({"http:", "https:"})

# How a base URL the WHATWG parser would write otherwise than given is refused: the worker posts under the text as given, so a rewritten one is another URL than the operator gave.
REWRITTEN_BASE = (
    "is rewritten by the URL parser: whitespace or a control character, an empty userinfo, "
    "an extra slash, a default port, an upper-case scheme or host, a non-ASCII host or a dot "
    "segment"
)

# The headers the worker's client sets itself, by lower-cased name, which an extra header may not replace, and the prefix of the SDK's own.
RESERVED_HEADERS = frozenset(
    {"authorization", "content-type", "content-length", "accept", "user-agent", "host"}
)
SDK_HEADER_PREFIX = "x-stainless-"

# The extra headers whose value is a credential, by lower-cased name: the whole value under one is withheld beside the key, whatever its shape; every other header's value is configuration; a provider's own key header joins here.
CREDENTIAL_HEADERS = frozenset(
    {
        # The Authorization family's one member --headers-env may carry: Authorization itself is reserved above, the client's own bearer, whose key value is a credential always.
        "proxy-authorization",
        # A provider's key beside the bearer, under the two names providers spell it.
        "x-api-key",
        "api-key",
        # Google AI Studio's key header.
        "x-goog-api-key",
        # Azure API Management's subscription key.
        "ocp-apim-subscription-key",
        # LiteLLM's virtual key when the client's Authorization is forwarded upstream, and its docs' example name for a configured key header.
        "x-litellm-api-key",
        "x-litellm-key",
        # A session cookie, sent or set.
        "cookie",
        "set-cookie",
        # A session or service token under its own header.
        "x-auth-token",
    }
)

# A token typed as a flag: a dash, then anything but a digit or a dot, so a negative number stays a value, as argparse reads one.
FLAG_SHAPED = re.compile(r"^-[^\d.]")

# argparse's own messages that quote a value from argv, each cut to its words without the value. A value may itself hold ` (choose from`, so the choice's cut is greedy and ends at argparse's own, the last on the line.
QUOTED_VALUE = [
    (re.compile(r"invalid choice: .* \(choose from"), "invalid choice (choose from"),
    (re.compile(r"invalid (\S+) value: .*$"), r"invalid \1 value"),
    (re.compile(r"ignored explicit argument .*$"), "ignored explicit argument"),
]
# An endpoint group's name, the contract's shape compiled: an ASCII identifier of at most 32 characters, so a bad one, a key typed where a name goes among them, is refused by shape and never printed.
GROUP_NAME = re.compile(GROUP_NAME_PATTERN)

# How a name outside GROUP_NAME is refused, the text left out.
NO_GROUP_NAME = "is no group name: an ASCII identifier of at most 32 characters"

# How a model with no colon is refused, the text left out.
NO_GROUP = "names no group: a model is NAME:model, the endpoint group's name, a colon and the id that endpoint knows"

# A model's id, the contract's shape compiled: no whitespace or control character, so a bad one is refused by shape and never printed.
MODEL_ID = re.compile(MODEL_ID_PATTERN)

# How an id outside MODEL_ID is refused, the text left out.
NO_MODEL_ID = (
    "has no model id after its group's name: no whitespace or control character"
)

# Where the parser keeps the groups while it reads them and the Endpoints once it is done: args.endpoints.
GROUPS_DEST = "endpoints"

# The two flags every group names, by the dest each fills; --headers-env may stay out.
REQUIRED_IN_GROUP = ("base_url", "api_key_env")

# The form every command that calls a model states in its help, its own example after it: one group where the command has one model, two where its roles may sit apart, since a group no model names is refused.
GROUPS_FORM = (
    "Endpoints are named groups: --endpoint NAME --base-url URL --api-key-env VAR "
    "[--headers-env VAR] [--api {{chat,responses}}], repeated per endpoint, each flag binding to "
    "the --endpoint before it, and every model is NAME:model, the group's name, a colon and the id "
    "that endpoint knows, so each model may sit on a group of its own and every group serves a "
    "model. A record names the group alone, never the URL or the key. For example: %(prog)s ... "
    "{example}"
)

# The groups of the help's examples: the first alone for a command with one model, both for one whose roles may sit apart.
ONE_GROUP = "--endpoint fast --base-url https://api.example/v1 --api-key-env FAST_KEY"
TWO_GROUPS = f"{ONE_GROUP} --endpoint slow --base-url http://127.0.0.1:8000/v1 --api-key-env SLOW_KEY"

# A path a flag named, resolved: a run reads and writes under it and prints nothing off it, its basename included, since a link at the name given resolves to a name the operator never typed.
Resolved = NewType("Resolved", Path)

# The environment variable naming the scratch store when --scratch does not. With neither, the renders sit under --out.
SCRATCH_VARIABLE = "THIRDVIEWBENCH_SCRATCH"

# The environment variable naming the store of the flagged logs' copies when --store does not. With neither, STORE_UNDER_MAIN under the main checkout.
STORE_VARIABLE = "THIRDVIEWBENCH_STORE"

# The environment variable naming the hub cache root when --cache does not, the survey's and the picks input's alike. With neither, hub files stream by range and nothing is kept.
CACHE_VARIABLE = "THIRDVIEWBENCH_CACHE"

# The audit's --out when none is given: the normal run's, under the work tier, which git ignores.
OUT_UNDER_MAIN = Path("work") / "audit"

# The store of the flagged logs' copies when neither --store nor STORE_VARIABLE names one: under the normal run's --out, one folder every run shares.
STORE_UNDER_MAIN = OUT_UNDER_MAIN / "sessions"
# A check a parser runs once it has read its arguments, over the parsed namespace: a rule across flags no single action can hold.
type AfterParse = Callable[[argparse.Namespace, argparse.ArgumentParser], None]

# The renderer's type of an argument's own text, bound here too for the modules that read it from the flags'.
__all__ = ["Given"]


class Commands(Protocol):
    """What a branch needs of the subparsers action, which argparse gives no public name."""

    def add_parser(self, name: str, *, help: str) -> Parser: ...


def takes_value(action: argparse.Action) -> bool:
    """Whether the option's action reads a value from the next token: a store of one or more values, not a flag that stands alone."""

    standing = (argparse._HelpAction, argparse._VersionAction, argparse._CountAction)

    return action.nargs != 0 and not isinstance(action, standing)


def option_values(parser: argparse.ArgumentParser) -> dict[str, bool]:
    """Every option string registered on `parser` and on every sub-parser under it, each with whether it takes a value."""

    known = {
        flag: takes_value(action)
        for flag, action in parser._option_string_actions.items()
    }
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                known.update(option_values(sub))

    return known


def flag_part(token: str) -> str:
    """The part of a flag-shaped token that names the flag: a double-dash token before any '=', a single-dash token by its first two characters, so a value glued to either is never printed."""

    if token.startswith("--"):
        return token.split("=", 1)[0]

    return token[:2]


class Screened(NamedTuple):
    """What the screen refuses argv for: the flag, and whether it is unknown to the tree or a registered one whose value is missing."""

    flag: Given
    unknown: bool


def screened(argv: Sequence[str], known: dict[str, bool]) -> Screened | None:
    """Why `argv` is refused before any parse, or None: a token typed as a flag that names no option of the tree, by its flag part alone, or a flag-shaped token where a registered option's value should be, by the option alone.

    No token that follows a value-taking option is read, and a lone -- ends the scan, as argparse reads it.
    """

    valued: str | None = None
    for token in argv:
        if token == "--":
            return None

        if valued is not None:
            flag, valued = valued, None
            if FLAG_SHAPED.match(token) is not None:
                return Screened(flag, unknown=False)
            continue

        if FLAG_SHAPED.match(token) is None:
            continue

        flag = flag_part(token)
        if flag not in known:
            return Screened(flag, unknown=True)

        if known[flag] and "=" not in token:
            valued = flag

    return None


class Subcommands(argparse._SubParsersAction):
    """The subparsers action of the tree: every parser it makes names itself as the command in its defaults, so a line said by the command's name has it wherever the parse ended, a leaf added tomorrow included."""

    def add_parser(self, name: str, **kwargs: Any) -> argparse.ArgumentParser:  # noqa: ANN401 - argparse's pass-through, as typeshed types it
        """The sub-parser `name`, with itself as its `command` default."""

        parser = super().add_parser(name, **kwargs)
        parser.set_defaults(command=parser)

        return parser


class HelpFormatter(argparse.HelpFormatter):
    """argparse's help formatter with no word broken at a wrap: a hyphenated name stays whole, and a literal longer than the line stands whole on a line of its own.

    textwrap, which argparse wraps help through, breaks a word at its hyphen, and --api- alone at
    a line end reads as a flag the tree does not have. The usage line wraps by argparse's own
    parts, [--flag VALUE] one part, and needs nothing here.
    """

    def _split_lines(self, text: str, width: int) -> list[str]:
        """An action's help wrapped to `width`, its words joined by one space and none broken; the color codes the help's markup puts in a word count at no width and stay on it."""

        words = [word for word in text.split() if self._decolor(word)]
        plain = " ".join(self._decolor(word) for word in words)
        # A help whose words are all escape-only wraps to no line, and the caller reads the first.
        if not plain:
            return [text]

        lines = []
        start = 0
        for line in textwrap.wrap(
            plain, width, break_on_hyphens=False, break_long_words=False
        ):
            end = start + len(line.split())
            lines.append(" ".join(words[start:end]))
            start = end

        return lines

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        """A description or epilog wrapped to `width` under `indent`, its words joined by one space and none broken; argparse colors it after the wrap, so it comes plain."""

        return textwrap.fill(
            " ".join(text.split()),
            width,
            initial_indent=indent,
            subsequent_indent=indent,
            break_on_hyphens=False,
            break_long_words=False,
        )


class Parser(argparse.ArgumentParser):
    """The tree's parser, the root and every sub-parser it builds.

    No abbreviation of a flag, so --api-key never reaches --api-key-env's value; a flag the tree
    does not have is refused by its flag part alone before any parse, wherever it stands; no
    refusal of argparse's own prints a value from argv; the help wraps through HelpFormatter, so
    no hyphenated name is split at a line end; and the checks across flags run once the
    arguments are read.

    Attributes:
        after_parse: the checks run over the parsed namespace, in order, once this parser has read its arguments; a sub-parser's run on its own namespace before the root sees it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 - argparse's pass-through, as typeshed types it
        kwargs.setdefault("allow_abbrev", False)
        kwargs.setdefault("formatter_class", HelpFormatter)
        super().__init__(*args, **kwargs)
        self.after_parse: list[AfterParse] = []

    def add_subparsers(self, **kwargs: Any) -> argparse._SubParsersAction:  # noqa: ANN401 - argparse's pass-through, as typeshed types it
        """The subparsers action, Subcommands, so every parser it makes names itself as the command."""

        kwargs.setdefault("action", Subcommands)

        return super().add_subparsers(**kwargs)

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> tuple[argparse.Namespace, list[str]]:
        """The arguments read with the unknown ones set aside for the root to refuse, then every check registered for after the parse."""

        parsed, extras = super().parse_known_args(args, namespace)
        for check in self.after_parse:
            check(parsed, self)

        return parsed, extras

    def parse_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        """The arguments parsed: a flag the tree does not have is refused first, by its flag part and never its value, and a value left over is counted, not printed."""

        argv = list(sys.argv[1:] if args is None else args)
        refused = screened(argv, option_values(self))
        if refused is not None and refused.unknown:
            self.error(f"unrecognized flag {refused.flag}, its value not shown")
        if refused is not None:
            self.error(
                f"argument {refused.flag}: a value is required, its text not shown"
            )

        parsed, extras = self.parse_known_args(argv, namespace)
        if extras:
            self.error(f"unrecognized arguments: {len(extras)} value(s) not shown")

        return parsed

    def error(self, message: str) -> NoReturn:
        """Argparse's refusal with any value it quoted from argv cut out: an invalid choice names the choices alone, an invalid value its argument and kind alone."""

        for quoted, words in QUOTED_VALUE:
            message = quoted.sub(words, message)

        super().error(message)


class GivenFolder(NamedTuple):
    """A folder a flag or an environment variable named: as given, which a record carries, and resolved, which a run writes under."""

    given: Given
    path: Path

    def as_given(self, part: str) -> Place:
        """The file `part`, a name, under the folder as a line says it: the renderer's place for a file under a folder as given, never the resolved path."""

        return given_place(self.given, part)


class GivenFile(NamedTuple):
    """A file a flag named: as given, whose basename a line may say, and resolved, which a run reads and writes."""

    given: str
    path: Resolved

    @property
    def name(self) -> str:
        """The file's name as the operator gave it."""

        return Path(self.given).name


@dataclass
class Groups:
    """The endpoint groups of one command line while it is read, until the parse ends and they become Endpoints: by name in the order opened, each the values of its flags so far, the group open for the next flag, and the models named per model flag.

    Attributes:
        groups: per group name, its flags' values by dest, as they came.
        current: the group the next group flag fills, None before any --endpoint.
        named: per model flag's dest, the flag as typed and the models it named.
    """

    groups: dict[str, dict[str, str]] = field(default_factory=dict)
    current: str | None = None
    named: dict[str, tuple[str, list[GroupedModel]]] = field(default_factory=dict)

    @classmethod
    def of(cls, namespace: argparse.Namespace) -> Groups:
        """The namespace's groups under construction, made on the first endpoint or model flag."""

        groups = getattr(namespace, GROUPS_DEST, None)
        if not isinstance(groups, Groups):
            groups = cls()
            setattr(namespace, GROUPS_DEST, groups)

        return groups


class OpenGroup(argparse.Action):
    """--endpoint NAME: opens the group the endpoint flags after it fill, a name opened already refused."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[object] | None,
        option_string: str | None = None,
    ) -> None:
        """Open the group, or refuse the name's second --endpoint."""

        groups = Groups.of(namespace)
        name = str(values)
        if name in groups.groups:
            parser.error(f"{option_string} {name} is opened twice")

        groups.groups[name] = {}
        groups.current = name


class GroupFlag(argparse.Action):
    """--base-url, --api-key-env, --headers-env or --api: fills the open group, refused before any --endpoint and refused a second time in one group."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[object] | None,
        option_string: str | None = None,
    ) -> None:
        """Store the value in the open group, or refuse the flag's place."""

        groups = Groups.of(namespace)
        if groups.current is None:
            parser.error(
                f"{option_string} comes before any --endpoint: a group's flags follow its --endpoint NAME"
            )

        group = groups.groups[groups.current]
        if self.dest in group:
            parser.error(
                f"{option_string} is given twice in the group {groups.current}"
            )

        group[self.dest] = str(values)


class ModelFlag(argparse.Action):
    """A model flag, --model, --drafters, --scorers, --pilot-scorers, --embedder or --judges: its NAME:model values stored once, a repeat refused so no earlier model is replaced silently, and noted for the check against the groups after the parse."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[object] | None,
        option_string: str | None = None,
    ) -> None:
        """Store the models, or refuse the flag's second occurrence."""

        groups = Groups.of(namespace)
        if self.dest in groups.named:
            parser.error(
                f"{option_string} is given twice: name every model once after one {option_string}"
            )

        given = values if isinstance(values, list) else [values]
        models = [model for model in given if isinstance(model, GroupedModel)]
        groups.named[self.dest] = (str(option_string), models)
        setattr(namespace, self.dest, values)


class OnceFlag(argparse.Action):
    """A flag whose values are given once after one occurrence: a second occurrence is refused by the flag and the kind, so no earlier value is replaced in silence."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[object] | None,
        option_string: str | None = None,
    ) -> None:
        """Store the values, or refuse the flag's second occurrence."""

        if getattr(namespace, self.dest, None) is not None:
            parser.error(
                f"{option_string} is given twice: give every value once after one {option_string}"
            )

        setattr(namespace, self.dest, values)


def refusal(kind: str, failure: str = "") -> argparse.ArgumentTypeError:
    """The output guard's refusal: the kind alone, and after a colon the failure that showed it, an errno's words or git's exit kind. Never the path, which the operator typed and argparse's flag name stands for, nor git's text, which names it."""

    if not failure:
        return argparse.ArgumentTypeError(kind)

    return argparse.ArgumentTypeError(f"{kind}: {failure}")


def exit_on_problems(problems: list[str], where: str) -> None:
    """Print each problem on its own stderr line and the count last, then exit 1; nothing at all when there is none.

    Args:
        problems: one line each, as the command words them.
        where: what the count closes with after "problem(s)": under a tier, in a file.
    """

    if not problems:
        return

    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{len(problems)} problem(s) {where}", file=sys.stderr)
    raise SystemExit(1)


@contextmanager
def probing() -> Generator[None]:
    """The output guard's reading of a path, a stat or a git call: an OS error inside is refused by its kind alone, and a name the system takes no call on, one with a NUL byte, as no usable path, where argparse would print either with the path."""

    try:
        yield
    except OSError as error:
        refuse(refusal(why(error)))
    except ValueError:
        refuse(refusal("not a usable path"))


@contextmanager
def placed_at(place: str) -> Generator[None]:
    """The reads and writes at one place: an OS error inside is raised again as a PlacedError, which a line says by the place and the kind; one placed nearer keeps its place."""

    try:
        yield
    except PlacedError:
        raise
    except OSError as error:
        refuse(PlacedError(place, error))


@contextmanager
def refusing(node: str, step: str) -> Generator[None]:
    """A library step's refusal under a leaf of the tree, said as the command line says one.

    A ValueError or an OSError inside ends the run on one stderr line, `<node> <step>: <reason>`,
    exit 1, with the `<step>: ` the library opens its own reason with said once and a reason
    spanning lines, a record's pydantic report among them, collapsed to one.
    """

    try:
        yield
    except (OSError, ValueError) as error:
        reason = one_line(error).removeprefix(f"{step}: ")
        raise SystemExit(f"{node} {step}: {reason}") from error


def main_checkout() -> Path:
    """The main checkout's top level, which every worktree of this repository shares, so a run from a pinned worktree writes beside the runs before it. ROOT when git cannot say."""

    asked = git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if asked.returncode != 0:
        return ROOT

    return Path(asked.stdout.strip()).parent


def found_along(path: Path) -> Iterator[tuple[Path, os.stat_result]]:
    """`path` and its parents that are there, nearest first, each with its stat, read through found_at() so a stat the system refuses is the guard's to word."""

    for parent in [path, *path.parents]:
        found = found_at(parent)
        if found is not None:
            yield parent, found


def nearest_folder(path: Path) -> Path:
    """The nearest of `path` and its parents that is there, since the path may not be yet, which must be a folder for anything to be made at or under it.

    Raises:
        argparse.ArgumentTypeError: the nearest is a file.
    """

    nearest, found = next(found_along(path))
    if S_ISDIR(found.st_mode):
        return nearest

    if nearest == path:
        raise refusal("a file, not a folder")

    raise refusal("under a file, so nothing can be made there")


def checkout_holding(path: Path) -> Path | None:
    """The top level of the git checkout `path` sits in, asked from the nearest part of it that exists, or None outside any.

    Raises:
        argparse.ArgumentTypeError: the path is a file or under one, or git could not answer.
    """

    try:
        return toplevel(nearest_folder(path))
    except GitError as error:
        refuse(
            refusal(
                "git could not say which checkout holds it", exit_kind(error.returncode)
            )
        )


def would_track(folder: Path, asked: str) -> bool:
    """Whether `folder` sits in a git checkout where git would track `asked`, the folder itself with a slash or a file under it; False outside any checkout or where git ignores it.

    Raises:
        argparse.ArgumentTypeError: the folder is a file or under one, or git could not answer, by the output guard's words.
    """

    checkout = checkout_holding(folder)
    if checkout is None:
        return False

    answer = git(checkout, "check-ignore", "-q", "--", asked)
    if answer.returncode in (0, 1):
        return answer.returncode == 1

    raise refusal(
        "git could not say whether it ignores it", exit_kind(answer.returncode)
    )


def refuse_tracked(folder: Path, asked: str) -> None:
    """Refuse when `folder` sits in a git checkout where git would track `asked`, the folder itself with a slash or a file under it. Outside any checkout nothing is asked.

    Raises:
        argparse.ArgumentTypeError: git would track `asked` or could not say, the folder is a file or under one, or a read of the path failed.
    """

    with probing():
        tracked = would_track(folder, asked)

    if tracked:
        raise refusal(
            "inside a checkout where git would track it. Pick a folder outside any "
            "checkout, or one git ignores, such as work/audit."
        )


def output_folder(text: str) -> Path:
    """The --out folder, resolved: a name at all, never a file or under one, and inside a git checkout only where git ignores, since measured data must never land where git would track it, whichever checkout a run is started from.

    An empty name would resolve to the working directory and name its files from the root, so it is refused as
    no folder before anything resolves.
    """

    if text == "":
        raise refusal("an empty name is no folder")

    with probing():
        path = Path(text).resolve()

    # Asked with a trailing slash, so git reads the path as a folder whether or not it exists yet. A bare name
    # that does not exist matches no folder-only rule, generated/ and the fleet's build/ alike, and a file under the
    # folder would be answered by a rule over that one name, not for the rest the run writes.
    refuse_tracked(path, path.as_posix() + "/")

    return path


def given_output_folder(text: str) -> GivenFolder:
    """The --out folder as typed beside output_folder()'s resolution of it: a run writes under the path, and a line names a file under it by the typed spelling."""

    return GivenFolder(text, output_folder(text))


def names_a_folder(text: str) -> bool:
    """Whether a raw --out names a folder: it ends in a separator, or its last part is empty, a dot or two dots, which resolving would drop."""

    return text.endswith("/") or text.rsplit("/", 1)[-1] in {"", ".", ".."}


def output_file(text: str) -> Path:
    """A file --out: named as a file, resolved whole first, a link at its name included, never a folder, in a folder output_folder takes, and itself where git ignores, since a folder git ignores can hold a file it tracks."""

    if names_a_folder(text):
        raise refusal("named as a folder, not a file")

    with probing():
        path = Path(text).resolve()
        is_folder = is_folder_at(path)

    if is_folder:
        raise refusal("a folder, not a file")

    folder = output_folder(str(path.parent))
    file = folder / path.name
    refuse_tracked(folder, str(file))

    return file


def relay_patterns_file(text: str) -> PatternsFile:
    """--relay-patterns: the file read whole here, so a bad entry is refused before any log is read, by its position and the kind, never by its text or the path.

    The entries, the sha256 every record names it by, and the path the worker is handed, which
    the launch makes absolute.
    """

    try:
        return read_patterns(Path(text))
    except FileRefusalError as refused:
        refuse(argparse.ArgumentTypeError(f"{one_line(refused)}"))
    except OSError as unreadable:
        refuse(refusal(why(unreadable)))
    except ValueError:
        refuse(refusal("not a usable path"))


# What --log-format's help says of each adapter, joined in the order of the choices a command takes.
FORMAT_WORDS: dict[LogFormat, str] = {
    "claude-code": (
        "Claude Code's own logs, every marker of that harness in the adapter's table and its "
        "agent-*.jsonl subagent transcripts left aside"
    ),
    "generic": (
        "a role-and-message JSONL, one record a line, the kind by type "
        "else role, user and assistant alone, the words under message, content or text, the "
        "session key a uuid5 over the log's first record and the file's name a label alone, a "
        "turn's uuid derived over that key, the line and the text, replies joined by message "
        "id, token usage absent counting as zero context; two logs opening with one record "
        "share a key, and the second with other content is refused, never merged"
    ),
    "codex": (
        "Codex CLI's rollout files, one session per file under its sessions folder, the session "
        "the session_meta line's id, the reader's words the user message items less the blocks "
        "that harness writes in the user's place, the model's the assistant message items, "
        "every call item a tool call and a call's output a tool result, an event_msg copy, a "
        "reasoning item, a compaction and a line of an unknown kind no turn, a subagent's "
        "rollout no session"
    ),
    "staging": (
        "a tier root build wrote, each path a tier root: every source folder's sessions by the "
        "rows of its sessions.parquet, the session's id the row's, never derived again, the "
        "session model the row's as stored, none under a chat source, the source block the "
        "folder's source.yaml and LICENSE.md; read by root draft itself through the store's "
        "reader, the sessions worker no part of it, and no patterns file or scrub list beside it"
    ),
}


def add_log_format_flags(
    parser: argparse.ArgumentParser,
    seen_as: str,
    choices: Sequence[LogFormat] = LOG_FORMATS,
    required: bool = True,
) -> None:
    """The two flags every command reading session logs takes: --log-format, required and never defaulted, one of `choices`; --relay-patterns, the patterns file, matched on `seen_as`, a turn's text as this command's reader sees it.

    Args:
        parser: the command's parser.
        seen_as: where the command's reader matches a pattern, as its help says it.
        choices: the adapters the command reads under, every adapter unless the command has readers for fewer.
        required: False for a command with another input beside the logs, which holds the flag required under the logs input itself.
    """

    words = "; ".join(f"{name}, {FORMAT_WORDS[name]}" for name in choices)
    parser.add_argument(
        "--log-format",
        choices=choices,
        required=required,
        metavar="NAME",
        help=f"the format adapter every log is read through, required and never sniffed: {words}",
    )
    parser.add_argument(
        "--relay-patterns",
        type=relay_patterns_file,
        metavar="FILE",
        help=(
            "a JSON list of literal texts a relayed turn opens with or holds, one entry "
            '{"match": "starts" | "contains", "text": "..."} per line, matched case-insensitively '
            f"on {seen_as}, never a regex: a turn an entry matches is a relay, no turn of the "
            "reader's. Validated whole before any log is read, recorded by its sha256; a records "
            "folder read under another file or none is a new --out (default: none, the adapter's "
            "structural rules alone)"
        ),
    )


def guarded_folder(
    text: str, origin: str, command: argparse.ArgumentParser
) -> GivenFolder:
    """The folder `text` names as given_output_folder() reads it, for a value argparse did not type: the refusal names `origin`, the flag, the variable or the default that carried it."""

    try:
        return given_output_folder(text)
    except argparse.ArgumentTypeError as error:
        command.error(f"{origin}: {error}")


def named_folder(
    text: str | None, origin: str, command: argparse.ArgumentParser
) -> GivenFolder | None:
    """The folder `text` names as given beside its resolved path, None for a missing or empty value."""

    if not text:
        return None

    return guarded_folder(text, origin, command)


def given_folder(
    flag: str | None, name: str, variable: str, command: argparse.ArgumentParser
) -> GivenFolder | None:
    """The folder the flag `name` names when given, else the one the environment variable `variable` names, an empty value in either meaning none, so a set variable is overridden back to none from the command line."""

    if flag is not None:
        return named_folder(flag, name, command)

    return named_folder(os.environ.get(variable), variable, command)


def token_of(
    variable: str | None, flag: str, command: argparse.ArgumentParser
) -> str | None:
    """The bearer token the variable `flag` named holds, None without the flag for an anonymous read.

    The value is handed on and never printed; a named variable that is unset or empty ends the
    command at the parser, exit 2, naming the flag and the variable.
    """

    if variable is None:
        return None

    token = os.environ.get(variable)
    if not token:
        command.error(f"{flag}: {variable} is unset or empty")

    return token


def overlap(scratch: Path, out: Path) -> str | None:
    """How the scratch store and --out fail to be apart, as the refusal words it: the store is --out, contains it, or lies inside it; None when the two are disjoint, so a wipe of the store takes no record."""

    if scratch == out:
        return "is"

    if out.is_relative_to(scratch):
        return "contains"

    if scratch.is_relative_to(out):
        return "inside"

    return None


def scratch_store(
    flag: str | None, out: Path, command: argparse.ArgumentParser
) -> GivenFolder | None:
    """The scratch store of a run that renders, the one home of the rule for every command that renders: --scratch when given, else SCRATCH_VARIABLE from the environment, None when neither names one and the renders stay under --out.

    A store that is `out`, resolved, contains it, or lies inside it is refused by place before
    anything is written, naming the flag or the variable that carried it: a wipe of the store
    must take no record.
    """

    scratch = given_folder(flag, "--scratch", SCRATCH_VARIABLE, command)
    if scratch is None:
        return None

    words = overlap(scratch.path, out)
    if words is not None:
        origin = "--scratch" if flag is not None else SCRATCH_VARIABLE
        command.error(
            f"{origin}: {words} --out, and a wipe of the store must take no record"
        )

    return scratch


def session_store(flag: str | None, command: argparse.ArgumentParser) -> Store:
    """The store of the flagged logs' copies, the one home of the rule: --store when given, else STORE_VARIABLE from the environment, else STORE_UNDER_MAIN under the main checkout, which every worktree shares, so every run keeps one store.

    The store may sit under --out, both durable, as the default does under the default --out. The store
    carries the words that named it, the flag, the variable or the default, which every refusal
    of the run names it by in place of its path.
    """

    store = given_folder(flag, "--store", STORE_VARIABLE, command)
    origin = "--store"
    if flag is None and store is not None:
        origin = STORE_VARIABLE
    if store is None:
        under_main = str(main_checkout() / STORE_UNDER_MAIN)
        store = guarded_folder(under_main, "--store (default)", command)
        origin = "--store (default)"

    return Store(store.given, store.path, origin)


def scratch_or_out(scratch: GivenFolder | None, out: Path) -> Path:
    """Where a run's renders go: the scratch store when one is set, else --out, which keeps the records either way."""

    if scratch is None:
        return out

    return scratch.path


def folder(text: str) -> Path:
    """A folder that is there, the question asked under the probe: a system that refuses to look is the parser's refusal by the errno's kind alone, the flag standing for the typed path."""

    path = Path(text)
    with probing():
        is_dir = is_folder_at(path)

    if is_dir:
        return path

    raise argparse.ArgumentTypeError("not a folder")


def folder_as_given(text: str) -> GivenFolder:
    """A folder as given beside its path, there or not: a build makes it, a line names it by the typed spelling, and the run works under the path."""

    return GivenFolder(Given(text), Path(text))


def given_existing_folder(text: str) -> GivenFolder:
    """A folder that is there, as given beside its resolved path: a run reads under the path, and a line names a file under it by the typed spelling."""

    with probing():
        path = folder(text).resolve()

    return GivenFolder(Given(text), path)


def shipped_read[Item](
    command: argparse.ArgumentParser, read: Callable[[], Item], under: str
) -> Item:
    """A repository file read for a command inside its refusal boundary: the loader's refusal, which names the file by its place under the repository and never by a path, is the command's usage error under `under`, never a traceback.

    Every shipped file a command's options carry (the graders' question set, the classify prompts)
    is read here and nowhere else: an Options field holds the read set and never a default that
    reads, so a new command tomorrow reaches its file through this boundary or not at all.
    """

    try:
        return read()
    except FileRefusalError as refused:
        command.error(f"{under}: {refused}")


def file(text: str) -> Path:
    """A file that is there, and that the system lets the parser see: refused by the errno's words alone when it does not, where argparse would end in a traceback naming the path."""

    path = Path(text)
    with probing():
        is_file = is_file_at(path)

    if is_file:
        return path

    raise argparse.ArgumentTypeError("not a file")


def needle_file(given: Path | None, command: argparse.ArgumentParser) -> Path | None:
    """The needle file --needles names when given, else the one NEEDLE_FILE names, an unset or empty variable meaning none; a variable naming no file ends the command at the parser, exit 2, naming the variable and the kind."""

    if given is not None:
        return given

    text = os.environ.get(NEEDLE_FILE)
    if not text:
        return None

    try:
        return file(text)
    except argparse.ArgumentTypeError as error:
        command.error(f"{NEEDLE_FILE}: {error}")


def needle_kinds(text: str) -> frozenset[NeedleKind]:
    """The kinds of needle a gate reads, comma-separated, each one of KINDS and none twice: refused by the position of the one outside them, never its text."""

    names = text.split(",")
    for position, name in enumerate(names, 1):
        if name not in KINDS:
            raise argparse.ArgumentTypeError(
                f"kind {position} is none of {', '.join(KINDS)}"
            )

    if len(set(names)) < len(names):
        raise argparse.ArgumentTypeError("a kind is named twice")

    return frozenset(kind for kind in KINDS if kind in names)


def probability(text: str) -> float:
    """A number from 0 to 1."""

    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("not a probability from 0 to 1")

    return value


def cosine(text: str) -> float:
    """A cosine above zero and at most one."""

    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("not a cosine above 0 and at most 1")

    return value


def count(text: str) -> int:
    """A whole number, zero or more."""

    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("below zero")

    return value


def at_least_one(text: str) -> int:
    """A whole number, one or more."""

    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("below one")

    return value


def retries(text: str) -> int:
    """A number of retries, from zero to MOST_RETRIES."""

    value = int(text)
    if not 0 <= value <= MOST_RETRIES:
        raise argparse.ArgumentTypeError(f"not from 0 to {MOST_RETRIES} retries")

    return value


def seconds(text: str) -> float:
    """A finite number of seconds, zero or more, never a negative zero, which the worker's grammar refuses."""

    value = float(text)
    if not math.isfinite(value) or math.copysign(1.0, value) < 0:
        raise argparse.ArgumentTypeError("not a number of seconds")

    return value


def base_fault(text: str) -> str | None:
    """Why `text` is no base URL a worker posts under, None when it is one, each fault said without the value, which may carry a token.

    Every rule is a check on the WHATWG parser's reading of the text: a text it cannot parse (no
    scheme, an empty host, a port past 65535 or not a number, an unclosed IPv6 bracket), a query
    or fragment mark, which the serialization keeps where search and hash read an empty one as
    none, a scheme other than http or https, a username or a password, and a serialization that
    is not the text as given, the empty path's slash aside.

    The last rule refuses what the parser would rewrite rather than post it as a browser would: a
    tab or newline it strips, a space or control character it percent-encodes, an empty userinfo
    or an extra slash it drops, a default port, an upper-case scheme or host, an IDN or
    percent-encoded host, a dot segment. The worker posts under the base as given, so a rewrite
    is another URL than the one the operator gave, and whitespace in a credential flag is never
    right. The worker refuses the same inputs at its start.
    """

    try:
        url = ada_url.URL(text)
    except ValueError:
        return "is not a URL"

    before_fragment, fragment_mark, _ = url.href.partition("#")
    rules = [
        ("?" in before_fragment, "carries a query"),
        (fragment_mark != "", "carries a fragment"),
        (url.protocol not in HTTP_SCHEMES, "is not an http or https URL"),
        (url.username != "" or url.password != "", "carries credentials"),
        (url.href not in (text, f"{text}/"), REWRITTEN_BASE),
    ]
    for found, fault in rules:
        if found:
            return fault

    return None


def base_url(text: str) -> str:
    """An endpoint's base URL as the worker takes it, used as given with its path kept, refused by its fault alone and never by its value, which may carry a token."""

    fault = base_fault(text)
    if fault is not None:
        raise argparse.ArgumentTypeError(f"{fault}")

    return text


def variable_name(text: str) -> str:
    """An environment variable's name, by VARIABLE_NAME's shape alone. The refusal never echoes the text: a value pasted where a name belongs must not land on stderr."""

    if VARIABLE_NAME.fullmatch(text) is None:
        raise argparse.ArgumentTypeError(NO_VARIABLE_NAME)

    return text


def set_variable(text: str) -> str:
    """The name of a variable that is set and not empty in this process's environment, which the workers inherit; the value is read for its presence alone and kept nowhere."""

    name = variable_name(text)
    if not os.environ.get(name):
        raise argparse.ArgumentTypeError(f"{name} is not set")

    return name


def reserved_header(headers: dict[str, object]) -> str | None:
    """The lower-cased name of a header the worker's client sets itself among `headers`, or None: an extra header under that name would replace the client's own, the bearer first of all."""

    for name in headers:
        lowered = name.lower()
        if lowered in RESERVED_HEADERS or lowered.startswith(SDK_HEADER_PREFIX):
            return lowered

    return None


def headers_variable(text: str) -> str:
    """The name of a set variable holding a JSON object of strings, the extra request headers, under no name the worker's client sets itself; refused by the name and, for a reserved header, the header's name alone."""

    name = set_variable(text)
    try:
        parsed = json_value(os.environ[name])
    except ValueError:
        parsed = None

    if not isinstance(parsed, dict) or not all(
        isinstance(value, str) for value in parsed.values()
    ):
        raise argparse.ArgumentTypeError(f"{name} holds no JSON object of strings")

    reserved = reserved_header(parsed)
    if reserved is not None:
        raise argparse.ArgumentTypeError(
            f"{name} holds the header {reserved}, which the client sets itself"
        )

    return name


def name_fault(text: str) -> str | None:
    """Why `text` is no live group's name, None when it is one: outside the shape, said without the text."""

    if GROUP_NAME.fullmatch(text) is None:
        return NO_GROUP_NAME

    return None


def group_name(text: str) -> str:
    """An endpoint group's name, by shape alone; a value outside the shape is refused without being printed."""

    if GROUP_NAME.fullmatch(text) is None:
        raise argparse.ArgumentTypeError(NO_GROUP_NAME)

    return text


def grouped_model(text: str) -> GroupedModel:
    """A model as NAME:model: the group's name by shape, a colon, and the id the endpoint knows, colons of its own kept; refused by its form alone and never by its text, since a key typed here must not be printed."""

    name, colon, model_id = text.partition(":")
    if not colon:
        raise argparse.ArgumentTypeError(NO_GROUP)

    fault = name_fault(name)
    if fault is not None:
        raise argparse.ArgumentTypeError(f"before its first colon {fault}")

    if MODEL_ID.fullmatch(model_id) is None:
        raise argparse.ArgumentTypeError(NO_MODEL_ID)

    return GroupedModel(name, model_id)


def finish_groups(args: argparse.Namespace, command: argparse.ArgumentParser) -> None:
    """The check after the parse: every group has its --base-url and --api-key-env, every model's group was opened, every group is named by a model, and args.endpoints becomes the Endpoints in place of the groups under construction.

    Each failure is the command's usage error, exit 2, naming the flag and the group's name alone.
    """

    groups: Groups = Groups.of(args)
    endpoints: dict[str, Endpoint] = {}
    for name, flags in groups.groups.items():
        missing = [
            f"--{dest.replace('_', '-')}"
            for dest in REQUIRED_IN_GROUP
            if dest not in flags
        ]
        if missing:
            command.error(
                f"--endpoint {name} has no {' and no '.join(missing)} after it"
            )

        endpoints[name] = Endpoint(**flags)

    for flag, models in groups.named.values():
        for model in models:
            if model.endpoint not in endpoints:
                command.error(
                    f"{flag} names the endpoint group {model.endpoint}, which no --endpoint opened"
                )

    named = {model.endpoint for _, models in groups.named.values() for model in models}
    for name in endpoints:
        if name not in named:
            command.error(
                f"--endpoint {name} is named by no model: a group serves a model named {name}:<id>"
            )

    setattr(args, GROUPS_DEST, endpoints)


# The words the commands that retry share: the failures a call is retried on, the classify call and its one more refusal, and the hold the audit, the graders and the draft take.
WORKER_FAILURES = "429, 408, 5xx, a connection error or a timeout"
CLASSIFY_CALL = "a classify call"
CLASSIFY_FAILURES = f"{WORKER_FAILURES}, never another 4xx"
RUN_PAUSES = "is a budget hold: the whole run pauses once until that instant, then the held call goes again"


def add_retry_flags(
    parser: Parser,
    defaults: Retry,
    *,
    call: str,
    on: str,
    past_cap: str,
) -> None:
    """--retries, --backoff and --backoff-cap, the one definition every command that retries a call takes.

    The retries after a call's first attempt, the base of the doubling wait and the cap on any one
    wait, a Retry-After within the cap honored in place of the wait.

    `defaults` are the command's own. The words beside the one shape: `call` names the call
    retried, as a noun phrase; `on` the failures it is retried on, and what a call past its
    retries becomes where the command says; `past_cap` what a Retry-After past the cap does,
    after "one past it".
    """

    parser.add_argument(
        "--retries",
        type=retries,
        default=defaults.retries,
        metavar="N",
        help=(
            f"the retries of {call} after its first attempt, on {on} "
            f"(default: {defaults.retries}, {defaults.retries + 1} attempts in all)"
        ),
    )
    parser.add_argument(
        "--backoff",
        type=seconds,
        default=defaults.backoff,
        metavar="SECONDS",
        help=(
            "the base of the wait before a retry, doubled per retry, each wait picked uniformly "
            f"from zero to the base, decimals allowed (default: {defaults.backoff:g})"
        ),
    )
    parser.add_argument(
        "--backoff-cap",
        type=seconds,
        default=defaults.cap,
        metavar="SECONDS",
        help=(
            "the cap on any one wait; a Retry-After within it is honored in place of the wait, "
            f"one past it {past_cap} (default: {defaults.cap:g})"
        ),
    )


def add_endpoint_groups(
    parser: Parser,
    routes: str,
    example: str,
    retry: Retry,
    *,
    call: str,
    on: str,
    past_cap: str,
    required: bool = True,
) -> None:
    """The endpoint groups of every command that calls a model, with the retry flags beside them.

    --endpoint NAME, repeatable, the flags that bind to the --endpoint before them, each value
    checked here before any walk or call, and the retry flags through add_retry_flags under
    `retry` and its words, so no command that calls a model lacks them. --api names the API the
    group's models answer on, chat completions unless it says responses, one per group.

    A command with a mode that constructs no client, the audit's dry run, passes `required` off:
    the flags are then optional to argparse, the command refuses their absence itself outside that
    mode, and the check after the parse holds a group to its flags and a model to its group as before.

    `routes` names what the command posts under a group's base, for the help.

    Under `required`, the default, --base-url and --api-key-env are required to argparse too, so
    the synopsis shows them as a group's own and a line with neither anywhere is refused by
    argparse's required line; a group
    short of one among several is the check after the parse, which finishes the groups into
    args.endpoints. The command's help states the form with `example`, the command's own group
    and model flags, after it.
    """

    parser.add_argument(
        "--endpoint",
        dest=GROUPS_DEST,
        action=OpenGroup,
        type=group_name,
        required=required,
        metavar="NAME",
        help=(
            "opens an endpoint group, which the --base-url, --api-key-env, --headers-env and "
            "--api after it fill until the next --endpoint: an ASCII identifier of at most 32 "
            "characters, which every model on it names as NAME:model and every record names in "
            "place of the URL; repeated per endpoint, each named by a model"
        ),
    )
    parser.add_argument(
        "--base-url",
        action=GroupFlag,
        type=base_url,
        required=required,
        default=argparse.SUPPRESS,
        metavar="URL",
        help=(
            "the open group's base URL, used as given with its path kept, so a /v1 or /api/v1 "
            f"goes here: this command posts to {routes}"
        ),
    )
    parser.add_argument(
        "--api-key-env",
        action=GroupFlag,
        type=set_variable,
        required=required,
        default=argparse.SUPPRESS,
        metavar="VAR",
        help=(
            "the name of the environment variable holding the open group's bearer token, which "
            "the worker reads once when it builds its client, before any request, and never "
            "from a flag, a file or a .env; any non-empty value serves a keyless server"
        ),
    )
    parser.add_argument(
        "--headers-env",
        action=GroupFlag,
        type=headers_variable,
        default=argparse.SUPPRESS,
        metavar="VAR",
        help=(
            "the name of a variable holding a JSON object of extra request headers, sent as "
            "given on every call of the open group, none the client sets itself; a value under "
            f"{', '.join(sorted(CREDENTIAL_HEADERS))} is a credential as the key value is, by "
            "the header's name and never by its shape, and every other header's value is "
            "configuration (default: none)"
        ),
    )
    parser.add_argument(
        "--api",
        action=GroupFlag,
        choices=API_NAMES,
        default=argparse.SUPPRESS,
        help=(
            "the API the open group's models answer on: chat posts the messages to "
            "/chat/completions and reads the first choice's content; responses posts them as the "
            "Responses API's input to /responses and reads its output_text; one API per group, so "
            "a gateway whose models split is two groups on one base URL and key variable "
            "(default: chat)"
        ),
    )
    add_retry_flags(parser, retry, call=call, on=on, past_cap=past_cap)
    parser.epilog = GROUPS_FORM.format(example=example)
    parser.after_parse.append(finish_groups)


def words_of[Source](
    flag: str,
    given: Source | None,
    shipped_of: Callable[[], Source],
    command: argparse.ArgumentParser,
) -> Source:
    """The words a flag names, as given, else the shipped file read here, so a missing or malformed shipped file is the flag's usage error before any call."""

    if given is not None:
        return given

    try:
        return shipped_of()
    except OSError as unread:
        command.error(f"{flag}: {why(unread)}")
    except FileRefusalError as error:
        command.error(f"{flag}: {error}")
