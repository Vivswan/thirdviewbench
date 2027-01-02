"""The guarantee's census over the root commands: every line root build, root check, root draft and root embed print or persist about an input is rendered from a position and fixed words.

A line about an input: a problem line, a refusal, a coverage or status line, a stored reason. A
position is a file's basename or role, a line or record index, a round or count, so no stored
value, a model id, a source name, a session holder, a drafter, a tier file field, and no path from
a record or resolved from an argument reaches a line. The scope is every module under
data/build, the root branch's command module among them; the problem tail its runners end on,
exit_on_problems of arguments.py, is the tune census's, which reads that module whole. The census
closes accidental omissions and analysis gaps, not deliberate hiding: it reads the source, not the run.

The taint. An expression carries a PATH when it is a Path-bound name, a Path field, a Path()
call, a Path-returning function of the scope, or a join off the tier as given; it is RESOLVED, a
path still, when it is a resolved, absolute or read-link form of any path, a Resolved field or a
path made from one, and stays so through .name and .stem, since a link at the name given resolves
to a name the operator never typed, and so is an OS error, bound by an except clause over it or
over a class above it, Exception or BaseException, named by a parameter's or a field's annotation,
or handed to a callback, whose string form, filename, filename2 and strerror spell the path the
system resolved; it carries TEXT when it is a str field of a record read from disk, a
figure (a session id, a hash, a uuid) and a closed enumeration excepted, a record handed whole
to a line, a mapping's key over such a field, or a third party's object whose string form spells
a file's names, an Arrow type. A container, a comprehension, an f-string, a concatenation, a
.join, a .format, a str(), a URL cut into its parts, or a method or attribute over either carries
it on, and so does a name assigned from it or a loop over it. A name whose annotation names a record is read by that
record's own fields, a dataclass of the scope by its type hints; any other record is read by its
field names; a name annotated and initialized holds the stronger of the two. The closed form:
taint flows through every call the census does not know, which carries the worst kind of its
arguments; through a function of the scope, which returns what its return expressions carry
under its annotations and what its arguments carry into a return; and through chains of calls,
since a parameter handed to a callee's sinking parameter sinks too, to a fixpoint over the
scope; a call outside KNOWN_CALLS carries its arguments' kinds whether positional, keyword or
starred, a dict literal carries its values, a method of a class of the scope sinks like a function,
and a lambda's body is read where it is written. Only the calls KNOWN_CALLS names, each with what it returns, and the sanitizers stop it. The sanitizers: the tier as given, root and out_dir, which a line may name but never
resolve; a path relative to the walked folder and a name read off one, the operator's own tree,
which listing.py alone declares as Relative and Listed; .name, .stem and .suffix off a path that
is no folder step and no resolved one; a GivenFile's name, the flag's text as the operator gave
it; len() and the counting builtins, a count by its attribute's name, an exit code or an errno,
a position, a fixed word, a figure, a closed-enum member; a file's content, a handle and a
stat, which are nothing until a record reads the content; a record's class and a validation
under one, which read their arguments into fields the census then reads by type; a return
annotation naming a count, a truth or nothing; and the fields OWN_WORDS and AS_GIVEN list,
the build's own rendered lines and the flags as given.

The sinks: the arguments of a raise, of print(), say(), an argparse error() and a write to
stderr or stdout; the place a placed_at() names; a reason, error or detail keyword of any call, a line persisted at its making;
every f-string and every str.format of the scope, wherever it sits, but in the
functions that assemble a request's text or id, which the worker reads and no line carries; and
the arguments a call hands to a parameter the callee sinks, however many calls deep, a resolved
path where the callee sinks a path's basename among them. A name raised again is no sink of its
own: the raise that made the exception was, and an OS error raised again is said by the except
that catches it.
"""

import ast
import builtins
import collections
import collections.abc
import dataclasses
import importlib
import types
import typing
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, create_model

from thirdviewbench import arguments as arguments_module
from thirdviewbench import contracts
from thirdviewbench.arguments import Resolved
from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.root import SHA256_HEX
from thirdviewbench.contracts.sessions import lowercase_uuid
from thirdviewbench.data import build
from thirdviewbench.data.audit import retry, walk
from thirdviewbench.data.build.compaction import Compactor
from thirdviewbench.data.build.listing import Listed, Relative
from thirdviewbench.readers.needles import NEEDLE_ID
from thirdviewbench.testing import contracts_modules
from thirdviewbench.workers import GroupedModel

# The package the census reads, module by module, and the source tree it sits in.
PACKAGE = Path(build.__file__).parent
SOURCE = PACKAGE.parents[1]

# The functions that assemble a request's text or id, the input itself and the worker's handle for it, or a file's path under the tier, which no line carries: their f-strings are no sinks, their raises and prints are. None for a whole module.
CONTENT_BUILDERS: dict[str, tuple[str, ...] | None] = {
    "data/build/draft/prompts.py": None,
    "data/build/draft/pipeline.py": ("query_round", "fact_round", "batch_id", "judged"),
    "data/build/hashes.py": ("folder_hash",),
}

# The functions whose one print is the command's report, a record the operator asked for whole and the data thread reads, not a line: a dump of a record there is no sink.
REPORT_PRINTERS: dict[str, tuple[str, ...]] = {
    "data/build/draft/cli.py": ("run_draft",),
}

# The contracts modules the root commands read records through: their models' fields are the text the taint follows.
RECORD_MODULES = (
    "root",
    "store",
    "build",
    "survey",
    "draft",
    "embed",
    "classify",
    "sessions",
    "audit",
    "failure_line",
    "atif",
)

# The modules beside the package whose dataclasses the commands hold: the audit's retries and walk, the workers' endpoint and model, and the flags' given file and folder.
RECORD_HOLDERS = (
    retry,
    walk,
    arguments_module,
    importlib.import_module("thirdviewbench.workers"),
)

# The patterns of a figure: a str field constrained to one is no text. A sha256, a session hash among them, a hub commit, a needle's id.
FIGURES = (
    rf"^{SHA256_HEX}$",
    r"^[0-9a-f]{40}$",
    rf"^{NEEDLE_ID}$",
)

# The validators of a figure: a str field the contract reads through one is no text either, the uuid in its lowercase text form.
FIGURE_RULES = (lowercase_uuid,)

# The fields the build fills with its own rendered lines or fixed words and never reads back from a file: a line this census read at its making, a name the build chose, or a failure's words, a closed set's member with the status figure.
OWN_WORDS = frozenset(
    {
        ("Cost", "models"),
        ("DraftFailure", "words"),
        ("Failed", "error"),
        # The sidecar's reasons say themselves in fixed words with the status figure: under --queries, oversize at the provider, HTTP 413.
        ("UnderStandard", "words"),
        ("Oversize", "words"),
        ("ProviderRefused", "words"),
        ("Needle", "words"),
        # The needle drop's place: the refusal renderer's line over the record's contract, declared names and positions, never a key or a text.
        ("Needle", "place"),
        ("Failure", "words"),
        ("Filled", "problems"),
        # The continuation fill's own words: a held session's reason is the stage, the checkpoint and a position, or the route's failure by kind with its figures.
        ("Unfit", "reason"),
        ("NoAnswer", "words"),
        ("SourceFill", "problems"),
        # NameRule's kind, pattern and the words they make are the house's own: the kind as the layout line says it, the rule's regex, and `a <kind> matches <regex>`.
        ("NameRule", "breach"),
        ("NameRule", "pattern"),
        ("NameRule", "what"),
        # Near's labels and places are the check's own lines: <source>/<session> for the dropped-session record, <file> row N for the problem line.
        ("Near", "first"),
        ("Near", "first_at"),
        ("Near", "second"),
        ("Near", "second_at"),
        ("Notice", "said"),
        ("Outcome", "covered"),
        ("Outcome", "name"),
        ("Outcome", "problems"),
        ("Problem", "detail"),
        # The line a dry run's file would end on is the build's own: unfit_destination's words, or a placed OS error's flag and kind.
        ("DryRun", "ending"),
        ("Parsed", "unread"),
        # The draft's prompts file's texts are the build's own fixed words, the repository's file or the one --prompts names whole, rendered into the requests the worker reads and never read back from an input.
        ("DrafterPrompts", "system"),
        ("DrafterPrompts", "full_detail_phrase"),
        ("DrafterPrompts", "query_prompt"),
        ("DrafterPrompts", "fact_prompt"),
        ("DraftQuestion", "name"),
        ("DraftQuestion", "instructions"),
        ("DraftFrame", "headings"),
        ("DraftFrame", "kept"),
        ("DraftFrame", "item"),
        ("DraftFrame", "tool_calls"),
        ("DraftFrame", "query_hint"),
        ("DraftFrame", "fact_hint"),
        ("ScorerPrompts", "system"),
        ("ScorerPrompts", "opening"),
        ("ScorerPrompts", "about"),
        ("ScorerPrompts", "ask"),
        ("ScorerPrompts", "question_item"),
        ("ScorerPrompts", "candidate_item"),
        ("ScorerPrompts", "field"),
        ("KindNouns", "one"),
        ("KindNouns", "many"),
    }
)

# The fields that carry a flag's value as the operator gave it, which a line may name and never resolve: a given file's text and its name among them.
AS_GIVEN = frozenset(
    {
        ("BuildReport", "out_dir"),
        ("GivenFile", "given"),
        ("GivenFile", "name"),
        ("Settings", "tokenizer"),
    }
)

# The records whose every field is a flag's value as given: a model as NAME:model on its group.
GIVEN_RECORDS = (GroupedModel.__name__, Compactor.__name__)

# The names a parameter or a field goes by when it holds the tier, the input, the output as the operator gave it: a line may name it, and its resolved form is a path.
GIVEN_NAMES = (
    "root",
    "out",
    "out_dir",
    "paths",
    "records",
    "report",
    "scrub_list",
)

# The field names that hold a path on whatever their root, where the root's own model is not known.
PATH_NAMES = ("path", "file", "folder")

# What a call the census knows by name returns, in words: each is one rule of shape_of_known_call, and the test over KNOWN_CALLS holds every row to these words.
type Returns = Literal[
    "a count, a truth or a figure",
    "fixed words or positions of a renderer",
    "its first argument's own shape",
    "a path, resolved over a resolved argument",
    "a resolved path",
    "the listing's own path",
    "a listed name",
    "text of its arguments",
]
RETURNS: tuple[str, ...] = typing.get_args(Returns.__value__)

# Every call the census knows by name and what it returns: the whole allow list, so a call outside it carries the worst kind of its arguments,
# positional, keyword or starred, and a new pattern is a row here, which the test enumerates, never a silent pass. The counting, arithmetic and
# type-testing builtins return a count, a truth or a figure; never a selector, min, max or next, which returns one of its arguments' elements.
# The renderers outside the scope, each pinned by its own tests, return fixed words or positions: an OS error's kind by its errno alone, its
# place and that kind, the place a block's OS errors are said at, the contracts' position renderer over a document, and the profile
# library's attribution lines, a field, a line's number and a table row's name over a resolved profile. A record copied or a
# pass-through returns its first argument's own shape. Path() makes a path, resolved over a resolved argument and the tier as given over
# a flag's text as given, whose spelling stays the operator's own; a link read, a real or an absolute path is resolved; Relative() is the
# listing's own, Listed() a listed name; str(), repr(), format() and a URL cut into its parts are text of their arguments. The chat route's
# two bound readers, content_bounds and body_bounds, turn the loader's kind of a refused text, one of its fixed constants, into a failure's
# fixed words.
KNOWN_CALLS: dict[str, Returns] = {
    "len": "a count, a truth or a figure",
    "sum": "a count, a truth or a figure",
    "abs": "a count, a truth or a figure",
    "round": "a count, a truth or a figure",
    "int": "a count, a truth or a figure",
    "float": "a count, a truth or a figure",
    "bool": "a count, a truth or a figure",
    "any": "a count, a truth or a figure",
    "all": "a count, a truth or a figure",
    "isinstance": "a count, a truth or a figure",
    "issubclass": "a count, a truth or a figure",
    "hasattr": "a count, a truth or a figure",
    "callable": "a count, a truth or a figure",
    "hash": "a count, a truth or a figure",
    "divmod": "a count, a truth or a figure",
    "range": "a count, a truth or a figure",
    "ord": "a count, a truth or a figure",
    "os_words": "fixed words or positions of a renderer",
    "why": "fixed words or positions of a renderer",
    "unread_kind": "fixed words or positions of a renderer",
    "collision": "fixed words or positions of a renderer",
    "placed_at": "fixed words or positions of a renderer",
    "RefusalError": "fixed words or positions of a renderer",
    "first_problem": "fixed words or positions of a renderer",
    "stored_detail": "fixed words or positions of a renderer",
    "every_problem": "fixed words or positions of a renderer",
    "content_bounds": "fixed words or positions of a renderer",
    "body_bounds": "fixed words or positions of a renderer",
    "known_place": "fixed words or positions of a renderer",
    "attribution_problems": "fixed words or positions of a renderer",
    "replace": "its first argument's own shape",
    "copy": "its first argument's own shape",
    "deepcopy": "its first argument's own shape",
    "sorted": "its first argument's own shape",
    "reversed": "its first argument's own shape",
    "list": "its first argument's own shape",
    "tuple": "its first argument's own shape",
    "set": "its first argument's own shape",
    "frozenset": "its first argument's own shape",
    "Path": "a path, resolved over a resolved argument",
    "fspath": "a path, resolved over a resolved argument",
    "readlink": "a resolved path",
    "realpath": "a resolved path",
    "abspath": "a resolved path",
    Relative.__name__: "the listing's own path",
    Listed.__name__: "a listed name",
    "str": "text of its arguments",
    "repr": "text of its arguments",
    "format": "text of its arguments",
    "urlsplit": "text of its arguments",
    "urlparse": "text of its arguments",
}

# The resolving calls by name, bare or on os and os.path, and the pass-throughs a loop reads through: two views of the table.
RESOLVING_CALLS = tuple(
    name for name, words in KNOWN_CALLS.items() if words == "a resolved path"
)
PASS_THROUGH = tuple(
    name
    for name, words in KNOWN_CALLS.items()
    if words == "its first argument's own shape"
)

# The modules whose join makes a path of every argument, as a Path's / does.
PATH_MODULES = ("os.path", "posixpath", "ntpath")

# The methods of a path whose result is no path: a file's content, which is nothing until a record reads it, a handle, a stat, a truth.
CONTENT_METHODS = (
    "read_bytes",
    "read_text",
    "open",
    "stat",
    "exists",
    "is_dir",
    "is_file",
    "is_symlink",
)

# The attributes that are a count whatever their root: a process's exit code, an error's errno, a stat's size.
COUNT_PARTS = ("returncode", "errno", "st_size")

# The annotations of a third party's objects whose string form spells a file's own names, an Arrow type its struct fields and its extension name: text, whatever the parameter's name.
FOREIGN_TEXT = ("pa.DataType", "pa.Schema", "pa.Field")

# The Path attributes and methods that resolve a path, whose result is a leak through every part of it, the ones that step to a folder, and the ones whose result is a path of the receiver's own kind.
RESOLVERS = ("resolve", "absolute", "expanduser", "as_uri", "readlink")
FOLDER_PARTS = ("parent", "parents")
SAME_KIND_PARTS = (
    "as_posix",
    "with_name",
    "with_stem",
    "with_suffix",
    "joinpath",
    "relative_to",
)

# The attributes that take the folder off a path, its basename, stem, suffix or parts: the one sanitizer of a Path-bound name, none of a resolved one.
SAFE_PARTS = ("name", "stem", "suffix", "parts")

# The methods whose result is a position or a count whatever the receiver carries, and IdentityLines.repeat_of, whose words name the first line's place and never the value handed in.
POSITION_METHODS = ("index", "count", "repeat_of")

# The methods of a mapping or a sequence whose result is made of its items.
ITEMS_OF = ("items", "values", "keys", "get", "pop", "setdefault")

# The methods that dump a record whole into text.
DUMPS = ("model_dump_json", "model_dump", "json", "dict")

# The names of the typing containers, which an annotation reads through collections.abc as well as the builtins.
MAPPINGS = ("Mapping", "MutableMapping")
SEQUENCES = ("Sequence", "MutableSequence", "Iterable", "Iterator", "Collection", "Set")

# The calls that print or write a line, the one that names the place an OS error is said at, and the problem tail of arguments.py, outside the scope: a sink for every argument.
# The helper every refusal raised from a caught exception goes through: the exception in its call is read as a raise's.
HELPER = "refuse"

SINK_CALLS = ("print", "say", "error", "write", "placed_at", "exit_on_problems")

# The keywords of any call that take a line to persist, a reason, an error or a detail: a sink at the line's making.
SINK_KEYWORDS = ("reason", "error", "detail")

# The planted leaks, one per rule: a name, the module to plant in, a function appended to it, with no caller in the scope, and the findings the census must say of it, in order.
PLANTS = [
    (
        "a resolved path handed to the problem tail outside the scope",
        "data/build/cli.py",
        (
            "def planted(problems: list[str], raw: Path) -> None:\n"
            "    exit_on_problems(problems, str(raw.resolve()))\n"
        ),
        ["planted: str(raw.resolve())"],
    ),
    (
        "a resolved path among the problem tail's lines outside the scope",
        "data/build/cli.py",
        (
            "def planted(raw: Path, where: str) -> None:\n"
            "    exit_on_problems([str(raw.resolve())], where)\n"
        ),
        ["planted: [str(raw.resolve())]"],
    ),
    (
        "a Path parameter raised whole",
        "data/build/build.py",
        'def planted(path: Path) -> None:\n    raise TierError(f"{path}: planted")\n',
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a Path parameter raised whole through the helper",
        "data/build/build.py",
        (
            "def planted(path: Path) -> None:\n    try:\n        path.stat()\n"
            '    except OSError:\n        refuse(TierError(f"{path}: planted"))\n'
        ),
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "the tier as given, resolved and printed",
        "data/build/check/readers.py",
        'def planted(root: Path) -> None:\n    print(f"{root.resolve()}: planted")\n',
        [
            "planted: f'{root.resolve()}: planted'",
            "planted: f'{root.resolve()}: planted'",
        ],
    ),
    (
        "a join of the tier as given and a listing path",
        "data/build/check/readers.py",
        (
            "def planted(root: Path, relative: Relative) -> None:\n"
            '    raise LogError(f"{root / relative}: planted")\n'
        ),
        [
            "planted: f'{root / relative}: planted'",
            "planted: f'{root / relative}: planted'",
        ],
    ),
    (
        "a record's model id looped out of a store",
        "data/build/check/embeddings.py",
        (
            "def planted(store: Store) -> None:\n"
            "    for row in store.rows:\n"
            '        print(f"model {row.embed_model}")\n'
        ),
        ["planted: f'model {row.embed_model}'", "planted: f'model {row.embed_model}'"],
    ),
    (
        "a tier file's embedder field",
        "data/build/check/records.py",
        'def planted(declared: TierFile) -> str:\n    return f"{declared.embedder.model}"\n',
        ["planted: f'{declared.embedder.model}'"],
    ),
    (
        "a record's source name through a property",
        "data/build/build.py",
        'def planted(item: Kept) -> None:\n    raise TierError(f"{item.source}: planted")\n',
        ["planted: f'{item.source}: planted'", "planted: f'{item.source}: planted'"],
    ),
    (
        "a session holder handed one level down",
        "data/build/build.py",
        (
            "def planted_where(holder: str) -> None:\n"
            '    raise TierError(f"under {holder}")\n\n\n'
            "def planted(kept: list[Kept]) -> None:\n"
            "    planted_where(kept[0].source)\n"
        ),
        ["planted: kept[0].source"],
    ),
    (
        "a mapping's key looped into a line",
        "data/build/build.py",
        (
            "def planted(report: BuildReport) -> None:\n"
            "    for source in report.sources:\n"
            '        print(f"{source}: planted")\n'
        ),
        ["planted: f'{source}: planted'", "planted: f'{source}: planted'"],
    ),
    (
        "a str.format over a pointer's session",
        "data/build/check/records.py",
        (
            "def planted(record: Trajectory) -> None:\n"
            "    raise LogError('{}: planted'.format(record.session))\n"
        ),
        [
            "planted: '{}: planted'.format(record.session)",
            "planted: '{}: planted'.format(record.session)",
        ],
    ),
    (
        "a record dumped whole",
        "data/build/build.py",
        "def planted(item: Kept) -> None:\n    raise TierError(item.record.model_dump_json())\n",
        ["planted: item.record.model_dump_json()"],
    ),
    (
        "a source id behind a stored reason",
        "data/build/draft/pipeline.py",
        (
            "def planted(session: Session) -> str:\n"
            '    return f"session {session.run.source_id} failed"\n'
        ),
        ["planted: f'session {session.run.source_id} failed'"],
    ),
    (
        "a join over the continuation spec's products",
        "data/build/check/tier_file.py",
        (
            "def planted(declared: TierFile) -> None:\n"
            '    print(", ".join(p.product for p in declared.continuations.prompts.values()))\n'
        ),
        [
            "planted: ', '.join((p.product for p in declared.continuations.prompts.values()))"
        ],
    ),
    (
        "a local pre-bound from a row's model",
        "data/build/embed.py",
        (
            "def planted(row: EmbeddingRow) -> None:\n"
            '    words = f"{row.embed_model}"\n'
            "    raise StoreError(words)\n"
        ),
        ["planted: words", "planted: f'{row.embed_model}'"],
    ),
    (
        "a resolved path's basename raised",
        "data/build/build.py",
        (
            "def planted(out_dir: Path) -> None:\n"
            '    raise TierError(f"{out_dir.resolve().name}: planted")\n'
        ),
        [
            "planted: f'{out_dir.resolve().name}: planted'",
            "planted: f'{out_dir.resolve().name}: planted'",
        ],
    ),
    (
        "a basename off a path made from a resolved one",
        "data/build/draft/writer.py",
        (
            "def planted(out: GivenFile) -> None:\n"
            '    raise ValueError(f"{report_path(out.path).name}: planted")\n'
        ),
        [
            "planted: f'{report_path(out.path).name}: planted'",
            "planted: f'{report_path(out.path).name}: planted'",
        ],
    ),
    (
        "an Arrow type's own text, a struct's field names in it",
        "data/build/embeddings.py",
        (
            "def planted(kind: pa.DataType) -> None:\n"
            '    raise StoreError(f"the vector column is {kind}, not a list")\n'
        ),
        [
            "planted: f'the vector column is {kind}, not a list'",
            "planted: f'the vector column is {kind}, not a list'",
        ],
    ),
    (
        "a source URL's host in a line",
        "data/build/notices.py",
        (
            "def planted(profile: Profile) -> None:\n"
            '    print(f"under {urlsplit(profile.sources[0]).hostname}")\n'
        ),
        [
            "planted: f'under {urlsplit(profile.sources[0]).hostname}'",
            "planted: f'under {urlsplit(profile.sources[0]).hostname}'",
        ],
    ),
    (
        "a stored reason made of the run's source and row",
        "data/build/draft/input.py",
        (
            "def planted(raw: Run) -> RefusedSession:\n"
            "    return RefusedSession(\n"
            "        source_id=raw.source_id,\n"
            '        reason=f"{raw.source}: row {raw.source_id}: outside the contract",\n'
            "    )\n"
        ),
        [
            "planted: f'{raw.source}: row {raw.source_id}: outside the contract'",
            "planted: f'{raw.source}: row {raw.source_id}: outside the contract'",
        ],
    ),
    (
        "a path from a record through a Relative-returning helper",
        "data/build/landing.py",
        (
            "def planted(item: Kept) -> None:\n"
            '    raise ValueError(f"{table_path(item.source, SESSIONS_FILE)}: planted")\n'
        ),
        [
            "planted: f'{table_path(item.source, SESSIONS_FILE)}: planted'",
            "planted: f'{table_path(item.source, SESSIONS_FILE)}: planted'",
        ],
    ),
    (
        "an OS error's filename, its basename through a Path, raised",
        "data/build/draft/run.py",
        (
            "def planted(out: GivenFile) -> None:\n"
            "    try:\n"
            "        out.path.read_bytes()\n"
            "    except OSError as error:\n"
            '        raise ValueError(f"{Path(str(error.filename)).name}: planted") from error\n'
        ),
        [
            "planted: f'{Path(str(error.filename)).name}: planted'",
            "planted: f'{Path(str(error.filename)).name}: planted'",
        ],
    ),
    (
        "an OS error printed whole, its strerror and its filename2 beside it",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    try:\n"
            "        root.stat()\n"
            "    except PermissionError as error:\n"
            '        print(f"{error}: {error.strerror}: {error.filename2}")\n'
        ),
        [
            "planted: f'{error}: {error.strerror}: {error.filename2}'",
            "planted: f'{error}: {error.strerror}: {error.filename2}'",
        ],
    ),
    (
        "an OS error a callback is handed, its filename printed",
        "data/build/listing.py",
        "def planted(error: OSError) -> None:\n    print(error.filename)\n",
        ["planted: error.filename"],
    ),
    (
        "an OS error bound by an except clause over Exception, printed whole",
        "data/build/embeddings.py",
        (
            "def planted(path: Path) -> None:\n"
            "    try:\n"
            "        path.read_bytes()\n"
            "    except Exception as error:\n"
            '        print(f"{error}")\n'
        ),
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a resolved path under a Path annotation, its basename printed",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    resolved: Path = root.resolve()\n"
            "    print(resolved.name)\n"
        ),
        ["planted: resolved.name"],
    ),
    (
        "a resolved path by a name, its basename printed",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    resolved = root.resolve()\n"
            "    print(resolved.name)\n"
        ),
        ["planted: resolved.name"],
    ),
    (
        "a resolved path through a call the census does not know",
        "data/build/draft/run.py",
        "def planted(out: GivenFile) -> None:\n    print(one_line(out.path))\n",
        ["planted: one_line(out.path)"],
    ),
    (
        "a resolved path's basename through os.path",
        "data/build/draft/run.py",
        (
            "def planted(out: GivenFile) -> None:\n"
            "    raise ValueError(os.path.basename(out.path))\n"
        ),
        ["planted: os.path.basename(out.path)"],
    ),
    (
        "a path resolved by os.path.realpath, its basename printed",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    print(Path(os.path.realpath(root)).name)\n"
        ),
        ["planted: Path(os.path.realpath(root)).name"],
    ),
    (
        "a resolved path's basename through a helper of the scope returning text",
        "data/build/draft/run.py",
        (
            "def basename_of(path: Path) -> str:\n"
            "    return path.name\n"
            "\n"
            "\n"
            "def planted(out: GivenFile) -> None:\n"
            "    print(basename_of(out.path))\n"
        ),
        ["planted: basename_of(out.path)"],
    ),
    (
        "an OS error's filename through a helper of the scope, by its annotation",
        "data/build/listing.py",
        (
            "def filename_of(error: OSError) -> str:\n"
            "    return Path(str(error.filename)).name\n"
            "\n"
            "\n"
            "def planted(error: OSError) -> None:\n"
            "    print(filename_of(error))\n"
        ),
        ["planted: filename_of(error)"],
    ),
    (
        "a resolved path's basename as a keyword of a call the census does not know",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    print(shorten(text=root.resolve().name, width=80))\n"
        ),
        ["planted: shorten(text=root.resolve().name, width=80)"],
    ),
    (
        "a resolved path's basename as the least of a sequence",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    print(min(p.resolve().name for p in root.iterdir()))\n"
        ),
        ["planted: min((p.resolve().name for p in root.iterdir()))"],
    ),
    (
        "a resolved path's basename joined after a fixed part by os.path",
        "data/build/draft/run.py",
        (
            "def planted(out: GivenFile) -> None:\n"
            "    print(os.path.join('source', out.path.name))\n"
        ),
        ["planted: os.path.join('source', out.path.name)"],
    ),
    (
        "a resolved path's basename joined onto the tier as given by joinpath",
        "data/build/check/readers.py",
        (
            "def planted(root: Path, out: GivenFile) -> None:\n"
            "    print(root.joinpath(out.path.name))\n"
        ),
        ["planted: root.joinpath(out.path.name)"],
    ),
    (
        "any call outside the table, a resolved path among its keyword values",
        "data/build/draft/run.py",
        "def planted(out: GivenFile) -> None:\n    print(unlisted(1, where=out.path))\n",
        ["planted: unlisted(1, where=out.path)"],
    ),
    (
        "a dict literal's values printed, a resolved path among them",
        "data/build/check/readers.py",
        "def planted(root: Path) -> None:\n    print({'k': root.resolve()})\n",
        ["planted: {'k': root.resolve()}"],
    ),
    (
        "an OS error bound under its module-qualified name",
        "data/build/embeddings.py",
        (
            "def planted(path: Path) -> None:\n"
            "    try:\n"
            "        path.read_bytes()\n"
            "    except builtins.OSError as error:\n"
            '        print(f"{error}")\n'
        ),
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a method of a class of the scope that sinks, called on an instance",
        "data/build/build.py",
        (
            "class Box:\n"
            "    def show(self, path: Path) -> None:\n"
            '        raise TierError(f"{path.name}: planted")\n'
            "\n"
            "\n"
            "def planted(out: GivenFile) -> None:\n"
            "    Box().show(out.path)\n"
        ),
        ["planted: out.path"],
    ),
    (
        "a sinking function handed a starred list",
        "data/build/build.py",
        (
            "def sink_one(path: Path) -> None:\n"
            '    raise TierError(f"{path.name}: planted")\n'
            "\n"
            "\n"
            "def planted(out: GivenFile) -> None:\n"
            "    args = [out.path]\n"
            "    sink_one(*args)\n"
        ),
        ["planted: *args"],
    ),
    (
        "a lambda that prints a resolved path's basename",
        "data/build/check/readers.py",
        (
            "def planted(root: Path) -> None:\n"
            "    show = lambda: print(root.resolve().name)\n"
            "    show()\n"
        ),
        ["planted: root.resolve().name"],
    ),
    (
        "a resolved path two calls deep, sunk by the last",
        "data/build/build.py",
        (
            "def two_deep(path: Path) -> None:\n"
            '    raise TierError(f"{path.name}: planted")\n'
            "\n"
            "\n"
            "def one_deep(path: Path) -> None:\n"
            "    two_deep(path)\n"
            "\n"
            "\n"
            "def planted(out: GivenFile) -> None:\n"
            "    one_deep(out.path)\n"
        ),
        ["planted: out.path"],
    ),
]

# The positions and fixed words a line may carry, one per sanitizer: a name, the module, a function appended to it, which the census must say nothing of.
CONTROLS = [
    (
        "the tier as given",
        "data/build/check/readers.py",
        'def planted(root: Path) -> None:\n    print(f"skipped, {root} is outside")\n',
    ),
    (
        "a listing path, its stem and a line number",
        "data/build/check/readers.py",
        (
            "def planted(relative: Relative, number: int) -> None:\n"
            '    raise LogError(f"{relative}:{number}: {relative.stem} again")\n'
        ),
    ),
    (
        "a listing name through a Relative-returning helper",
        "data/build/tier.py",
        (
            "def planted(source: Listed) -> None:\n"
            '    raise TierError(f"{table_path(source, SESSIONS_FILE)}: planted")\n'
        ),
    ),
    (
        "a session's id and a record's line",
        "data/build/build.py",
        (
            "def planted(item: Kept) -> None:\n"
            '    raise TierError(f"line {item.line}: session {item.session_sha256}")\n'
        ),
    ),
    (
        "a position among the spec's styles",
        "data/build/check/tier_file.py",
        (
            "def planted(declared: TierFile) -> None:\n"
            "    names = [style for style in declared.continuations.prompts]\n"
            '    print(f"style {names.index(names[0]) + 1} of {len(names)}")\n'
        ),
    ),
    (
        "a problem's name and detail, the build's own words",
        "data/build/build.py",
        (
            "def planted(problem: Problem) -> None:\n"
            '    print(f"line {problem.line}: {problem.name}: {problem.detail}")\n'
        ),
    ),
    (
        "a flag's file by the name the operator gave it",
        "data/build/draft/run.py",
        (
            "def planted(out: GivenFile, number: int) -> None:\n"
            '    raise ValueError(f"{out.name}: line {number}: planted")\n'
        ),
    ),
    (
        "a tier file's embedder by its role and a count",
        "data/build/check/records.py",
        (
            "def planted(declared: TierFile, rows: dict[str, int]) -> None:\n"
            "    count = rows.get(declared.embedder.grouped(), 0)\n"
            '    print(f"the tier file\'s embedder with {count} row(s)")\n'
        ),
    ),
    (
        "a placed read, the file by the name the operator gave it",
        "data/build/draft/run.py",
        (
            "def planted(out: GivenFile) -> bytes:\n"
            "    with placed_at(out.name):\n"
            "        return out.path.read_bytes()\n"
        ),
    ),
    (
        "an OS error through the shared renderer, its kind alone",
        "data/build/draft/cli.py",
        (
            "def planted(out: GivenFile) -> None:\n"
            "    try:\n"
            "        out.path.read_bytes()\n"
            "    except OSError as error:\n"
            '        raise SystemExit(f"root draft: {os_words(error)}") from error\n'
        ),
    ),
    (
        "a count over a resolved path's parts",
        "data/build/draft/run.py",
        "def planted(out: GivenFile) -> None:\n    print(len(out.path.parts))\n",
    ),
    (
        "a position from a comprehension keyed by a record's text",
        "data/build/embed.py",
        (
            "def planted(requests: list[EmbedRequest]) -> None:\n"
            "    positions = {request.id: position for position, request in enumerate(requests, 1)}\n"
            "    print(positions.get(requests[0].id))\n"
        ),
    ),
    (
        "git's exit code off an answer the census does not know",
        "data/build/check/ignore.py",
        (
            "def planted(root: Path) -> None:\n"
            "    print(f\"exit {git(root.resolve(), 'status').returncode}\")\n"
        ),
    ),
    (
        "the least of two counts",
        "data/build/check/run.py",
        (
            "def planted(listing: Listing) -> None:\n"
            "    print(min(len(listing.files), 3))\n"
        ),
    ),
    (
        "a string join of listing names after a fixed separator",
        "data/build/check/run.py",
        (
            "def planted(listing: Listing) -> None:\n"
            "    print(', '.join(relative.name for relative in listing.files))\n"
        ),
    ),
    (
        "a record read from a listed file under its class, its figure printed",
        "data/build/check/tables.py",
        (
            "def planted(root: Path, relative: Relative) -> None:\n"
            "    row = validated(loaded_json(read_under(root, relative)), SessionRow)\n"
            '    print(f"session {row.session_sha256}")\n'
        ),
    ),
]

# A kind: a resolved path, a path, text, the tier or a flag as given, the listing's own path, or the three probes a callee's parameter is tainted with to learn whether it reaches a line, which behave as a resolved path, a path and text and outrank all.
type Kind = (
    Literal[
        "probe_resolved",
        "probe_path",
        "probe_text",
        "resolved",
        "path",
        "text",
        "given",
        "relative",
    ]
    | None
)

# A record whose fields the census reads by type: a contracts model, or a dataclass, a NamedTuple or a pydantic model of the scope.
type Record = type[BaseModel] | type

# The probe a parameter is tainted with per kind it may sink: a resolved path, a path, text.
PROBES: tuple[tuple[Kind, Kind], ...] = (
    ("resolved", "probe_resolved"),
    ("path", "probe_path"),
    ("text", "probe_text"),
)

# The kinds that reach a line as a leak, the path-like ones, and every kind from the worst down.
LEAKS = ("probe_resolved", "probe_path", "probe_text", "resolved", "path", "text")
PATHLIKE = ("probe_resolved", "probe_path", "resolved", "path", "given", "relative")
KINDS: tuple[Kind, ...] = (
    "probe_resolved",
    "probe_path",
    "probe_text",
    "resolved",
    "path",
    "text",
    "given",
    "relative",
)

# What a name or an expression is known to hold: a kind, a record of a model, a sequence or a mapping of shapes, or a tuple of them.
type Shape = (
    tuple[Literal["kind"], Kind]
    | tuple[Literal["model"], Record]
    | tuple[Literal["seq"], "Shape"]
    | tuple[Literal["map"], "Shape", "Shape"]
    | tuple[Literal["tuple"], *tuple["Shape", ...]]
    | None
)

RESOLVED: Shape = ("kind", "resolved")
PATH: Shape = ("kind", "path")
TEXT: Shape = ("kind", "text")
GIVEN: Shape = ("kind", "given")
RELATIVE: Shape = ("kind", "relative")

# The types an annotation names outright: the listing's own path, a resolved path, a listed name, any record, a path, text.
NAMED_TYPES: dict[object, Shape] = {
    Relative: RELATIVE,
    Resolved: RESOLVED,
    Listed: None,
    BaseModel: ("model", BaseModel),
    Path: PATH,
    str: TEXT,
    Given: GIVEN,
}

# One function of the scope as a call sees it: its module, its parameters in order, the kinds each parameter sinks, the kinds each parameter carries into a return, and the shape it returns on its own.
type Signature = tuple[
    str, list[str], dict[str, set[Kind]], dict[str, set[Kind]], Shape
]


def modules() -> list[Path]:
    """Every module the census reads whole, in path order: the package's own, the root branch's command module among them."""

    return sorted(PACKAGE.rglob("*.py"))


def module_name(path: Path) -> str:
    """The dotted name of a module of the package by its path."""

    parts = path.relative_to(SOURCE.parent).with_suffix("").parts

    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def is_record(value: object) -> bool:
    """Whether a value is a class the census reads by its fields: a pydantic model, a dataclass or a NamedTuple."""

    return isinstance(value, type) and (
        (issubclass(value, BaseModel) and value is not BaseModel)
        or dataclasses.is_dataclass(value)
        or hasattr(value, "_fields")
    )


def is_contract(record: Record) -> bool:
    """Whether a record is one of the contracts' own, whose methods compute over stored fields, and not a record of the scope under the same name."""

    return record.__module__.startswith(f"{contracts.__name__}.")


# A record's key in the census's maps: its module's name and its own, so a name two modules declare keeps both records.
type RecordKey = tuple[str, str]


def records_in(
    loaded: collections.abc.Iterable[types.ModuleType],
) -> dict[RecordKey, Record]:
    """Every record the modules bind, each under its module's name and its own: a name two modules declare keeps both."""

    return {
        (module.__name__, value.__name__): value
        for module in loaded
        for value in vars(module).values()
        if is_record(value) and value.__module__ == module.__name__
    }


@cache
def record_models() -> dict[RecordKey, type[BaseModel]]:
    """Every pydantic model the record modules bind, by module and name."""

    return {
        key: value
        for key, value in records_in(contracts_modules(RECORD_MODULES)).items()
        if issubclass(value, BaseModel)
    }


@cache
def scope_records() -> dict[RecordKey, Record]:
    """Every record a module of the scope or a record holder binds, by module and name, read by their type hints as the contracts' models are by their fields."""

    loaded = [importlib.import_module(module_name(path)) for path in modules()]
    loaded.extend(RECORD_HOLDERS)

    return records_in(loaded)


@cache
def models() -> dict[RecordKey, Record]:
    """Every record the census knows, the scope's and the contracts', by module and name."""

    return {**scope_records(), **record_models()}


def shared_names(
    records: collections.abc.Mapping[RecordKey, Record],
) -> dict[str, Record]:
    """The records an annotation may name where a module's own globals bind nothing: each name one module alone declares; a name several declare is left out, since each module's globals bind the one it means."""

    by_name: dict[str, list[Record]] = collections.defaultdict(list)
    for (_, name), record in records.items():
        by_name[name].append(record)

    return {name: found[0] for name, found in by_name.items() if len(found) == 1}


@cache
def aliases() -> dict[str, object]:
    """Every module-level name of the record modules that is an annotation: the figures, the ids and the Literals, which a parameter may be annotated with."""

    found: dict[str, object] = {}
    for loaded in contracts_modules(RECORD_MODULES):
        found.update(
            {
                key: value
                for key, value in vars(loaded).items()
                if typing.get_origin(value) in (Annotated, Literal, typing.Union)
            }
        )

    return found


def fields_of(record: Record) -> dict[str, object]:
    """A record's fields by name with their annotations: a model's fields, a dataclass's or a NamedTuple's type hints, and the properties of either by what each returns."""

    found: dict[str, object] = {}
    if issubclass(record, BaseModel):
        found = {
            name: (
                Annotated[(field.annotation, *field.metadata)]
                if field.metadata
                else field.annotation
            )
            for name, field in record.model_fields.items()
        }
    else:
        try:
            found = typing.get_type_hints(record, include_extras=True)
        except NameError, TypeError:
            found = {}

    for name, value in vars(record).items():
        if isinstance(value, property) and value.fget is not None:
            hints = typing.get_type_hints(value.fget, include_extras=True)
            if "return" in hints:
                found[name] = hints["return"]

    return found


def method_return(record: Record, attr: str) -> object | None:
    """What a record's method returns, by its annotation, None for a name that is no method or an unannotated one."""

    method = getattr(record, attr, None)
    if not callable(method) or isinstance(method, type):
        return None

    try:
        return typing.get_type_hints(method).get("return")
    except NameError, TypeError:
        return None


def patterns_in(metadata: tuple[object, ...]) -> set[str]:
    """Every pattern an annotation's metadata constrains it to: a constraint's own, or those inside a Field() given as metadata."""

    found: set[str] = set()
    for meta in metadata:
        pattern = getattr(meta, "pattern", None)
        if isinstance(pattern, str):
            found.add(pattern)
        found.update(patterns_in(tuple(getattr(meta, "metadata", ()))))

    return found


def rules_in(metadata: tuple[object, ...]) -> set[object]:
    """Every validator an annotation's metadata reads the value through: an AfterValidator's own function, or those inside a Field() given as metadata."""

    found: set[object] = set()
    for meta in metadata:
        func = getattr(meta, "func", None)
        if callable(func):
            found.add(func)
        found.update(rules_in(tuple(getattr(meta, "metadata", ()))))

    return found


def figure_pattern(metadata: tuple[object, ...]) -> bool:
    """Whether an annotation's metadata constrains it to a figure's pattern, or reads it through a figure's validator."""

    return bool(patterns_in(metadata) & set(FIGURES)) or bool(
        rules_in(metadata) & set(FIGURE_RULES)
    )


def worse(*kinds: Kind) -> Kind:
    """The stronger of some kinds: a probe over a path over text over the tier as given over the listing's own."""

    return next((kind for kind in KINDS if kind in kinds), None)


def joined(*kinds: Kind) -> Kind:
    """The kind a / join of some kinds makes: a path once any side is a path or the tier as given, else the text a side carries, else the listing's own, else nothing."""

    for probe in ("probe_resolved", "probe_path"):
        if probe in kinds:
            return probe

    if "resolved" in kinds:
        return "resolved"

    if "path" in kinds or "given" in kinds:
        return "path"

    return worse(*kinds)


def kind_of_shape(shape: Shape) -> Kind:
    """The kind a shape carries into a line: its kind, a record or a container of records handed whole is text, a record of a flag as given is given, a container of a kind that kind."""

    if shape is None:
        return None

    if shape[0] == "kind":
        return shape[1]

    if shape[0] == "model":
        return "given" if shape[1].__name__ in GIVEN_RECORDS else "text"

    return worse(*(kind_of_shape(part) for part in shape[1:]))


def carried(shape: Shape) -> Kind:
    """The kind a shape carries into a method the census does not know: its kind, a container's worst, and nothing for a record, which such a method takes whole without making its text."""

    if shape is None or shape[0] == "model":
        return None

    if shape[0] == "kind":
        return shape[1]

    return worse(*(carried(part) for part in shape[1:]))


def worst(*shapes: Shape) -> Shape:
    """The shape a container of some shapes is read as: the first record or container among them, else the worst kind."""

    for shape in shapes:
        if shape is not None and shape[0] != "kind":
            return shape

    kind = worse(*(kind_of_shape(shape) for shape in shapes))

    return ("kind", kind) if kind else None


def container_shape(origin: object, arguments: tuple[object, ...]) -> Shape:
    """What a mapping, a tuple or a sequence annotation holds, by its arguments: a mapping its keys and values, a tuple of fixed length each place, a sequence its worst item."""

    if origin is dict or getattr(origin, "__name__", "") in MAPPINGS:
        if len(arguments) != 2:
            return None

        return ("map", shape_of_type(arguments[0]), shape_of_type(arguments[1]))

    if origin is tuple and Ellipsis not in arguments:
        parts = [shape_of_type(argument) for argument in arguments]
        return ("tuple", *parts) if any(parts) else None

    return ("seq", worst(*(shape_of_type(argument) for argument in arguments)))


def shape_of_type(kind: object) -> Shape:
    """What a value of an annotation holds: Path a path.

    Relative the listing's own; Listed, a figure or a Literal nothing; str text; the refusal's
    Given text as given; an OSError or a class under it a resolved path; a model, generic or not,
    a record; a list or set of X a sequence of X's shape; a dict of K to V a mapping of their
    shapes; a union the worst of its members.
    """

    if kind in NAMED_TYPES:
        return NAMED_TYPES[kind]

    if isinstance(kind, type) and issubclass(kind, OSError):
        return RESOLVED

    origin = typing.get_origin(kind)
    arguments = typing.get_args(kind)
    containers = (list, set, tuple, frozenset, dict)
    shape: Shape = None
    if origin is Annotated:
        base, *metadata = arguments
        shape = None if figure_pattern(tuple(metadata)) else shape_of_type(base)
    elif is_record(kind):
        shape = ("model", kind)
    elif is_record(origin):
        shape = ("model", origin)
    elif origin is Literal or isinstance(kind, type) or not arguments:
        shape = None
    elif origin in containers or getattr(origin, "__name__", "") in (
        *MAPPINGS,
        *SEQUENCES,
    ):
        shape = container_shape(origin, arguments)
    elif "Union" in str(origin) or "UnionType" in str(type(kind)):
        shape = worst(*(shape_of_type(argument) for argument in arguments))

    return shape


def item_of(shape: Shape) -> Shape:
    """What iterating a shape yields: a sequence's item, a mapping's key, a tuple's worst place, a kind itself."""

    if shape is None or shape[0] == "model":
        return None

    if shape[0] in ("seq", "map"):
        return shape[1]

    if shape[0] == "tuple":
        return worst(*shape[1:])

    return shape


def as_given(shape: Shape) -> Shape:
    """A shape with every path in it the tier or a flag as given: a parameter or a field named so holds the operator's own text."""

    if shape is None:
        return None

    if shape[0] == "kind":
        return GIVEN if shape[1] == "path" else shape

    if shape[0] == "model":
        return shape

    return (shape[0], *(as_given(part) for part in shape[1:]))


def without_text(shape: Shape) -> Shape:
    """A shape less its text: a str annotation says nothing about where a value came from, so a parameter or a local annotated str, or a container of str, starts unknown; a path, the listing's own and a record stay."""

    if shape is None or shape == TEXT:
        return None

    if shape[0] in ("seq", "map", "tuple"):
        parts = [without_text(part) for part in shape[1:]]
        return (shape[0], *parts) if any(parts) else None

    return shape


def field_shape(record: Record, attr: str) -> Shape | Literal["unknown"]:
    """What a record's field or method holds, by its own annotation.

    An own word or a flag as given as the tables say, a str field named as a path a path, one
    named as given the tier as given, a method what it returns, a scope record's less its text;
    "unknown" for a name that is neither.
    """

    if record is BaseModel:
        return "unknown"

    shape: Shape | Literal["unknown"] = "unknown"
    fields = fields_of(record)
    returns = method_return(record, attr)
    if (record.__name__, attr) in OWN_WORDS:
        shape = None
    elif (record.__name__, attr) in AS_GIVEN:
        shape = GIVEN
    elif attr in fields:
        shape = shape_of_type(fields[attr])
        if attr in GIVEN_NAMES:
            shape = as_given(shape)
        elif attr in PATH_NAMES and shape == TEXT:
            shape = PATH
    elif returns is not None:
        shape = shape_of_type(returns)
        if not is_contract(record):
            shape = without_text(shape)

    return shape


def holds_text(shape: Shape) -> bool:
    """Whether a field's values are text themselves: a str, a sequence of str, a mapping to str; a record is not, nor a mapping whose keys alone are str, since its keys name its entries."""

    if shape is None or shape[0] == "model":
        return False

    if shape[0] == "kind":
        return shape[1] == "text"

    return holds_text(shape[-1])


@cache
def text_field_names() -> frozenset[str]:
    """The names of the contracts' stored text fields, the taint of an attribute whose root the census does not know: a str field, a container of str, a mapping to str; a property, computed and never stored, is read off a known root alone."""

    names = {
        name
        for model in record_models().values()
        for name, field in model.model_fields.items()
        if holds_text(shape_of_type(field.annotation))
    }

    return frozenset(names - set(PATH_NAMES) - set(GIVEN_NAMES))


@cache
def namespace() -> dict[str, object]:
    """The names every annotation may use when the census reads it, under a module's own globals: the aliases, the records one module alone declares, the listing's two types, Path, the typing names and the builtin exceptions.

    The builtin exceptions so an annotation over an OS error reads through; a record two modules
    declare is each module's own, by its globals.
    """

    exceptions = {
        name: value
        for name, value in vars(builtins).items()
        if isinstance(value, type) and issubclass(value, BaseException)
    }

    return {
        **exceptions,
        **aliases(),
        **shared_names(models()),
        Relative.__name__: Relative,
        Listed.__name__: Listed,
        "Path": Path,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "bytes": bytes,
        "object": object,
        "list": list,
        "dict": dict,
        "set": set,
        "frozenset": frozenset,
        "tuple": tuple,
        "Sequence": collections.abc.Sequence,
        "Mapping": collections.abc.Mapping,
        "Iterable": collections.abc.Iterable,
        "Iterator": collections.abc.Iterator,
        "Collection": collections.abc.Collection,
        "Literal": Literal,
    }


class Unknown:
    """A name an annotation uses that the census does not know: any subscript, attribute or union of it is itself."""

    def __getitem__(self, item: object) -> Unknown:
        return self

    def __getattr__(self, item: str) -> Unknown:
        return self

    def __or__(self, other: object) -> Unknown:
        return self

    def __ror__(self, other: object) -> Unknown:
        return self


class Names(dict[str, object]):
    """The annotation namespace with every unknown name an Unknown."""

    def __missing__(self, key: str) -> object:
        return Unknown()


def names_of(module: str) -> Names:
    """The namespace a module's annotations are read in: the shared names under the module's own globals, so a name two modules bind apart reads as each means it; the shared names alone for a source that is no module of the tree."""

    path = SOURCE / module
    if not path.is_file():
        return Names(namespace())

    loaded = importlib.import_module(module_name(path))

    return Names({**namespace(), **vars(loaded)})


def shape_of_annotation(
    annotation: ast.expr | None, names: Names, name: str = ""
) -> Shape:
    """What a parameter or a variable annotated so holds, read through the record modules' own types in `names`, its text dropped.

    A path where the annotation names Path among things the census does not know, nothing for
    the rest; a name among GIVEN_NAMES holds its paths as given.
    """

    if annotation is None:
        return None

    text = ast.unparse(annotation)
    if text in FOREIGN_TEXT:
        return TEXT

    try:
        kind = eval(text, {"__builtins__": builtins}, names)
    except Exception:  # noqa: BLE001
        kind = Unknown()

    if isinstance(kind, Unknown):
        shape = PATH if "Path" in text else None
    else:
        shape = without_text(shape_of_type(kind))

    return as_given(shape) if name in GIVEN_NAMES else shape


def inner_parts(node: ast.AST) -> list[ast.expr]:
    """The expressions a container expression is made of: an f-string's interpolations, a literal's items, a dictionary literal's keys and values, a conditional's branches, a boolean's operands, a comprehension's made parts; none for a leaf."""

    parts: list[ast.expr] = []
    if isinstance(node, ast.JoinedStr):
        parts = [
            part.value for part in node.values if isinstance(part, ast.FormattedValue)
        ]
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        parts = list(node.elts)
    elif isinstance(node, ast.BoolOp):
        parts = list(node.values)
    elif isinstance(node, ast.Dict):
        parts = [*(key for key in node.keys if key is not None), *node.values]
    elif isinstance(node, ast.IfExp):
        parts = [node.body, node.orelse]
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]

    return parts


def names_a_folder(node: ast.expr) -> bool:
    """Whether an expression steps to a folder, .parent or an item of .parents, so that its .name is a folder's name."""

    if isinstance(node, ast.Subscript):
        return names_a_folder(node.value)

    return isinstance(node, ast.Attribute) and node.attr in FOLDER_PARTS


def as_kind(kind: Kind) -> Shape:
    """A kind as a shape, nothing for none."""

    return ("kind", kind) if kind else None


def part_of(root: Kind, attr: str, value: ast.expr) -> Kind:
    """What a Path part off a path-like kind carries.

    Off a resolved path every part the resolved path; a resolver a resolved path, a folder step a
    path off the tier as given and the kind itself off the rest, a part of the same kind the kind,
    which the caller joins with the arguments of a joinpath or a with_name, a safe part nothing
    but off a folder step of a path, anything else nothing.
    """

    part: Kind = None
    if root in ("resolved", "probe_resolved"):
        part = root
    elif attr in RESOLVERS:
        part = "resolved"
    elif attr in FOLDER_PARTS:
        part = "path" if root == "given" else root
    elif attr in SAME_KIND_PARTS:
        part = root
    elif attr in SAFE_PARTS and root not in ("given", "relative"):
        part = root if names_a_folder(value) else None

    return part


class Scope:
    """What the census knows while it reads one function: the shapes its names hold, the signatures of the whole scope's functions, and the namespace the module's annotations are read in."""

    def __init__(
        self,
        shapes: dict[str, Shape],
        signatures: dict[str, list[Signature]],
        names: Names,
        module: str = "",
    ) -> None:
        self.shapes = shapes
        self.signatures = signatures
        self.names = names
        self.module = module
        self.by_name = True

    def kind_of(self, node: ast.AST) -> Kind:
        """The kind an expression carries into a line."""

        return kind_of_shape(self.shape_of(node))

    def returned_by(self, name: str) -> Shape | Literal["unknown"]:
        """What a call by `name` to a function of the scope returns on its own, "unknown" for a name no function of the scope has."""

        entries = callees_of(self.signatures, self.module, name)
        if not entries:
            return "unknown"

        return worst(*(entry[4] for entry in entries))

    def carried_back(self, name: str, node: ast.Call) -> Kind:
        """The kind a call to a function of the scope carries back from its arguments: the worst of those handed to a parameter the function returns for that kind."""

        kinds: list[Kind] = []
        for entry in callees_of(self.signatures, self.module, name):
            for parameter, argument in handed_arguments(node, entry[1]):
                kind = self.kind_of(argument)
                returning = entry[3].get(parameter, set())
                if kind is not None and leaks_into(base_kind(kind), returning):
                    kinds.append(kind)

        return worse(*kinds)

    def shape_of_known_call(
        self, name: str, node: ast.Call, over: Shape
    ) -> Shape | Literal["unknown"]:
        """What a call by a name the census knows holds, "unknown" for any other name: what KNOWN_CALLS says it returns, each row's words one rule here, and a record's class the record."""

        record = self.names.get(name)
        returns = KNOWN_CALLS.get(name)
        nothing = (
            "a listed name",
            "a count, a truth or a figure",
            "fixed words or positions of a renderer",
        )
        shape: Shape | Literal["unknown"] = "unknown"
        if returns == "a path, resolved over a resolved argument":
            shape = as_kind(joined("path", kind_of_shape(over)))
            if kind_of_shape(over) == "given":
                shape = GIVEN
        elif returns == "a resolved path":
            shape = RESOLVED
        elif returns == "the listing's own path":
            shape = RELATIVE
        elif returns == "text of its arguments":
            shape = as_kind(kind_of_shape(over))
        elif returns in nothing:
            shape = None
        elif is_record(record):
            shape = ("model", record)
        elif returns == "its first argument's own shape" and node.args:
            shape = self.shape_of(node.args[0])

        return shape

    def items_of(self, receiver: Shape, method: str) -> Shape:
        """What a mapping's items(), values(), keys(), get(), pop() or setdefault() yield, read off the mapping's shape; a sequence's get or pop its item; a kind itself."""

        if receiver is None or receiver[0] in ("kind", "model", "tuple"):
            return receiver

        if receiver[0] == "seq":
            return receiver[1] if method in ("get", "pop") else receiver

        keys, values = receiver[1], receiver[2]
        if method == "items":
            return ("seq", ("tuple", keys, values))

        if method == "keys":
            return ("seq", keys)

        return ("seq", values) if method == "values" else values

    def shape_of_name_call(self, node: ast.Call, over: Shape) -> Shape:
        """What a call by a bare name holds: a name the census knows its shape; a call handed a record's class that record, read from a document.

        A function of the scope what it returns on its own and what its arguments carry back,
        one returning the listing's own or a path carrying its arguments' kinds; any other call
        the worst kind of its arguments, keyword values among them.
        """

        name = node.func.id if isinstance(node.func, ast.Name) else ""
        known = self.shape_of_known_call(name, node, over)
        if known != "unknown":
            return known

        validated_as = [
            self.names.get(argument.id)
            for argument in node.args
            if isinstance(argument, ast.Name) and is_record(self.names.get(argument.id))
        ]
        if validated_as:
            return ("model", validated_as[0])

        returned = self.returned_by(name)
        if returned == "unknown":
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            kinds = (carried(self.shape_of(argument)) for argument in arguments)
            return as_kind(worse(*kinds))

        if returned == RELATIVE:
            return as_kind(joined("relative", kind_of_shape(over)))

        if returned == PATH:
            return as_kind(joined("path", kind_of_shape(over)))

        return worst(returned, as_kind(self.carried_back(name, node)))

    def shape_of_join(self, node: ast.Call, receiver: Shape) -> Shape:
        """What a join holds: os.path's the joined kind of every argument, as a Path's / does; a string's what iterating its argument yields and the separator's kind."""

        func = node.func
        value = func.value if isinstance(func, ast.Attribute) else func
        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        if ast.unparse(value) in PATH_MODULES:
            return as_kind(joined(*(self.kind_of(argument) for argument in arguments)))

        if not node.args:
            return None

        element = kind_of_shape(item_of(self.shape_of(node.args[0])))

        return as_kind(worse(carried(receiver), element))

    def shape_of_path_method(
        self, kind: Kind, attr: str, value: ast.expr, over: Shape
    ) -> Shape:
        """What a method of a path-like kind holds: a part its part, one of the same kind joined with the arguments, content, a handle, a stat or a truth nothing, any other the worse of the receiver and the arguments."""

        parts = (*RESOLVERS, *FOLDER_PARTS, *SAME_KIND_PARTS, *SAFE_PARTS)
        if attr in parts:
            part = part_of(kind, attr, value)
            if attr in SAME_KIND_PARTS:
                part = joined(part, kind_of_shape(over))

            return as_kind(part)

        if attr in CONTENT_METHODS:
            return None

        return as_kind(worse(kind, kind_of_shape(over)))

    def shape_of_method_call(self, node: ast.Call, over: Shape) -> Shape:
        """What a method call holds: a mapping's or a sequence's item methods its items.

        A position method nothing; a resolving call on a module a resolved path; a record
        class validating a document that record; a join as shape_of_join has it; a method of a
        path-like kind as shape_of_path_method has it; a record's dump text, its annotated
        method what it returns, its other methods what their arguments carry; any other method
        the worst kind of its receiver and its arguments.
        """

        func = node.func
        value = func.value if isinstance(func, ast.Attribute) else func
        receiver = self.shape_of(value) if isinstance(func, ast.Attribute) else None
        attr = func.attr if isinstance(func, ast.Attribute) else ""
        pathlike = receiver is not None and receiver[0] == "kind"
        pathlike = pathlike and receiver is not None and receiver[1] in PATHLIKE
        record = (
            receiver[1] if receiver is not None and receiver[0] == "model" else None
        )
        validated_as = self.names.get(value.id) if isinstance(value, ast.Name) else None
        shape: Shape = None
        if attr in ITEMS_OF:
            shape = self.items_of(receiver, attr)
        elif attr in POSITION_METHODS:
            shape = None
        elif attr in RESOLVING_CALLS or (receiver is None and attr in RESOLVERS):
            shape = RESOLVED
        elif attr.startswith("model_validate") and is_record(validated_as):
            shape = ("model", validated_as)
        elif attr == "join":
            shape = self.shape_of_join(node, receiver)
        elif pathlike and receiver is not None:
            shape = self.shape_of_path_method(receiver[1], attr, value, over)
        elif record is not None and attr in DUMPS:
            shape = TEXT
        elif record is not None and field_shape(record, attr) != "unknown":
            shape = field_shape(record, attr)
        elif record is not None:
            shape = as_kind(carried(over))
        else:
            shape = as_kind(worse(carried(receiver), carried(over)))

        return shape

    def shape_of_call(self, node: ast.Call) -> Shape:
        """What a call's result holds, by the name called or the method."""

        arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
        over = worst(*(self.shape_of(argument) for argument in arguments))
        if isinstance(node.func, ast.Name):
            return self.shape_of_name_call(node, over)

        if isinstance(node.func, ast.Attribute):
            return self.shape_of_method_call(node, over)

        return None

    def shape_of_attribute(self, node: ast.Attribute) -> Shape:
        """What an attribute holds: a count by its name nothing; off a known record its field's own shape.

        Off the tier as given its `given`, the flag's text, as given too; off a path-like kind
        its part; off an unknown root a name among GIVEN_NAMES the tier as given, a path name a
        path, a resolver a path and a text name text; off text or a container nothing.
        """

        if node.attr in COUNT_PARTS:
            return None

        root = self.shape_of(node.value)
        if root is not None and root[0] == "model":
            found = field_shape(root[1], node.attr)
            if found != "unknown":
                return found

            root = None

        shape: Shape = None
        if root == GIVEN and node.attr == "given":
            shape = GIVEN
        elif root is not None and root[0] == "kind" and root[1] in PATHLIKE:
            shape = as_kind(part_of(root[1], node.attr, node.value))
        elif root == TEXT:
            shape = TEXT
        elif root is None and self.by_name:
            if node.attr in GIVEN_NAMES:
                shape = GIVEN
            elif node.attr in RESOLVERS:
                shape = RESOLVED
            elif node.attr in PATH_NAMES:
                shape = PATH
            elif node.attr in text_field_names():
                shape = TEXT

        return shape

    def shape_of(self, node: ast.AST) -> Shape:
        """What an expression holds, by the taint in the module docstring."""

        if isinstance(node, ast.Name):
            return self.shapes.get(node.id)

        if isinstance(node, ast.Attribute):
            return self.shape_of_attribute(node)

        if isinstance(node, ast.Call):
            return self.shape_of_call(node)

        if isinstance(node, ast.Starred):
            return self.shape_of(node.value)

        return self.shape_of_compound(node)

    def shape_of_literal(self, node: ast.AST) -> Shape | Literal["unknown"]:
        """What a dict literal or a comprehension holds: a dict literal a mapping of its keys and values, a dict comprehension a mapping of what it makes, a list, set or generator comprehension a sequence of it; "unknown" for any other node."""

        if isinstance(node, ast.Dict):
            keys = worst(*(self.shape_of(key) for key in node.keys if key is not None))
            values = worst(*(self.shape_of(value) for value in node.values))
            return ("map", keys, values) if keys or values else None

        if isinstance(node, ast.DictComp):
            return ("map", self.shape_of(node.key), self.shape_of(node.value))

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            item = self.shape_of(node.elt)
            return ("seq", item) if item is not None else None

        return "unknown"

    def shape_of_compound(self, node: ast.AST) -> Shape:
        """What a subscript, a joined expression, a container or a comprehension holds.

        A dict literal or a comprehension as shape_of_literal has it; a sequence's or a
        mapping's item, a tuple's worst place, a kind's own slice, a / join's joined kind, the
        worse kind of two concatenated, a container's worst part, a tuple a sequence of it.
        """

        literal = self.shape_of_literal(node)
        if literal != "unknown":
            return literal

        shape: Shape = None
        if isinstance(node, ast.Subscript):
            root = self.shape_of(node.value)
            if root is not None and root[0] in ("seq", "map"):
                shape = root[-1]
            elif root is not None and root[0] == "tuple":
                shape = worst(*root[1:])
            elif root is not None and root[0] != "model":
                shape = root
        elif isinstance(node, ast.BinOp):
            left, right = self.kind_of(node.left), self.kind_of(node.right)
            if isinstance(node.op, ast.Div):
                shape = as_kind(joined(left, right))
            elif isinstance(node.op, (ast.Add, ast.Mod)):
                shape = as_kind(worse(left, right))
        else:
            parts = [
                item_of(self.shape_of(part.value))
                if isinstance(part, ast.Starred)
                else self.shape_of(part)
                for part in inner_parts(node)
            ]
            shape = worst(*parts)
            if isinstance(node, ast.Tuple) and any(parts):
                shape = ("tuple", *parts)
            elif isinstance(node, ast.List) and shape is not None:
                shape = ("seq", shape)

        return shape


def iterated(iterable: ast.expr, scope: Scope) -> Shape:
    """What a loop over `iterable` binds its target to: the iterable's item, through sorted, list and their kind; enumerate pairs a position with the item, zip the items of each."""

    if isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name):
        name = iterable.func.id
        if name == "enumerate" and iterable.args:
            return ("tuple", None, item_of(scope.shape_of(iterable.args[0])))

        if name == "zip" and iterable.args:
            items = [item_of(scope.shape_of(argument)) for argument in iterable.args]
            return ("tuple", *items)

        if name in PASS_THROUGH and iterable.args:
            return item_of(scope.shape_of(iterable.args[0]))

    return item_of(scope.shape_of(iterable))


def names_in(target: ast.AST) -> set[str]:
    """Every name a target binds: a name, a tuple's or list's names, a starred one's; none for a store into a subscript or an attribute."""

    if isinstance(target, ast.Name):
        return {target.id}

    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return names_in(target.value)

    return set()


def bindings(target: ast.AST, shape: Shape) -> dict[str, Shape]:
    """What a target binds from a shape: a tuple's places to a target of as many names, a sequence's item to each name of a longer one, the shape itself to a name."""

    if isinstance(target, (ast.Tuple, ast.List)):
        if (
            shape is not None
            and shape[0] == "tuple"
            and len(target.elts) == len(shape) - 1
        ):
            found: dict[str, Shape] = {}
            for element, part in zip(target.elts, shape[1:], strict=True):
                found.update(bindings(element, part))
            return found

        each = item_of(shape) if shape is not None and shape[0] == "seq" else shape
        return {name: each for item in target.elts for name in names_in(item)}

    if isinstance(target, ast.Starred):
        return bindings(target.value, shape)

    return {target.id: shape} if isinstance(target, ast.Name) else {}


def own_nodes(statements: list[ast.stmt]) -> list[ast.AST]:
    """Every node of `statements` in source order, short of nested functions, classes and lambdas, which bind their own names."""

    found: list[ast.AST] = []
    pending: collections.deque[ast.AST] = collections.deque(statements)
    while pending:
        node = pending.popleft()
        found.append(node)
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue

        pending.extend(ast.iter_child_nodes(node))

    return found


def stronger(new: Shape, old: Shape) -> bool:
    """Whether a binding adds knowledge: a shape where there was none, or a worse kind."""

    if new is None:
        return False

    if old is None:
        return True

    return old[0] == "kind" and new[0] == "kind" and worse(new[1], old[1]) != old[1]


def matched_record(pattern: ast.pattern, names: Names) -> Record | None:
    """The record a class pattern matches, None for any other pattern or a class the census does not know."""

    if not isinstance(pattern, ast.MatchClass):
        return None

    found = names.get(ast.unparse(pattern.cls))

    return found if is_record(found) else None


def bound_by_match(node: ast.AST, names: Names) -> dict[str, Shape]:
    """What a match pattern binds: a name over a class pattern the record, a keyword pattern's name the record's field."""

    found: dict[str, Shape] = {}
    if isinstance(node, ast.MatchAs) and node.name is not None:
        record = matched_record(node.pattern, names) if node.pattern else None
        if record is not None:
            found[node.name] = ("model", record)

    if isinstance(node, ast.MatchClass):
        record = matched_record(node, names)
        for attr, pattern in zip(node.kwd_attrs, node.kwd_patterns, strict=True):
            if record is None or not isinstance(pattern, ast.MatchAs):
                continue

            if pattern.pattern is None and pattern.name is not None:
                shape = field_shape(record, attr)
                found[pattern.name] = None if shape == "unknown" else shape

    return found


def catches_an_os_error(caught: ast.expr | None, names: Names) -> bool:
    """Whether an except clause catches an OS error: OSError, a class under it, or one above it, Exception or BaseException, named bare, qualified by a module, or among a tuple, read through the module's names and the builtins."""

    if caught is None:
        return False

    if isinstance(caught, ast.Tuple):
        return any(catches_an_os_error(item, names) for item in caught.elts)

    text = ast.unparse(caught)
    found = names.get(text, getattr(builtins, text.rsplit(".", 1)[-1], None))
    if "." in text and text.split(".", 1)[0] in names:
        try:
            found = eval(text, {"__builtins__": builtins}, dict(names))
        except Exception:  # noqa: BLE001
            found = None

    if not isinstance(found, type):
        return False

    return issubclass(found, OSError) or issubclass(OSError, found)


def bound_by(node: ast.AST, scope: Scope) -> dict[str, Shape]:
    """What one statement binds: an annotated or plain assignment, the stronger of its annotation and its value, a walrus, a loop or a comprehension target, a with item, a match pattern, an except clause's OS error as a resolved path."""

    found: dict[str, Shape] = {}
    if isinstance(node, (ast.MatchAs, ast.MatchClass)):
        found = bound_by_match(node, scope.names)
    elif isinstance(node, ast.ExceptHandler):
        if node.name and catches_an_os_error(node.type, scope.names):
            found = {node.name: RESOLVED}
    elif isinstance(node, ast.AnnAssign):
        name = node.target.id if isinstance(node.target, ast.Name) else ""
        shape = shape_of_annotation(node.annotation, scope.names, name)
        valued = scope.shape_of(node.value) if node.value is not None else None
        found = bindings(node.target, valued if stronger(valued, shape) else shape)
    elif isinstance(node, ast.Assign):
        shape = scope.shape_of(node.value)
        for target in node.targets:
            found.update(bindings(target, shape))
    elif isinstance(node, ast.NamedExpr):
        found = bindings(node.target, scope.shape_of(node.value))
    elif isinstance(node, (ast.For, ast.comprehension)):
        found = bindings(node.target, iterated(node.iter, scope))
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        found = bindings(node.optional_vars, scope.shape_of(node.context_expr))

    return found


def bound_in(
    statements: list[ast.stmt], seed: dict[str, Shape], scope: Scope
) -> dict[str, Shape]:
    """The shapes the names of `statements` hold, from `seed` to a fixpoint: assigned from, annotated as, looped over or entered with something; the known types first, then the names, so a root the first pass settles is never read by its field names."""

    shapes = dict(seed)
    scope.shapes = shapes
    for by_name in (False, True):
        scope.by_name = by_name
        grown = True
        while grown:
            grown = False
            for node in own_nodes(statements):
                for name, shape in bound_by(node, scope).items():
                    if stronger(shape, shapes.get(name)):
                        shapes[name] = shape
                        grown = True

    return shapes


def parameters_of(function: ast.FunctionDef) -> list[ast.arg]:
    """A function's parameters in order, the *args among them."""

    arguments = function.args
    parameters = [*arguments.posonlyargs, *arguments.args]
    if arguments.vararg is not None:
        parameters.append(arguments.vararg)
    parameters.extend(arguments.kwonlyargs)

    return parameters


def function_seed(
    function: ast.FunctionDef,
    enclosing: dict[str, Shape],
    names: Names,
    owner: Record | None = None,
) -> dict[str, Shape]:
    """The shapes in force at a function's start: its enclosing scope's, each parameter what its annotation says, nothing for one unannotated, and a method's self its owner when that is a record."""

    seed = dict(enclosing)
    parameters = parameters_of(function)
    for parameter in parameters:
        seed.pop(parameter.arg, None)
        shape = shape_of_annotation(parameter.annotation, names, parameter.arg)
        if shape is not None:
            seed[parameter.arg] = shape

    if owner is not None and parameters and parameters[0].arg == "self":
        seed["self"] = ("model", owner)

    return seed


def sink_arguments(node: ast.Call) -> list[ast.expr]:
    """The arguments a call sinks: all of them for print, say, an error() and a write to stderr or stdout, a reason, error or detail keyword of any call, none else."""

    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    if name not in SINK_CALLS:
        return [
            keyword.value for keyword in node.keywords if keyword.arg in SINK_KEYWORDS
        ]

    if name == "write" and not (
        isinstance(func, ast.Attribute)
        and ast.unparse(func.value) in ("sys.stderr", "sys.stdout", "stderr", "stdout")
    ):
        return []

    return [*node.args, *(keyword.value for keyword in node.keywords)]


def refused_exception(node: ast.Call) -> ast.expr | None:
    """The exception a call of the helper raises, read as a raise's; None for any other call."""

    if isinstance(node.func, ast.Name) and node.func.id == HELPER and node.args:
        return node.args[0]

    return None


def exception_arguments(exception: ast.expr) -> list[ast.expr]:
    """What a raise exposes: a call's arguments; a name raised again nothing, since the raise that made the exception was the sink and an OS error raised again is said by the except that catches it; any other expression itself."""

    if isinstance(exception, ast.Call):
        return [*exception.args, *(keyword.value for keyword in exception.keywords)]

    if isinstance(exception, ast.Name):
        return []

    return [exception]


def exposed_in(statements: list[ast.stmt], strings: bool) -> list[ast.expr]:
    """The expressions some statements expose to a line, a lambda's body among them: a raise's arguments, a sink call's arguments and, when `strings` says so, every f-string and str.format."""

    exposed: list[ast.expr] = []
    for node in own_nodes(statements):
        if isinstance(node, ast.Lambda):
            exposed.extend(exposed_in([ast.Expr(node.body)], strings))
        elif isinstance(node, ast.Raise) and node.exc is not None:
            exposed.extend(exception_arguments(node.exc))
        elif isinstance(node, ast.Call):
            raised = refused_exception(node)
            if raised is not None:
                exposed.extend(exception_arguments(raised))
            exposed.extend(sink_arguments(node))
            formats = (
                isinstance(node.func, ast.Attribute) and node.func.attr == "format"
            )
            if strings and formats:
                exposed.append(node)
        elif isinstance(node, ast.JoinedStr) and strings:
            exposed.append(node)

    return exposed


def builds_content(module: str, function: str) -> bool:
    """Whether the function assembles a request's text or id, whose f-strings are no sinks."""

    if module not in CONTENT_BUILDERS:
        return False

    builders = CONTENT_BUILDERS[module]

    return builders is None or function in builders


def base_kind(kind: Kind) -> Kind:
    """The kind a probe stands for; any other kind itself."""

    return next((plain for plain, probe in PROBES if probe == kind), kind)


def callees_of(
    signatures: dict[str, list[Signature]], module: str, name: str
) -> list[Signature]:
    """The functions a call by `name` may reach: the module's own when it defines one, else every function of the scope under that name."""

    own = [entry for entry in signatures.get(name, []) if entry[0] == module]

    return own or signatures.get(name, [])


def reached_by(
    call: ast.Call, signatures: dict[str, list[Signature]], module: str
) -> list[tuple[list[str], Signature]]:
    """The functions a call may reach with the parameters its arguments land in: a bare name's callees whole, a method's every method of the scope under that name, less its self or cls, whatever instance it is called on."""

    func = call.func
    if isinstance(func, ast.Name):
        return [(entry[1], entry) for entry in callees_of(signatures, module, func.id)]

    if not isinstance(func, ast.Attribute):
        return []

    return [
        (entry[1][1:], entry)
        for entry in signatures.get(func.attr, [])
        if entry[1][:1] in (["self"], ["cls"])
    ]


def returns_in(statements: list[ast.stmt]) -> list[ast.expr]:
    """The expressions some statements return, short of nested functions' own."""

    return [
        node.value
        for node in own_nodes(statements)
        if isinstance(node, ast.Return) and node.value is not None
    ]


def leaks_into(kind: Kind, sunk: set[Kind]) -> bool:
    """Whether an argument of `kind` leaks through a parameter that sinks the kinds `sunk`: a resolved path where a resolved path or a path is sunk, a path or text where its own kind is."""

    if kind == "resolved":
        return bool(sunk & {"resolved", "path"})

    return kind in sunk


def handed_arguments(
    call: ast.Call, parameters: list[str]
) -> list[tuple[str, ast.expr]]:
    """The arguments of a call by the parameter each lands in, positionally then by keyword; a *args lands in every parameter from its position on and a **kwargs in every parameter, since either may reach any of them."""

    handed: list[tuple[str, ast.expr]] = []
    for position, argument in enumerate(call.args):
        if isinstance(argument, ast.Starred):
            handed.extend((parameter, argument) for parameter in parameters[position:])
            break

        if position < len(parameters):
            handed.append((parameters[position], argument))

    for keyword in call.keywords:
        if keyword.arg is None:
            handed.extend((parameter, keyword.value) for parameter in parameters)
        else:
            handed.append((keyword.arg, keyword.value))

    return handed


def handed_on(statements: list[ast.stmt], scope: Scope, probe: Kind) -> bool:
    """Whether some statements, a lambda's body among them, hand an expression carrying `probe` to a parameter of a function or a method of the scope that sinks the probe's kind: a chain of calls sinks what its last link does."""

    for node in own_nodes(statements):
        if isinstance(node, ast.Lambda) and handed_on(
            [ast.Expr(node.body)], scope, probe
        ):
            return True

        if not isinstance(node, ast.Call):
            continue

        for parameters, entry in reached_by(node, scope.signatures, scope.module):
            for parameter, argument in handed_arguments(node, parameters):
                sunk = entry[2].get(parameter, set())
                if scope.kind_of(argument) == probe and leaks_into(
                    base_kind(probe), sunk
                ):
                    return True

    return False


def returned_shape(
    function: ast.FunctionDef, names: Names, scope: Scope, returns: list[ast.expr]
) -> Shape:
    """What a function returns on its own: a return annotation naming a count, a truth, a figure or nothing is trusted and returns nothing.

    Under any other annotation, text among them, the return expressions are read under the
    parameters' annotations, and the worse of the annotation and the expressions is returned.
    """

    annotation = function.returns
    if annotation is not None:
        text = ast.unparse(annotation)
        try:
            kind = eval(text, {"__builtins__": builtins}, names)
        except Exception:  # noqa: BLE001
            kind = Unknown()

        if not isinstance(kind, Unknown) and shape_of_type(kind) is None:
            return None

    annotated = shape_of_annotation(annotation, names)

    return worst(annotated, *(scope.shape_of(expression) for expression in returns))


def flows_of(
    function: ast.FunctionDef,
    signatures: dict[str, list[Signature]],
    names: Names,
    module: str,
    strings: bool,
) -> tuple[dict[str, set[Kind]], dict[str, set[Kind]], Shape]:
    """Per parameter the kinds a function sinks and the kinds it carries into a return, and the shape it returns on its own.

    Each parameter is tainted alone with a probe, as a resolved path, a path and text in turn,
    and found to carry the probe into an exposed expression of the body or to a callee's
    parameter that sinks the kind, or into a return; one annotated as a record or a container
    of records, which the census reads by type, is never probed. The shape returned on its own
    is the return annotation's or what the return expressions carry under the annotations alone.
    """

    sunk: dict[str, set[Kind]] = {}
    returning: dict[str, set[Kind]] = {}
    exposed = exposed_in(function.body, strings)
    returns = returns_in(function.body)
    for parameter in parameters_of(function):
        annotated = shape_of_annotation(parameter.annotation, names, parameter.arg)
        if annotated is not None and annotated[0] != "kind":
            continue

        for kind, probe in PROBES:
            scope = Scope({}, signatures, names, module)
            bound_in(function.body, {parameter.arg: ("kind", probe)}, scope)
            if any(
                scope.kind_of(expression) == probe for expression in exposed
            ) or handed_on(function.body, scope, probe):
                sunk.setdefault(parameter.arg, set()).add(kind)
            if any(scope.kind_of(expression) == probe for expression in returns):
                returning.setdefault(parameter.arg, set()).add(kind)

    scope = Scope({}, signatures, names, module)
    bound_in(function.body, function_seed(function, {}, names), scope)
    returned = returned_shape(function, names, scope, returns)

    return sunk, returning, returned


def functions_in(tree: ast.Module) -> list[ast.FunctionDef]:
    """Every function of a module, nested ones and methods included."""

    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]


class Reading:
    """One module read under the whole scope's knowledge: its findings, each `function: expression`."""

    def __init__(
        self, scope: Scope, signatures: dict[str, list[Signature]], module: str
    ) -> None:
        self.scope = scope
        self.signatures = signatures
        self.module = module
        self.found: list[str] = []

    def note(self, where: str, node: ast.AST) -> None:
        """Keep a finding when an expression carries a leak into a line."""

        if self.scope.kind_of(node) in LEAKS:
            self.found.append(f"{where}: {ast.unparse(node)}")

    def read_call(self, where: str, node: ast.Call, strings: bool) -> None:
        """A call's sinks: its sunk arguments, a dump of the command's report in a report printer excepted, a str.format over a tainted name, and an argument handed to a parameter its callee sinks for that argument's kind.

        The callee is a function or a method of the scope, a method by its name on any instance.
        """

        reports = where in REPORT_PRINTERS.get(self.module, ())
        for argument in sink_arguments(node):
            dumped = isinstance(argument, ast.Call) and (
                isinstance(argument.func, ast.Attribute) and argument.func.attr in DUMPS
            )
            if not (reports and dumped):
                self.note(where, argument)

        func = node.func
        if strings and isinstance(func, ast.Attribute) and func.attr == "format":
            self.note(where, node)

        for parameters, entry in reached_by(node, self.signatures, self.module):
            for parameter, argument in handed_arguments(node, parameters):
                sunk = entry[2].get(parameter, set())
                if leaks_into(self.scope.kind_of(argument), sunk):
                    self.found.append(f"{where}: {ast.unparse(argument)}")
                    break

    def read_statements(self, where: str, statements: list[ast.stmt]) -> None:
        """Every sink of some statements under the shapes in force: raises, sink calls, f-strings, formats and handed arguments, a lambda's body read where it is written; the f-strings and formats of a content builder are no sinks."""

        strings = not builds_content(self.module, where)
        for node in own_nodes(statements):
            if isinstance(node, ast.Raise) and node.exc is not None:
                for argument in exception_arguments(node.exc):
                    self.note(where, argument)
            elif isinstance(node, ast.Call):
                raised = refused_exception(node)
                if raised is not None:
                    for argument in exception_arguments(raised):
                        self.note(where, argument)
                self.read_call(where, node, strings)
            elif isinstance(node, ast.JoinedStr) and strings:
                self.note(where, node)
            elif isinstance(node, ast.Lambda):
                self.read_statements(where, [ast.Expr(node.body)])

    def read_function(
        self,
        function: ast.FunctionDef,
        enclosing: dict[str, Shape],
        owner: Record | None = None,
    ) -> None:
        """One function with its enclosing shapes, a method with its owner, then each function nested in it with this one's."""

        seed = function_seed(function, enclosing, self.scope.names, owner)
        shapes = bound_in(function.body, seed, self.scope)
        self.read_statements(function.name, function.body)
        for node in own_nodes(function.body):
            if isinstance(node, ast.FunctionDef):
                self.read_function(node, shapes)
                self.scope.shapes = shapes

    def read_module(self, tree: ast.Module) -> None:
        """A module: its top-level statements under its module-level shapes, then each function and each class's methods."""

        module_shapes = bound_in(tree.body, {}, self.scope)
        self.read_statements("module", tree.body)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                self.read_function(node, module_shapes)
            elif isinstance(node, ast.ClassDef):
                owner = self.scope.names.get(node.name)
                record = owner if is_record(owner) else None
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        self.read_function(method, module_shapes, record)


def signatures_of(
    trees: dict[str, ast.Module], namespaces: dict[str, Names]
) -> dict[str, list[Signature]]:
    """Every function of the scope by name: its module, its parameters, the kinds each sinks and carries into a return, and what it returns on its own, read to a fixpoint, since a call's shape and a chain's sinks rest on the callees' own.

    Each function keeps the entry of its own, by its module and line: two functions of one
    module under one name, two classes' close(self), would otherwise write each other's at
    every pass and the fixpoint would never settle.
    """

    signatures: dict[str, list[Signature]] = {}
    places: dict[tuple[str, int], int] = {}
    for name, tree in trees.items():
        for function in functions_in(tree):
            parameters = [p.arg for p in parameters_of(function)]
            returned = shape_of_annotation(function.returns, namespaces[name])
            entries = signatures.setdefault(function.name, [])
            places[name, function.lineno] = len(entries)
            entries.append((name, parameters, {}, {}, returned))

    grown = True
    while grown:
        grown = False
        for name, tree in trees.items():
            for function in functions_in(tree):
                strings = not builds_content(name, function.name)
                sunk, returning, returned = flows_of(
                    function, signatures, namespaces[name], name, strings
                )
                parameters = [p.arg for p in parameters_of(function)]
                entries = signatures[function.name]
                position = places[name, function.lineno]
                entry = entries[position]
                kept = returned if stronger(returned, entry[4]) else entry[4]
                grown = grown or (sunk, returning, kept) != entry[2:]
                entries[position] = (name, parameters, sunk, returning, kept)

    return signatures


def census(sources: dict[str, str]) -> dict[str, list[str]]:
    """The findings per module over the sources given by name: first the whole scope's signatures, then each module read under them."""

    trees = {name: ast.parse(source) for name, source in sources.items()}
    namespaces = {name: names_of(name) for name in sources}
    signatures = signatures_of(trees, namespaces)
    found: dict[str, list[str]] = {}
    for name, tree in trees.items():
        reading = Reading(
            Scope({}, signatures, namespaces[name], name), signatures, name
        )
        reading.read_module(tree)
        if reading.found:
            found[name] = reading.found

    return found


def sources_of_the_scope() -> dict[str, str]:
    """Every module's source by its path under src/thirdviewbench."""

    return {
        str(path.relative_to(SOURCE)): path.read_text(encoding="utf-8")
        for path in modules()
    }


def test_the_census_reads_the_build_package_with_its_command_module() -> None:
    """The modules read are the package's own, the draft's and the root branch's command module among them, and none of the audit's, the survey's or the tune's."""

    sources = sources_of_the_scope()

    assert {
        "data/build/build.py",
        "data/build/check/records.py",
        "data/build/check/readers.py",
        "data/build/check/layout.py",
        "data/build/check/tables.py",
        "data/build/check/continuations.py",
        "data/build/check/sessions.py",
        "data/build/check/trajectories.py",
        "data/build/check/ignore.py",
        "data/build/check/siblings.py",
        "data/build/check/embeddings.py",
        "data/build/check/tier_file.py",
        "data/build/check/run.py",
        "data/build/embed.py",
        "data/build/embeddings.py",
        "data/build/notices.py",
        "data/build/draft/run.py",
        "data/build/draft/pipeline.py",
        "data/build/draft/stages.py",
        "data/build/cli.py",
    } <= set(sources)
    assert not any(name.startswith(("data/audit", "data/tune")) for name in sources)


def test_the_taint_reads_the_contracts_fields_by_type_and_the_listing_as_the_operators_tree() -> (
    None
):
    """A known record's field is read by its own type, a figure and a Literal clean, a str text, a tier file's embedder a record; the listing's own path and name are clean; an unknown root's attribute is text when any record has such a str field."""

    named = shared_names(models())
    rows = [models()[(f"{contracts.__name__}.store", "EmbeddingRow")]]
    problem = models()[(f"{contracts.__name__}.build", "Problem")]
    assert field_shape(named["BuildRecord"], "source_id") == TEXT
    assert [field_shape(row, "embed_model") for row in rows] == [TEXT]
    assert [field_shape(row, "session_sha256") for row in rows] == [None]
    assert field_shape(problem, "name") is None
    assert field_shape(problem, "detail") is None
    assert field_shape(named["TierFile"], "embedder") == (
        "model",
        named["Embedder"],
    )
    assert field_shape(named["Kept"], "source") == TEXT
    assert field_shape(named["Kept"], "session_sha256") is None
    assert field_shape(named["Tier"], "declared") == ("model", named["TierFile"])
    assert field_shape(named["BuildReport"], "out_dir") == GIVEN
    assert shape_of_type(Relative) == RELATIVE
    assert shape_of_type(Resolved) == RESOLVED
    assert shape_of_type(Listed) is None
    assert {
        "model",
        "name",
        "source",
        "embedder",
        "text",
        "content",
    } <= text_field_names()
    assert not {"line", "path", "root", "seed"} & text_field_names()


def test_every_exempted_field_is_a_str_field_of_its_record() -> None:
    """The tables of own words and flags as given name fields that are there and hold text, in their values or their keys: a stale entry would exempt nothing, or hide a field renamed under it."""

    for record, field in [*OWN_WORDS, *AS_GIVEN]:
        shapes = [
            shape_of_type(fields_of(found)[field])
            for (_, name), found in models().items()
            if name == record and field in fields_of(found)
        ]

        assert shapes, (record, field)
        for shape in shapes:
            keyed = shape is not None and shape[0] == "map" and holds_text(shape[1])

            assert holds_text(shape) or keyed, (record, field)


def test_no_line_of_the_root_commands_carries_a_stored_value_or_a_path() -> None:
    """Over the scope as it is, the census finds nothing: no raise, print, say, error, write, f-string or format carries a path or a record's text, and no call hands one to a parameter its callee sinks."""

    sources = sources_of_the_scope()

    assert census(sources) == {}


@pytest.mark.parametrize(
    ("module", "plant", "finding"),
    [plant[1:] for plant in PLANTS],
    ids=[plant[0] for plant in PLANTS],
)
def test_the_census_names_a_planted_leak_by_its_function_and_expression(
    module: str, plant: str, finding: list[str]
) -> None:
    """Each leak, planted as a function appended to its module, is the finding of that module, said once per sink it reaches, and the scope is otherwise clean."""

    sources = sources_of_the_scope()
    sources[module] = sources[module] + "\n\n" + plant

    assert census(sources) == {module: finding}


@pytest.mark.parametrize(
    ("module", "plant"),
    [control[1:] for control in CONTROLS],
    ids=[control[0] for control in CONTROLS],
)
def test_a_position_or_a_fixed_word_passes_the_census(module: str, plant: str) -> None:
    """A line of positions and fixed words, the tier as given, a listing path or name, a session's id, a count, the build's own words, is no finding: a census that refused these would refuse every line."""

    sources = sources_of_the_scope()
    sources[module] = sources[module] + "\n\n" + plant

    assert census(sources) == {}


def read_kinds(
    source: str, function: str, module: str = "read.py"
) -> Callable[[str], Kind]:
    """The kinds of expressions inside `function` of `source`, for a test that asks about one, read in the namespace of `module`: the shared names alone under a name that is no module of the tree, the module's own globals over them for one that is."""

    tree = ast.parse(source)
    names = names_of(module)
    signatures = signatures_of({module: tree}, {module: names})
    scope = Scope({}, signatures, names, module)
    node = next(f for f in functions_in(tree) if f.name == function)
    bound_in(node.body, function_seed(node, {}, names), scope)

    return lambda text: scope.kind_of(ast.parse(text, mode="eval").body)


def test_a_known_records_fields_are_read_by_their_own_types() -> None:
    """Inside a function whose parameters are a Kept, a Tier, a TierFile and the fill's Stored.

    A line number and a session id are clean, a source id and a source name text, the tier's
    stored sessions by their keys text, the tier file's embedder id text, and a loop over the
    stored embedding rows binds each to its record.
    """

    source = (
        "def read(item: Kept, tier: Tier, declared: TierFile, stored: Stored) -> None:\n"
        "    for row in stored.rows:\n"
        "        pass\n"
    )

    # Two modules of the scope declare a Stored, so the read is placed in the one whose Stored it means; the other three names one module alone declares.
    kind = read_kinds(source, "read", "data/build/embed.py")

    assert kind("item.line") is None
    assert kind("item.session_sha256") is None
    assert kind("item.record.source_id") == "text"
    assert kind("item.source") == "text"
    assert kind("tier.stored.by_session") == "text"
    assert kind("tier.stored.numbers") == "text"
    assert kind("declared.embedder.model") == "text"
    assert kind("row.embed_model") == "text"
    assert kind("row.session_sha256") is None


def test_an_os_error_an_except_clause_binds_is_a_resolved_path_through_its_parts_and_a_path_made_of_them() -> (
    None
):
    """Inside an except clause over OSError, or a class under it, the error, its filename, filename2 and strerror are a resolved path, and so are a Path made of one and that Path's basename.

    The shared renderer over the error, a function the census does not know, and a count over
    the error's arguments are clean.
    """

    source = (
        "def read(out: GivenFile) -> None:\n"
        "    try:\n"
        "        out.path.read_bytes()\n"
        "    except (ValueError, PermissionError) as error:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("error") == "resolved"
    assert kind("error.filename") == "resolved"
    assert kind("error.filename2") == "resolved"
    assert kind("error.strerror") == "resolved"
    assert kind("error.errno") is None
    assert kind("Path(str(error.filename)).name") == "resolved"
    assert kind("os_words(error)") is None
    assert kind("first_problem(error, out, GivenFile)") is None
    assert kind("len(error.args)") is None
    assert kind("one_line(error)") == "resolved"
    assert kind("os.readlink(out.path)") == "resolved"
    assert kind("Path(os.path.realpath(out.given)).name") == "resolved"
    assert kind("Path(out.given)") == "given"
    assert kind("out.path.read_bytes()") is None


def test_a_broad_except_clause_binds_an_os_error_and_an_annotated_name_holds_the_stronger_shape() -> (
    None
):
    """An except clause over Exception binds its error as a resolved path, since an OS error is one; a name annotated Path and assigned a resolved path holds the resolved path.

    A helper of the scope returning its argument's part carries the argument's kind to its
    call, and nothing for an argument that is no leak.
    """

    source = (
        "def part(path: Path) -> str:\n"
        "    return path.name\n"
        "\n"
        "def read(out: GivenFile, root: Path) -> None:\n"
        "    resolved: Path = root.resolve()\n"
        "    try:\n"
        "        out.path.read_bytes()\n"
        "    except Exception as error:\n"
        "        pass\n"
    )

    kind = read_kinds(source, "read")

    assert kind("error") == "resolved"
    assert kind("resolved") == "resolved"
    assert kind("resolved.name") == "resolved"
    assert kind("part(out.path)") == "resolved"
    assert kind("part(root)") is None


def test_every_known_call_says_what_it_returns_and_no_other_call_escapes_with_a_tainted_argument() -> (
    None
):
    """Each row of KNOWN_CALLS is a name and one of the Returns words, enumerated here.

    A call outside the table, by any name, carries a tainted argument's kind, positional,
    keyword, starred, spread or inside a dict literal; a known call its stated kind.
    """

    assert KNOWN_CALLS
    assert all(name.isidentifier() for name in KNOWN_CALLS)
    assert set(KNOWN_CALLS.values()) <= set(RETURNS)
    assert set(RESOLVING_CALLS) == {"readlink", "realpath", "abspath"}
    assert "sorted" in PASS_THROUGH

    kind = read_kinds(
        "def read(out: GivenFile, item: Kept) -> None:\n    pass\n", "read"
    )

    assert kind("unlisted(out.path)") == "resolved"
    assert kind("unlisted(1, where=out.path)") == "resolved"
    assert kind("unlisted(*[out.path])") == "resolved"
    assert kind("unlisted(**{'where': out.path})") == "resolved"
    assert kind("unlisted({'k': out.path})") == "resolved"
    assert kind("unlisted(item.source)") == "text"
    assert kind("min(out.path.name, 'a')") == "resolved"
    assert kind("os.path.join('source', out.path.name)") == "resolved"
    assert kind("len(out.path.parts)") is None
    assert kind("', '.join(sorted([out.name]))") == "given"


def test_a_record_kept_in_a_subpackage_of_the_contracts_is_read_as_a_flat_modules_is() -> (
    None
):
    """The record modules are read through every module under them, so the survey's models and aliases, kept in the package contracts/survey/, feed the taint as a flat module's would, a PEP 604 union among the aliases collected.

    The control is the package's own namespace, what a shallow read binds: no model at all, so the
    names below come from the walk alone.
    """

    package = contracts_modules(("survey",))[0]
    shallow = [
        value
        for value in vars(package).values()
        if isinstance(value, type) and issubclass(value, BaseModel)
    ]
    assert shallow == []

    found = record_models()
    assert (f"{package.__name__}.summary", "RunSummary") in found
    assert (f"{package.__name__}.run", "RunDate") in found
    assert {
        "task",
        "task_sha256",
        "raw_session_sha256",
        "repository",
    } <= text_field_names()
    assert typing.get_origin(aliases()["Grading"]) is Literal
    # typing.Union is types.UnionType from CPython 3.14, so a PEP 604 alias is collected under the one spelling.
    assert typing.get_origin(aliases()["FieldFilter"]) is typing.Union


def test_a_name_two_record_modules_declare_keeps_both_records_and_leaves_the_shared_names() -> (
    None
):
    """What would drift silently: a bare-name map over the record modules, where the later module's record overwrites the earlier's, the census reading one of the pair and skipping the other's fields.

    A planted pair must both appear under their modules; the shared names, read where a module's
    own globals bind nothing, hold the name one module alone declares; the contracts' own pairs,
    Run among them, both stand, and the fields the overwritten records alone hold are text.
    """

    alpha = types.ModuleType("planted.alpha")
    beta = types.ModuleType("planted.beta")
    alpha.Same = create_model("Same", words=(str, ...), __module__=alpha.__name__)
    beta.Same = create_model("Same", count=(int, ...), __module__=beta.__name__)
    beta.Only = create_model("Only", __module__=beta.__name__)
    survey_run = f"{contracts.__name__}.survey.run"

    found = records_in([alpha, beta])

    assert set(found) == {
        ("planted.alpha", "Same"),
        ("planted.beta", "Same"),
        ("planted.beta", "Only"),
    }
    assert shared_names(found) == {"Only": beta.Only}
    assert {(survey_run, "Run"), (f"{contracts.__name__}.audit", "Run")} <= set(
        record_models()
    )
    assert "Run" not in shared_names(models())
    assert names_of("data/build/draft/input.py")["Run"] is models()[(survey_run, "Run")]
    assert {"arguments_json", "companion_path"} <= text_field_names()
