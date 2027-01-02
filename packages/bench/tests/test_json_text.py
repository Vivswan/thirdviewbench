"""The one bounded JSON loader: its bounds hold on every interpreter before any parse, its kinds carry no word of the text, the depth scan reads a generator's depth, and nothing under src but the loader imports json.

What would drift silently: json's own limits follow the interpreter, a RecursionError first at
depth 9,999 on CPython 3.13 and near 65,000 on 3.14 and sys.get_int_max_str_digits for the
digits, so a 10,000-deep text crashed one interpreter and parsed on the other; and a depth read
off the parsed value misses what a repeated key discards and lets the interpreter decide between
the nesting bound and a malformed text.
"""

import ast
import json
import random
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from thirdviewbench.readers import json_text
from thirdviewbench.readers.json_text import (
    DIGITS,
    FLOAT_RANGE,
    INTERPRETER_INTEGER,
    LONG_INTEGER,
    MALFORMED,
    NESTED,
    NESTING,
    JSONTextError,
    json_value,
    nested_past,
    nesting_of,
)
from thirdviewbench.workers import PACKAGE

# Every module under src; the loader, the one that imports json to read; and the loader's public API, the names a module may import from it, so a name outside it, json and the private builder among them, is imported by nobody.
SOURCE = PACKAGE / "src"
LOADER = "thirdviewbench/readers/json_text.py"
LOADER_MODULE = "thirdviewbench.readers.json_text"

# The one module beside the loader allowed its own import of json, with the reason: the public guard runs it standalone under `python -I`, where the package is not importable, so it is standard library alone and writes with json.dump.
STANDALONE = {
    "thirdviewbench/data/survey/sources/shape.py": "the public guard's reader"
}
PUBLIC_API = frozenset(
    {
        "json_value",
        "JSONTextError",
        "NESTING",
        "DIGITS",
        "NESTED",
        "LONG_INTEGER",
        "INTERPRETER_INTEGER",
        "FLOAT_RANGE",
        "MALFORMED",
        "nested_past",
        "nesting_of",
        "dumps",
        "dump",
        "JSONDecodeError",
    }
)

# String literals a generated document holds, each one a naive count misreads: brackets and braces, an escaped quote, an escaped backslash before the closing quote, an escaped backslash then an escaped quote, and brackets as unicode escapes.
LITERALS = (
    '"[{"',
    '"]}"',
    '"a\\"[b"',
    '"c\\\\"',
    '"\\\\\\"{"',
    '"\\u005b\\u007b"',
    '""',
)

# The import forms the census names, each a hit at its line: json or a submodule under any alias or wildcard, the loader whole, or from the loader a wildcard or a name outside its public API; a relative form is planted in the loader's package alone.
IMPORT_FORMS: tuple[str, ...] = (
    "import json",
    "import json as j",
    "import json.decoder",
    "import json.scanner as scanner",
    "from json import loads",
    "from json import loads as parse",
    "from json import JSONDecoder as D, _default_decoder",
    "from json import dumps",
    "from json import *",
    "from json.decoder import JSONDecoder",
    "from json.decoder import scanstring",
    "from json.decoder import *",
    "from json.scanner import make_scanner as scan",
    "from thirdviewbench.readers.json_text import _decoder",
    "from thirdviewbench.readers.json_text import _json",
    "from thirdviewbench.readers.json_text import json",
    "from thirdviewbench.readers.json_text import json_value, _decoder",
    "from thirdviewbench.readers.json_text import *",
    "from thirdviewbench.readers import json_text",
    "import thirdviewbench.readers.json_text",
    "import thirdviewbench.readers.json_text as loader",
    "from .json_text import _decoder as build",
    "from .json_text import _json",
    "from . import json_text",
)

# The scopes an import is planted in, {i} the import, with the import's line in each: the module level, a function, a class, a conditional, a try, and a function nested in a function.
SCOPE_FORMS: tuple[tuple[str, int], ...] = (
    ("{i}\n", 1),
    ("def f():\n    {i}\n    return 1\n", 2),
    ("class C:\n    {i}\n", 2),
    ("if flag:\n    {i}\n", 2),
    ("try:\n    {i}\nexcept ImportError:\n    pass\n", 2),
    ("def f():\n    def g():\n        {i}\n        return 1\n\n    return g\n", 3),
)

# What the census leaves alone: the loader's public names, the writers among them, another library's loads, a package whose name begins like json's, and pydantic's writer.
NO_HIT_FORMS: tuple[str, ...] = (
    "from thirdviewbench.readers.json_text import json_value, JSONTextError\n",
    "from thirdviewbench.readers.json_text import NESTED, NESTING, MALFORMED\n",
    "from thirdviewbench.readers.json_text import JSONDecodeError, dump, dumps\n",
    "import tomllib\n\nrow = tomllib.loads(text)\n",
    "from tomllib import loads\n\nrow = loads(text)\n",
    "import jsonschema\n",
    "from jsonschema import validate\n",
    "from pydantic_core import to_json\n\ntext = to_json(row)\n",
)


def nested(levels: int, inner: str = "1") -> str:
    """A JSON array nested `levels` deep around `inner`."""

    return "[" * levels + inner + "]" * levels


def wide(items: int) -> str:
    """A JSON array of `items` empty arrays: two levels deep however many items."""

    return "[" + ",".join(["[]"] * items) + "]"


def digits(count: int) -> str:
    """An integer of `count` ones, as text."""

    return "1" * count


def ones(count: int) -> int:
    """The integer of `count` ones, by arithmetic, so no text conversion meets the interpreter's limit."""

    return (10**count - 1) // 9


def deep_list(levels: int) -> object:
    """1 under `levels` lists."""

    value: object = 1
    for _ in range(levels):
        value = [value]

    return value


@contextmanager
def int_digits(limit: int) -> Generator[None]:
    """The interpreter's own digit limit set to `limit`, 0 for none, and put back after."""

    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(before)


def document(levels: int, pick: random.Random) -> str:
    """A JSON text nested exactly `levels` deep: arrays and objects mixed, every object's key repeated with a shallower value beside the deep one in either order, and LITERALS among the leaves."""

    if levels == 0:
        return pick.choice((*LITERALS, "1", "true", "null"))

    pair = [document(levels - 1, pick), document(pick.randint(0, levels - 1), pick)]
    pick.shuffle(pair)
    if pick.random() < 0.5:
        return "[" + ", ".join((*pair, pick.choice(LITERALS))) + "]"

    return (
        '{"x": '
        + pair[0]
        + ', "x": '
        + pair[1]
        + ', "[": '
        + pick.choice(LITERALS)
        + "}"
    )


def is_json(module: str) -> bool:
    """Whether a dotted module name is json or one of its submodules."""

    return module == "json" or module.startswith("json.")


def relative_base(package: str, level: int, module: str | None) -> str:
    """The absolute module a relative import names from inside `package`: one level is the package itself, each further level its parent, and `module` the dotted name after the dots."""

    parts = package.split(".") if package else []
    kept = parts[: len(parts) - (level - 1)]
    if module:
        kept = [*kept, module]

    return ".".join(kept)


def json_imports(source: str, package: str) -> list[int]:
    """The lines of a module's imports that reach json or the loader's non-public names, in order, every Import and ImportFrom at every depth.

    A hit: json or a submodule, under any alias or wildcard; the loader module itself, whole or by
    its name from its package; and from the loader, a wildcard or any name outside PUBLIC_API. A
    relative form resolves against `package`, the dotted package the module sits in.
    """

    loader_package, _, loader_name = LOADER_MODULE.rpartition(".")
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            if any(is_json(name) or name == LOADER_MODULE for name in names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = relative_base(package, node.level, node.module)
            names = {alias.name for alias in node.names}
            from_loader = base == LOADER_MODULE and not names <= PUBLIC_API
            whole_loader = base == loader_package and loader_name in names
            if is_json(base) or from_loader or whole_loader:
                lines.append(node.lineno)

    return sorted(set(lines))


def package_of(path: Path, root: Path) -> str:
    """The dotted package a module under `root` sits in: its folders, a __init__.py's own folder among them."""

    return ".".join(path.relative_to(root).parent.parts)


def imports_under(root: Path) -> dict[str, list[int]]:
    """Per module under `root` but the loader and the standalone modules with a hit, by its path there in path order: the lines json_imports finds."""

    found: dict[str, list[int]] = {}
    for path in sorted(root.rglob("*.py")):
        name = str(path.relative_to(root))
        if name == LOADER or name in STANDALONE:
            continue

        lines = json_imports(path.read_text(encoding="utf-8"), package_of(path, root))
        if lines:
            found[name] = lines

    return found


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (nested(NESTING + 1), NESTED),
        (nested(10_000), NESTED),
        (nested(100_000), NESTED),
        ('["\\ud800", ' + nested(NESTING + 1) + "]", NESTED),
        ('{"x": ' + nested(NESTING) + ', "x": 1}', NESTED),
        ("[" * 10_000 + "0" + "]" * 9_999, NESTED),
        ("[" * (NESTING + 1), NESTED),
        (digits(DIGITS + 1), LONG_INTEGER),
        ("-" + digits(DIGITS + 1), LONG_INTEGER),
        ("[" + digits(DIGITS + 1) + "]", LONG_INTEGER),
        (wide(NESTING)[:-1] + "," + digits(DIGITS + 1) + "]", LONG_INTEGER),
        ("1e99999999999999999999", FLOAT_RANGE),
        ("1e309", FLOAT_RANGE),
        ("-1e309", FLOAT_RANGE),
        ('{"x": [1.5, 1e309]}', FLOAT_RANGE),
        ("NaN", MALFORMED),
        ("[Infinity, -Infinity]", MALFORMED),
    ],
    ids=[
        "one-past-nesting",
        "ten-thousand-deep",
        "hundred-thousand-deep",
        "surrogate-before-deep",
        "deep-value-under-a-repeated-key",
        "ten-thousand-deep-and-cut",
        "one-past-nesting-and-cut",
        "one-past-digits",
        "negative-past-digits",
        "past-digits-at-depth-1",
        "past-digits-after-1025-openers",
        "huge-exponent",
        "past-float-s-range",
        "negative-past-float-s-range",
        "past-float-s-range-at-depth-2",
        "nan",
        "infinities",
    ],
)
def test_the_loader_refuses_past_its_bounds_by_kind_on_every_interpreter(
    text: str, kind: str
) -> None:
    """With the interpreter's own digit limit lifted, the loader's bounds are the ones refusing, each by its kind with no cause behind it.

    One level or one digit past a bound, the 10,000-deep text one interpreter crashed on, a deep
    value json would discard under a repeated key, a deep text cut short, nested past the bound
    before it is malformed, a numeral float reads as an infinity, and NaN and the infinities as
    malformed.
    """

    with int_digits(0), pytest.raises(JSONTextError) as error:
        json_value(text)

    assert (error.value.kind, str(error.value), error.value.__cause__) == (
        kind,
        kind,
        None,
    )


@pytest.mark.parametrize(
    "text",
    ["{", "", "\ufeff[]", "[" * NESTING, '["' + "[" * 2_000, "[1, 2"],
    ids=["cut", "empty", "bom", "cut-at-nesting", "unterminated-string", "cut-list"],
)
def test_a_text_under_the_bounds_that_is_no_json_is_json_s_own_refusal(
    text: str,
) -> None:
    """A text the bounds admit and json refuses is json's own JSONDecodeError, its words and the character and never the text; an unterminated string runs to the end, so the brackets inside it are no nesting."""

    with pytest.raises(json.JSONDecodeError) as error:
        json_value(text)

    assert "[[" not in str(error.value)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (nested(NESTING), deep_list(NESTING)),
        ('{"x": ' + nested(NESTING - 1) + ', "x": 1}', {"x": 1}),
        ('["' + "[" * 2_000 + '"]', ["[" * 2_000]),
        (digits(DIGITS), ones(DIGITS)),
        (wide(NESTING + 1), [[]] * (NESTING + 1)),
        (repr(sys.float_info.max), sys.float_info.max),
        ('{"a": [1, 2.5, "x", null, true]}', {"a": [1, 2.5, "x", None, True]}),
    ],
    ids=[
        "at-nesting",
        "at-nesting-under-a-repeated-key",
        "brackets-inside-a-string",
        "at-digits",
        "wide",
        "at-float-s-max",
        "plain",
    ],
)
def test_the_loader_reads_the_bounds_themselves_and_width_past_them(
    text: str, expected: object
) -> None:
    """NESTING levels and DIGITS digits read, 1,025 openers side by side read as width, 2,000 brackets inside a string as a string, and float's largest value as itself."""

    with int_digits(0):
        assert json_value(text) == expected


def test_an_integer_past_the_interpreter_s_own_lower_limit_is_its_own_kind() -> None:
    """An interpreter whose digit limit is set below DIGITS cannot read an integer the loader admits: refused by its own kind, never as malformed, and one at that limit still reads."""

    floor = sys.int_info.str_digits_check_threshold
    with int_digits(floor):
        assert json_value(digits(floor)) == ones(floor)

        with pytest.raises(JSONTextError) as error:
            json_value(digits(floor + 1))

    assert error.value.kind == INTERPRETER_INTEGER


def test_the_depth_scan_reads_the_depth_the_generator_built() -> None:
    """Over 300 generated documents up to 40 deep, arrays and objects mixed, every key repeated, strings holding brackets, escaped quotes, escaped backslashes and unicode escapes: the scan reads the generator's depth and json reads each as valid."""

    pick = random.Random(2026)
    for _ in range(300):
        levels = pick.randint(0, 40)
        text = document(levels, pick)

        json.loads(text)

        assert nesting_of(text.encode("utf-8")) == levels


@pytest.mark.parametrize(
    ("text", "past"),
    [
        (nested(NESTING), False),
        (nested(NESTING + 1), True),
        ('["' + "[" * 2_000 + '"]', False),
        ("[" * 2_000 + "]" * 2_000 + '"' + "[" * 2_000, True),
    ],
    ids=["at-the-bound", "past-it", "openers-inside-a-string", "deep-then-a-string"],
)
def test_the_bound_s_shortcut_counts_every_opener_and_the_rule_decides_the_rest(
    text: str, past: bool
) -> None:
    """A text with at most NESTING openers in all is within the bound with no scan, and one with more goes to the rule, which reads 2,000 openers inside a string as none and 2,000 nested before a string as past."""

    assert nested_past(text, NESTING) is past


def test_no_module_under_src_but_the_loader_imports_json_or_a_private_name_of_the_loader() -> (
    None
):
    """Every parse of a JSON text goes through json_value, so a module importing json tomorrow could read with the interpreter's limits again: the loader binds json once, as _json, and nothing else under src imports json or a non-public name of the loader.

    No module under src other than readers/json_text.py imports the json package or any of its
    submodules, in any scope, under any alias or wildcard (every Import and ImportFrom node of
    every module, walked at every depth), and no module imports from readers/json_text.py any name
    outside its public API, listed in this test (json_value, JSONTextError and the other names it
    exports on purpose; never json, never a decoder or a private name); dynamic imports through
    importlib, __import__ or sys.modules are outside it and named here as such. Importing the
    loader module itself, whole or by its name from its package, imports every name of it and is
    a hit alike. One module is exempt by name with its reason, STANDALONE: the public guard runs it
    under a bare interpreter, so it imports json itself, once, to write.
    """

    loader = (SOURCE / LOADER).read_text(encoding="utf-8")
    binding = loader.splitlines().index("import json as _json") + 1
    standalone = {
        name: json_imports((SOURCE / name).read_text(encoding="utf-8"), "")
        for name in STANDALONE
    }

    assert json_imports(loader, LOADER_MODULE.rpartition(".")[0]) == [binding]
    assert all(len(lines) == 1 for lines in standalone.values())
    assert imports_under(SOURCE) == {}


def imported_decoder() -> object:
    """The decoder object the loader once exported, as a caller would import it."""

    from thirdviewbench.readers.json_text import DECODER

    return DECODER


def test_the_loader_exports_no_decoder_and_no_json() -> None:
    """A decoder or json itself a caller could import would parse without json_value's depth scan: the import the loader once allowed fails, no attribute of the module is a decoder, no public name builds one, and json is bound as _json alone."""

    with pytest.raises(ImportError):
        imported_decoder()

    held = {
        name
        for name in dir(json_text)
        if isinstance(getattr(json_text, name), json.JSONDecoder)
    }
    public = {name for name in dir(json_text) if not name.startswith("_")}

    assert held == set()
    assert "bounded_decoder" not in public
    assert "json" not in public
    assert json_text._json is json


def planted(root: Path, name: str, source: str) -> None:
    """A module written under `root` at `name`, its folders made."""

    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def test_the_census_walk_fails_on_a_planted_module(tmp_path: Path) -> None:
    """The negative control of the gate itself: a planted src walked as src is, the loader's copy under its path, and the forms that once slipped past the census, each recast as the import it begins with.

    Beside the package: a wildcard import of json, json imported whole, the decoder class under an
    alias with the default decoder, the scanner's function by name, the loader's json binding
    imported, and two functions importing loads locally from json and from tomllib in either
    order, the json one's import named alone. Inside the loader's own package: the private builder
    imported relatively, the loader module imported relatively whole, and loads by name. A writer
    importing json is named too; a module importing json_value is not.
    """

    planted(tmp_path, LOADER, (SOURCE / LOADER).read_text(encoding="utf-8"))
    planted(tmp_path, "beside.py", "from json import *\n\nrow = loads(line)\n")
    planted(
        tmp_path,
        "chain.py",
        'import json\n\nrow = json._default_decoder.decode("7e309")\n',
    )
    planted(
        tmp_path,
        "method.py",
        'from json import JSONDecoder as D, _default_decoder\n\nrow = D.decode(_default_decoder, "7e309")\n',
    )
    planted(
        tmp_path,
        "scanner.py",
        "from json.scanner import make_scanner as scan\n\nrow = scan(ctx)\n",
    )
    planted(
        tmp_path,
        "reexport.py",
        'from thirdviewbench.readers.json_text import _json\n\nvalue = _json._default_decoder.decode("7e309")\n',
    )
    planted(
        tmp_path,
        "scoped.py",
        "def read_json(text):\n    from json import loads\n\n    return loads(text)\n\n\n"
        "def read_toml(text):\n    from tomllib import loads\n\n    return loads(text)\n",
    )
    planted(
        tmp_path,
        "scoped_reverse.py",
        "def read_toml(text):\n    from tomllib import loads\n\n    return loads(text)\n\n\n"
        "def read_json(text):\n    from json import loads\n\n    return loads(text)\n",
    )
    planted(
        tmp_path,
        "thirdviewbench/readers/relative.py",
        'from .json_text import _decoder\n\nvalue = _decoder().decode("[" * 1025 + "1" + "]" * 1025)\n',
    )
    planted(
        tmp_path,
        "thirdviewbench/readers/whole.py",
        "from . import json_text\n\nrow = json_text._json.loads(line)\n",
    )
    planted(
        tmp_path,
        "thirdviewbench/named.py",
        "from json import loads\n\nrow = loads(line)\n",
    )
    planted(
        tmp_path, "thirdviewbench/writer.py", "import json\n\ntext = json.dumps(row)\n"
    )
    planted(
        tmp_path,
        "thirdviewbench/reader.py",
        "from thirdviewbench.readers.json_text import dumps, json_value\n\nrow = json_value(line)\n",
    )

    assert imports_under(tmp_path) == {
        "beside.py": [1],
        "chain.py": [1],
        "method.py": [1],
        "reexport.py": [1],
        "scanner.py": [1],
        "scoped.py": [2],
        "scoped_reverse.py": [8],
        "thirdviewbench/named.py": [1],
        "thirdviewbench/readers/relative.py": [1],
        "thirdviewbench/readers/whole.py": [1],
        "thirdviewbench/writer.py": [1],
    }


def test_every_import_form_in_every_scope_is_a_hit(tmp_path: Path) -> None:
    """The generated table: every import form the census names, in every scope, planted beside the package and inside the loader's own package, is named at the import's line, and the forms the census leaves alone are not.

    A relative form is planted inside the loader's package alone, where it names the loader.
    """

    expected: dict[str, list[int]] = {}
    for i, form in enumerate(IMPORT_FORMS):
        places = ["thirdviewbench/readers"]
        if not form.startswith("from ."):
            places.append("")
        for place in places:
            for j, (template, line) in enumerate(SCOPE_FORMS):
                path = f"{place}/form_{i}_{j}.py".lstrip("/")
                planted(tmp_path, path, template.format(i=form))
                expected[path] = [line]
    for i, source in enumerate(NO_HIT_FORMS):
        planted(tmp_path, f"no_hit_{i}.py", source)
        planted(tmp_path, f"thirdviewbench/readers/no_hit_{i}.py", source)

    assert imports_under(tmp_path) == expected


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("import json\n\nrow = json.loads(line)\n", [1]),
        ("import json as js\n\nrow = js.loads(line)\n", [1]),
        ("import json.decoder\n\nrow = json.loads(line)\n", [1]),
        ("from json import loads as decode\n\nrow = decode(line)\n", [1]),
        (
            "x = 1\nfrom json.decoder import *\n\nrow = JSONDecoder().decode(line)\n",
            [2],
        ),
        ("def f(x):\n    import json\n\n    return json.loads(x)\n", [2]),
        ("import json\n\ntext = json.dumps(row)\n", [1]),
        ("from thirdviewbench.readers.json_text import _decoder\n", [1]),
        (
            "from thirdviewbench.readers.json_text import json_value\n\nrow = json_value(line)\n",
            [],
        ),
        (
            "from thirdviewbench.readers.json_text import dumps\n\ntext = dumps(row)\n",
            [],
        ),
        ("import tomllib\n\nrow = tomllib.loads(line)\n", []),
        ("import jsonschema\n", []),
    ],
    ids=[
        "json",
        "module-alias",
        "submodule-import",
        "name-alias",
        "wildcard-of-the-submodule",
        "local-import",
        "a-writer-imports-json-too",
        "the-loader-s-private-builder",
        "json-value-is-the-way",
        "dumps-through-the-loader-is-the-way",
        "another-library-s-loads",
        "a-name-beginning-like-json-s",
    ],
)
def test_the_import_census_finds_a_planted_import_under_each_form(
    source: str, lines: list[int]
) -> None:
    """The negative control of the census over one source.

    An import of json under each form, a local one and a writer's among them, and the loader's
    private builder are found at their lines; json_value, dumps through the loader, another
    library and a look-alike name are not.
    """

    assert json_imports(source, "") == lines
