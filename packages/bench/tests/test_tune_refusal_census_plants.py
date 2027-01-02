"""The planted leaks the tune census must name, one per rule, each appended to a module of the scope; the census itself is helpers/census/tune.py."""

import pytest
from helpers.census.tune import census, sources_of_the_scope

# The planted leaks, one per rule: a name, the module to plant in, a function appended to it, with no caller in the scope, and the findings the census must say of it, in order.
PLANTS = [
    (
        "a file's bytes through the shared regular-file read, raised whole",
        "data/audit/walk/units.py",
        (
            "def planted(path: Path) -> None:\n"
            '    raise ValueError(f"{regular_bytes(path)}: planted")\n'
        ),
        [
            "planted: f'{regular_bytes(path)}: planted'",
            "planted: f'{regular_bytes(path)}: planted'",
        ],
    ),
    (
        "a Path parameter raised whole",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    raise ValueError(f"{path}: planted")\n',
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a Path parameter raised whole through the helper",
        "data/tune/util.py",
        (
            "def planted(path: Path) -> None:\n    try:\n        path.stat()\n"
            '    except OSError:\n        refuse(ValueError(f"{path}: planted"))\n'
        ),
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a str() of a Path parameter",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError(str(path))\n",
        ["planted: str(path)"],
    ),
    (
        "a local pre-bound from a Path parameter's f-string",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    msg = f"{path}: planted"\n    raise ValueError(msg)\n',
        ["planted: msg", "planted: f'{path}: planted'"],
    ),
    (
        "a Path-returning function of another module",
        "data/tune/frame.py",
        (
            "def planted(loop: Loop, section: Section) -> None:\n"
            '    raise ValueError(f"{selection_path(loop, 1, section)}: planted")\n'
        ),
        [
            "planted: f'{selection_path(loop, 1, section)}: planted'",
            "planted: f'{selection_path(loop, 1, section)}: planted'",
        ],
    ),
    (
        "a record's path field",
        "data/tune/frame.py",
        'def planted(loop: Loop) -> None:\n    raise ValueError(f"{loop.rounds_path}: planted")\n',
        [
            "planted: f'{loop.rounds_path}: planted'",
            "planted: f'{loop.rounds_path}: planted'",
        ],
    ),
    (
        "a join off a Path parameter",
        "data/tune/util.py",
        'def planted(path: Path, what: str) -> None:\n    raise ValueError(f"{path / what}: planted")\n',
        ["planted: f'{path / what}: planted'", "planted: f'{path / what}: planted'"],
    ),
    (
        "a loop target over Path-bound items",
        "data/tune/util.py",
        (
            "def planted(*paths: Path) -> None:\n"
            "    for path in paths:\n"
            '        raise ValueError(f"{path}: planted")\n'
        ),
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a print of a Path",
        "data/audit/run.py",
        'def planted(out: Path) -> None:\n    print(f"{records_path(out)}: planted")\n',
        [
            "planted: f'{records_path(out)}: planted'",
            "planted: f'{records_path(out)}: planted'",
        ],
    ),
    (
        "a say of a record's text field",
        "data/audit/run.py",
        'def planted(options: Options) -> None:\n    say(f"{options.prompts.texts.opening}: planted")\n',
        [
            "planted: f'{options.prompts.texts.opening}: planted'",
            "planted: f'{options.prompts.texts.opening}: planted'",
            "planted: f'{options.prompts.texts.opening}: planted'",
        ],
    ),
    (
        "a dictionary key raised through a loop variable",
        "data/tune/util.py",
        (
            "def planted(path: Path) -> None:\n"
            '    problems = {f"{path}: planted": True}\n'
            "    for problem in problems:\n"
            "        raise ValueError(problem)\n"
        ),
        ["planted: problem", "planted: f'{path}: planted'"],
    ),
    (
        "a str of a Path handed to a where parameter",
        "data/tune/util.py",
        'def planted(path: Path) -> None:\n    document_of(b"{}", str(path))\n',
        ["planted: str(path)"],
    ),
    (
        "a str.format over a Path",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError('{}: planted'.format(path))\n",
        [
            "planted: '{}: planted'.format(path)",
            "planted: '{}: planted'.format(path)",
        ],
    ),
    (
        "an argparse error over a resolved argument",
        "data/audit/cli.py",
        (
            "def planted(args: argparse.Namespace, out: Path) -> None:\n"
            '    args.command.error(f"{out.resolve()}: planted")\n'
        ),
        [
            "planted: f'{out.resolve()}: planted'",
            "planted: f'{out.resolve()}: planted'",
        ],
    ),
    (
        "a .name off a record",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    raise ValueError(f"{file.name}: planted")\n',
        ["planted: f'{file.name}: planted'", "planted: f'{file.name}: planted'"],
    ),
    (
        "a record dumped whole",
        "data/audit/run.py",
        "def planted(turn: Turn) -> None:\n    raise ValueError(turn.model_dump_json())\n",
        ["planted: turn.model_dump_json()"],
    ),
    (
        "a mapping's key looped into a line",
        "data/tune/round/validate.py",
        'def planted(tags: Tags) -> None:\n    for place in tags.clauses:\n        print(f"{place}: planted")\n',
        ["planted: f'{place}: planted'", "planted: f'{place}: planted'"],
    ),
    (
        "a word_place of a record's field",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    raise ValueError(f"{word_place(file.name)}: planted")\n',
        [
            "planted: f'{word_place(file.name)}: planted'",
            "planted: f'{word_place(file.name)}: planted'",
        ],
    ),
    (
        "a model_validate outside the renderer's wrapper",
        "data/tune/frame.py",
        "def planted(document: dict) -> Loop:\n    return Loop.model_validate(document)\n",
        ["planted: Loop.model_validate(document) outside the renderer's wrapper"],
    ),
    (
        "an exception's string",
        "data/audit/run.py",
        'def planted(path: Path) -> None:\n    try:\n        path.read_bytes()\n    except OSError as error:\n        raise ValueError(f"{error}") from error\n',
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a record built from free text",
        "data/audit/report.py",
        'def planted(turn: Turn) -> MissingUnit:\n    return MissingUnit(session=turn.text, uuid="x")\n',
        ["planted: turn.text builds a record"],
    ),
    (
        "a helper's return printed",
        "data/audit/run.py",
        "def helper(path: Path) -> str:\n    return str(path)\n\n\ndef planted(path: Path) -> None:\n    print(helper(path))\n",
        ["planted: helper(path)"],
    ),
    (
        "a record built from a local bound to free text",
        "data/audit/report.py",
        'def planted(turn: Turn) -> MissingUnit:\n    text = turn.text\n    return MissingUnit(session=text, uuid="x")\n',
        ["planted: text builds a record"],
    ),
    (
        "a record built from free text in a helper",
        "data/audit/records/cover.py",
        "def planted(turn: Turn) -> Copy:\n    return Copy(session_id=turn.text)\n",
        ["planted: turn.text builds a record"],
    ),
    (
        "a caught builtin exception printed",
        "data/audit/records/cover.py",
        'def planted(path: Path) -> None:\n    try:\n        path.mkdir()\n    except FileExistsError as error:\n        print(f"{error}")\n',
        ["planted: f'{error}'", "planted: f'{error}'"],
    ),
    (
        "a record's dump printed past a validator on its free text",
        "data/audit/run.py",
        "from thirdviewbench.contracts.root import Profile\n\n\ndef planted(profile: Profile) -> None:\n    print(profile.model_dump_json())\n",
        ["planted: profile.model_dump_json()"],
    ),
    (
        "a record's dump printed",
        "data/audit/run.py",
        "def planted(turn: Turn) -> None:\n    print(turn.model_dump_json())\n",
        ["planted: turn.model_dump_json()"],
    ),
    (
        "a record's dump written to a file",
        "data/audit/run.py",
        'def planted(turn: Turn, sink: IO[str]) -> None:\n    sink.write(turn.model_dump_json() + "\\n")\n',
        ["planted: turn.model_dump_json() + '\\n'"],
    ),
    (
        "a mapping's keys widened from a record's free text and built into a record",
        "data/audit/report.py",
        (
            "def planted(turns: list[Turn]) -> MissingUnit:\n"
            "    seen: dict = {}\n"
            "    for turn in turns:\n"
            "        seen.setdefault(turn.text, {}).update(dict.fromkeys([turn.text]))\n"
            "    for key in seen:\n"
            '        return MissingUnit(session=key, uuid="x")\n'
            '    raise ValueError("none")\n'
        ),
        ["planted: key builds a record"],
    ),
    (
        "a bounded word handed to a Place",
        "data/tune/frame.py",
        'def planted(file: CandidateFile) -> None:\n    document_of(b"{}", file.name)\n',
        ["planted: file.name"],
    ),
    (
        "a Place built outside the renderer",
        "data/tune/util.py",
        "def planted(path: Path) -> None:\n    raise ValueError(Place(str(path)))\n",
        [
            "planted: Place(str(path))",
            "planted: Place(str(path)) outside the renderer",
        ],
    ),
    (
        "an ErrorLine built outside scrubbed, the route's line made after the needle check",
        "data/audit/call/chat.py",
        "def planted(error: APIStatusError) -> ErrorLine:\n    return ErrorLine(str(error.body))\n",
        ["planted: ErrorLine(str(error.body)) outside its maker"],
    ),
    (
        "a StopReason built outside stop_word, in another module of the scope",
        "data/audit/run.py",
        "def planted(turn: Turn) -> str:\n    return f'stop {StopReason(turn.text)}'\n",
        ["planted: StopReason(turn.text) outside its maker"],
    ),
    (
        "a planned file's path under the store in a plan line, where its place belongs",
        "pack/plan.py",
        (
            "def planted(node: str, item: Planned) -> str:\n"
            '    return f"{node}: {item.in_repository}: {item.size} byte(s)"\n'
        ),
        ["planted: f'{node}: {item.in_repository}: {item.size} byte(s)'"],
    ),
]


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
