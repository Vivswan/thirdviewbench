"""The planted leaks the build census must name, one per rule, and the positions and fixed words it must pass, one per sanitizer, each appended to a module of the scope; the census itself is helpers/census/build.py."""

import pytest
from helpers.census.build import census, sources_of_the_scope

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
        "data/build/build/build.py",
        'def planted(path: Path) -> None:\n    raise TierError(f"{path}: planted")\n',
        ["planted: f'{path}: planted'", "planted: f'{path}: planted'"],
    ),
    (
        "a Path parameter raised whole through the helper",
        "data/build/build/build.py",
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
        "data/build/build/build.py",
        'def planted(item: Kept) -> None:\n    raise TierError(f"{item.source}: planted")\n',
        ["planted: f'{item.source}: planted'", "planted: f'{item.source}: planted'"],
    ),
    (
        "a session holder handed one level down",
        "data/build/build/build.py",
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
        "data/build/build/build.py",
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
        "data/build/build/build.py",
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
        "data/build/embed/embed.py",
        (
            "def planted(row: EmbeddingRow) -> None:\n"
            '    words = f"{row.embed_model}"\n'
            "    raise StoreError(words)\n"
        ),
        ["planted: words", "planted: f'{row.embed_model}'"],
    ),
    (
        "a resolved path's basename raised",
        "data/build/build/build.py",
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
        "data/build/embed/embeddings.py",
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
        "data/build/check/notices.py",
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
        "data/build/build/landing.py",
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
        "data/build/folder/listing.py",
        "def planted(error: OSError) -> None:\n    print(error.filename)\n",
        ["planted: error.filename"],
    ),
    (
        "an OS error bound by an except clause over Exception, printed whole",
        "data/build/embed/embeddings.py",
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
        "data/build/folder/listing.py",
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
        "data/build/embed/embeddings.py",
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
        "data/build/build/build.py",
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
        "data/build/build/build.py",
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
        "data/build/build/build.py",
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
        "data/build/build/tier.py",
        (
            "def planted(source: Listed) -> None:\n"
            '    raise TierError(f"{table_path(source, SESSIONS_FILE)}: planted")\n'
        ),
    ),
    (
        "a session's id and a record's line",
        "data/build/build/build.py",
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
        "data/build/build/build.py",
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
        "data/build/embed/embed.py",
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
