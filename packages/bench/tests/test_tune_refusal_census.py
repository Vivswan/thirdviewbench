"""The guarantee's census over the audit, the tune loop, the runner and the pack, pinned over the scope as it is: the modules read, the taint over the record modules' fields, and a clean census under the lax reading.

Under the strict reading the tune loop's findings are the sanctioned labels alone. The census
itself is helpers/census/tune.py.
"""

from helpers.census.tune import (
    BOUNDED,
    CLEAN,
    LEFT_OUT,
    LEFT_OUT_PATHS,
    MODELS,
    PATH,
    TEXT,
    TEXT_ATTRS,
    census,
    field_shape,
    sources_of_the_scope,
)


def test_the_census_reads_the_audit_the_tune_loop_the_runner_and_the_pack_but_the_labeling_kit() -> (
    None
):
    """The modules read are the four packages' own, the audit's command module among them, the flags' module and the provider client's home, and none of the labeling kit.

    Among the packages' own: the report, round and prepare packages, the runner's command and its
    replay modules, and the run pack's.
    """

    sources = sources_of_the_scope()

    assert {"data/tune/access.py", "data/tune/commands.py", "data/tune/util.py"} <= set(
        sources
    )
    assert {
        "data/audit/run.py",
        "data/audit/report.py",
        "data/audit/records/records.py",
    } <= set(sources)
    assert {"run/cli.py", "run/replay/contexts.py", "run/replay/generate.py"} <= set(
        sources
    )
    assert {"score/read.py", "score/pass_lines.py"} <= set(sources)
    assert {
        "pack/run.py",
        "pack/work.py",
        "pack/data.py",
        "pack/plan.py",
        "pack/needles.py",
    } <= set(sources)
    assert {"arguments.py", "data/audit/cli.py", "client.py"} <= set(sources)
    assert not any(part in LEFT_OUT for name in sources for part in name.split("/"))
    assert not set(LEFT_OUT_PATHS) & set(sources)


def test_the_taint_reads_the_record_modules_fields_by_type_and_the_rest_by_name() -> (
    None
):
    """A known record's field is read by its own type, a figure, a Literal, a given text and a count clean by type, a str text, a Path a path.

    An unknown root's attribute is text when any record has such a str field, and .name off it
    is text while .name off a path is clean.
    """

    assert field_shape(MODELS["CandidateFile"], "name") == BOUNDED
    assert field_shape(MODELS["Turn"], "text") == TEXT
    assert field_shape(MODELS["CandidateFile"], "sha256") == CLEAN
    assert field_shape(MODELS["Candidate"], "questions") == PATH
    assert field_shape(MODELS["Plan"], "units") == CLEAN
    assert field_shape(MODELS["SectionStatus"], "status") == CLEAN
    assert field_shape(MODELS["SetRun"], "name") == CLEAN
    assert field_shape(MODELS["Session"], "id") == CLEAN
    assert field_shape(MODELS["Ended"], "error") == TEXT
    assert {"model", "name"} <= TEXT_ATTRS
    assert not {"tokenizer", "backend"} & TEXT_ATTRS
    assert not {"sha256", "questions_sha256", "path", "root"} & TEXT_ATTRS


def test_no_line_of_the_audit_or_the_tune_loop_carries_a_stored_value_or_a_path() -> (
    None
):
    """Over the scope as it is, the census finds nothing: no raise, print, error, write, f-string or format carries a path or a record's text, and no call hands one to a parameter its callee sinks."""

    sources = sources_of_the_scope()

    assert census(sources) == {}


# The tune loop's lines that name a file by the basename of a stored path, each a label in a status
# line a command prints and never a refusal, with the one word on why it stays: the strict census's
# sanction table, every entry a finding and nothing else one.
BASENAME_LABELS = {
    ("data/tune/commands.py", "select"): "label",
    ("data/tune/commands.py", "rounds_append"): "label",
    ("data/tune/commands.py", "rounds_status"): "label",
    ("data/tune/commands.py", "lock"): "label",
    ("data/tune/gate.py", "selection_words"): "label",
    ("data/tune/gate.py", "text_of"): "label",
    ("data/tune/locks.py", "text_of"): "label",
}


def strict_findings(sources: dict[str, str]) -> set[tuple[str, str]]:
    """The tune loop's functions the strict census finds a basename, a str() of a path or an exception's text in, by module and function."""

    found = census(sources, strict=True)

    return {
        (module, line.split(":", 1)[0])
        for module, lines in found.items()
        if module.startswith("data/tune/")
        for line in lines
    }


def test_no_refusal_of_the_tune_loop_names_a_file_by_a_basename_outside_the_sanctioned_labels() -> (
    None
):
    """Under the strict reading the tune loop's findings are exactly the sanction table's labels.

    There a basename off a path, file_place() over one and an exception's strerror carry what
    they come off, so every refusal names a file by the place its argument gave or its role in a
    record, never by a stored or resolved path's name, and no OS error by its own words.
    """

    sources = sources_of_the_scope()

    assert strict_findings(sources) == set(BASENAME_LABELS)
    assert set(BASENAME_LABELS.values()) == {"label"}


def test_the_strict_census_names_a_basename_of_a_stored_path_and_a_strerror_in_a_refusal() -> (
    None
):
    """A raise over the basename of a record's path, over file_place() of one, or over an OS error's strerror is a finding under the strict reading alone; the lax reading, which keeps the audit's own lines, says nothing of it."""

    sources = sources_of_the_scope()
    module = "data/tune/frame.py"
    planted = (
        "\n\ndef planted(file: CandidateFile, error: OSError) -> None:\n"
        '    raise ValueError(f"{Path(file.path).name}: {error.strerror}")\n'
        "\n\ndef planted_place(file: CandidateFile) -> None:\n"
        '    raise ValueError(f"{file_place(file.path)}: planted")\n'
    )
    sources[module] = sources[module] + planted

    assert census(sources) == {}
    assert strict_findings(sources) == {
        *BASENAME_LABELS,
        (module, "planted"),
        (module, "planted_place"),
    }
