"""The guarantee's census over the root commands, pinned over the scope as it is: the modules read, the taint over the contracts' fields and the listing, the exempting tables, and a clean census; the census itself is helpers/census/build.py."""

from helpers.census.build import (
    AS_GIVEN,
    GIVEN,
    OWN_WORDS,
    RELATIVE,
    RESOLVED,
    TEXT,
    census,
    field_shape,
    fields_of,
    holds_text,
    models,
    shape_of_type,
    shared_names,
    sources_of_the_scope,
    text_field_names,
)

from thirdviewbench import contracts
from thirdviewbench.arguments import Resolved
from thirdviewbench.data.build.folder.listing import Listed, Relative


def test_the_census_reads_the_build_package_with_its_command_module() -> None:
    """The modules read are the package's own, the draft's and the root branch's command module among them, and none of the audit's, the survey's or the tune's."""

    sources = sources_of_the_scope()

    assert {
        "data/build/build/build.py",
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
        "data/build/embed/embed.py",
        "data/build/embed/embeddings.py",
        "data/build/check/notices.py",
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
