"""The companion's host stand-in: one GET per listing and per file, a status or a refused tree as a counted problem, the id form rendered from the position alone, the listing from the boundary's companion, the tree answer and the file bytes.

The declared part is test_survey_companion_declared.py's and the dated table and template prep
test_survey_companion_revisions.py's.
"""

import errno
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey_companion import (
    ALPHA_PATH,
    BETA_PATH,
    COMMIT,
    FILES,
    PREP,
    REBUILT,
    REPOSITORY,
    TREE_PATH,
    StandIn,
    declared_on,
    disk_declaration,
    example_run,
    git_blob_sha,
    github_declaration,
    opened_by,
    opener_over,
    part_of,
    run_of,
    source_over,
    source_with,
    taken,
    written_folder,
)

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.companion import Companion
from thirdviewbench.contracts.survey.run import Message, Run
from thirdviewbench.data.survey.sources import companion as companions
from thirdviewbench.data.survey.sources.companion import Listings, with_companion
from thirdviewbench.data.survey.sources.declared import (
    Boundary,
    OutsideDeclaredError,
    RefusedError,
)
from thirdviewbench.data.survey.sources.formats import hub
from thirdviewbench.data.survey.sources.formats.hub import hub_cost
from thirdviewbench.readers.strict_yaml import validated


def test_the_host_is_asked_once_per_listing_and_file_anonymously_and_the_cache_answers_after(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """One GET lists the tree and one fetches each file, none with the hub's token; the copies sit under the cache by the commit; with the host emptied and the process's listings fresh, the same turn comes from the cache alone."""

    companion = github_declaration()
    before = hub_cost()

    opened, commit = opened_by(
        example_run("alpha"), companion, "companion", "group 0 row 1"
    )
    again, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")

    assert (commit, opened.messages[0].text) == (COMMIT, REBUILT["alpha"])
    assert again.messages == opened.messages
    assert [path for path, _ in stand_in.requests] == [
        f"/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1",
        f"/{REPOSITORY}/{COMMIT}/tasks/DNA/alpha/instruction.md",
    ]
    assert all(authorization is None for _, authorization in stand_in.requests)
    cache = tmp_path / "cache" / "github" / REPOSITORY
    assert (cache / f"{COMMIT}.tree.json").is_file()
    copy = cache / COMMIT / "tasks/DNA/alpha/instruction.md"
    assert copy.read_bytes() == FILES["tasks/DNA/alpha/instruction.md"].encode()
    cost = hub_cost() - before
    assert cost.fetched > 0 and cost.cached > 0

    stand_in.files = {}
    companions.LISTINGS = Listings()
    hub.TREES.clear()
    offline, commit = opened_by(
        example_run("alpha"), companion, "companion", "group 0 row 1"
    )

    assert (commit, offline.messages[0].text) == (COMMIT, REBUILT["alpha"])
    assert len(stand_in.requests) == 2


def test_a_status_from_the_host_is_a_counted_problem_by_its_status(
    stand_in: type[StandIn],
) -> None:
    """A file the tree lists but the host answers 404 or 500 for is the status on the run, the 500 with its attempts after the policy's retries, and a run whose path the listing lacks never asks the host for it."""

    stand_in.statuses = {
        "tasks/DNA/alpha/instruction.md": 404,
        "tasks/RNA/beta/instruction.md": 500,
    }
    companion = github_declaration()

    missing, _ = opened_by(
        example_run("alpha"), companion, "companion", "group 0 row 1"
    )
    failing, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 1")
    unlisted, _ = opened_by(
        example_run("gamma"), companion, "companion", "group 0 row 1"
    )

    assert missing.problems == (f"{companions.UNREAD}: HTTP 404",)
    assert failing.problems == (f"{companions.UNREAD}: HTTP 500 after 2 attempt(s)",)
    assert unlisted.problems == (companions.UNLISTED,)
    asked = [path for path, _ in stand_in.requests]
    assert asked.count(f"/{REPOSITORY}/{COMMIT}/tasks/RNA/beta/instruction.md") == 2
    assert not any("gamma" in path for path in asked)


def test_a_tree_the_host_refuses_is_the_one_problem_on_every_run_of_the_process(
    stand_in: type[StandIn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing the host answers with a status is the status on every run, asked once per process, never once per run."""

    monkeypatch.setattr(hub, "GITHUB_API", f"{hub.GITHUB_API}/none")
    companion = github_declaration()

    first, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")
    second, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 1")

    assert (
        first.problems
        == second.problems
        == (f"{companions.UNREAD}: companion listing: HTTP 404",)
    )
    assert len(stand_in.requests) == 1


@pytest.mark.parametrize(
    ("form", "line"),
    [
        (
            "T{position:{width}d}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position:03q}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position}{position}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T001",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position[0]}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position.index}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{0}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position:<03d}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position!s:.1}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position:>3}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        (
            "T{position:,}",
            "companion.opener.disk.prep.file.id_form: has an id form that is not fixed text around one position, bare or zero-padded to a width",
        ),
        ("{position:03d}", None),
        ("task-{position}", None),
        ("T{position:01d}", None),
    ],
    ids=[
        "a nested placeholder",
        "a format spec the renderer refuses",
        "the position twice",
        "a positional placeholder",
        "a constant form",
        "an index on the position",
        "an attribute of the position",
        "a numbered placeholder",
        "a left-aligned width",
        "a conversion with a precision",
        "a right-aligned width",
        "grouping",
        "a plain width",
        "a word before the position",
        "a width under the listing",
    ],
)
def test_an_id_form_is_validated_by_rendering_it_once_from_the_position_alone(
    form: str, line: str | None, tmp_path: Path
) -> None:
    """A form outside the grammar, fixed text around one position, bare or zero-padded to a width, could render one id for two positions, fail at run or reach into the position: refused at declaration by place and kind.

    A left alignment or a precision cuts a wider number. A form inside the grammar renders every
    integer to its own id by construction, a width under the listing included, since zero
    padding never cuts.
    """

    declaration = opener_over(tmp_path, prep={**PREP, "id_form": form})

    if line is None:
        assert source_over(tmp_path, declaration).companion is not None
        return

    with pytest.raises(RefusalError) as refused:
        source_over(tmp_path, declaration)

    assert refused.value.problems() == [line]


def test_a_rebuilt_word_on_another_kind_is_refused_by_place_and_reason_through_the_renderer() -> (
    None
):
    """The contract's renderer names the field and the rule's sentence, never a bare value_error, for the rebuilt word on a kind outside the two and for a kind against its role.

    A rebuilt assistant turn outside the closing place is refused by the run, by position.
    """

    rebuilt = {
        "role": "system",
        "text": "x",
        "tool_calls": [],
        "kind": "system",
        "provenance": "rebuilt",
    }
    against = {
        "role": "tool",
        "text": "x",
        "tool_calls": [],
        "kind": "human",
        "provenance": "recorded",
    }

    with pytest.raises(RefusalError) as refused_word:
        validated(rebuilt, Message)
    with pytest.raises(RefusalError) as refused_kind:
        validated(against, Message)

    assert refused_word.value.problems() == [
        "provenance: is rebuilt on a turn whose kind is neither human nor assistant"
    ]
    assert refused_kind.value.problems() == ["kind: is no kind of the message's role"]

    misplaced = {
        **example_run("alpha").model_dump(),
        "messages": [
            {**rebuilt, "role": "assistant", "kind": "assistant"},
            {**against, "role": "user", "kind": "human"},
        ],
    }
    with pytest.raises(RefusalError) as refused_place:
        validated(misplaced, Run)

    assert refused_place.value.problems() == [
        "messages.0.provenance: is rebuilt outside the opening human turn and the closing assistant turn"
    ]


@pytest.mark.parametrize(
    ("slug", "kind", "position"),
    [("a\\b", "DNA", 1), ("C#", "DNA", 1), ("test?2", "RNA", 3)],
    ids=["a backslash", "a hash", "a question mark"],
)
def test_a_slug_character_outside_the_class_is_refused_before_any_request(
    stand_in: type[StandIn], slug: str, kind: str, position: int
) -> None:
    """A slug with a character outside letters, digits, dash, underscore and dot reaches neither the host nor the disk: a run recording it is outside the form, the door refuses it by kind, and a listed entry holding one refuses the listing by its position.

    Without this a backslash or a URL delimiter in a record would be read or sent as written.
    """

    companion = github_declaration()
    path = f"tasks/{kind}/{slug}/instruction.md"
    run = run_of({"id": "run-odd", "task": slug, "kind": kind, "path": path})

    outside, _ = opened_by(run, companion, "companion", "group 0 row 1")
    with pytest.raises(OutsideDeclaredError, match=r"form$") as refused:
        declared_on(companion).companion_bytes(part_of(companion), COMMIT, path)

    assert outside.problems == (companions.OUTSIDE_FORM,)
    assert str(refused.value) == "a path outside the companion's form"
    assert stand_in.requests == []

    stand_in.files = {**stand_in.files, path: b"Count package reads.\n"}
    listed, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 2")

    assert listed.problems == (
        f"{companions.UNREAD}: companion entry {position}: a character outside the slug's class",
    )
    assert [asked for asked, _ in stand_in.requests] == [
        f"/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"
    ]


@pytest.mark.usefixtures("fresh_listings")
def test_a_request_refused_by_text_touches_the_declared_folder_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admission is by text, before anything is touched.

    Once the boundary stands, a path outside the form, a path with a parent segment, a commit
    outside the table and a source without a companion each cost the declared folder no lstat,
    readlink or stat; the admitted read of the same folder stats it, the positive control.
    """

    folder = written_folder(tmp_path)
    declared = Companion(**disk_declaration(folder))
    boundary = declared_on(declared)
    part = part_of(declared)
    counts = {"lstat": 0, "readlink": 0, "stat": 0}

    def counted(name: str, call: Callable[..., object]) -> Callable[..., object]:
        def spy(path: object, *rest: object, **named: object) -> object:
            if str(path).startswith(str(folder)):
                counts[name] += 1
            return call(path, *rest, **named)

        return spy

    for name in counts:
        monkeypatch.setattr(os, name, counted(name, getattr(os, name)))

    with pytest.raises(OutsideDeclaredError):
        boundary.companion_bytes(part, COMMIT, "tasks/DNA/../alpha/instruction.md")
    with pytest.raises(OutsideDeclaredError):
        boundary.companion_bytes(part, COMMIT, "notes/README.md")
    with pytest.raises(OutsideDeclaredError):
        boundary.companion_bytes(part, "0" * 40, ALPHA_PATH)
    with pytest.raises(OutsideDeclaredError):
        boundary.companion_entries(part, "0" * 40)
    with pytest.raises(OutsideDeclaredError):
        Boundary.of(source_with((), None)).companion_entries(part, COMMIT)
    untouched = dict(counts)

    assert (
        boundary.companion_bytes(part, COMMIT, ALPHA_PATH) == FILES[ALPHA_PATH].encode()
    )
    assert untouched == {"lstat": 0, "readlink": 0, "stat": 0}
    assert sum(counts.values()) > 0


@pytest.mark.usefixtures("fresh_listings")
def test_the_listing_and_its_key_come_from_the_boundary_s_companion_alone(
    tmp_path: Path,
) -> None:
    """The companion a read goes through is the boundary's own: a source carrying another companion declaration changes nothing, so the listing cached under the boundary's companion never stands in for another's.

    Two disk companions at one commit under one prep, one holding alpha and beta and one beta
    alone: alpha read through the first boundary opens, and read through the second is unlisted,
    whichever source each pairs with and in either order.
    """

    both = Companion(**disk_declaration(written_folder(tmp_path / "both")))
    beta_alone = Companion(
        **disk_declaration(
            written_folder(tmp_path / "beta", {BETA_PATH: FILES[BETA_PATH]})
        )
    )
    source_both = replace(source_with((), both), opener_place="companion")
    source_beta = replace(source_with((), beta_alone), opener_place="companion")
    through_both = Boundary.of(source_both)
    through_beta = Boundary.of(source_beta)

    mismatched, _ = taken(
        with_companion(
            example_run("alpha"), {}, source_beta, through_both, "group 0 row 1"
        )
    )
    matched, _ = taken(
        with_companion(
            example_run("alpha"), {}, source_beta, through_beta, "group 0 row 1"
        )
    )
    other_mismatch, _ = taken(
        with_companion(
            example_run("alpha"), {}, source_both, through_beta, "group 0 row 1"
        )
    )
    other_match, _ = taken(
        with_companion(
            example_run("alpha"), {}, source_both, through_both, "group 0 row 1"
        )
    )

    assert (mismatched.problems, mismatched.messages[0].provenance) == ((), "rebuilt")
    assert mismatched.messages[0].text == other_match.messages[0].text
    assert matched.problems == (companions.UNLISTED,)
    assert other_mismatch.problems == (companions.UNLISTED,)


@pytest.mark.parametrize("target", ["outside", "inside"])
@pytest.mark.usefixtures("fresh_listings")
def test_a_listed_link_is_refused_by_position_and_the_plain_file_read(
    tmp_path: Path, target: str
) -> None:
    """A listed entry that is a symbolic link, to a file beside the root or to one inside it, refuses the listing by the entry's position under one rule, and a read of it is refused past the listing too, while the plain file beside it is read.

    Without this a link's target would supply the rebuilt human turn.
    """

    folder = written_folder(tmp_path)
    linked = folder / COMMIT / "tasks/DNA/alpha/instruction.md"
    linked.unlink()
    outside = tmp_path / "outside" / "instruction.md"
    outside.parent.mkdir()
    outside.write_text("Outside package.\n", encoding="utf-8")
    inside = folder / COMMIT / "tasks/RNA/beta/instruction.md"
    linked.symlink_to(outside if target == "outside" else inside)
    companion = Companion(**disk_declaration(folder))

    boundary = declared_on(companion)
    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )
    with pytest.raises(RefusedError, match=r"a link$"):
        boundary.companion_bytes(
            part_of(companion), COMMIT, "tasks/DNA/alpha/instruction.md"
        )
    plain = boundary.companion_bytes(
        part_of(companion), COMMIT, "tasks/RNA/beta/instruction.md"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: companion entry 1: a link",),
        None,
    )
    assert plain == FILES["tasks/RNA/beta/instruction.md"].encode()
    assert str(folder) not in " ".join(opened.problems)


@pytest.mark.usefixtures("fresh_listings")
def test_an_earlier_folder_the_scan_cannot_read_refuses_the_listing_and_shifts_no_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder the scan cannot list, sorting before the run's own, refuses the whole listing by kind on every run, so no later file takes an earlier position.

    The denial is injected at the scan, as the root check's pin injects at its walk, since CI
    runs as root, where a read bit taken away denies nothing.
    """

    folder = written_folder(tmp_path)
    earlier = folder / COMMIT / "tasks" / "DNA"
    scandir = os.scandir

    def scan_refusing_earlier(path: object, *args: object, **kwargs: object) -> object:
        if Path(os.fspath(path)) == earlier:
            raise PermissionError(errno.EACCES, "Permission denied", str(earlier))

        return scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", scan_refusing_earlier)
    companion = Companion(**disk_declaration(folder))

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: companion listing: Permission denied",),
        None,
    )
    assert opened.messages == example_run("beta").messages
    assert str(folder) not in " ".join(opened.problems)


@pytest.mark.usefixtures("fresh_listings")
def test_a_folder_whose_probe_fails_refuses_the_listing_before_any_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder whose kind the scan cannot tell, sorting before the run's own, refuses the whole listing by kind, where a walk would have counted it as a file and handed the next file its id.

    The same listing whole gives the second file T002, the agreement control.

    The failure is injected at the planted folder's stat, since no mode denies a stat to root.
    """

    folder = written_folder(tmp_path)
    earlier = folder / COMMIT / "tasks" / "DNA"
    companion = Companion(**disk_declaration(folder))

    whole, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 2")

    assert whole.messages[0].text == REBUILT["beta"]

    stat = Path.stat

    def stat_refused_at_the_planted_folder(
        self: Path, *, follow_symlinks: bool = True
    ) -> os.stat_result:
        if self == earlier:
            raise OSError(errno.EIO, "Input/output error", str(self))

        return stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat_refused_at_the_planted_folder)
    companions.LISTINGS = Listings()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: companion listing: Input/output error",),
        None,
    )
    assert opened.messages == example_run("beta").messages


def beta_entry() -> dict[str, object]:
    """The second file's well-formed tree entry, git's blob sha by hand."""

    return {
        "path": BETA_PATH,
        "type": "blob",
        "mode": "100644",
        "sha": git_blob_sha(FILES[BETA_PATH].encode()),
    }


@pytest.mark.parametrize(
    ("entry", "line"),
    [
        (
            {"mode": "100644", "type": "blob", "sha": "0" * 40},
            "tree.0.path: Field required",
        ),
        (
            {"path": "", "mode": "100644", "type": "blob", "sha": "0" * 40},
            "tree.0.path: String should have at least 1 character",
        ),
        (
            {"path": ALPHA_PATH, "mode": "100644", "sha": "0" * 40},
            "tree.0.type: Field required",
        ),
        (
            {"path": ALPHA_PATH, "mode": "100644", "type": [], "sha": "0" * 40},
            "tree.0.type: Input should be 'blob', 'tree' or 'commit'",
        ),
        (
            {"path": ALPHA_PATH, "mode": "100644", "type": {"a": 1}, "sha": "0" * 40},
            "tree.0.type: Input should be 'blob', 'tree' or 'commit'",
        ),
        (
            {"path": ALPHA_PATH, "mode": 33188, "type": "blob", "sha": "0" * 40},
            "tree.0.mode: Input should be a valid string",
        ),
        (
            {"path": ALPHA_PATH, "mode": "100644", "type": "blob", "sha": "abc"},
            "tree.0.sha: String should match pattern '^[0-9a-f]{40}$'",
        ),
        (
            {
                "path": "tasks/DNA/../alpha/instruction.md",
                "mode": "100644",
                "type": "blob",
                "sha": "0" * 40,
            },
            "tree.0.path: has a path that is not its own one spelling",
        ),
    ],
    ids=[
        "no path",
        "an empty path",
        "no type",
        "a list type",
        "an object type",
        "a mode that is no string",
        "a sha that is no commit",
        "a path with a parent segment",
    ],
)
def test_a_tree_entry_outside_its_contract_is_refused_by_place_and_kind(
    stand_in: type[StandIn], tmp_path: Path, entry: dict[str, object], line: str
) -> None:
    """The earlier entry of a two-entry tree outside the contract refuses the listing by the renderer's place and kind before any id, so the second file never takes the first id and no file is fetched, and the refused answer leaves no copy.

    Without this an empty path dropped out of the listing and a list in the type raised the
    interpreter's own error.
    """

    stand_in.entries = [entry, beta_entry()]
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: companion listing: {line}",),
        None,
    )
    assert opened.messages == example_run("beta").messages
    assert [asked for asked, _ in stand_in.requests] == [TREE_PATH]
    assert not (
        tmp_path / "cache" / "github" / REPOSITORY / f"{COMMIT}.tree.json"
    ).exists()


def test_a_tree_answer_with_fields_beyond_the_contract_passes_and_the_companion_reads(
    stand_in: type[StandIn],
) -> None:
    """A field the API adds, at the top of the answer or on an entry, is the hub's record and not ours: it is kept unread, refuses nothing, and the companion reads the file; without this an API addition would refuse every listing."""

    stand_in.tree_extra = {"next_page": None}
    stand_in.entries = [
        {
            "path": ALPHA_PATH,
            "type": "blob",
            "mode": "100644",
            "sha": "0" * 40,
            "added": 1,
        },
        beta_entry(),
    ]
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (commit, opened.messages[0].text, opened.problems) == (
        COMMIT,
        REBUILT["beta"],
        (),
    )


def test_a_submodule_entry_beside_the_blobs_passes_and_is_no_candidate(
    stand_in: type[StandIn],
) -> None:
    """A commit entry, a submodule, is a real answer and passes the contract, and even in the form's shape it is neither file nor folder, so it takes no position and is never fetched; without this a repository with a submodule refused every listing."""

    stand_in.entries = [
        {"path": ALPHA_PATH, "type": "blob", "mode": "100644", "sha": "0" * 40},
        {
            "path": "tasks/DNA/aaa/instruction.md",
            "type": "commit",
            "mode": "160000",
            "sha": "1" * 40,
        },
        beta_entry(),
    ]
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (commit, opened.messages[0].text) == (COMMIT, REBUILT["beta"])
    asked = [asked for asked, _ in stand_in.requests]
    assert asked == [TREE_PATH, f"/{REPOSITORY}/{COMMIT}/{BETA_PATH}"]


@pytest.mark.parametrize(
    ("planted", "value", "line"),
    [
        (
            "entries",
            [{"path": ALPHA_PATH, "mode": "100644", "sha": "0" * 40}],
            "tree.0.type: Field required",
        ),
        ("cut_tree", True, "no JSON in the tree answer"),
        ("truncated", True, "the tree is cut at the API's cap"),
        (
            "tree_text",
            f'{{"sha": "{COMMIT}", "tree": [], "truncated": false, "extra": NaN}}'.encode(),
            "no JSON in the tree answer",
        ),
        (
            "tree_text",
            f'{{"sha": "{COMMIT}", "tree": [], "truncated": false, "extra": 1e309}}'.encode(),
            "no JSON in the tree answer",
        ),
        (
            "tree_text",
            f'{{"sha": "{COMMIT}", "tree": [], "truncated": 1e309, "truncated": false}}'.encode(),
            "no JSON in the tree answer",
        ),
    ],
    ids=[
        "an entry without its type",
        "a JSON cut under its own Content-Length",
        "a tree cut at the API's cap",
        "a NaN in an extra field",
        "a 1e309 in an extra field",
        "a repeated key hiding an overflow",
    ],
)
def test_a_refused_tree_answer_leaves_no_copy_and_the_next_read_fetches_again(
    stand_in: type[StandIn], tmp_path: Path, planted: str, value: object, line: str
) -> None:
    """A tree answer refused after it arrived, outside its contract, no JSON a reader can write back (a NaN or a 1e309 in any field) or cut at the cap, is published nowhere, so the next read asks the host again and the whole answer rebuilds the turn.

    Without this the refused bytes sat under the cache and every later read trusted them.
    """

    clears: dict[str, object] = {
        "entries": None,
        "cut_tree": False,
        "truncated": False,
        "tree_text": None,
    }
    setattr(stand_in, planted, value)
    companion = github_declaration()
    tree_copy = tmp_path / "cache" / "github" / REPOSITORY / f"{COMMIT}.tree.json"

    refused, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 2")

    assert refused.problems == (f"{companions.UNREAD}: companion listing: {line}",)
    assert not tree_copy.exists()

    setattr(stand_in, planted, clears[planted])
    companions.LISTINGS = Listings()
    whole, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 2")

    assert whole.messages[0].text == REBUILT["beta"]
    assert tree_copy.is_file()
    assert [asked for asked, _ in stand_in.requests].count(TREE_PATH) == 2


def test_a_body_a_short_content_length_hides_is_refused_by_the_listing_s_hash(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """A host sending the whole file under a Content-Length of eleven shows the client eleven bytes alone: the prefix is not the listing's blob, so it is refused as differing and nothing is cached.

    Without this the prefix was rebuilt as the instruction and kept.
    """

    stand_in.short = {BETA_PATH}
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: differs from the listing",),
        None,
    )
    assert opened.messages == example_run("beta").messages
    assert not (
        tmp_path / "cache" / "github" / REPOSITORY / COMMIT / BETA_PATH
    ).exists()


def test_a_host_that_compresses_on_request_is_asked_for_identity_and_answers_whole(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """The reader asks the host for identity encoding on the tree and the file, so a host that compresses on request sends the bytes as they are and both answers are taken whole.

    Without this the decoded body was held against the encoded Content-Length and a complete
    answer was refused as cut.
    """

    stand_in.compressing = True
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (commit, opened.messages[0].text) == (COMMIT, REBUILT["beta"])
    assert stand_in.encodings == ["identity", "identity"]
    copy = tmp_path / "cache" / "github" / REPOSITORY / COMMIT / BETA_PATH
    assert copy.read_bytes() == FILES[BETA_PATH].encode()


def test_a_file_whose_bytes_are_not_the_listing_s_is_refused_and_not_cached(
    stand_in: type[StandIn], tmp_path: Path
) -> None:
    """A well-formed body whose git blob hash is not the one the tree lists is refused as differing from the listing, by kind alone, and nothing is cached, while the tree itself stays published.

    Without this a file edited behind the listing would rebuild the turn.
    """

    stand_in.shas = {BETA_PATH: git_blob_sha(b"another instruction\n")}
    companion = github_declaration()

    opened, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (opened.problems, commit) == (
        (f"{companions.UNREAD}: differs from the listing",),
        None,
    )
    cache = tmp_path / "cache" / "github" / REPOSITORY
    assert not (cache / COMMIT / BETA_PATH).exists()
    assert (cache / f"{COMMIT}.tree.json").is_file()


@pytest.mark.parametrize(
    ("planted", "kind"),
    [("partial", "HTTP 206"), ("cut", "cut")],
    ids=["a 206 reply", "a body short of its Content-Length"],
)
def test_an_incomplete_file_answer_is_refused_and_nothing_is_cached(
    stand_in: type[StandIn], tmp_path: Path, planted: str, kind: str
) -> None:
    """A partial-content reply or a body shorter than its Content-Length is refused by kind with no copy written under the cache, so the next read asks the host again and the whole file then rebuilds the turn.

    Without this a cut instruction would be cached and rebuilt as if whole.
    """

    path = "tasks/RNA/beta/instruction.md"
    setattr(stand_in, planted, {path})
    companion = github_declaration()
    copy = tmp_path / "cache" / "github" / REPOSITORY / COMMIT / path

    refused, commit = opened_by(
        example_run("beta"), companion, "companion", "group 0 row 2"
    )

    assert (refused.problems, commit) == ((f"{companions.UNREAD}: {kind}",), None)
    assert not copy.exists()

    setattr(stand_in, planted, set())
    whole, _ = opened_by(example_run("beta"), companion, "companion", "group 0 row 2")

    assert whole.messages[0].text == REBUILT["beta"]
    assert copy.read_bytes() == FILES[path].encode()
    asked = [asked for asked, _ in stand_in.requests]
    assert asked.count(f"/{REPOSITORY}/{COMMIT}/{path}") == 2


def test_a_tree_entry_with_a_link_mode_is_refused_by_position(
    stand_in: type[StandIn],
) -> None:
    """A blob the tree marks with git's link mode is a symbolic link the raw host would serve as its target's path: the listing refuses it by position and the file is never fetched.

    Without this a link in the repository would open a run with a path as its turn.
    """

    stand_in.modes = {"tasks/RNA/beta/instruction.md": "120000"}
    companion = github_declaration()

    opened, _ = opened_by(example_run("alpha"), companion, "companion", "group 0 row 1")

    assert opened.problems == (f"{companions.UNREAD}: companion entry 2: a link",)
    assert [asked for asked, _ in stand_in.requests] == [
        f"/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"
    ]
