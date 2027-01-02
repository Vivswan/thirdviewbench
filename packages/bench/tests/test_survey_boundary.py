"""The boundary census: the hub's and the system's primitives are named in declared.py, where the boundary is, and in hub.py, where they live, and nowhere else in the survey.

So no reader or adapter can read a location the declaration excludes or print its path. The
scanner is the package's (thirdviewbench.testing.boundary), the one a sources tree outside this
repository calls over its own modules.
"""

from pathlib import Path

from thirdviewbench.data.survey import run
from thirdviewbench.testing import direct_calls

SURVEY = Path(run.__file__).parent
SOURCES = SURVEY / "sources"
SOURCES_PACKAGE = "thirdviewbench.data.survey.sources"

# Where the package tree starts: the folder `thirdviewbench` sits in.
SRC = SURVEY.parents[2]

# Where a primitive may be named: the boundary, and the primitives' own home.
HOMES = frozenset({SOURCES / "declared.py", SOURCES / "formats" / "hub.py"})


def test_no_module_of_the_survey_reaches_a_primitive_past_the_boundary() -> None:
    """A reader or adapter opening, listing or probing a location itself would read what the declaration excludes or print a stored path, and nothing else would notice.

    Every module of the survey but the boundary and the primitives' home names none of the hub's
    primitives, and none under sources/ reads or lists the disk itself.
    """

    found = {}
    for module in sorted(SURVEY.rglob("*.py")):
        if module in HOMES:
            continue

        package = ".".join(module.parent.relative_to(SRC).parts)
        calls = direct_calls(
            module, with_disk=SOURCES in module.parents, package=package
        )
        if calls:
            found[str(module.relative_to(SURVEY))] = calls

    assert found == {}


def test_a_planted_direct_call_turns_the_census_red(tmp_path: Path) -> None:
    """The census is seen failing: a stand-in adapter importing the hub's open, reaching its listing as hub.<name>, through an alias and through the facade's name, opening a path and reading one is reported line by line.

    zipfile's member stream by the class's own name is not, nor tarfile's open over a stream
    imported bare: the fileobj keyword clears the bare name as it clears the qualified call.
    """

    planted = tmp_path / "planted.py"
    planted.write_text(
        "import zipfile\n"
        "from pathlib import Path\n"
        "from tarfile import open\n"
        "from thirdviewbench.data.survey.sources.formats import hub\n"
        "from thirdviewbench.data.survey.sources.formats.hub import opened\n"
        "from .formats.hub import HubFile\n"
        "import thirdviewbench.data.survey.sources.formats.hub as client\n"
        "from thirdviewbench.adapters import hub as taken\n"
        "\n"
        "\n"
        "def rows(location: str) -> bytes:\n"
        "    hub.hub_entries(location)\n"
        "    client.hub_entries(location)\n"
        "    taken.hub_entries(location)\n"
        '    with open(location, "rb") as file:\n'
        "        file.read()\n"
        "    zipfile.ZipFile.open(zipfile.ZipFile(location), location).read()\n"
        '    open(mode="r:", fileobj=file)\n'
        "    return Path(location).read_bytes()\n",
        encoding="utf-8",
    )

    assert direct_calls(planted, with_disk=True, package=SOURCES_PACKAGE) == [
        "planted.py:5: imports opened from hub",
        "planted.py:6: imports HubFile from hub",
        "planted.py:12: hub.hub_entries",
        "planted.py:13: client.hub_entries",
        "planted.py:14: taken.hub_entries",
        "planted.py:15: open()",
        "planted.py:19: .read_bytes()",
    ]
