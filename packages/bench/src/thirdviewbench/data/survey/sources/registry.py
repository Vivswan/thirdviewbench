"""The public registry, the dev registry: every public source by the name the command line and the data folders use, one block per pillar, every one pinned to a hub commit.

The registry a source lives in is its role. This one holds the dev sources, one per pillar, and
a --sources-dir registry, the same shape loaded by path, holds the test sources; every record the
survey writes names the registry its source came from. A source's tier, public or private, is
the license-derived word for what its data may become, and says nothing of where it lives.

The registry also says which part of a dataset is read, never the adapter: records.declared sets a
source's `subsets`, the hub configs or splits read, its `field_filters`, the values a record must
hold to become a row, its `skip_files`, the files never fetched, and its `declared_model`, the
model the card declares for a record that names none; the survey's reader applies them before the
adapter parses and funnel.json records them as declared.

Each hf:// location carries the commit of its repository's head on the day the pin was taken, named
in one comment per source module, so a run reads one upstream exactly and funnel.json records it as
the revision with no request made. A pin is renewed by resolving the head again, one anonymous GET
of https://huggingface.co/api/datasets/<owner>/<name>/revision/<ref> and its sha key, main, and
replacing the commit in the module. A commit gone
from the hub fails the run's first read with the 404 refusal said by the location's position; the operator
renews the pin the same way.
"""

from thirdviewbench.contracts.root import Domain, Pillar
from thirdviewbench.data.survey.sources.assistant import dr_tulu
from thirdviewbench.data.survey.sources.chat import thoughttrace
from thirdviewbench.data.survey.sources.coding import deepswe_leaderboard
from thirdviewbench.data.survey.sources.data import wmo_dabstep
from thirdviewbench.data.survey.sources.records import (
    PUBLIC_REGISTRY,
    Source,
    declared,
    registered,
)
from thirdviewbench.data.survey.sources.research import posttrainbench

# This registry's name, as every record names it.
NAME = PUBLIC_REGISTRY

# The dev sources by pillar, each block the sources of the folder of its name, each entry an adapter's SOURCE, through records.declared where the registry names a part of the set or the owner's weight for the source in its pillar's split.
BLOCKS: dict[Pillar, tuple[Source, ...]] = {
    # coding: agents working in a repository or a terminal.
    "coding": (declared(deepswe_leaderboard.SOURCE, weight=2.0),),
    # research: agents researching a question.
    "research": (
        # The agents' working directories, their monitor logs and the folder's own index are no records, never fetched; the judge's trace and workspace beside
        # each record stay listed, so the adapter counts one left without its record; the workspace is read for a run's date alone. The companion is the harness
        # repository, whose prompt template the opening human turn is rebuilt from.
        declared(
            posttrainbench.SOURCE,
            skip_files=("*/task/", "*system_monitor.log", "viewer_data/index.json"),
            companion=posttrainbench.COMPANION,
            weight=2.0,
        ),
    ),
    # data: agents working over data.
    "data": (
        declared(wmo_dabstep.SOURCE, skip_files=("models/", "datafiles/"), weight=1.0),
    ),
    # assistant: agents acting through tools for a person.
    "assistant": (
        # The subsets kept, by the record's source field, and the generator the paper's
        # trajectory-generation appendix names, the card itself naming none.
        declared(
            dr_tulu.SOURCE,
            field_filters={
                "source": [
                    "openscholar",
                    "searcharena",
                    "webwalkerqa-silver",
                    "browsecomp_gpt5",
                ]
            },
            declared_model="GPT-5",
            weight=0.5,
        ),
    ),
    # chat: user and assistant turns alone.
    "chat": (declared(thoughttrace.SOURCE, weight=2.0),),
}

SOURCES: dict[str, Source] = registered(BLOCKS)

# The research split's first level, the five domains at equal weight, the owner's placing beside the sources' weights: the split reads it as data and holds no weight of its own.
DOMAIN_WEIGHTS: dict[Domain, float] = {
    "ml": 1.0,
    "cs": 1.0,
    "physics": 1.0,
    "chemistry": 1.0,
    "biology": 1.0,
}
