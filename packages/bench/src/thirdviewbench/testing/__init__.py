"""The helpers the tests of this tree and of a sources tree outside it share, re-exported from one module, so that tree names this module alone and this tree moves its own modules freely behind it.

The members are frozen as data in packages/bench/tests/data/testing/members.txt by module and name, the
adapters facade's form: a member added or dropped is an edit of the list and of this module
together, and a public rename or move of a member turns packages/bench/tests/test_facades.py red
here, before any import in that tree breaks. Nothing is defined here, and no module behind it
imports pytest: a helper bound to pytest stays in its tree's own tests.
"""

from thirdviewbench.testing.boundary import direct_calls
from thirdviewbench.testing.namespaces import contracts_modules
from thirdviewbench.testing.refusals import (
    census,
    package_modules,
    package_types,
    registered_types,
)
from thirdviewbench.testing.runs import (
    OUTPUTS,
    SCAFFOLD,
    options_of,
    pinnable,
    reading,
    summaries_in,
    written,
)
from thirdviewbench.testing.staging import (
    ROW_GROUP_SIZE,
    ZIP_DIR,
    Pinned,
    entry_of,
    files_of,
    gzipped,
    location_of,
    rows_file,
    rows_files,
    rows_of,
    tree_of,
    units_in,
    write_rows,
    zipped,
)

__all__ = [
    "OUTPUTS",
    "ROW_GROUP_SIZE",
    "SCAFFOLD",
    "ZIP_DIR",
    "Pinned",
    "census",
    "contracts_modules",
    "direct_calls",
    "entry_of",
    "files_of",
    "gzipped",
    "location_of",
    "options_of",
    "package_modules",
    "package_types",
    "pinnable",
    "reading",
    "registered_types",
    "rows_file",
    "rows_files",
    "rows_of",
    "summaries_in",
    "tree_of",
    "units_in",
    "write_rows",
    "written",
    "zipped",
]
