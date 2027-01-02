"""The code the tests' runs name: one tree id planted by hand, which no clone has.

The helpers hand it to every run's options and conftest's autouse patch to every command line, so
no test reads git for the code and an uncommitted edit under the tree refuses no test.
"""

from thirdviewbench.contracts.code import TreeCode

# The code every test run names.
CODE = TreeCode(id="c0de" * 16)

# Another run's code, which a resume under CODE refuses.
OTHER_CODE = TreeCode(id="0dd" * 21 + "0")
