"""The pack branch of the command tree: data, run, check and upload, each action's parser registered by its own module, mounted by the shared command module.

`thirdviewbench pack data --store DIR --needles FILE`, `thirdviewbench pack run --run DIR --out DIR`,
`thirdviewbench pack check --run DIR --out DIR` and `thirdviewbench pack upload --store DIR --repo NAME
--token-env VAR --needles FILE [--dry-run]`.
"""

from thirdviewbench.arguments import Commands
from thirdviewbench.pack.check import add_pack_check
from thirdviewbench.pack.data import add_pack_data
from thirdviewbench.pack.run import add_pack_run
from thirdviewbench.pack.upload import add_pack_upload


def add_pack(commands: Commands) -> None:
    """The pack branch: the store's plan, one run's archive and its check, and the upload, each action module registering its own action by one line here.

    `thirdviewbench pack data --store DIR --needles FILE`, `thirdviewbench pack run --run DIR --out DIR`,
    `thirdviewbench pack check --run DIR --out DIR` and `thirdviewbench pack upload --store DIR --repo NAME
    --token-env VAR --needles FILE [--dry-run]`.
    """

    parser = commands.add_parser(
        "pack",
        help=(
            "the store and its archives: data, the upload's plan over store/data with the needle scan; run, one run's "
            "archive, store/runs/<tier>/<run_id>, written from its work folder; check, that archive read back against "
            "it; upload, the store mirrored to the private hub dataset repository in one commit"
        ),
    )
    actions = parser.add_subparsers(title="actions", required=True)

    add_pack_data(actions)
    add_pack_run(actions)
    add_pack_check(actions)
    add_pack_upload(actions)
