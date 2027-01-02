"""What the profile command's tests share: the command run over an action's arguments, with its exit code and what it printed."""

import pytest

from thirdviewbench.cli import build_parser


def run(
    action: str, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> tuple[int | str | None, list[str], list[str]]:
    """The profile command's action over argv: its exit code, its stdout lines, its stderr lines."""

    code: int | str | None = 0
    try:
        args = build_parser().parse_args(["profile", action, *argv])
        args.run(args)
    except SystemExit as ending:
        code = ending.code

    captured = capsys.readouterr()
    return code, captured.out.splitlines(), captured.err.splitlines()
