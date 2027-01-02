"""The denial-pin reader the pre-commit hook runs over test modules: every shape a reviewer found the text scan missing or wrongly refusing, read by the parser; a text that is no Python is a finding; main prints the lines and exits by them."""

import io
import json
import sys

import pytest

from thirdviewbench.hooks.denial_pins import (
    CLEAN,
    FAILED,
    FOUND,
    MODE_REMOVES_RIGHTS,
    NOT_PYTHON,
    NOT_RELATIVE,
    SKIP_ON_ROOT,
    UID,
    USAGE,
    findings,
    main,
    run,
)

# A module's text ending in one call, each refused at its opening line with its kind; a call over two lines is named by the first.
REFUSED = {
    "zero": ("p.chmod(0)", MODE_REMOVES_RIGHTS),
    "zero through str": ("os.chmod(str(p), 0)", MODE_REMOVES_RIGHTS),
    "read-only through a nested path": (
        'os.chmod(p.parent / "x", 0o400)',
        MODE_REMOVES_RIGHTS,
    ),
    "zero on a Path call": ("Path(p).chmod(0)", MODE_REMOVES_RIGHTS),
    "owner execute alone": ("p.chmod(0o100)", MODE_REMOVES_RIGHTS),
    "owner write alone": ("p.chmod(0o200)", MODE_REMOVES_RIGHTS),
    "owner write and execute": ("p.chmod(0o300)", MODE_REMOVES_RIGHTS),
    "execute everywhere": ("p.chmod(0o111)", MODE_REMOVES_RIGHTS),
    "read-only everywhere": ("p.chmod(0o444)", MODE_REMOVES_RIGHTS),
    "read and execute": ("p.chmod(0o555)", MODE_REMOVES_RIGHTS),
    "read-only by keyword": ("os.chmod(p, mode=0o500)", MODE_REMOVES_RIGHTS),
    "spaces inside the parens": ("p.chmod( 0o400 )", MODE_REMOVES_RIGHTS),
    "a space before the paren": ("p.chmod (0)", MODE_REMOVES_RIGHTS),
    "parenthesized mode": ("p.chmod((0))", MODE_REMOVES_RIGHTS),
    "digit separator": ("p.chmod(0o_400)", MODE_REMOVES_RIGHTS),
    "decimal": ("p.chmod(256)", MODE_REMOVES_RIGHTS),
    "leading zeros": ("p.chmod(0o00400)", MODE_REMOVES_RIGHTS),
    "separator inside": ("p.chmod(0o4_00)", MODE_REMOVES_RIGHTS),
    "a keyword after the mode": (
        "os.chmod(p, 0, follow_symlinks=False)",
        MODE_REMOVES_RIGHTS,
    ),
    "a comment inside the call": (
        "os.chmod(p,  # target (temporary)\n    0)",
        MODE_REMOVES_RIGHTS,
    ),
    "a paren in a comment": ("os.chmod(p,  # )\n    0o400)", MODE_REMOVES_RIGHTS),
    "the mode on the next line": ("os.chmod(\n    p, 0o400\n)", MODE_REMOVES_RIGHTS),
    "fchmod": ("os.fchmod(fd, 0)", MODE_REMOVES_RIGHTS),
    "lchmod": ("os.lchmod(p, 0)", MODE_REMOVES_RIGHTS),
    "a skip on a root check": (
        '@pytest.mark.skipif(is_root(), reason="root")\ndef test_x(): ...',
        SKIP_ON_ROOT,
    ),
    "a skip whose check names root": (
        "@pytest.mark.skipif(is_root())\ndef test_x(): ...",
        SKIP_ON_ROOT,
    ),
    "a skip call": ('pytest.skip("root")', SKIP_ON_ROOT),
    "a skip naming Root in another case": ('pytest.skip("Root user")', SKIP_ON_ROOT),
    "a skip on a root constant": (
        'pytest.mark.skipif(IS_ROOT, reason="requires unprivileged user")',
        SKIP_ON_ROOT,
    ),
    "the uid read": ("if os.geteuid() == 0:\n    pass", UID),
}

# A module's text that pins nothing.
PASSING = {
    "descriptor zero in the path position": "os.chmod(0, 0o644)",
    "owner read and write with the special bits spelled": "p.chmod(0o0644)",
    "owner read and write": "p.chmod(0o644)",
    "owner all": "p.chmod(0o700)",
    "the owner's full mode by name": "p.chmod(stat.S_IRWXU)",
    "a keyword after a mode that keeps rights": "os.chmod(p, 0o644, follow_symlinks=False)",
    "a mode through a name": "p.chmod(mode)",
    "a commented-out call": "# p.chmod(0)",
    "a call inside a triple-quoted string": '"""\nos.chmod(p, 0)  # )\n"""',
    "a skip without root": 'pytest.mark.skipif(sys.platform == "win32", reason="posix modes")',
    "a chmod with no arguments": "chmod()",
}


@pytest.mark.parametrize(("text", "kind"), list(REFUSED.values()), ids=list(REFUSED))
def test_a_denial_pin_is_found_at_its_calls_line_by_the_parser(
    text: str, kind: str
) -> None:
    """Each shape a reviewer found the text scan missing, a comment, a parenthesis, a separator, a decimal, a keyword after the mode, a mode on the next line, is read by the parser and named at the call's opening line."""

    module = f"import os\n\n{text}\n"

    assert findings(module) == [(3, kind)]


@pytest.mark.parametrize("text", list(PASSING.values()), ids=list(PASSING))
def test_a_mode_that_keeps_the_owners_rights_a_name_a_comment_and_a_string_pin_nothing(
    text: str,
) -> None:
    """Each shape the text scan wrongly refused, a commented-out call, a call inside a string, a descriptor in the path position, and each mode that keeps the owner's read and write, is no finding."""

    assert findings(f"import os\n\n{text}\n") == []


def test_a_line_with_two_pins_is_two_findings_and_a_text_that_is_no_python_is_one() -> (
    None
):
    """A skip on the uid names both kinds on its line, each once, and a module the parser refuses is one finding at its line, never the text."""

    skip = 'import os\n\n@pytest.mark.skipif(os.geteuid() == 0, reason="root reads")\ndef test_x(): ...\n'

    assert findings(skip) == [(3, SKIP_ON_ROOT), (3, UID)]
    assert findings("def f(:\n") == [(1, NOT_PYTHON)]


def test_main_prints_path_line_and_kind_per_finding_over_stdin_records_and_exits_by_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The hook feeds JSON Lines records and reads `path:line<tab>kind` lines back, FOUND with any finding, CLEAN with none; any other argument form is the usage on stderr and FAILED, since nothing else calls the module."""

    records = [
        {"path": "tests/test_a.py", "text": "import os\np.chmod(0)\n"},
        {"path": "tests/test_b.py", "text": "p.chmod(0o644)\n"},
    ]
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO("".join(f"{json.dumps(record)}\n" for record in records)),
    )

    code = main(["-"])

    assert (code, capsys.readouterr().out) == (
        FOUND,
        f"tests/test_a.py:2\t{MODE_REMOVES_RIGHTS}\n",
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{json.dumps(records[1])}\n"))
    assert (main(["-"]), capsys.readouterr().out) == (CLEAN, "")
    assert (main(["tests/test_a.py"]), capsys.readouterr().err) == (
        FAILED,
        f"{USAGE}\n",
    )
    assert (main([]), capsys.readouterr().err) == (FAILED, f"{USAGE}\n")


def test_a_syntax_warning_in_a_module_reaches_neither_stream(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid escape in a string makes the parser warn with the source's own text; a warning is no denial, so the scan is clean with nothing on stdout or stderr."""

    record = {"path": "tests/test_pattern.py", "text": 'pattern = "\\d"\n'}
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{json.dumps(record)}\n"))

    code = run(["-"])

    assert (code, capsys.readouterr()) == (CLEAN, ("", ""))


def test_whatever_ends_the_scan_early_is_one_kind_line_and_the_failed_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record that is no JSON, or anything else raised, reaches the hook as `scan: <kind>` and exit 2, never a traceback, so the hook fails closed instead of reading it as no findings."""

    monkeypatch.setattr(sys, "stdin", io.StringIO("not json\n"))

    assert (run(["-"]), capsys.readouterr().err) == (FAILED, "scan: JSONDecodeError\n")


@pytest.mark.parametrize(
    "record",
    [
        {"path": "/example/tests/test_a.py", "text": "p.chmod(0)\n"},
        {"path": "tests/../secret.py", "text": "p.chmod(0)\n"},
        {"path": "C:/example/tests/x.py", "text": "p.chmod(0)\n"},
        {"path": "\\tests\\x.py", "text": "p.chmod(0)\n"},
        {"path": ["tests", "x.py"], "text": "p.chmod(0)\n"},
        "tests/x.py",
    ],
    ids=[
        "absolute",
        "climbing",
        "drive",
        "backslash",
        "array path",
        "non-mapping record",
    ],
)
def test_a_record_whose_path_is_no_relative_text_is_refused_before_it_reaches_stdout(
    record: object, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The module holds the hook's relative text paths by construction: an anchored path in either flavour, a climbing one, an array, or a record that is no mapping is `scan: path not relative` and FAILED, with no finding line printed."""

    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{json.dumps(record)}\n"))

    code = run(["-"])

    assert (code, capsys.readouterr()) == (FAILED, ("", f"scan: {NOT_RELATIVE}\n"))
