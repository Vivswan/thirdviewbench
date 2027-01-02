"""The named endpoint groups across the command tree.

The groups as every command that calls a model takes them, every model as NAME:model, the
parser's refusals that name a flag and a group and never a URL or a key, a two-group run per
role-splitting command with each role's requests at its own group, the records naming the
group, the resume guards comparing the grouped model, and the embed encoding table without its
alias.
"""

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest
from helpers.audit import EXPECTED_LINES, LOGS, QUESTIONS_FILE, RETRY, options
from helpers.chat_route import Canned, body_of, responses_document
from helpers.classify import stand_in
from helpers.classify_route import CHAT, chat_with, said, unanswered
from helpers.classify_route import EXPECTED as CLASSIFIED
from helpers.classify_route import REPLIED_MODEL as CLASSIFY_REPLIED_MODEL
from helpers.classify_route import exchanged as classified_through
from helpers.draft import stand_in as draft_stand_in
from helpers.draft_route import (
    FACTS_DRAFT,
    FACTS_REQUEST,
    REASONED_REQUEST,
    TEXT_REQUEST,
    with_message,
)
from helpers.draft_route import REPLIED_MODEL as DRAFT_REPLIED_MODEL
from helpers.draft_route import exchanged as drafted_through
from helpers.embed import stand_in as embed_stand_in
from helpers.endpoint import (
    AUDIT_ARGV,
    BASE_FAULTS,
    BASE_URL,
    BASES_TAKEN,
    BOTH,
    ENDPOINT,
    ENDPOINT_ARGV,
    ENDPOINTS,
    GROUP,
    KEY_VARIABLE,
    MODEL,
    OTHER,
    OTHER_ARGV,
    OTHER_BASE_URL,
    OTHER_ENDPOINT,
    OTHER_KEY_VARIABLE,
    OTHER_TOKEN,
    PLANTED,
    REWRITTEN,
    TOKEN,
    grouped,
)
from helpers.graders import (
    BASE,
    GUIDE,
    answers_in,
    grade_argv,
    profile_file,
    ran,
    sent,
    votes_in,
)
from helpers.root_draft import EXPECTED_RECORDS, MODELS_ARGV
from helpers.root_draft import LOGS as DRAFT_LOGS
from helpers.root_draft import SCRIPTS as DRAFT_SCRIPTS
from helpers.root_draft import options as draft_options

from thirdviewbench.arguments import base_fault
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.classify import (
    Classification,
    ClassifyPrompts,
    ClassifyRequest,
    Failure,
)
from thirdviewbench.contracts.draft import Draft, DraftRequest
from thirdviewbench.contracts.embed import Embedding, EmbedRequest
from thirdviewbench.contracts.root import ModelRef
from thirdviewbench.data.audit.call.chat import (
    EMPTY_BODY,
    NO_TEXT,
    OUTSIDE_SHAPE,
    ROUTE,
    STATUS_WORDS,
    Posting,
)
from thirdviewbench.data.audit.run import Workers, audit
from thirdviewbench.data.build.draft.cost import cost_lines
from thirdviewbench.data.build.draft.draft import REFUSAL, RefusedRequestError
from thirdviewbench.data.build.draft.ledger import Ledger, resolution_of
from thirdviewbench.data.build.draft.pipeline import effort_of
from thirdviewbench.data.build.draft.run import (
    draft,
    plan,
)
from thirdviewbench.data.build.draft.writer import report_path
from thirdviewbench.data.build.embed.embed import (
    ENCODINGS,
    RAW_INPUT,
    TOKEN_LIMIT,
    Text,
    cut,
    row_of,
)
from thirdviewbench.data.build.folder.listing import Listed
from thirdviewbench.retry import Retry
from thirdviewbench.workers import Endpoint, GroupedModel

# The flags of a run with the extra headers' variable named too.
HEADERS_VARIABLE = "EXAMPLE_HEADERS"

# Where a flag the tree does not have may stand on a line: before the command, between the command and its positional, and last, with a dash-led value.
POSITIONS = [
    "before the command",
    "after the command",
    "trailing with a dash-led value",
]

# Every value of the two groups that a refusal, a record or a report must never carry.
SECRETS = (
    BASE_URL,
    OTHER_BASE_URL,
    TOKEN,
    OTHER_TOKEN,
    KEY_VARIABLE,
    OTHER_KEY_VARIABLE,
    PLANTED,
)

# The commands by their words, for the help.
COMMANDS = {
    "audit run": ["audit", "run"],
    "root embed": ["root", "embed"],
    "root draft": ["root", "draft"],
    "grade": ["grade"],
}

# Base URLs the WHATWG parser reads otherwise than the regex did, each with its fault and an ASCII id.
PARSER_FAULTS = [
    ("empty query", "http://127.0.0.1:9/v1?", "carries a query"),
    ("empty fragment", "http://127.0.0.1:9/v1#", "carries a fragment"),
    ("port 65536", "http://127.0.0.1:65536/v1", "is not a URL"),
    ("lone surrogate", "http://127.0.0.1:9/v1\udcff", "is not a URL"),
    ("upper-case scheme", "HTTP://127.0.0.1:9/v1", REWRITTEN),
    ("upper-case host", "http://EXAMPLE.com/v1", REWRITTEN),
    ("IDN host", "http://b\u00fccher.example/v1", REWRITTEN),
    ("percent-encoded host", "http://ex%61mple.com/v1", REWRITTEN),
    ("uncompressed IPv6", "http://[0:0:0:0:0:0:0:1]:9/v1", REWRITTEN),
    ("default port", "http://example.com:80/v1", REWRITTEN),
    ("dot segment", "http://example.com/v1/../v2", REWRITTEN),
    ("leading space", " http://127.0.0.1:9/v1", REWRITTEN),
    ("newline inside", "http://127.0.0.1:9/v\n1", REWRITTEN),
    ("delete inside", "http://127.0.0.1:9/v\x7f1", REWRITTEN),
]

# Base URLs the WHATWG parser writes as given, so the parser takes them: a port 0, a trailing dot, a percent-encoded path, an IPv6 literal with a port, a scheme-only host with no path.
PARSER_TAKEN = [
    "http://example.com:0/v1",
    "http://example.com./v1",
    "http://example.com/v%201",
    "http://[::1]:8080/v1",
    "https://example.com",
]


def audit_line(tmp_path: Path, *extra: str) -> list[str]:
    """An audit run line over the hand-written logs, writing under tmp_path, with `extra` after the flags."""

    return [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        *AUDIT_ARGV,
        "--out",
        str(tmp_path / "out"),
        *extra,
    ]


def audit_line_under(tmp_path: Path, groups: list[str], model: str) -> list[str]:
    """An audit run line writing under tmp_path with the group flags `groups` and the model as given."""

    return [
        "audit",
        "run",
        "--questions",
        str(QUESTIONS_FILE),
        str(LOGS),
        "--log-format",
        "claude-code",
        "--model",
        model,
        *groups,
        "--out",
        str(tmp_path / "out"),
    ]


def lines_of(tmp_path: Path) -> dict[str, list[str]]:
    """Each command that calls a model, by name, as a full line with one group and every model on it."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    return {
        "audit run": audit_line(tmp_path),
        "root embed": [
            "root",
            "embed",
            str(tmp_path),
            "--model",
            f"{GROUP}:m",
            *ENDPOINT_ARGV,
        ],
        "root draft": [
            "root",
            "draft",
            "--log-folder",
            str(DRAFT_LOGS),
            "--out",
            str(tmp_path / "records.jsonl"),
            "--score",
            "0.5",
            "--similarity",
            "0.9",
            *MODELS_ARGV,
        ],
        "grade": grade_argv(tmp_path, profile, query=False),
    }


def models_of(command: str, args: object) -> list[GroupedModel]:
    """The models a parsed line of `command` hands its run, as the parser resolved them."""

    if command == "root draft":
        return [*args.drafters, *args.scorers, *args.pilot_scorers, args.embedder]

    if command == "grade":
        return list(args.judges)

    return [args.model]


def without(line: list[str], flags: tuple[str, ...]) -> list[str]:
    """The line with each of `flags` and its value removed."""

    kept = []
    skip = False
    for word in line:
        if skip:
            skip = False
            continue
        if word in flags:
            skip = True
            continue
        kept.append(word)

    return kept


def refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The parser's refusal of `argv`: exit 2, and the last line of stderr."""

    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args(argv)

    assert exited.value.code == 2

    return capsys.readouterr().err.splitlines()[-1]


def carries_none(text: str) -> bool:
    """Whether the text carries no URL, token, variable name or planted value of the two groups."""

    return not any(secret in text for secret in SECRETS)


def test_a_grouped_model_spells_as_the_operator_gave_it_colons_of_its_own_kept() -> (
    None
):
    """Every record names a model as NAME:model, the group's name, a colon and the id as the endpoint knows it, so an id with colons of its own reads back whole."""

    assert str(grouped("org/model:tag", OTHER)) == "other:org/model:tag"


@pytest.mark.parametrize("command", ["audit run", "root embed", "root draft", "grade"])
def test_every_command_that_calls_a_model_takes_named_endpoint_groups_and_refuses_to_start_without_one(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command reaching a worker without a group would fail after the walk, or run under a default endpoint no design has.

    With one group the parser hands the Endpoints and every model on it to the run, and without
    any it refuses before anything, naming --endpoint: argparse's required line, or for the audit
    and root draft, whose flags are optional to argparse for the audit's dry run and root draft's
    --sessions-only, the check after the parse naming the group the model wants opened.
    """

    line = lines_of(tmp_path)[command]

    args = build_parser().parse_args(line)
    err = refused(without(line, ("--endpoint", "--base-url", "--api-key-env")), capsys)

    assert args.endpoints == ENDPOINTS
    assert {model.endpoint for model in models_of(command, args)} == {GROUP}
    flag = {"audit run": "--model", "root draft": "--drafters"}.get(command)
    if flag is None:
        assert "the following arguments are required:" in err
    else:
        assert (
            f"{flag} names the endpoint group {GROUP}, which no --endpoint opened"
            in err
        )
    assert "--endpoint" in err


@pytest.mark.parametrize(
    ("groups", "model", "expected"),
    [
        (
            ["--base-url", BASE_URL, *ENDPOINT_ARGV],
            str(MODEL),
            "--base-url comes before any --endpoint: a group's flags follow its --endpoint NAME",
        ),
        (
            ["--endpoint", GROUP, "--api-key-env", KEY_VARIABLE],
            str(MODEL),
            f"--endpoint {GROUP} has no --base-url after it",
        ),
        (
            ["--endpoint", GROUP],
            str(MODEL),
            f"--endpoint {GROUP} has no --base-url and no --api-key-env after it",
        ),
        (
            [*ENDPOINT_ARGV, "--endpoint", OTHER, "--api-key-env", OTHER_KEY_VARIABLE],
            str(MODEL),
            f"--endpoint {OTHER} has no --base-url after it",
        ),
        (
            [*ENDPOINT_ARGV, "--endpoint", OTHER, "--base-url", OTHER_BASE_URL],
            str(MODEL),
            f"--endpoint {OTHER} has no --api-key-env after it",
        ),
        (
            [*ENDPOINT_ARGV, "--endpoint", OTHER],
            str(MODEL),
            f"--endpoint {OTHER} has no --base-url and no --api-key-env after it",
        ),
        (
            [*ENDPOINT_ARGV, *ENDPOINT_ARGV],
            str(MODEL),
            f"--endpoint {GROUP} is opened twice",
        ),
        (
            ["--endpoint", f"sk-{PLANTED}", *ENDPOINT_ARGV[2:]],
            str(MODEL),
            "argument --endpoint: is no group name: an ASCII identifier of at most 32 characters",
        ),
        (
            ["--endpoint", "a" * 33, *ENDPOINT_ARGV[2:]],
            str(MODEL),
            "argument --endpoint: is no group name: an ASCII identifier of at most 32 characters",
        ),
        (
            ENDPOINT_ARGV,
            "stand-in-model",
            "argument --model: names no group: a model is NAME:model, the endpoint group's name, a colon and the id that endpoint knows",
        ),
        (
            ENDPOINT_ARGV,
            f"{OTHER}:stand-in-model",
            f"--model names the endpoint group {OTHER}, which no --endpoint opened",
        ),
        (
            ENDPOINT_ARGV,
            f"sk-{PLANTED}:stand-in-model",
            "argument --model: before its first colon is no group name: an ASCII identifier of at most 32 characters",
        ),
        (
            [*ENDPOINT_ARGV, *OTHER_ARGV],
            str(MODEL),
            f"--endpoint {OTHER} is named by no model: a group serves a model named {OTHER}:<id>",
        ),
        (
            ["--endpoint", GROUP, "--base-url", BASE_URL, *ENDPOINT_ARGV[2:]],
            str(MODEL),
            f"--base-url is given twice in the group {GROUP}",
        ),
    ],
    ids=[
        "a group flag before any --endpoint",
        "the one group without --base-url",
        "the one group with neither",
        "a second group without --base-url",
        "a second group without --api-key-env",
        "a second group with neither",
        "a group opened twice",
        "a name that is a key",
        "a name of 33 characters",
        "a model without its group",
        "a model on a group never opened",
        "a model whose group part is a key",
        "a group no model names",
        "a group flag twice in one group",
    ],
)
def test_a_group_or_a_model_outside_the_form_is_refused_at_the_parser_naming_the_flag_and_the_group_never_a_value(
    groups: list[str],
    model: str,
    expected: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A flag bound to no group, a group short of a flag, a name opened twice, malformed or reserved, a model without its group or on one never opened, and a group no model names would each reach a worker under an endpoint the operator did not mean.

    Each is exit 2 with one error line naming the flag and the group's name, nothing written, and
    no URL, variable name or value on stderr; the audit's flags are optional to argparse for its
    dry run, so a group short of a flag, alone or among several, is the check after the parse.
    """

    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args(audit_line_under(tmp_path, groups, model))

    err = capsys.readouterr().err
    assert exited.value.code == 2
    assert err.splitlines()[-1].endswith(f"error: {expected}")
    assert err.count("error:") == 1
    assert not (tmp_path / "out").exists()
    assert carries_none(err)


def test_a_model_flag_given_twice_is_refused_so_no_earlier_model_is_replaced_silently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Argparse keeps the last of a repeated flag: a second --model on another group would silently route the run elsewhere, so every model flag is taken once, the repeat refused by name."""

    err = refused(audit_line(tmp_path, "--model", f"{GROUP}:second"), capsys)

    assert err.endswith(
        "error: --model is given twice: name every model once after one --model"
    )


@pytest.mark.parametrize(
    ("extra", "named"),
    [
        (["--api-key", PLANTED], "--api-key"),
        ([f"--api-key={PLANTED}"], "--api-key"),
        (["--api-key", f"-{PLANTED}"], "--api-key"),
        (["--mod", "m"], "--mod"),
        ([f"-x={PLANTED}"], "-x"),
    ],
    ids=[
        "--api-key with the key after it",
        "--api-key=key as one token",
        "--api-key with a dash-led key after it",
        "--mod, an abbreviation",
        "-x=key, a single dash",
    ],
)
def test_an_unknown_or_abbreviated_flag_is_refused_by_its_name_alone_never_its_value(
    extra: list[str],
    named: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Argparse matched --api-key to --api-key-env by abbreviation, so a raw key typed there was printed as a variable not set, and it printed every unrecognized argument whole.

    Abbreviations are off on every parser of the tree, and a flag the tree does not have is refused
    before any parse by its flag part alone, whatever follows it.
    """

    err = refused(audit_line(tmp_path, *extra), capsys)

    assert err.endswith(f"error: unrecognized flag {named}, its value not shown")
    assert PLANTED not in err


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("command", ["audit run", "root embed", "root draft", "grade"])
def test_a_flag_the_tree_does_not_have_is_refused_wherever_it_stands_on_every_command(
    command: str, position: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Before the command the raw key became an invalid choice and was printed; between the command and its positional the type function printed it; trailing with a dash-led value both tokens were printed.

    The screen refuses the flag part first, wherever it stands.
    """

    line = lines_of(tmp_path)[command]
    if position == "before the command":
        line = ["--api-key", PLANTED, *line]
    elif position == "after the command":
        words = 1 if command == "grade" else 2
        line = [*line[:words], "--api-key", PLANTED, *line[words:]]
    else:
        line = [*line, "--api-key", f"-{PLANTED}"]

    err = refused(line, capsys)

    assert err.endswith("error: unrecognized flag --api-key, its value not shown")
    assert PLANTED not in err


def no_folder_line(tmp_path: Path) -> list[str]:
    """A root embed line whose tier folder is not there."""

    return [
        "root",
        "embed",
        str(tmp_path / "none"),
        "--model",
        f"{GROUP}:m",
        *ENDPOINT_ARGV,
    ]


@pytest.mark.parametrize(
    ("line_of", "words"),
    [
        (no_folder_line, "argument root: not a folder"),
        (
            lambda tmp_path: [*audit_line(tmp_path), "--threshold", PLANTED],
            "argument --threshold: invalid probability value",
        ),
        (
            lambda tmp_path: [*audit_line(tmp_path), "--limit", PLANTED],
            "argument --limit: invalid count value",
        ),
        (lambda _: [PLANTED, "run"], "invalid choice (choose from"),
    ],
    ids=[
        "a folder that is not there",
        "a probability that is no number",
        "a count that is no number",
        "a command that is no choice",
    ],
)
def test_no_refusal_of_the_parser_or_a_type_function_prints_the_value_it_refuses(
    line_of: Callable[[Path], list[str]],
    words: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A type function printed the path it refused and argparse printed an invalid number or choice whole, so a key landing in any of them was echoed.

    Every refusal names the argument and the kind, the choices alone for a choice.
    """

    err = refused(line_of(tmp_path), capsys)

    assert words in err
    assert PLANTED not in err
    assert "none" not in err.split("error:", 1)[1]


@pytest.mark.parametrize(
    ("url", "fault"), BASE_FAULTS, ids=[fault for _, fault in BASE_FAULTS]
)
def test_a_base_url_with_a_fault_is_refused_by_the_fault_alone_from_the_table_both_sides_hold(
    url: str, fault: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parser once passed an empty authority, a non-numeric or out-of-range port, an embedded tab and an empty userinfo that the worker refused or posted elsewhere.

    Both sides refuse every input of one table; the parser names the fault as the WHATWG parser
    reads it and never the value, which may carry a token.
    """

    line = audit_line(tmp_path)
    line[line.index("--base-url") + 1] = url

    err = refused(line, capsys)

    assert err.rsplit("error: ", 1)[1] == f"argument --base-url: {fault}"
    assert PLANTED not in err
    assert [base_fault(taken) for taken in BASES_TAKEN] == [None] * len(BASES_TAKEN)


@pytest.mark.parametrize(
    ("url", "fault"),
    [(url, fault) for _, url, fault in PARSER_FAULTS],
    ids=[name for name, _, _ in PARSER_FAULTS],
)
def test_a_base_url_the_url_parser_reads_otherwise_than_given_is_refused_by_its_reading_never_the_value(
    url: str, fault: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The regex path took an IDN host, a default port and a lone surrogate as given, which the worker then posted rewritten, and counted a port past 65535 by its own rule.

    The WHATWG parser's reading is the rule: a query or fragment mark is one when empty, a text it
    cannot parse is no URL, and a text it would write otherwise than given is refused rather than
    posted as another URL. The refusal is the fault alone: no host, port or scheme of the value.
    """

    line = audit_line(tmp_path)
    line[line.index("--base-url") + 1] = url

    err = refused(line, capsys)

    assert err.rsplit("error: ", 1)[1] == f"argument --base-url: {fault}"
    assert [base_fault(taken) for taken in PARSER_TAKEN] == [None] * len(PARSER_TAKEN)


def test_a_variable_name_outside_the_shape_or_a_variable_unset_or_malformed_is_refused_without_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A raw key where a variable's name goes must not be printed, and a variable that is unset, empty or not a JSON object of strings is refused by the flag and the name before any walk, not by a worker after it.

    A group with its headers' variable named hands it on.
    """

    monkeypatch.delenv("EXAMPLE_UNSET", raising=False)
    monkeypatch.setenv("EXAMPLE_EMPTY", "")
    monkeypatch.setenv("EXAMPLE_LIST", '["X-Example-Header"]')
    monkeypatch.setenv("EXAMPLE_AUTH", '{"Authorization": "Basic example"}')
    monkeypatch.setenv(HEADERS_VARIABLE, '{"X-Example-Header": "example-value"}')
    line = audit_line(tmp_path)
    key_at = line.index("--api-key-env") + 1
    shape = list(line)
    shape[key_at] = PLANTED
    unset = list(line)
    unset[key_at] = "EXAMPLE_UNSET"
    empty = list(line)
    empty[key_at] = "EXAMPLE_EMPTY"

    refusals = [
        refused(shape, capsys),
        refused(unset, capsys),
        refused(empty, capsys),
        refused([*line, "--headers-env", "EXAMPLE_LIST"], capsys),
        refused([*line, "--headers-env", "EXAMPLE_UNSET"], capsys),
        refused([*line, "--headers-env", "EXAMPLE_AUTH"], capsys),
    ]
    args = build_parser().parse_args([*line, "--headers-env", HEADERS_VARIABLE])

    assert [refusal.split("error: ", 1)[1] for refusal in refusals] == [
        (
            "argument --api-key-env: is not a variable name: letters, digits and "
            "underscores, the first no digit"
        ),
        "argument --api-key-env: EXAMPLE_UNSET is not set",
        "argument --api-key-env: EXAMPLE_EMPTY is not set",
        "argument --headers-env: EXAMPLE_LIST holds no JSON object of strings",
        "argument --headers-env: EXAMPLE_UNSET is not set",
        (
            "argument --headers-env: EXAMPLE_AUTH holds the header authorization, which "
            "the client sets itself"
        ),
    ]
    assert PLANTED not in "".join(refusals)
    assert "Basic example" not in "".join(refusals)
    assert args.endpoints == {GROUP: Endpoint(BASE_URL, KEY_VARIABLE, HEADERS_VARIABLE)}


@pytest.mark.parametrize(
    ("command", "groups"),
    [
        ("audit run", ("fast",)),
        ("root embed", ("fast",)),
        ("root draft", ("fast", "slow")),
        ("grade", ("fast", "slow")),
    ],
)
def test_every_commands_help_states_the_grouped_form_with_an_example_the_parser_takes(
    command: str, groups: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """An operator reading --help must find the form once, the group flags and every model as NAME:model, and an example the parser would take.

    Two groups where the command's roles may sit apart, one group where it has one model, since a
    group no model names is refused.
    """

    with pytest.raises(SystemExit) as shown:
        build_parser().parse_args([*COMMANDS[command], "--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert shown.value.code == 0
    assert "--endpoint NAME --base-url URL --api-key-env VAR [--headers-env VAR]" in out
    assert "every model is NAME:model" in out
    assert "For example: thirdviewbench " + " ".join(COMMANDS[command]) in out
    assert ("--endpoint fast --base-url https://api.example/v1" in out) is (
        "fast" in groups
    )
    assert ("--endpoint slow --base-url http://127.0.0.1:8000/v1" in out) is (
        "slow" in groups
    )
    assert all(f"{group}:example" in out for group in groups)


def test_the_audit_refuses_to_resume_a_records_file_written_under_the_model_on_another_group_and_resumes_under_the_same(
    tmp_path: Path,
) -> None:
    """Two groups' scores in one records file would mix silently into one report: a resume under the same model id on another group is refused by the file's basename, the record's line number, the view and fixed words, and the same grouped model resumes.

    The line names neither the stored model, nor the other model or its group, nor the resolved path.
    """

    out = tmp_path / "out"
    audit(options(out))
    records = (out / "records.jsonl").read_bytes()
    moved = replace(
        options(out), model=grouped("stand-in-model", OTHER), endpoints=BOTH
    )

    with pytest.raises(ValueError) as refused:
        audit(moved)
    audit(options(out))

    assert (
        str(refused.value)
        == "records.jsonl:1: written under another --model on find: a new --out"
    )
    assert (out / "records.jsonl").read_bytes() == records


@pytest.mark.parametrize(
    ("field", "stored"),
    [
        ("endpoint", OTHER),
        ("requested_model", PLANTED),
        ("requested_model", f"{BASE_URL}?key={PLANTED}"),
    ],
    ids=[
        "another group on the find call",
        "a key stored as the find call's model",
        "a URL stored as the find call's model",
    ],
)
def test_the_audit_compares_the_find_calls_group_on_a_resume_naming_the_call_and_its_own_model_never_the_stored_one(
    field: str, stored: str, tmp_path: Path
) -> None:
    """Two slips of the resume guard, a silent reuse and a leak.

    A file under another group would resume as if under the live group; a guard printing the
    stored model would echo a key or a URL a malformed record holds there. The find call's
    grouped model is compared, and the line names the file, the record's line number, the call
    and fixed words alone.
    """

    out = tmp_path / "out"
    out.mkdir()
    record = json.loads(EXPECTED_LINES[0])
    record["find"][field] = stored
    (out / "records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        audit(options(out))

    assert str(refused.value) == (
        "records.jsonl:1: written under another --model on find: a new --out"
    )
    assert carries_none(str(refused.value))


def test_the_audit_hands_the_classify_call_the_models_id_its_groups_endpoint_the_retries_and_the_window(
    tmp_path: Path,
) -> None:
    """The classify call reads its endpoint from the posting alone, so an audit that handed it another group's flags would post the model's calls to the wrong endpoint with the wrong key.

    Every classify run of an audit posts the model's id after the group's name, under the group's
    three flags, with the run's retry settings and the window.
    """

    seen: set[tuple[str, Endpoint, Retry, int]] = set()

    def watching(
        posting: Posting,
        texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        window: int,
    ) -> Iterator[Classification]:
        seen.add((posting.model, posting.endpoint, posting.retry, window))
        return stand_in(posting, texts, requests, window)

    audit(options(tmp_path / "out", workers=Workers(classify=watching)))

    assert seen == {("stand-in-model", ENDPOINT, RETRY, 1)}


def test_every_call_of_the_pinned_audit_records_names_the_group_and_never_its_url_or_key() -> (
    None
):
    """records.jsonl's Call carries the group a call went through: every call of the pinned records, which the run writes byte for byte, names the tests' group, and no line carries the group's URL, variable or token."""

    calls = [
        call
        for line in EXPECTED_LINES
        for view in ("find", "second_view", "third_view")
        if (call := json.loads(line).get(view)) is not None
    ]

    assert calls
    assert {call["endpoint"] for call in calls} == {GROUP}
    assert carries_none("".join(EXPECTED_LINES))


def test_root_drafts_scorers_on_a_second_group_reach_their_own_endpoint_with_its_own_key_and_the_records_name_the_drafters_groups_alone(
    tmp_path: Path,
) -> None:
    """With the scorers on a second group, their draft calls post under the second group's endpoint while the drafters' draft calls and the embed call keep the first's.

    The report names each scorer as NAME:model, both groups by name, and the cost under the
    grouped names; the records file is byte for byte the one-group run's, since the drafters sat
    on the first group in both runs and a record names the drafters' groups alone, the scorers'
    being the report's.
    """

    drafted_under: set[tuple[str, Endpoint, Retry, int]] = set()
    embedded_under: set[tuple[str, Endpoint, Retry, int]] = set()

    def drafting(
        posting: Posting, requests: Iterable[DraftRequest], window: int
    ) -> Iterator[Draft | None]:
        drafted_under.add((posting.model, posting.endpoint, posting.retry, window))
        return draft_stand_in(posting, requests, window)

    def embedding(
        posting: Posting, requests: Iterable[EmbedRequest], window: int
    ) -> Iterator[Embedding | None]:
        embedded_under.add((posting.model, posting.endpoint, posting.retry, window))
        return embed_stand_in(posting, requests, window)

    out = tmp_path / "records.jsonl"

    report = draft(
        draft_options(
            out,
            scorers=[grouped("scorer-a", OTHER), grouped("scorer-b", OTHER)],
            endpoints=BOTH,
            scripts=replace(DRAFT_SCRIPTS, draft=drafting, embed=embedding),
        )
    )

    # The draft call and the embed call make one attempt per line, the retries being the stage's own rounds, so their retries are 0 whatever the run's.
    once = replace(RETRY, retries=0)
    assert drafted_under == {
        ("drafter-a", ENDPOINT, once, 1),
        ("scorer-a", OTHER_ENDPOINT, once, 1),
        ("scorer-b", OTHER_ENDPOINT, once, 1),
    }
    assert embedded_under == {("embedder-model", ENDPOINT, once, 1)}
    assert (
        report.settings.drafters,
        report.settings.scorers,
        report.settings.embedder,
        report.settings.endpoints,
    ) == (
        ["example:drafter-a", "example:drafter-b", "example:drafter-c"],
        ["other:scorer-a", "other:scorer-b"],
        "example:embedder-model",
        ["example", "other"],
    )
    assert (
        report.measured.models["other:scorer-a"].calls,
        report.measured.models["other:scorer-b"].calls,
    ) == (12, 12)
    assert out.read_text(encoding="utf-8") == EXPECTED_RECORDS
    assert carries_none(report_path(out).read_text(encoding="utf-8"))


def test_the_draft_refuses_to_resume_records_drafted_with_a_role_on_another_group_and_resumes_under_the_groups_reordered(
    tmp_path: Path,
) -> None:
    """The group a role sat on shapes the kept lines as the model does: a resume with the scorers moved to another group is refused by the report beside the records, naming the settings that differ.

    The same groups declared in another order are the same setting, and resume.
    """

    out = tmp_path / "records.jsonl"
    moved = {
        "scorers": [grouped("scorer-a", OTHER), grouped("scorer-b", OTHER)],
        "endpoints": BOTH,
    }
    draft(draft_options(out))

    with pytest.raises(ValueError) as refused:
        plan(draft_options(out, **moved))
    resumed = plan(draft_options(out))

    reordered = tmp_path / "reordered.jsonl"
    draft(draft_options(reordered, **moved))
    swapped = {OTHER: OTHER_ENDPOINT, GROUP: ENDPOINT}
    again = plan(draft_options(reordered, scorers=moved["scorers"], endpoints=swapped))

    assert str(refused.value) == (
        "the report beside records.jsonl says the records were drafted under other settings, "
        "endpoints, scorers: another setting is a new --out"
    )
    assert (resumed.done, again.done) == (2, 2)


def test_the_draft_refuses_records_drafted_under_other_drafters_whatever_the_report_beside_them_says(
    tmp_path: Path,
) -> None:
    """The report beside a records file vouches for the run that wrote the report, not for the lines: a records file swapped in from a run under other drafters, beside a report matching the request, resumed with every session done under those.

    Each record's tier facts carry the drafting record of the run that wrote it, compared
    with the one the flags name before its session is marked done, a mismatch refused in the
    existing form.
    """

    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    draft(draft_options(first))
    # The drafting record names drafters by id alone, so the swapped-in file differs by a drafter id; the same ids on another group would be the same drafting.
    draft(
        draft_options(
            second, drafters=[grouped(f"drafter-{letter}") for letter in "abe"]
        )
    )
    first.write_bytes(second.read_bytes())

    with pytest.raises(
        ValueError,
        match=re.escape(
            "first.jsonl: line 1 was drafted under other tier facts than the flags name, "
            "drafting: a new --out"
        ),
    ):
        plan(draft_options(first))


def test_two_groups_serving_one_drafter_id_are_one_drafter_in_the_drafting_record(
    tmp_path: Path,
) -> None:
    """One id on two groups runs and is charged twice, and the drafting record names it once by id: the tier publishes no endpoint group, the run's flag, so the record carries nothing of which call went through which group.

    What would drift silently: a record listing the id twice, or naming a group beside it, would
    put a local flag's name into the published tier.yaml.
    """

    out = tmp_path / "records.jsonl"
    drafters = [grouped("drafter-a"), grouped("drafter-b"), grouped("drafter-b", OTHER)]

    report = draft(draft_options(out, drafters=drafters, endpoints=BOTH))

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert lines
    assert {json.dumps(line["tier"]["drafting"]["drafters"]) for line in lines} == {
        json.dumps(
            [
                {"id": "drafter-a", "reasoning": "medium"},
                {"id": "drafter-b", "reasoning": "medium"},
            ]
        )
    }
    assert (
        "endpoint"
        not in out.read_text(encoding="utf-8").split('"drafting"')[1].split("]")[0]
    )
    assert {"example:drafter-b", "other:drafter-b"} <= set(report.measured.models)


def test_grades_two_judges_on_two_groups_each_reach_their_own_endpoint_with_their_own_key_and_every_record_names_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two judges on two groups run through two classify runs, each under its own group's base URL and key variable.

    Every vote and every kept answer names its judge's group beside the judge's id, and neither
    file carries a URL, a variable or a token.
    """

    seen: set[tuple[str, Endpoint]] = set()

    def watching(
        posting: Posting,
        texts: ClassifyPrompts,
        requests: Iterable[ClassifyRequest],
        window: int,
    ) -> Iterator[Classification]:
        seen.add((posting.model, posting.endpoint))
        return stand_in(posting, texts, requests, window)

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path,
        profile,
        *OTHER_ARGV,
        query=False,
        judges=("--judges", f"{GROUP}:judge-1", f"{OTHER}:judge-2"),
    )

    code, _, _ = ran(argv, tmp_path, monkeypatch, classify=watching)

    out = tmp_path / "out"
    votes = votes_in(out)
    kept = [
        json.loads(line)
        for line in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()[1:]
    ]
    assert code == 0
    assert seen == {("judge-1", ENDPOINT), ("judge-2", OTHER_ENDPOINT)}
    assert {(vote["judge"], vote["endpoint"]) for vote in votes} == {
        ("judge-1", GROUP),
        ("judge-2", OTHER),
    }
    assert {(answer["judge"], answer["endpoint"]) for answer in kept} == {
        ("judge-1", GROUP),
        ("judge-2", OTHER),
    }
    assert len(votes) == len(kept) == 4
    assert carries_none((out / "votes.jsonl").read_text(encoding="utf-8"))
    assert carries_none((out / "answers.jsonl").read_text(encoding="utf-8"))


def test_a_judge_moved_to_another_group_is_another_answer_bought_again_and_kept_beside_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The group joins the answer's identity: a rerun into the same folder with the same judge id on another group carries nothing, buys every question again, and the store then holds both groups' answers, each under its own name."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    first, _, _ = ran(grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch)
    bought = len(sent(tmp_path))
    (tmp_path / "out" / "votes.jsonl").unlink()
    moved = grade_argv(
        tmp_path, profile, query=False, judges=("--judges", f"{OTHER}:judge-1")
    )
    at = moved.index("--endpoint")
    moved[at : at + len(ENDPOINT_ARGV)] = OTHER_ARGV

    second, _, err = ran(moved, tmp_path, monkeypatch)

    kept = [
        json.loads(line)
        for line in (tmp_path / "out" / "answers.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[1:]
    ]
    assert (first, second, len(sent(tmp_path)), answers_in(tmp_path / "out")) == (
        0,
        0,
        2 * bought,
        2 * bought,
    )
    assert "carried" not in err
    assert {(answer["judge"], answer["endpoint"]) for answer in kept} == {
        ("judge-1", GROUP),
        ("judge-1", OTHER),
    }


def test_the_embed_encoding_table_has_no_alias_and_an_unknown_model_is_sent_whole() -> (
    None
):
    """The table once held an alias of one endpoint's own, and a model it did not name was cut at four characters a token, a silent cut.

    Now such a model's text goes to the route whole, its limit the route's to refuse, so a failure
    names the request and never a cut.
    """

    long_text = "x" * (TOKEN_LIMIT * 4 + 1)

    assert "text-embedding-3-small-inference" not in ENCODINGS
    assert cut(long_text, "example-embedding-model") == (long_text, False)
    assert cut("short", "example-embedding-model") == ("short", False)


def test_reasoning_none_asks_the_drafter_for_no_effort_where_every_other_value_is_sent(
    tmp_path: Path,
) -> None:
    """An endpoint without reasoning models refuses a request carrying reasoning_effort, so --reasoning none is taken by the parser and sends no effort, while low, medium and high reach the request as given."""

    line = lines_of(tmp_path)["root draft"]
    line.extend(["--reasoning", "none"])

    args = build_parser().parse_args(line)

    assert args.reasoning == "none"
    assert [
        effort_of(ModelRef(id="d", reasoning=effort))
        for effort in ("none", "low", "medium", "high")
    ] == [
        None,
        "low",
        "medium",
        "high",
    ]


def test_a_reply_without_a_usage_leaves_the_count_unknown_never_a_measured_zero() -> (
    None
):
    """The embed row once wrote tokens 0 and the draft report 0 input tokens for a reply that reported no usage, and a reply reporting one count alone was summed as no usage or its other side shown as a measured zero.

    The row's tokens are None, a reported count being the request's and no text's own, each
    count's coverage stands on its own, the totals say over how
    many calls each was reported, where seven reported tokens still give 7, and every charge is
    to the model on its group.
    """

    reported = Embedding.model_validate(
        {
            "id": "0123456789ab0123456789ab0123456789ab0123456789ab0123456789ab0123",
            "requested_model": "m",
            "vectors": [[1.0]],
            "input_tokens": 7,
            "attempts": 1,
            "failure": None,
            "hold": None,
        }
    )
    unreported = reported.model_copy(update={"input_tokens": None})
    text = Text(
        "0123456789ab0123456789ab0123456789ab0123456789ab0123456789ab0123",
        "seven words of text to embed here",
        RAW_INPUT,
        False,
    )
    both = Draft.model_validate(
        {
            "id": "d",
            "requested_model": "m",
            "reasoning": None,
            "model": "m-1",
            "text": "x",
            "json": None,
            "input_tokens": 7,
            "output_tokens": 3,
            "attempts": 1,
            "failure": None,
            "hold": None,
        }
    )
    input_alone = both.model_copy(update={"output_tokens": None})
    output_alone = both.model_copy(update={"input_tokens": None})
    ledger = Ledger(cap=None)
    for got in (both, input_alone, output_alone, both, unreported):
        send = ledger.authorize(
            "example:m",
            "0123456789ab0123456789ab0123456789ab0123456789ab0123456789ab0123",
            "embed",
            1,
            1,
        )
        assert send is not None
        ledger.resolve(send, resolution_of(got))

    assert [
        row_of(got.vectors[0], text, grouped("m"), Listed("example-source")).tokens
        for got in (reported, unreported)
    ] == [None, None]
    assert resolution_of(unreported).input_tokens is None
    assert (
        resolution_of(reported).input_tokens,
        resolution_of(reported).output_tokens,
    ) == (7, None)
    assert (
        resolution_of(input_alone).input_tokens,
        resolution_of(input_alone).output_tokens,
    ) == (7, None)
    assert (
        resolution_of(output_alone).input_tokens,
        resolution_of(output_alone).output_tokens,
    ) == (None, 3)
    assert cost_lines("cost", ledger.cost()) == [
        "cost: example:m: 5 calls, 21 input tokens over 3 of 5 calls, 9 output tokens over 3 of 5 calls",
        "cost: all models: 5 calls, 21 input tokens over 3 of 5 calls, 9 output tokens over 3 of 5 calls",
    ]
    assert cost_lines("estimate", Ledger(cap=None).cost()) == [
        "estimate: all models: 0 calls, 0 input tokens, 0 output tokens"
    ]


@pytest.mark.parametrize("flag", ["--api-key-env", "--headers-env", "--base-url"])
@pytest.mark.parametrize("command", ["audit run", "root embed", "root draft", "grade"])
def test_a_dash_led_value_after_an_endpoint_flag_is_refused_by_the_flag_alone_and_never_printed(
    command: str, flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The screen once printed a dash-led raw value that followed a registered flag taking a value, as a flag of its own: the token after such a flag is its value, and a flag-shaped one is refused by the option alone."""

    err = refused([*lines_of(tmp_path)[command], flag, f"-{PLANTED}"], capsys)

    assert err.endswith(
        f"error: argument {flag}: a value is required, its text not shown"
    )
    assert PLANTED not in err


# The usage facts.json and chat.json report, which the pinned records FACTS_DRAFT and CLASSIFIED[0] carry.
FACTS_USAGE = (24, 18)
CLASSIFIED_USAGE = (200, 40)


def test_a_group_without_api_is_chat_and_api_takes_responses_or_is_refused_by_the_choices_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The API is the group's: a group with no --api answers on chat completions, --api responses puts the whole group on the Responses API, and a word outside the two is argparse's own invalid choice, the choices named and the value cut."""

    parser = build_parser()
    plain = parser.parse_args(audit_line_under(tmp_path, ENDPOINT_ARGV, str(MODEL)))
    responses = parser.parse_args(
        audit_line_under(tmp_path, [*ENDPOINT_ARGV, "--api", "responses"], str(MODEL))
    )
    err = refused(
        audit_line_under(tmp_path, [*ENDPOINT_ARGV, "--api", PLANTED], str(MODEL)),
        capsys,
    )

    assert plain.endpoints[GROUP] == ENDPOINT
    assert plain.endpoints[GROUP].api == "chat"
    assert responses.endpoints[GROUP] == Endpoint(
        base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses"
    )
    assert err.endswith(
        "error: argument --api: invalid choice (choose from 'chat', 'responses')"
    )
    assert PLANTED not in err


def test_a_responses_group_posts_the_same_messages_as_input_to_the_responses_route_and_output_text_parses_into_the_chat_groups_record() -> (
    None
):
    """One request on a chat group and on a responses group over the same base posts to each API in its form and parses into one record.

    The chat group posts the messages to /chat/completions; the responses group posts them as
    the Responses API's input to /responses, the cap and the effort under the API's names, no
    temperature and no text format. The reply text read from output_text over its parts parses
    into the record the chat reply gives, and no URL reaches it.
    """

    responses = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses")
    reply = httpx2.Response(
        200,
        json=responses_document(FACTS_DRAFT.text, DRAFT_REPLIED_MODEL, *FACTS_USAGE),
    )

    on_chat = drafted_through([Canned("facts.json")], [FACTS_REQUEST])
    on_responses = drafted_through([reply], [FACTS_REQUEST], endpoint=responses)
    sampled = drafted_through([reply], [TEXT_REQUEST], endpoint=responses)
    reasoned = drafted_through([reply], [REASONED_REQUEST], endpoint=responses)

    (chat_sent,), (responses_sent,) = on_chat.sent, on_responses.sent
    assert str(chat_sent.url) == f"{BASE_URL}{ROUTE}"
    assert str(responses_sent.url) == f"{BASE_URL}/responses"
    assert responses_sent.headers["authorization"] == f"Bearer {TOKEN}"
    chat_body, responses_body = body_of(chat_sent), body_of(responses_sent)
    assert responses_body["input"] == chat_body["messages"]
    assert responses_body["model"] == chat_body["model"]
    assert not {"messages", "text", "max_completion_tokens"} & set(responses_body)
    (sampled_sent,), (reasoned_sent,) = sampled.sent, reasoned.sent
    sampled_body, reasoned_body = body_of(sampled_sent), body_of(reasoned_sent)
    assert sampled_body["max_output_tokens"] == TEXT_REQUEST.max_tokens
    assert not {"temperature", "reasoning"} & set(sampled_body)
    assert reasoned_body["reasoning"] == {"effort": REASONED_REQUEST.reasoning}
    assert reasoned_body["model"] == REASONED_REQUEST.model
    assert on_chat.records == on_responses.records == [FACTS_DRAFT]
    assert BASE_URL not in on_responses.records[0].model_dump_json()


def test_the_responses_route_is_retried_and_refused_as_the_chat_route_is_and_a_chat_groups_400_names_the_kind_never_the_model() -> (
    None
):
    """The retries and the refusal kinds are the seam's, not the route's.

    On a responses group a 429 within the cap is waited and the next answer read, attempts two;
    an empty body, an output the SDK cannot walk and a message with no text are the house's
    kinds in fixed words. On a chat group a gateway's 400 unsupported_api_for_model is the status
    kind with its figure, the model it names reaching no record.
    """

    responses = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses")
    answered = responses_document(said(), CLASSIFY_REPLIED_MODEL, *CLASSIFIED_USAGE)

    retried = classified_through(
        [
            Canned("rate-limited.json", 429, {"retry-after": "2"}),
            httpx2.Response(200, json=answered),
        ],
        endpoint=responses,
    )

    assert retried.records == [CLASSIFIED[0].model_copy(update={"attempts": 2})]
    assert retried.sleeps == [2.0]
    assert [str(sent.url) for sent in retried.sent] == [f"{BASE_URL}/responses"] * 2

    unusable = [
        (httpx2.Response(200, content=b""), "empty_content", EMPTY_BODY),
        (
            httpx2.Response(200, json={**answered, "output": {"text": PLANTED}}),
            "outside_schema",
            OUTSIDE_SHAPE,
        ),
        (
            httpx2.Response(200, json={**answered, "output": []}),
            "empty_content",
            NO_TEXT,
        ),
    ]
    for reply, kind, words in unusable:
        exchange = classified_through([reply], endpoint=responses)
        failure = Failure(kind=kind, status=None, retry_after=None, message=words)
        assert exchange.records == [unanswered(CHAT, failure)], words
        assert PLANTED not in exchange.records[0].model_dump_json()

    refused_api = httpx2.Response(
        400,
        json={
            "error": {
                "message": f"The model {PLANTED} is not supported on this API",
                "type": "invalid_request_error",
                "code": "unsupported_api_for_model",
            }
        },
    )
    on_chat = classified_through([refused_api])

    assert on_chat.records == [
        unanswered(
            CHAT,
            Failure(kind="status", status=400, retry_after=None, message=STATUS_WORDS),
        )
    ]
    assert PLANTED not in on_chat.records[0].model_dump_json()


def test_a_refusal_alone_or_beside_text_reads_the_same_on_both_routes() -> None:
    """A refusal the model wrote is one reading on both APIs, the chat envelope's refusal field and the Responses message's refusal parts.

    Alone, the classify call records refusal answers with the usage and the draft call the
    refusal failure; beside text, the refusal still decides on both routes; the refusal's words
    reach no record.
    """

    responses = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses")
    refusal = f"I cannot help with {PLANTED}."
    classify_cases = [
        (
            chat_with({"role": "assistant", "content": None, "refusal": refusal}),
            responses_document(
                "", CLASSIFY_REPLIED_MODEL, *CLASSIFIED_USAGE, refusal=refusal
            ),
        ),
        (
            chat_with({"role": "assistant", "content": said(), "refusal": refusal}),
            responses_document(
                said(), CLASSIFY_REPLIED_MODEL, *CLASSIFIED_USAGE, refusal=refusal
            ),
        ),
    ]
    for on_chat, on_responses in classify_cases:
        chat = classified_through([on_chat])
        both = classified_through(
            [httpx2.Response(200, json=on_responses)], endpoint=responses
        )

        assert chat.records == [CLASSIFIED[1]]
        assert both.records == [CLASSIFIED[1]]
        assert PLANTED not in both.records[0].model_dump_json()

    draft_cases = [
        (
            with_message(
                "facts.json", {"role": "assistant", "content": None, "refusal": refusal}
            ),
            responses_document("", DRAFT_REPLIED_MODEL, *FACTS_USAGE, refusal=refusal),
        ),
        (
            with_message(
                "facts.json",
                {"role": "assistant", "content": FACTS_DRAFT.text, "refusal": refusal},
            ),
            responses_document(
                FACTS_DRAFT.text, DRAFT_REPLIED_MODEL, *FACTS_USAGE, refusal=refusal
            ),
        ),
    ]
    for on_chat, on_responses in draft_cases:
        chat = drafted_through([on_chat], [FACTS_REQUEST])
        both = drafted_through(
            [httpx2.Response(200, json=on_responses)],
            [FACTS_REQUEST],
            endpoint=responses,
        )

        (record,) = chat.records
        assert both.records == chat.records
        assert record.failure is not None
        assert (record.failure.kind, record.failure.message) == ("shape", REFUSAL)
        assert PLANTED not in record.model_dump_json()


def with_typeless(document: dict[str, object], where: str) -> dict[str, object]:
    """`document` with a content part that has no type first among the message's parts, for `where` "part", or an output item that has no type before the message, for "item", the planted value inside it."""

    output = document["output"]
    assert isinstance(output, list)
    if where == "item":
        output.insert(0, {"content": [{"type": "output_text", "text": PLANTED}]})
        return document

    message = output[-1]
    assert isinstance(message, dict)
    content = message["content"]
    assert isinstance(content, list)
    content.insert(0, {"refusal": PLANTED})

    return document


def test_a_responses_part_or_item_without_a_type_is_outside_the_shape_alone_or_beside_text() -> (
    None
):
    """A message part or an output item with no type is the route answering outside its shape, on the classify call and the draft call alike.

    The SDK constructs it as its first variant with type None and output_text passes it over, so
    the house's own shape check refuses it: alone or beside valid text, the classify record is
    the outside-shape failure and the draft call refuses the request by its position and the
    fixed words; nothing of the part reaches either.
    """

    responses = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE, api="responses")
    outside = Failure(
        kind="outside_schema", status=None, retry_after=None, message=OUTSIDE_SHAPE
    )
    for text in ("", said()):
        for where in ("part", "item"):
            document = with_typeless(
                responses_document(text, CLASSIFY_REPLIED_MODEL, *CLASSIFIED_USAGE),
                where,
            )
            exchange = classified_through(
                [httpx2.Response(200, json=document)], endpoint=responses
            )

            assert exchange.records == [unanswered(CHAT, outside)], (text, where)
            assert PLANTED not in exchange.records[0].model_dump_json()

    for text in ("", FACTS_DRAFT.text):
        for where in ("part", "item"):
            document = with_typeless(
                responses_document(text, DRAFT_REPLIED_MODEL, *FACTS_USAGE), where
            )
            with pytest.raises(RefusedRequestError) as refused:
                drafted_through(
                    [httpx2.Response(200, json=document)],
                    [FACTS_REQUEST],
                    endpoint=responses,
                )

            assert (refused.value.line, refused.value.words) == (1, OUTSIDE_SHAPE), (
                text,
                where,
            )
            assert PLANTED not in str(refused.value)
