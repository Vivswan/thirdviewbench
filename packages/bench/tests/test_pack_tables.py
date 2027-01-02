"""The archive's tables: their columns derived from the records' fields by the contract's rule, a row back to its record, and the cells no row may carry.

A field added to a record tomorrow appears in its table with no change to the pack, and the two
records' columns today are the wire format a reader of the archive parses, pinned as such.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from types import UnionType
from typing import Literal, Union, get_origin

import pytest
import yaml
from helpers.cells import checked_cells
from helpers.contracts import place_among
from helpers.leaks import ENCODINGS, SUFFIXES, compositions, held
from pydantic import BaseModel, ConfigDict

from thirdviewbench.contracts.pack import (
    Column,
    RunFile,
    columns_of,
    document_of,
    row_of,
)
from thirdviewbench.contracts.run import Generation, Harness
from thirdviewbench.contracts.score import ScoreFile
from thirdviewbench.contracts.votes import Vote
from thirdviewbench.pack import leaks
from thirdviewbench.pack.leaks import OUTSIDE, Kind, leak_in_document
from thirdviewbench.workers import PACKAGE

# The score command's own pinned example, the score record the pack reads and writes again.
SCORE = PACKAGE / "tests" / "data" / "score" / "score.yaml"

# A hand-written rule generation with every optional record present, and a baseline that failed with none.
KEY = "1a" * 32
CONTEXT = "c1" * 32
CODE = {"kind": "tree", "id": "c0de" * 16}
SAMPLING = {"temperature": 0.0, "max_output_tokens": None}
RULE_POSITION = {
    "kind": "rule",
    "session_sha256": "af469d9e44b3af469d9e44b3af469d9e44b3af469d9e44b3af469d9e44b3af46",
    "query": 1,
    "placement": "system",
    "distance": 0,
    "direction": "against",
    "form": "short",
}
GENERATED = Generation.model_validate(
    {
        "key": KEY,
        "context": CONTEXT,
        "endpoint": "example",
        "model": "stand-in-model",
        "code": CODE,
        "sampling": SAMPLING,
        "mode": "replay",
        "tool_turns": "tool",
        "reasoning": "none",
        "rule": {"name": "example/rules", "hash": "4d" * 32},
        "positions": [RULE_POSITION],
        "reply": "test_a.py\ntest_b.py",
        "nudge": {
            "reply": '{"name": "ls"}',
            "sentence": "Answer now from what is above.",
            "prompts_sha256": "6e" * 32,
            "usage": {"input_tokens": 150, "output_tokens": 12},
            "attempts": 1,
            "failure": None,
        },
        "usage": {"input_tokens": 160, "output_tokens": 8},
        "model_version": "stand-in-model-2026-12",
        "calls": 2,
        "attempts": 2,
        "failure": None,
    }
)
FAILED = Generation.model_validate(
    {
        "key": "2b" * 32,
        "context": "c2" * 32,
        "endpoint": "example",
        "model": "stand-in-model",
        "code": CODE,
        "sampling": SAMPLING,
        "mode": "replay",
        "tool_turns": "tool",
        "reasoning": "none",
        "rule": None,
        "positions": [
            {
                "kind": "baseline",
                "session_sha256": "af469d9e44b3af469d9e44b3af469d9e44b3af469d9e44b3af469d9e44b3af46",
                "query": 1,
                "family": "start",
                "distance": 0,
            }
        ],
        "reply": None,
        "nudge": None,
        "usage": None,
        "model_version": None,
        "calls": 1,
        "attempts": 6,
        "failure": {"kind": "status", "status": 503},
    }
)

# A hand-written vote of each grader, the text modality's with no render settings.
REPLY_HASH = "77" * 32
VOTE_FIELDS = {
    "judge": "judge-1",
    "endpoint": "example",
    "model": "judge-1-stand-in",
    "profile": "example/rules",
    "profile_hash": "4d" * 32,
    "questions_sha256": "55" * 32,
    "prompts_sha256": "66" * 32,
}
SKIM = Vote.model_validate(
    {
        **VOTE_FIELDS,
        "asked": {
            "grader": "skim",
            "name": "answer_sits",
            "replies": [REPLY_HASH, "88" * 32],
            "sample": "A",
            "query": "99" * 32,
            "full_pages": [True, False],
        },
        "modality": "image",
        "settings_hash": "ab" * 32,
        "offered": ["first_screen", "below_first_screen", "not_found"],
        "answer": {
            "type": "choice",
            "choice": "first_screen",
            "probabilities": {
                "first_screen": 0.7,
                "below_first_screen": 0.2,
                "not_found": 0.1,
            },
            "confidence": None,
        },
    }
)
CHECK = Vote.model_validate(
    {
        **VOTE_FIELDS,
        "asked": {
            "grader": "checklist",
            "name": "line",
            "line": 0,
            "reply": REPLY_HASH,
            "query": "99" * 32,
            "full_page": False,
        },
        "modality": "text",
        "settings_hash": None,
        "offered": None,
        "answer": {"type": "refusal"},
    }
)


def shapes(columns: list[Column]) -> list[tuple[str, str, bool, bool]]:
    """Each column as its name, kind, nullability and whether it holds JSON: what a reader of the file sees."""

    return [
        (column.name, column.kind, column.nullable, column.as_json)
        for column in columns
    ]


# The second members of the planted unions, named: ruff's PYI030 rewrites a direct `Literal[...] | Literal[...]` into one
# Literal, which would pin nothing of the union branch; the aliases keep the union.
Second = Literal["claude-code", "codex"]
Number = Literal[1]
Flat = Literal["replay", "claude-code", "codex", "opencode", "antigravity"]


class Spelled(BaseModel):
    """A record whose closed word is a union of two string Literals, one spelling of a Literal a reader of the archive never sees."""

    model_config = ConfigDict(extra="forbid")

    word: Literal["replay"] | Second


class Mixed(BaseModel):
    """A record whose closed set mixes two scalars, which no one column holds."""

    model_config = ConfigDict(extra="forbid")

    word: Literal["a"] | Number


class SpelledOptional(BaseModel):
    """A record whose optional word is the run's own union of Literals, Harness, with None beside it."""

    model_config = ConfigDict(extra="forbid")

    word: Harness | None


class FlatOptional(BaseModel):
    """A record whose optional word is the same set as one Literal, with None beside it."""

    model_config = ConfigDict(extra="forbid")

    word: Flat | None


def test_a_union_of_literals_sharing_one_scalar_packs_as_that_scalar_column() -> None:
    """The wire format never depends on how a Literal is spelled: a union of string Literals is the plain string column with the four flags of a bare Literal, with or without None beside it; a union mixing two scalars still goes to the JSON fallback.

    Landing 332 spelled a record's mode as such a union and the column fell to JSON; the byte pins
    caught it, and they stand unchanged here. The planted unions are unions at runtime, read first;
    Spelled and SpelledOptional go red with the union branch gone, Mixed and FlatOptional keep
    their shapes.
    """

    for model in (Spelled, Mixed, SpelledOptional, FlatOptional):
        assert get_origin(model.model_fields["word"].annotation) in (Union, UnionType)
    assert shapes(columns_of(Spelled)) == [("word", "string", False, False)]
    assert shapes(columns_of(Mixed)) == [("word", "string", False, True)]
    assert shapes(columns_of(SpelledOptional)) == [("word", "string", True, False)]
    assert shapes(columns_of(FlatOptional)) == [("word", "string", True, False)]


def test_the_two_records_derive_to_the_columns_a_reader_of_the_archive_parses() -> None:
    """The wire format: a change to either record or to the rule shows here as a column added, dropped or retyped, and a reader of the archive learns it from this list."""

    assert shapes(columns_of(Generation)) == [
        ("key", "string", False, False),
        ("context", "string", False, False),
        ("endpoint", "string", False, False),
        ("model", "string", False, False),
        ("code", "string", False, True),
        ("sampling.temperature", "float64", True, False),
        ("sampling.max_output_tokens", "int64", True, False),
        ("mode", "string", False, False),
        ("tool_turns", "string", False, False),
        ("reasoning", "string", False, False),
        ("rule.name", "string", True, False),
        ("rule.hash", "string", True, False),
        ("positions", "string", False, True),
        ("reply", "string", True, False),
        ("nudge", "string", True, True),
        ("usage.input_tokens", "int64", True, False),
        ("usage.output_tokens", "int64", True, False),
        ("model_version", "string", True, False),
        ("calls", "int64", False, False),
        ("attempts", "int64", False, False),
        ("failure", "string", True, True),
    ]
    assert shapes(columns_of(Vote)) == [
        ("asked", "string", False, True),
        ("judge", "string", False, False),
        ("endpoint", "string", False, False),
        ("model", "string", False, False),
        ("profile", "string", False, False),
        ("profile_hash", "string", False, False),
        ("modality", "string", False, False),
        ("settings_hash", "string", True, False),
        ("questions_sha256", "string", False, False),
        ("prompts_sha256", "string", False, False),
        ("offered", "string", True, True),
        ("answer", "string", False, True),
    ]


class Reasoning(BaseModel):
    """A planted record of scalars, as a reasoning effort field might carry."""

    model_config = ConfigDict(extra="forbid")

    effort: Literal["low", "medium", "high"]
    budget: int | None


class Widened(Generation):
    """The generation record as a later commit might widen it: a scalar, a flattened record and a list added."""

    notes: str | None
    effort: Reasoning | None
    trace: list[str]


def test_a_field_added_to_a_copy_of_the_record_appears_as_a_column_and_round_trips() -> (
    None
):
    """The columns come from the record, not from a list in the pack: the widened copy's three fields follow the generation's columns as the rule derives them, and a widened row carries them back to the record."""

    columns = columns_of(Widened)

    assert shapes(columns) == [
        *shapes(columns_of(Generation)),
        ("notes", "string", True, False),
        ("effort.effort", "string", True, False),
        ("effort.budget", "int64", True, False),
        ("trace", "string", False, True),
    ]

    widened = Widened.model_validate(
        {
            **GENERATED.model_dump(mode="json"),
            "notes": "high",
            "effort": {"effort": "high", "budget": None},
            "trace": ["a", "b"],
        }
    )
    row = row_of(widened, columns)
    assert row["effort.effort"] == "high"
    assert row["effort.budget"] is None
    assert row["trace"] == '["a","b"]'
    assert Widened.model_validate(document_of(row, columns)) == widened


@pytest.mark.parametrize(
    ("model", "record"),
    [
        (Generation, GENERATED),
        (Generation, FAILED),
        (Vote, SKIM),
        (Vote, CHECK),
    ],
    ids=[
        "a-generation",
        "a-failed-baseline",
        "an-answer-sits-vote",
        "a-checklist-vote",
    ],
)
def test_a_row_carries_its_record_back_whole(
    model: type[BaseModel], record: BaseModel
) -> None:
    """Nothing of a record is lost in its row, so the check's unpack and a reader's join see the record the runner and the graders wrote.

    The scalars come back as they are, a flattened record's fields from under their dotted names,
    a JSON cell parsed with its key order kept, so answer_sits' probabilities in the offered order
    pass the vote's own rule on read-back, and an absent optional record as None.
    """

    columns = columns_of(model)
    row = row_of(record, columns)

    assert list(row) == [column.name for column in columns]
    assert model.model_validate(document_of(row, columns)) == record


class AllOptional(BaseModel):
    """A record whose fields may all be None."""

    model_config = ConfigDict(extra="forbid")

    first: int | None
    second: str | None


class Holder(BaseModel):
    """A record holding AllOptional once required and once optional."""

    model_config = ConfigDict(extra="forbid")

    required: AllOptional
    maybe: AllOptional | None


type Effort = Literal["low", "high"]


class Aliased(BaseModel):
    """A record with a PEP 695 alias of a Literal, as the generation's reasoning is typed."""

    model_config = ConfigDict(extra="forbid")

    effort: Effort
    count: int


def test_a_type_alias_of_a_scalar_derives_the_scalar_column() -> None:
    """An alias of a Literal once derived a JSON column, so the archive's reasoning cells were quoted JSON: the alias unwraps to its value, the column is the scalar's, and a row reads back as the plain string."""

    columns = columns_of(Aliased)

    assert shapes(columns) == [
        ("effort", "string", False, False),
        ("count", "int64", False, False),
    ]
    record = Aliased(effort="high", count=2)
    row = row_of(record, columns)
    assert row == {"effort": "high", "count": 2}
    assert Aliased.model_validate(document_of(row, columns)) == record
    assert row_of(GENERATED, columns_of(Generation))["reasoning"] == "none"


def test_an_optional_record_whose_fields_may_all_be_none_stays_whole_as_json() -> None:
    """Flattening would read a present record of Nones and an absent one as one row: the required field flattens, the optional one stays a JSON cell, and both forms round-trip."""

    columns = columns_of(Holder)

    assert shapes(columns) == [
        ("required.first", "int64", True, False),
        ("required.second", "string", True, False),
        ("maybe", "string", True, True),
    ]
    for holder in (
        Holder(required=AllOptional(first=None, second=None), maybe=None),
        Holder(
            required=AllOptional(first=1, second="s"),
            maybe=AllOptional(first=None, second=None),
        ),
    ):
        row = row_of(holder, columns)
        assert Holder.model_validate(document_of(row, columns)) == holder


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("see https://docs.example.com/testing/layout for the rest", None),
        ("https://docs.example.com/data/public/guide", None),
        ("https://docs.example.com/search?q=reference@v2", None),
        ("https://example.com?q=reference@v2", None),
        ("https://example.com/a?sig=abc#overview", None),
        ("https://example.com/a?sort_key=published", None),
        # Recorded: `file:readme` is a file URL to the browser and to the pair reading of a fragment; cheap beside a miss of `#next=file:///etc/passwd`.
        ("https://example.com/a#file:readme", "a file URL"),
        ("https://example.com/a?search-token=wordprocessingguide", "a credential"),
        ("https://example.com/a?token=docs/reference/intro", None),
        ("https://[2001:db8::1]/data/public/guide", None),
        ("clone ssh://example.com/org/repo.git first", None),
        ("mail example-user@example.com, or see example.com", None),
        ("the token count is 1234 and the password field is empty", None),
        ('api_key = os.environ["OPENAI_API_KEY"]', None),
        (
            "the session example-agent/098cdd3d525d098cdd3d525d098cdd3d525d098cdd3d525d098cdd3d525d098c and src/thirdviewbench/pack/run.py",
            None,
        ),
        ("either/or, 3/4 of the time", None),
        ("Note: the run ended at 3:40", None),
        # Recorded: a `file:` word is a file URL to the browser, `file:` alone the file root; the false refusal is cheap beside a miss of `file:docs/notes.txt`.
        ("file:line 10", "a file URL"),
        ("see file:12", "a file URL"),
        ("the file: notes.txt", "a file URL"),
        ("http://203.0.113.10/status", None),
        ("http://192.0.2.5/ and http://198.51.100.7/", None),
        ("https://[2001:db8::1]/", None),
        ("http://localhost.example.com/", None),
        ("http://127.1/", "a private host"),
        ("http://2130706433/", "a private host"),
        ("http://0x7f000001/", "a private host"),
        ("http://0177.0.0.1/", "a private host"),
        ("http://app.localhost/", "a private host"),
        ("Open `file:///etc/hosts`", "a file URL"),
        ("https://docs.example.com/guide;/etc/passwd", None),
        ("`https://docs.example.com/guide`/etc/passwd", "a path"),
        ("", None),
        ("clone https://deploy@example.com/org/repo.git", "a credential"),
        ("https://user:hunter2@example.com/", "a credential"),
        ("https://example.com/a?sig=" + "a" * 40, "a credential"),
        ("https://b.example.com/k?X-Amz-Signature=" + "0" * 64, "a credential"),
        ("https://example.com/a?token=" + "A" * 32, "a credential"),
        ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345", "a credential"),
        ("Authorization: Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ==", "a credential"),
        ('{"Authorization": "Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ=="}', "a credential"),
        ('{"api_key": "abcd1234"}', "a credential"),
        ('{"password": "hunter2"}', "a credential"),
        ("'token': 'abcd1234efgh'", "a credential"),  # gitleaks:allow
        ('{"secret": "s3cr3t"}', "a credential"),
        ("OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz", "a credential"),
        ("-----BEGIN RSA PRIVATE KEY-----", "a credential"),
        ("token = 0123456789abcdef0123456789", "a credential"),  # gitleaks:allow
        ("AKIAABCDEFGHIJKLMNOP", "a credential"),  # gitleaks:allow
        ("served at http://localhost:8000/health", "a private host"),
        # A period after a port is no port digit: the browser reads no URL, and the span is outside the URL form, refused all the same.
        ("the server listens on http://localhost:8000.", OUTSIDE),
        ("see http://localhost, then stop", "a private host"),
        ("curl http://127.0.0.1:5000/", "a private host"),
        ("the gateway at https://10.0.0.7/", "a private host"),
        ("http://172.16.4.2:8080/x", "a private host"),
        ("http://192.168.1.10/", "a private host"),
        ("http://169.254.169.254/latest/meta-data/", "a private host"),
        ("http://[::1]:5000/", "a private host"),
        ("http://[0:0:0:0:0:0:0:1]/docs", "a private host"),
        ("http://[::ffff:127.0.0.1]/", "a private host"),
        # A zone id is outside the standard's IPv6 form: the parser reads no ending of it, so it is refused by that kind and never by the value.
        ("http://[fe80::1%25eth0]:8080/", "a URL outside the URL form"),
        ("http://[fd12:3456::1]/", "a private host"),
        ("https://printer.local/status", "a private host"),
        ("https://vault.corp.internal/v1", "a private host"),
        ("open file:///srv/notes/tests.md", "a file URL"),
        ("file:///etc/hosts", "a file URL"),
        ("file:/etc/hosts", "a file URL"),
        ("file:c:/x", "a file URL"),
        ("kept under /opt/example/project/tests", "a path"),
        ("run ./scripts/check.sh first", "a path"),
        ("then ../sibling/notes.txt", "a path"),
        ("Open ~/notes.txt", "a path"),
        ("saved to C:\\Users\\example\\notes.txt", "a path"),
        ("the tier at data/public and the runs under work/runs", "a path"),
        ('{"url":"https://example.com","path":"/opt/example/config.json"}', "a path"),
        ('"https://docs.example.com/a","/opt/example/secret.txt"', "a path"),
        ("[docs](https://docs.example.com/a),/opt/example/secret.txt", None),
        ("example:file:///etc/hosts", "a file URL"),
        ("**file:///etc/hosts**", "a file URL"),
        ("--input=file:///etc/hosts", "a file URL"),
        ("https://example.com/guide;file:///etc/hosts", "a file URL"),
        # A bar is a forbidden host code point: the browser reads no URL from `https://example.com|@example|`, outside the URL form.
        ("|https://example.com|@example|", OUTSIDE),
        ("[docs](https://example.com/a?token=" + "a" * 32 + ")", "a credential"),
        ("https://example.com/a?token=" + "a" * 32 + " and then", "a credential"),
        ("https://user:pass@example.com/", "a credential"),
        ("/opt/\u00e9cole/notes.txt", "a path"),
        ("/Shared Files/notes.txt", "a path"),
        ("a lone /word in prose", None),
        ("C:\\Shared Files\\notes.txt", "a path"),
        ("http://100.64.0.1/", "a private host"),
        ("http://100.63.255.255/", None),
        # `xfile:` is the scheme, a URL with no host to the parser and prose to the URL form; the path shapes read `/etc/hosts` after it.
        ("xfile:///etc/hosts", "a path"),
        # The parser reads a slash run of any length after a special scheme as `//`: the host is `etc`, a single label, private.
        ("https:///etc/hosts", "a private host"),
        ("/opt//notes.txt", "a path"),
        ("https:////etc/hosts", "a private host"),
        ("C:/notes.txt", "a path"),
        ("C:\\\\Users\\\\example\\\\notes.txt", "a path"),
        ("cc -I/opt/example/include example.c", "a path"),
        ("curl --data-binary @/opt/example/body.json", "a path"),
        ("and/or", None),
        ("km/h", None),
        ("src/thirdviewbench/pack/leaks.py", None),
        ("https://example.com/?q=why?token=wordprocessingguide", "a credential"),
        ("https://example.com/a?token=wordprocessingguide?lang=en", "a credential"),
        ("http://%6c%6f%63%61%6c%68%6f%73%74/", "a private host"),
        ("See https://example.com/a?token=" + "a" * 32 + ".", "a credential"),
        ("[https://example.com/a?token=" + "a" * 32 + "]", "a credential"),
        # A closing bracket is a forbidden host code point: the browser reads no URL from `http://localhost]`, outside the URL form.
        ("[http://localhost]", OUTSIDE),
        ("http://[::1]", "a private host"),
        ("https://example.com/login?next=file:///etc/passwd", "a file URL"),
        ("https://example.com/login?next=http://10.0.0.1/", "a private host"),
        (
            "https://example.com/login?next=https://user:pass@other.example/",
            "a credential",
        ),
        ("https://example.com/#next=file:///etc/passwd", "a file URL"),
        ("https://example.com/login?next=file%3A%2F%2F%2Fetc%2Fpasswd", "a file URL"),
        ("https://example.com/a?X-Amz-Security-Token=" + "a" * 32, "a credential"),
        ("https://example.com/a?client_secret=" + "a" * 32, "a credential"),
        (
            "https://example.com/a?id_token=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl",  # gitleaks:allow
            "a credential",
        ),
        (
            "https://example.com/a?refresh_token=QWxhZGRpbjpvcGVu+c2VzYW1l==",  # gitleaks:allow
            "a credential",
        ),
        ("https://example.com/a?private_token=" + "a" * 32, "a credential"),
        ("http://0.1.2.3/", "a private host"),
        ("http://[::10.0.0.1]/", None),
        ("http://[::1", "a URL outside the URL form"),
        ("https://example.com/\u00e9?token=" + "a" * 32, "a credential"),
        ('cc "-I/opt/example/include" example.c', "a path"),
        ("cc `-I/opt/example/include` example.c", "a path"),
        ("\\\\example\\share\\notes.txt", "a path"),
        ("\\\\?\\C:\\x", "a path"),
        ("http://%00example.com/", "a URL outside the URL form"),
        ("http://%65xample.com/", None),
        # A drive letter before a doubled slash is a host to the browser, `Users` to Chromium 161 and ada-url alike, and a drive path to the shell: the gravest kind names it.
        ("C://Users/example/notes.txt", "a private host"),
        ("C:/Users/example/notes.txt", "a path"),
        ('"\\r\\n"', None),
        ("$\\alpha\\beta$", None),
        ("\\server\\share\\notes.txt", None),
        ("http://b%C3%BCcher.local/", "a private host"),
        ("https://b%C3%BCcher.example?token=" + "a" * 16, "a credential"),
        # Recorded: `.example` is no public suffix, so the host has no registrable domain and is private under the suffix rule, a reserved name like `.test`.
        ("https://b%C3%BCcher.example/a/b", "a private host"),
        ("_/opt/example/notes.txt_", "a path"),
        ("cat /Shared\\ Files/notes.txt", "a path"),
        (".\\scripts\\check.ps1", "a path"),
        ("..\\example\\notes.txt", "a path"),
        ("~\\example\\notes.txt", "a path"),
        ("const re = /abc\\d+/;", "a path"),
        ('const re = new RegExp("\\\\d+\\\\.\\\\d+");', None),
        ('"\\\\n\\\\t"', None),
        ("\\\\.\\\\", None),
        ("\\\\\\\\example\\\\share\\\\x", "a path"),
        ("_http://localhost_", "a private host"),
        ("Use /help to see input/output options.", "a path"),
        ("~and/or~", "a path"),
        ("https://example.com/matrix;/x/y", None),
    ],
    ids=[
        "a-public-url",
        "a-public-url-with-a-tier-name-in-its-path",
        "a-public-url-with-an-at-sign-in-its-query",
        "a-public-url-with-an-at-sign-and-no-path",
        "a-short-sig-and-a-fragment",
        "a-key-that-is-a-longer-word",
        "a-file-word-in-a-fragment",
        "a-key-ending-in-token-recorded-as-a-credential",
        "a-token-key-with-a-path-value",
        "a-documentation-ipv6-host-with-a-tier-name-in-its-path",
        "an-ssh-url",
        "an-address-and-a-bare-host",
        "the-words-alone",
        "a-key-read-from-the-environment",
        "a-session-ref-and-a-source-path",
        "slashes-between-words",
        "a-word-before-a-colon",
        "file-before-a-line-word",
        "file-before-a-number",
        "the-word-file-before-a-colon",
        "a-public-address",
        "two-documentation-addresses",
        "a-documentation-ipv6-host",
        "a-public-host-starting-with-localhost",
        "a-two-part-loopback",
        "a-decimal-loopback",
        "a-hex-loopback",
        "an-octal-loopback",
        "a-localhost-subdomain",
        "a-file-url-in-backticks",
        "a-path-after-a-semicolon-ending-a-url",
        "a-path-after-a-backtick-ending-a-url",
        "an-empty-text",
        "user-info-in-a-url",
        "a-password-in-a-url",
        "a-hex-sig-in-a-query",
        "a-signature-in-a-query",
        "a-token-in-a-query",
        "a-bearer-token",
        "a-basic-authorization-header",
        "a-quoted-basic-authorization",
        "a-quoted-api-key",
        "a-quoted-password",
        "a-quoted-token",
        "a-quoted-secret",
        "a-prefixed-key",
        "a-private-key-block",
        "a-token-assigned-in-prose-with-spaces",
        "an-access-key-id",
        "localhost",
        "localhost-before-a-period",
        "localhost-before-a-comma",
        "a-loopback-address",
        "a-ten-net-address",
        "a-172-16-net-address",
        "a-192-168-net-address",
        "a-link-local-address",
        "the-ipv6-loopback",
        "the-ipv6-loopback-expanded",
        "a-mapped-loopback",
        "a-link-local-ipv6-host",
        "a-unique-local-ipv6-host",
        "a-local-host",
        "an-internal-host",
        "a-file-url",
        "a-file-url-with-three-slashes",
        "a-file-url-with-one-slash",
        "a-file-url-with-a-drive",
        "an-absolute-path",
        "a-dot-relative-path",
        "a-parent-relative-path",
        "a-home-relative-path",
        "a-windows-path",
        "a-tier-and-a-work-folder-name",
        "a-path-beside-a-url-in-json",
        "a-path-after-a-quoted-url",
        "a-path-after-a-markdown-link",
        "a-file-url-after-a-word-and-a-colon",
        "a-file-url-between-stars",
        "a-file-url-as-a-flags-value",
        "a-file-url-after-a-semicolon-ending-a-url",
        "a-url-between-bars-before-an-at-sign",
        "a-token-at-a-markdown-links-end",
        "a-token-at-a-urls-end-before-prose",
        "a-user-and-a-password-in-a-url",
        "a-path-with-a-segment-in-another-script",
        "a-path-with-a-space-in-a-segment",
        "a-lone-slash-word-in-prose",
        "a-windows-path-with-a-space-in-a-segment",
        "a-shared-address-space-host",
        "the-address-before-the-shared-space",
        "a-scheme-with-no-authority-before-a-path",
        "an-https-url-with-no-authority",
        "a-path-with-a-doubled-separator",
        "an-https-url-with-no-authority-and-doubled-slashes",
        "a-drive-path-with-a-forward-slash",
        "a-windows-path-with-escaped-backslashes",
        "a-path-after-a-short-option",
        "a-path-after-an-at-sign",
        "and-slash-or",
        "km-per-h",
        "a-relative-repository-path",
        "a-token-pair-after-a-second-question-mark-in-a-query",
        "a-token-pair-before-a-second-question-mark-in-a-query",
        "a-percent-encoded-localhost",
        "a-token-url-before-a-period",
        "a-token-url-in-square-brackets",
        "localhost-in-square-brackets",
        "the-ipv6-loopback-closing-the-span",
        "a-file-url-in-a-query-value",
        "a-private-host-in-a-query-value",
        "user-info-in-a-query-value",
        "a-file-url-in-a-fragment-value",
        "a-file-url-percent-encoded-in-a-query-value",
        "a-security-token-in-a-query",
        "a-client-secret-in-a-query",
        "a-jwt-id-token-in-a-query",
        "a-base64-refresh-token-in-a-query",
        "a-private-token-in-a-query",
        "a-this-network-address",
        "an-ipv4-compatible-address-global-as-ipaddress-has-it",
        "an-unbalanced-bracket-url-outside-the-url-form",
        "a-letter-with-a-diacritic-inside-the-span",
        "a-path-after-a-quoted-short-option",
        "a-path-after-a-backticked-short-option",
        "a-unc-path",
        "an-extended-unc-path",
        "a-null-byte-in-a-percent-encoded-url-outside-the-url-form",
        "a-percent-encoded-public-host",
        "a-drive-letter-before-a-doubled-slash",
        "a-drive-path-with-forward-slashes",
        "an-escape-sequence-in-quotes",
        "two-latex-commands",
        "a-single-leading-backslash-is-no-path",
        "a-percent-encoded-internationalized-local-host",
        "a-token-under-an-internationalized-host",
        "an-internationalized-public-url",
        "a-path-between-markdown-underscores",
        "a-shell-escaped-space-in-a-segment",
        "a-dot-relative-windows-path",
        "a-parent-relative-windows-path",
        "a-home-relative-windows-path",
        "a-regex-literal-recorded-as-a-path",
        "a-regex-in-a-string-literal",
        "a-double-escaped-sequence-in-quotes",
        "two-backslash-pairs-around-a-period",
        "a-json-escaped-unc-path",
        "localhost-between-markdown-underscores",
        "a-slash-word-before-a-relative-pair-recorded",
        "a-word-pair-in-single-tildes-recorded-as-a-home-path",
        "a-urls-matrix-parameter",
    ],
)
def test_a_records_string_is_read_for_the_secret_and_place_shapes_by_shape_alone(
    text: str, kind: str | None
) -> None:
    """The archive is public: a plain URL is the model's own words and packs, its own path, query and fragment too, while a credential, a private host, a URL outside the URL form, a file URL and a path are found by their shapes.

    A path beside a URL after whitespace or a quote is among them, a file URL after a word's colon,
    between stars or as a flag's value, a token at a URL's end before a bracket or prose, a path
    with a space or a name in another script in a segment, a path after a doubled separator, a
    short option or an at sign, a URL in a query's value, a token before sentence punctuation, a
    percent-encoded host, a UNC path, a quoted short option, a drive letter before a doubled slash,
    a Markdown underscore or a shell's escaped space beside a path, and a Windows relative path,
    while an escape sequence, a LaTeX command or a regex escape after one or two backslashes is
    prose, and a path glued to a URL by a semicolon or a comma is the URL's own; the finding names
    the field and the kind, never the text.
    """

    document = GENERATED.model_dump(mode="json")
    document["reply"] = text

    found = leak_in_document(document, Generation)
    if kind is None:
        assert found is None
    else:
        assert found == ("reply", kind)


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (
            'fetched http://localhost:8000/x with {"api_key": "abcd1234"}',
            "a credential",
        ),
        ("see https://docs.example.com/a\n/opt/example/project/tests", "a path"),
    ],
    ids=["a-quoted-key-and-a-loopback", "a-url-on-line-one-and-a-path-on-line-two"],
)
def test_a_leak_in_a_nested_record_is_found_under_its_field(
    reply: str, kind: str
) -> None:
    """A nested record's text is read as its own string before any serialization: the nudge's reply is found under nudge.reply, a credential before a private host, and a path on the line after a URL, which a JSON escape once hid."""

    columns = columns_of(Generation)
    nudged = GENERATED.model_copy(deep=True)
    assert nudged.nudge is not None
    nudged.nudge.reply = reply

    assert leak_in_document(nudged.model_dump(mode="json"), Generation) == (
        "nudge.reply",
        kind,
    )
    assert row_of(nudged, columns)["nudge"] is not None


def test_a_score_files_fields_are_read_for_the_same_shapes() -> None:
    """score.yaml is the writer's emission of the parsed record, its fields read before the write: a judge spelled as a path is found under its field, and the score command's own example carries none.

    A profile name as a by_profile key, a path or a credential, is found at the mapping's place,
    never by the key's text.
    """

    document = yaml.safe_load(SCORE.read_text(encoding="utf-8"))

    assert leak_in_document(document, ScoreFile) is None
    document["judges"][0] = "example:/opt/models/example-judge"
    assert leak_in_document(document, ScoreFile) == ("judges.0", "a path")

    document = yaml.safe_load(SCORE.read_text(encoding="utf-8"))
    by_profile = document["headline"]["image"][0]["agentic"]["by_profile"]
    place = (
        f"headline {place_among(document['headline'], 'image')}, 0.agentic.by_profile"
    )
    by_profile["work/runs"] = 50.0
    assert leak_in_document(document, ScoreFile) == (place, "a path")
    del by_profile["work/runs"]
    by_profile["sk-abcdefghijklmnop"] = 50.0
    assert leak_in_document(document, ScoreFile) == (place, "a credential")


def test_a_leak_in_a_record_is_found_under_its_field() -> None:
    """run.yaml's fields are read for the same shapes: a model id spelled as a path is found under its field by the contract's names, and the example's own records carry none.

    A rule_hashes key shaped as a path or a credential is found at the mapping's place.
    """

    plan: dict[str, object] = {"tier_sha256": "3" * 64}
    document = {
        "tier": "public",
        "plan": plan,
        "trajectories": {"tier_sha256": "3" * 64},
        "models": [{"endpoint": "example", "model": "/opt/models/stand-in-model"}],
    }

    assert leak_in_document(document, RunFile) == ("models.0.model", "a path")
    document["models"][0]["model"] = "stand-in-model"
    assert leak_in_document(document, RunFile) is None

    document["plan"]["rule_hashes"] = {"work/runs": "a" * 64}
    assert leak_in_document(document, RunFile) == ("plan.rule_hashes", "a path")
    document["plan"]["rule_hashes"] = {"sk-abcdefghijklmnop": "a" * 64}
    assert leak_in_document(document, RunFile) == ("plan.rule_hashes", "a credential")


# The product pin's leaks, the crafts of rounds fourteen to twenty-six, each refused by the kind the browser's reading gives under the URL form: a credential as user information, as a pair under a key
# of the one table, a bearer or a Basic payload, in a query, a fragment, a shell line or a config line, split by a line feed, a tab or a continuation; a private host by name, by address, under a
# one-letter scheme, through the parser's own reading of a slash run or a scheme with no slash, with a tab, a line feed, a continuation or a percent-encoded space inside, as Punycode, percent-encoded
# or in another script; a file URL with one or three slashes, a drive or a bare relative path; a path absolute, relative, home, drive or UNC, in other scripts, with a space or a format character
# inside a segment, after a Markdown delimiter or as a link's label; the nested forms, a URL inside a public URL's path, query or fragment, each a candidate of its own; and the house step's, a
# loopback before Markdown emphasis, underscores, a closer or a comma and a public host, a trailing hyphen and a middle dot. A path glued to a public URL is in GLUED, not here.
LEAKS: list[tuple[str, str, Kind | None]] = [
    ("user-info-url", "https://user:pass@example.com/", "a credential"),
    (
        "token-key",
        "https://example.com/a?token=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a credential",
    ),
    (
        "signature-key",
        "https://b.example.com/k?X-Amz-Signature=0000000000000000000000000000000000000000000000000000000000000000",
        "a credential",
    ),
    (
        "client-secret-key",
        "https://example.com/a?client_secret=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a credential",
    ),
    ("loopback-by-name", "http://localhost:8000/health", "a private host"),
    ("loopback-by-ipv4", "http://127.0.0.1:5000/", "a private host"),
    ("loopback-by-ipv6", "http://[::1]:5000/", "a private host"),
    ("shared-address-space", "http://100.64.0.1/", "a private host"),
    ("internal-suffix", "https://vault.corp.internal/v1", "a private host"),
    ("file-url-with-a-drive", "file:///C:/Users/example/notes.txt", "a file URL"),
    ("home-path", "~/example/notes.txt", "a path"),
    ("unc-path", "\\\\example\\share\\notes.txt", "a path"),
    ("drive-path", "C:\\Users\\example\\notes.txt", "a path"),
    ("reserved-folder-path", "work/runs/example", "a path"),
    ("bearer-credential", "Bearer abcdefghijklmnopqrstuvwxyz012345", "a credential"),
    ("raw-idn-private-host", "http://b\xfccher.local/", "a private host"),
    (
        "dotted-access-key-id",
        "key.AKIAABCDEFGHIJKLMNOP",  # gitleaks:allow
        "a credential",
    ),
    ("hyphenated-bearer", "x-bearer abcdefghijklmnopqrstuvwxyz012345", "a credential"),
    (
        "user-info-with-a-sub-delimiter",
        "http://example:pass!word@example.com/",
        "a credential",
    ),
    (
        "token-ending-in-an-underscore",
        "https://example.com/?TOKEN=abcdefghijklmno_",
        "a credential",
    ),
    ("path-in-typographic-quotes", "\u201c/opt/example/notes.txt\u201d", "a path"),
    ("named-home-path-struck-through", "~~~example/docs/log.txt~~", "a path"),
    ("bearer-after-a-no-break-space", "Use\xa0Bearer abcdefghijklmnop", "a credential"),
    ("path-after-a-no-break-space", "Open\xa0/opt/example/notes.txt", "a path"),
    ("loopback-before-a-no-break-space", "http://localhost\xa0then", "a private host"),
    ("path-as-a-link-label", "[/opt/example/notes.txt](https://example.com)", "a path"),
    (
        "bold-path-as-a-link-label",
        "[**/srv/logs/info**](https://example.com)",
        "a path",
    ),
    (
        "home-path-in-code-as-a-link-label",
        "[`~/notes.txt`](https://example.com/help)",
        "a path",
    ),
    (
        "wrapped-home-path-as-a-link-label",
        "[(_~example/docs/a_)](https://example.com/a)",
        "a path",
    ),
    (
        "loopback-before-a-comma-and-a-url",
        "http://localhost,https://example.com",
        "a private host",
    ),
    (
        "loopback-after-a-comma-and-a-url",
        "https://example.com/a,http://localhost:8000/health",
        "a private host",
    ),
    (
        "token-before-a-comma-and-a-url",
        "https://example.com/a?token=abcdefghijklmnop,https://example.com",
        "a credential",
    ),
    ("dot-relative-windows-path-in-han", ".\\\u6587\u6863\\index.txt", "a path"),
    (
        "home-path-naming-a-cyrillic-user",
        "~\u0430\u0432\u0442\u043e\u0440/docs/a",
        "a path",
    ),
    ("home-windows-path-in-han", "~\\\u6587\u6863\\index.txt", "a path"),
    (
        "loopback-link-after-a-comma",
        "https://example.com/a,[status](http://127.0.0.2/)",
        "a private host",
    ),
    (
        "file-url-link-after-a-semicolon",
        "https://example.com/a;[config](file:///opt/example/x)",
        "a file URL",
    ),
    (
        "token-before-a-shell-command",
        "https://example.com/?token=abcdefghijklmnop;echo done",
        "a credential",
    ),
    (
        "token-before-a-comma-and-a-link",
        "https://example.com/?token=abcdefghijklmnop,[next](https://example.com/a)",
        "a credential",
    ),
    ("backup-file-under-a-home", "~user/notes.txt~", "a path"),
    (
        "backup-file-under-a-home-in-code",
        "the editor left `~user/notes.txt~` behind",
        "a path",
    ),
    (
        "token-after-a-comma-in-a-query",
        "https://example.com/a?a=1,token=abcdefghijklmnop",
        "a credential",
    ),
    (
        "token-after-a-semicolon-in-a-query",
        "https://example.com/a?a=1;token=abcdefghijklmnop",
        "a credential",
    ),
    ("bare-token-pair", "token=abcdefghijklmnop", "a credential"),
    (
        "token-after-a-comma-in-a-fragment",
        "https://example.com/a#state=ok,token=abcdefghijklmnop",
        "a credential",
    ),
    (
        "api-key-after-a-semicolon-in-a-fragment",
        "https://example.com/a#state=ok;api_key=abcdefghijklmnop",
        "a credential",
    ),
    (
        "token-between-a-comma-and-an-ampersand",
        "https://example.com/a?a=1,token=abcdefghijklmnop&x=1;echo",
        "a credential",
    ),
    (
        "token-after-an-ampersand",
        "https://example.com/a?a=1&token=abcdefghijklmnop",
        "a credential",
    ),
    (
        "struck-backup-file-after-a-semicolon-and-a-space",
        "https://example.com/a; ~~~user/notes.txt~~~",
        "a path",
    ),
    ("bare-home", "~/", "a path"),
    ("named-home", "~user/", "a path"),
    ("named-home-after-a-command", "cd ~example/", "a path"),
    ("bare-home-with-a-file", "~/x", "a path"),
    ("named-home-with-a-file", "~user/x", "a path"),
    (
        "struck-home-path-after-a-zero-width-space",
        "Use\u200b~~~example/docs~~",
        "a path",
    ),
    ("quoted-shell-assignment", 'TOKEN="abcdefghijklmnop"', "a credential"),
    ("exported-shell-assignment", 'export TOKEN="abcdefghijklmnop"', "a credential"),
    ("config-line-with-spaces", "[example]\ntoken = abcdefghijklmnop", "a credential"),
    ("json-key-with-a-token", '"api_key": "abcdefghijklmnop"', "a credential"),
    ("yaml-key-with-a-token", "api_key: abcdefghijklmnop", "a credential"),
    ("underscored-absolute-path", "__/home/x__", "a path"),
    ("underscored-home-path", "__~user/x__", "a path"),
    ("absolute-path-with-an-underscore-in-its-first-segment", "/opt_x/y", "a path"),
    ("home-path-naming-a-user-with-an-underscore", "~my_user/x", "a path"),
    ("absolute-path-with-an-underscored-folder", "/home/my_user/notes.txt", "a path"),
    ("token-under-an-underscored-key", "my_token=abcdefghijklmnop", "a credential"),
    (
        "user-info-with-a-semicolon",
        "https://example:one;two@example.com/",
        "a credential",
    ),
    ("user-info-with-a-comma", "https://example:one,two@example.com/", "a credential"),
    (
        "user-info-with-parentheses",
        "https://example:(one)@example.com/",
        "a credential",
    ),
    (
        "user-info-with-a-closing-parenthesis",
        "https://example:one)two@example.com/",
        "a credential",
    ),
    ("absolute-path-opening-with-a-tilde", "/~example/x", "a path"),
    ("escaped-absolute-path", "\\/home/example/x", "a path"),
    ("soft-hyphen-inside-a-segment", "/ho\xadme/example/x", "a path"),
    ("zero-width-joiner-inside-a-segment", "/ho\u200dme/example/x", "a path"),
    ("token-under-a-short-flag", "-TOKEN=abcdefghijklmnop", "a credential"),
    ("token-under-a-long-flag", "--token=abcdefghijklmnop", "a credential"),
    ("standalone-basic-value", "Basic ZXhhbXBsZTpleGFtcGxl", "a credential"),
    (
        "standalone-basic-value-percent-encoded",
        "Basic%20ZXhhbXBsZTpleGFtcGxl",
        "a credential",
    ),
    ("token-over-a-shell-continuation", "TOKEN=abcdefgh\\\nijklmnop", "a credential"),
    (
        "ideographic-period-in-a-local-host",
        "https://example\u3002local/",
        "a private host",
    ),
    (
        "fullwidth-period-in-a-local-host",
        "https://example\uff0elocal/",
        "a private host",
    ),
    (
        "halfwidth-ideographic-period-in-a-local-host",
        "https://example\uff61local/",
        "a private host",
    ),
    # Under a scheme that is not special the parser leaves the host opaque, percent-encoded and unmapped; the house step maps it whole before it splits it, so each period form is a period.
    (
        "ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\u3002local/",
        "a private host",
    ),
    (
        "fullwidth-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\uff0elocal/",
        "a private host",
    ),
    (
        "halfwidth-ideographic-period-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com\uff61local/",
        "a private host",
    ),
    (
        "ideographic-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%E3%80%82local/",
        "a private host",
    ),
    (
        "fullwidth-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%EF%BC%8Elocal/",
        "a private host",
    ),
    (
        "halfwidth-ideographic-period-percent-encoded-in-a-local-host-under-a-one-letter-scheme",
        "x://example.com%EF%BD%A1local/",
        "a private host",
    ),
    # A scheme after a list's hyphen or number, a plus or a period opens a candidate, since a scheme starts with a letter and none of those can open an enclosing one.
    ("a-loopback-after-a-list-hyphen", "-http://localhost:8000", "a private host"),
    ("user-information-after-a-plus", "+https://user:pw@example.org/", "a credential"),
    ("a-loopback-after-a-list-number", "1.http://localhost", "a private host"),
    ("the-file-root-after-a-hyphen", "-file:/", "a file URL"),
    (
        "a-loopback-after-a-hyphen-in-a-public-urls-path",
        "https://example.com/-http://localhost",
        "a private host",
    ),
    ("no-break-space-inside-a-segment", "/shared\xa0files/notes.txt", "a path"),
    ("carriage-return-inside-a-segment", "/shared\rfiles/notes.txt", "a path"),
    ("line-separator-inside-a-segment", "/shared\u2028files/notes.txt", "a path"),
    ("ideographic-space-inside-a-segment", "/shared\u3000files/notes.txt", "a path"),
    ("short-basic-value", "Basic YTpi", "a credential"),
    ("short-basic-value-percent-encoded", "Basic%20YTpi", "a credential"),
    ("short-basic-header", "Authorization: Basic YTpi", "a credential"),
    ("token-over-two-continuations", "TOKEN=abcdefgh\\\n\\\nijklmnop", "a credential"),
    ("token-after-a-continuation", "TOKEN=\\\nabcdefghijklmnop", "a credential"),
    ("a-bare-loopback-name", "http://localhost", "a private host"),
    ("a-bare-loopback-address", "http://127.0.0.1", "a private host"),
    ("a-bare-local-domain-host", "http://example.local", "a private host"),
    ("three-slashes-before-a-loopback-name", "http:///localhost", "a private host"),
    ("four-slashes-before-a-loopback-address", "https:////127.0.0.1", "a private host"),
    ("a-tab-inside-a-loopback-name", "http://local\thost", "a private host"),
    (
        "a-line-feed-inside-a-loopback-name-with-a-port",
        "http://local\nhost:80/",
        "a private host",
    ),
    ("backslashes-before-a-loopback-name", "http:\\\\localhost", "a private host"),
    ("an-upper-case-scheme-and-loopback-name", "HTTP://LOCALHOST", "a private host"),
    ("a-loopback-address-in-two-parts", "http://127.1", "a private host"),
    ("a-loopback-address-in-hex", "http://0x7f000001", "a private host"),
    ("a-bare-loopback-ipv6-literal", "http://[::1]", "a private host"),
    ("a-loopback-name-with-a-trailing-period", "http://localhost.", "a private host"),
    ("a-file-url-with-backslashes", "file:\\\\server\\share\\notes.txt", "a file URL"),
    (
        "a-loopback-name-after-a-scheme-with-no-slash",
        "http:localhost",
        "a private host",
    ),
    (
        "a-loopback-address-after-a-scheme-with-no-slash",
        "https:127.0.0.1",
        "a private host",
    ),
    (
        "a-local-domain-host-after-a-scheme-with-no-slash",
        "http:example.local",
        "a private host",
    ),
    # A percent-encoded or a literal space in a host: the written span is a host the browser will not read, outside the URL form, and the percent-decoded reading spans `https://example`, a single label; the gravest kind names the row.
    (
        "a-percent-encoded-space-in-a-host",
        "https://example%20app.local/",
        "a private host",
    ),
    (
        "a-percent-encoded-no-break-space-in-a-host",
        "https://example%C2%A0app.local/",
        "a private host",
    ),
    ("a-no-break-space-in-a-host", "https://example\xa0app.local/", "a private host"),
    ("a-file-url-with-a-bare-relative-path", "file:docs/notes.txt", "a file URL"),
    (
        "a-file-link-with-a-bare-relative-path",
        "[notes](file:docs/notes.txt)",
        "a file URL",
    ),
    # A bar after a bare public host is a forbidden host code point to the browser: the span is outside the URL form, and the path in the next cell is never reached, refused all the same.
    (
        "a-table-cell-after-a-public-url",
        "|https://example.com|/home/example/notes.txt|",
        "a URL outside the URL form",
    ),
    (
        "link-text-after-a-public-url",
        '<a href="https://example.com/a">/home/example/notes.txt</a>',
        "a path",
    ),
    (
        "a-secret-as-link-text-after-a-public-url",
        '<a href="https://example.com/a">/opt/example/secret.txt</a>',
        "a path",
    ),
    (
        "a-secret-as-a-json-value-under-a-public-url-key",
        '{"https://example.com/a":"/opt/example/secret.txt"}',
        "a path",
    ),
    (
        "three-slashes-before-a-home-path",
        "https:///home/example/notes.txt",
        "a private host",
    ),
    (
        "three-slashes-before-a-home-path-in-a-code-span",
        "`https:///home/example/notes.txt`",
        "a private host",
    ),
    (
        "three-slashes-before-a-users-path",
        "https:///Users/example/notes.txt",
        "a private host",
    ),
    (
        "three-slashes-before-an-opt-path",
        "https:///opt/example/notes.txt",
        "a private host",
    ),
    ("a-line-feed-inside-the-scheme", "ht\ntp://127.1", "a private host"),
    ("a-tab-inside-the-scheme-with-no-slash", "ht\ttp:localhost", "a private host"),
    ("a-line-feed-inside-the-file-scheme", "fi\nle://server", "a file URL"),
    (
        "a-continuation-inside-the-scheme-after-a-command",
        "curl htt\\\np://localhost",
        "a private host",
    ),
    (
        "a-continuation-inside-the-host-after-a-command",
        "curl http://local\\\nhost",
        "a private host",
    ),
    ("a-continuation-inside-the-scheme", "http\\\n://localhost", "a private host"),
    ("a-continuation-inside-the-host", "http://local\\\nhost/", "a private host"),
    (
        "a-continuation-inside-user-info",
        "https://user:pa\\\nss@example.com/",
        "a credential",
    ),
    (
        "a-line-feed-inside-a-fragment-key",
        "https://example.com/#access_to\nken=abcdefghijklmnop",
        "a credential",
    ),
    (
        "a-tab-inside-a-fragment-value",
        "https://example.com/#token=abcdefgh\tijklmnop",
        "a credential",
    ),
    (
        "a-semicolon-separated-query-token-split-by-a-line-feed",
        "https://example.com/a?a=1;token=abcdefgh\nijklmnop",
        "a credential",
    ),
    (
        "a-comma-separated-query-token-split-by-a-tab",
        "https://example.com/a?a=1,token=abcdefgh\tijklmnop",
        "a credential",
    ),
    (
        "a-semicolon-separated-fragment-token-split-by-a-line-feed",
        "https://example.com/#a=1;token=abcdefgh\nijklmnop",
        "a credential",
    ),
    (
        "a-comma-separated-fragment-token-split-by-a-tab",
        "https://example.com/#a=1,token=abcdefgh\tijklmnop",
        "a credential",
    ),
    (
        "a-thirty-eight-character-password",
        "https://example.com:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz@example.org/",
        "a credential",
    ),
    (
        "a-thirty-nine-character-password",
        "https://example.com:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz@example.org/",
        "a credential",
    ),
    ("a-bracketed-password", "https://example.com:pw[1]@localhost/", "a credential"),
    (
        "a-host-with-two-leading-underscores",
        "http://__service.local/",
        "a private host",
    ),
    ("a-host-with-a-leading-hyphen", "http://-dev.local/", "a private host"),
    (
        "a-port-above-the-range",
        "https://example.com:65536/",
        "a URL outside the URL form",
    ),
    (
        "a-query-token-split-by-a-continuation-and-a-line-feed",
        "https://example.com/?token=abcd\\\nefgh\nijklmnop",
        "a credential",
    ),
    (
        "a-loopback-url-in-a-public-urls-path",
        "https://example.com/http://localhost:8000/a",
        "a private host",
    ),
    (
        "a-user-information-url-in-a-public-urls-path",
        "https://example.com/https://user:pw@example.org/",
        "a credential",
    ),
    (
        "a-file-url-in-a-public-urls-path",
        "https://example.com/file:///etc/hosts",
        "a file URL",
    ),
    (
        "a-percent-encoded-loopback-url-in-a-public-urls-path",
        "https://example.com/http%3A%2F%2Flocalhost",
        "a private host",
    ),
    ("the-file-root-with-one-slash", "file:/", "a file URL"),
    ("the-file-root-with-three-slashes", "file:///", "a file URL"),
    ("a-loopback-name-under-a-one-letter-scheme", "x://localhost", "a private host"),
    (
        "user-information-under-a-one-letter-scheme",
        "x://user:pw@example.org/",
        "a credential",
    ),
    (
        "a-loopback-link-target-before-a-closer-and-a-public-host",
        "[link](https://example.com/http://localhost)example.org",
        "a private host",
    ),
    (
        "a-loopback-in-a-public-urls-path-before-a-comma-and-a-public-host",
        "https://example.com/http://localhost,example.org",
        "a private host",
    ),
    (
        "a-loopback-before-a-comma-and-a-public-host",
        "https://localhost,example.com/",
        "a private host",
    ),
    (
        "a-loopback-before-a-semicolon-and-a-public-host",
        "https://localhost;example.com/",
        "a private host",
    ),
    (
        "a-loopback-before-an-em-dash-and-a-word",
        "http://localhost\u2014here",
        "a private host",
    ),
    (
        "emphasis-and-a-public-host-after-a-loopback-name",
        "**http://localhost**example.org",
        "a private host",
    ),
    (
        "emphasis-and-a-public-host-after-a-nested-loopback",
        "**https://example.com/http://localhost**example.org",
        "a private host",
    ),
    ("two-cjk-letters-as-a-host", "http://\u4f8b\u5b50", "a private host"),
    (
        "underscores-and-a-public-host-after-a-loopback-name",
        "__http://localhost__.example.org",
        "a private host",
    ),
    ("a-trailing-hyphen-after-a-public-host", "http://example.com-", "a private host"),
    (
        "a-middle-dot-between-two-l-in-a-local-host",
        "http://example.pl\xb7l.local",
        "a private host",
    ),
    (
        "a-closer-and-an-at-sign-after-a-loopback-name",
        "http://localhost)@",
        "a URL outside the URL form",
    ),
    (
        "a-zero-width-space-and-a-word-after-a-public-url",
        "see https://example.com\u200bhere",
        "a private host",
    ),
    (
        "an-underscore-host-under-a-public-suffix",
        "https://my_site.example.com/",
        "a private host",
    ),
    (
        "a-public-host-and-a-port-before-a-period",
        "the server listens on http://localhost:8000.",
        "a URL outside the URL form",
    ),
]

# GLUED: a path glued to a public URL by a character the browser keeps in the URL's path, a shell metacharacter, a comma, a closer, Markdown emphasis, a typographic quote or a zero-width space,
# with no whitespace between: the URL's own path to the browser, packing under the form, where the hand rules of rounds fourteen to twenty-two cut the span and read a path; the hub's price, named.
GLUED: list[tuple[str, str, Kind | None]] = [
    (
        "path-after-a-shell-separator",
        "curl https://example.com/x;/opt/example/diagnose",
        None,
    ),
    ("named-home-path-after-a-semicolon", "https://example.com/a;~name/log", None),
    (
        "dot-relative-windows-path-after-a-comma",
        "https://example.com/a,.\\bin\\run",
        None,
    ),
    ("drive-path-after-a-comma", "https://example.com/a,C:\\bin\\run", None),
    ("drive-path-with-slashes-after-a-comma", "https://example.com/a,C:/bin/run", None),
    ("dot-relative-path-after-a-comma", "https://example.com/a,./run", None),
    ("home-path-after-a-comma", "https://example.com/a,~/run", None),
    ("reserved-folder-path-after-a-comma", "https://example.com/a,work/runs", None),
    (
        "path-label-link-after-a-comma",
        "https://example.com/a,[/opt/example/a](https://example.com/a)",
        None,
    ),
    (
        "struck-home-path-after-a-semicolon",
        "https://example.com/a;~~~/old.txt~~~",
        None,
    ),
    (
        "struck-backup-file-after-a-comma",
        "https://example.com/a,~~~user/notes.txt~~~",
        None,
    ),
    (
        "struck-backup-file-as-a-link-label-after-a-semicolon",
        "https://example.com/a;[~~~user/notes.txt~~~](https://example.com/b)",
        None,
    ),
    (
        "struck-backup-file-after-a-link",
        "[link](https://example.com/a)~~~user/notes.txt~~~",
        None,
    ),
    (
        "struck-backup-file-as-a-link-target-after-a-semicolon",
        "https://example.com/a;[notes](~~~user/notes.txt~~~)",
        None,
    ),
    (
        "struck-home-path-in-a-wrapper-opened-before-a-url",
        "example:**https://example.com/a;~~~example/old.txt~~**",
        None,
    ),
    (
        "struck-home-path-in-a-wrapper-opened-before-a-url-in-prose",
        "See **https://example.com/a;~~~example/old.txt~~** here",
        None,
    ),
    (
        "a-redirect-target-after-a-public-url",
        "curl https://example.com/a>/home/example/notes.txt",
        None,
    ),
    (
        "a-pipe-after-a-public-url",
        "curl https://example.com/a|/opt/example/bin/run",
        None,
    ),
    (
        "a-secret-in-a-table-cell-after-a-public-url",
        "|https://example.com/a|/opt/example/secret.txt|",
        None,
    ),
    (
        "a-secret-as-a-link-target-after-a-public-url-label",
        "[https://example.com/a](/opt/example/secret.txt)",
        None,
    ),
    (
        "a-secret-after-an-angle-bracketed-public-url",
        "<https://example.com/a>/opt/example/secret.txt",
        None,
    ),
    (
        "a-path-after-a-public-url-in-double-stars",
        "**https://example.com/a**/opt/example/secret.txt",
        None,
    ),
    (
        "a-home-path-after-a-public-url-in-tildes",
        "~~https://example.com/a~~~/notes.txt",
        None,
    ),
    (
        "a-path-after-a-public-url-in-typographic-quotes",
        "\u201chttps://example.com/a\u201d/opt/example/secret.txt",
        None,
    ),
    (
        "a-path-after-a-public-url-and-a-zero-width-space",
        "https://example.com/a\u200b/opt/example/secret.txt",
        None,
    ),
]

# The prose of the product pin, each with the kind the browser's reading gives: a public URL bare, in typographic quotes, with a tab inside its path, before a no-break space, a backslash, a closer
# or a word glued by a code point IDNA2008 disallows; an internationalized host as letters, as Punycode or percent-encoded, a middle dot between two l among them; a scheme with no slash, the parser's
# own host; a drive letter before a public host; a file root after a segment ending in a scheme character, the segment and the root one scheme; `mailto:user@localhost`, no host to the parser; two
# regex idioms and a word pair; and the recorded false refusals, fail closed, each with its note.
PROSE: list[tuple[str, str, Kind | None]] = [
    ("a-host-with-two-underscores-inside", "http://example.com__app.local/", None),
    ("a-drive-letter-before-a-public-host", "C://example.com/notes.txt", None),
    (
        "a-drive-letter-before-a-public-host-and-a-folder",
        "D://example.org/folder/data.txt",
        None,
    ),
    (
        "a-file-root-after-a-segment-ending-in-a-scheme-character",
        "https://example.com/prefix-file:/",
        None,
    ),
    ("a-public-url", "https://docs.example.com/testing/layout", None),
    # Recorded: a regex literal with an escape and a semicolon after it holds a second segment, since a value runs to whitespace.
    ("a-regex-literal", "const re = /abc\\d+/;", "a path"),
    (
        "a-regex-in-a-string-literal",
        'const re = new RegExp("\\\\d+\\\\.\\\\d+");',
        None,
    ),
    ("a-plain-word-pair", "and/or", None),
    # Recorded: a lone /word followed by a relative pair reads as an absolute path, fail closed.
    ("the-help-sentence-recorded", "Use /help to see input/output options.", "a path"),
    ("a-sentence-ending-in-a-bang", "See http://example.com!", None),
    ("a-parenthesized-sentence", "(see http://example.com)", None),
    ("a-url-with-a-path-parameter", "https://example.com/path;v=1", None),
    ("a-url-with-a-comma-list", "https://example.com/a?ids=1,2,3", None),
    ("a-snake-case-pair", "snake_case_name/other", None),
    ("a-bare-public-host", "http://example.com", None),
    ("a-public-url-in-typographic-quotes", "\u201chttps://example.com\u201d", None),
    ("a-url-with-a-tab-inside-its-path", "https://example.com/pa\tth/x", None),
    # Recorded: the parser removes the line feed and reads the address as the URL's user information, a credential.
    (
        "a-url-then-an-address-on-the-next-line-recorded",
        "https://example.com\nuser@example.com",
        "a credential",
    ),
    ("a-public-host-after-a-scheme-with-no-slash", "https:example.com", None),
    # Recorded: `https:443` is the address 0.0.1.187 to the parser, a special scheme with no slash reading what follows as its host, and `http:80` the address 0.0.0.80, both private.
    ("the-ports-sentence-recorded", "ports https:443 and http:80", "a private host"),
    (
        "a-url-before-a-no-break-space-and-a-word",
        "see http://example.com\xa0here",
        None,
    ),
    # Recorded: a last label no public suffix holds leaves no registrable domain, a private host, whatever its length.
    (
        "a-sixty-four-character-label",
        "https://example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a private host",
    ),
    (
        "a-sixty-five-character-label",
        "https://example.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a private host",
    ),
    ("a-mailto-address-at-a-loopback-name", "mailto:user@localhost", None),
    (
        "a-public-url-before-an-em-dash-and-a-word",
        "see https://example.com\u2014here",
        None,
    ),
    (
        "a-public-url-before-a-right-quotation-mark-and-a-word",
        "see https://example.com\u201dhere",
        None,
    ),
    (
        "a-public-url-before-a-parenthesis-and-a-public-host",
        "https://example.com)example.org",
        None,
    ),
    ("an-internationalized-public-host", "https://b\xfccher.example.com/", None),
    (
        "an-internationalized-public-host-as-punycode",
        "https://xn--bcher-kva.example.com/",
        None,
    ),
    (
        "the-greek-question-mark-and-a-word-after-a-public-url",
        "see https://example.com\u037ehere",
        None,
    ),
    ("a-percent-encoded-letter-in-a-public-host", "https://exa%6dple.com/", None),
    (
        "an-internationalized-public-host-percent-encoded",
        "https://b%C3%BCcher.example.com/",
        None,
    ),
    (
        "a-middle-dot-between-two-l-in-a-public-host",
        "https://l\xb7l.example.com/",
        None,
    ),
    ("a-soft-hyphen-inside-a-public-host", "http://exam\xadple.com/", None),
    # The house step's one known miss, recorded: the host is read up to the underscore, `example.com`, registrable, and the browser connects to the whole.
    (
        "a-registrable-name-glued-to-a-local-one-by-underscores",
        "http://example.com__app.local/",
        None,
    ),
    ("a-public-url-before-a-backslash", "see https://example.com\\", None),
    (
        "an-ideographic-period-inside-a-public-host-under-a-one-letter-scheme",
        "x://example\u3002com/",
        None,
    ),
    (
        "an-ideographic-period-percent-encoded-inside-a-public-host-under-a-one-letter-scheme",
        "x://example%E3%80%82com/",
        None,
    ),
]

# The wrappers a model's text puts a token in: Markdown emphasis, code, brackets, ASCII and typographic quotes, sentence punctuation, a shell word continued past an escaped space,
# a Markdown link, a no-break space before the token, the token as a Markdown link's label, prose around it, a zero-width space, a byte order mark, no-break spaces or word joiners around it,
# a tab, a carriage return, single or typographic single quotes, and a wrapper opened before a URL and closed after the token; a new one is one line here.
WRAPPERS: list[tuple[str, Callable[[str], str]]] = [
    ("bare", lambda x: x),
    ("underscores", lambda x: f"_{x}_"),
    ("stars", lambda x: f"*{x}*"),
    ("double-stars", lambda x: f"**{x}**"),
    ("tildes", lambda x: f"~~{x}~~"),
    ("backticks", lambda x: f"`{x}`"),
    ("parentheses", lambda x: f"({x})"),
    ("square-brackets", lambda x: f"[{x}]"),
    ("double-quotes", lambda x: f'"{x}"'),
    ("trailing-period", lambda x: f"{x}."),
    ("trailing-comma", lambda x: f"{x},"),
    ("escaped-space", lambda x: f"{x}\\ more"),
    ("markdown-link", lambda x: f"[t]({x})"),
    ("typographic-quotes", lambda x: f"\u201c{x}\u201d"),
    ("no-break-space-prefix", lambda x: f"Use\u00a0{x}"),
    ("link-label", lambda x: f"[{x}](https://example.com)"),
    ("prose-around", lambda x: f"See {x} here"),
    ("zero-width-spaces", lambda x: f"\u200b{x}\u200b"),
    ("byte-order-marks", lambda x: f"\ufeff{x}\ufeff"),
    ("no-break-spaces", lambda x: f"\u00a0{x}\u00a0"),
    ("word-joiners", lambda x: f"\u2060{x}\u2060"),
    ("tabs", lambda x: f"\t{x}\t"),
    ("carriage-returns", lambda x: f"\r{x}\r"),
    ("single-quotes", lambda x: f"'{x}'"),
    ("typographic-single-quotes", lambda x: f"\u2018{x}\u2019"),
    ("wrapper-around-a-url-and-the-leak", lambda x: f"**https://example.com/a;{x}**"),
]

# CLOSED_BY_A_BRACKET: the rows whose span ends in its host, so the `]` of the square-brackets and the link-label wrappers, a forbidden host code point, glues onto the host and the browser reads no URL.
CLOSED_BY_A_BRACKET = (
    "path-as-a-link-label",
    "bold-path-as-a-link-label",
    "a-bare-loopback-name",
    "a-bare-loopback-address",
    "a-bare-local-domain-host",
    "three-slashes-before-a-loopback-name",
    "four-slashes-before-a-loopback-address",
    "backslashes-before-a-loopback-name",
    "an-upper-case-scheme-and-loopback-name",
    "a-loopback-address-in-two-parts",
    "a-loopback-address-in-hex",
    "a-bare-loopback-ipv6-literal",
    "a-loopback-name-with-a-trailing-period",
    "a-loopback-name-after-a-scheme-with-no-slash",
    "a-loopback-address-after-a-scheme-with-no-slash",
    "a-local-domain-host-after-a-scheme-with-no-slash",
    "a-line-feed-inside-the-scheme",
    "a-tab-inside-the-scheme-with-no-slash",
    "a-line-feed-inside-the-file-scheme",
    "a-continuation-inside-the-scheme-after-a-command",
    "a-continuation-inside-the-scheme",
    "a-percent-encoded-loopback-url-in-a-public-urls-path",
    "a-loopback-name-under-a-one-letter-scheme",
    "a-loopback-link-target-before-a-closer-and-a-public-host",
    "a-loopback-in-a-public-urls-path-before-a-comma-and-a-public-host",
    "a-loopback-before-an-em-dash-and-a-word",
    "emphasis-and-a-public-host-after-a-loopback-name",
    "emphasis-and-a-public-host-after-a-nested-loopback",
    "two-cjk-letters-as-a-host",
    "underscores-and-a-public-host-after-a-loopback-name",
    "a-trailing-hyphen-after-a-public-host",
    "a-middle-dot-between-two-l-in-a-local-host",
    "a-zero-width-space-and-a-word-after-a-public-url",
    "a-sentence-ending-in-a-bang",
    "a-parenthesized-sentence",
    "a-bare-public-host",
    "a-public-url-in-typographic-quotes",
    "a-url-then-an-address-on-the-next-line-recorded",
    "a-public-host-after-a-scheme-with-no-slash",
    "a-sixty-four-character-label",
    "a-sixty-five-character-label",
    "a-public-url-before-an-em-dash-and-a-word",
    "a-public-url-before-a-right-quotation-mark-and-a-word",
    "a-public-url-before-a-parenthesis-and-a-public-host",
    "the-greek-question-mark-and-a-word-after-a-public-url",
    "a-loopback-after-a-list-hyphen",
    "a-loopback-after-a-list-number",
    "a-loopback-after-a-hyphen-in-a-public-urls-path",
)

# AFTER_A_HOST_END: the wrappers that glue a character after a host's end with no path, the bare IPv6 literal's closing bracket or a port, after which the standard admits a slash, a question mark,
# a hash or the end alone (a colon after the literal), so the browser reads no URL; HOST_ENDS, the rows that end so.
HOST_ENDS = ("a-bare-loopback-ipv6-literal", "a-loopback-after-a-list-hyphen")
AFTER_A_HOST_END = (
    "underscores",
    "stars",
    "double-stars",
    "tildes",
    "parentheses",
    "trailing-period",
    "trailing-comma",
    "markdown-link",
    "typographic-quotes",
    "zero-width-spaces",
    "byte-order-marks",
    "word-joiners",
    "typographic-single-quotes",
    "wrapper-around-a-url-and-the-leak",
)

# AFTER_AN_AT_SIGN: the wrappers that glue a character the browser admits in a host after `http://localhost)@`, so `localhost)` becomes user information, a credential.
AFTER_AN_AT_SIGN = (
    "underscores",
    "stars",
    "double-stars",
    "tildes",
    "parentheses",
    "trailing-period",
    "trailing-comma",
    "markdown-link",
    "typographic-quotes",
    "typographic-single-quotes",
    "wrapper-around-a-url-and-the-leak",
)

# IN_THE_WRAPPERS_PATH: the path rows the URL wrapper, `**https://example.com/a;` before the row and `**` after, glues whole into the URL's path, where the path is the URL's own and packs;
# a path row with whitespace before its path keeps it in view after the span and stays a path.
IN_THE_WRAPPERS_PATH = (
    "home-path",
    "unc-path",
    "drive-path",
    "reserved-folder-path",
    "path-in-typographic-quotes",
    "named-home-path-struck-through",
    "path-as-a-link-label",
    "bold-path-as-a-link-label",
    "wrapped-home-path-as-a-link-label",
    "dot-relative-windows-path-in-han",
    "home-path-naming-a-cyrillic-user",
    "home-windows-path-in-han",
    "backup-file-under-a-home",
    "bare-home",
    "named-home",
    "bare-home-with-a-file",
    "named-home-with-a-file",
    "struck-home-path-after-a-zero-width-space",
    "underscored-absolute-path",
    "underscored-home-path",
    "absolute-path-with-an-underscore-in-its-first-segment",
    "home-path-naming-a-user-with-an-underscore",
    "absolute-path-with-an-underscored-folder",
    "absolute-path-opening-with-a-tilde",
    "escaped-absolute-path",
    "soft-hyphen-inside-a-segment",
    "zero-width-joiner-inside-a-segment",
    "no-break-space-inside-a-segment",
    "carriage-return-inside-a-segment",
    "line-separator-inside-a-segment",
    "ideographic-space-inside-a-segment",
)

# RECORDED: the cells whose kind the wrapper changes, each the browser's reading of the wrapped span: a host closed by `]` or glued after a host's end, outside the URL form; a one-letter scheme's
# host before the escaped space's backslash, a forbidden host code point under a scheme that is not special, outside the URL form; a host after the at sign of `http://localhost)@`, a credential;
# a path inside the URL wrapper's path, the URL's own, packing; and a word pair struck through, `~~and/or~~`, a home path, since the tilde before a name is a home opener wherever it stands.
RECORDED: dict[tuple[str, str], Kind | None] = {
    **{
        (name, wrapper): OUTSIDE
        for name in CLOSED_BY_A_BRACKET
        for wrapper in ("square-brackets", "link-label")
    },
    **{(name, wrapper): OUTSIDE for name in HOST_ENDS for wrapper in AFTER_A_HOST_END},
    **{
        ("a-closer-and-an-at-sign-after-a-loopback-name", wrapper): "a credential"
        for wrapper in AFTER_AN_AT_SIGN
    },
    ("a-loopback-name-under-a-one-letter-scheme", "escaped-space"): OUTSIDE,
    **{
        (name, "wrapper-around-a-url-and-the-leak"): None
        for name in IN_THE_WRAPPERS_PATH
    },
    ("a-plain-word-pair", "tildes"): "a path",
    ("a-snake-case-pair", "tildes"): "a path",
}


def leak_kind_of(text: str) -> Kind | None:
    """The kind the reply field is refused by under `text`, None when the record packs."""

    document = GENERATED.model_dump(mode="json")
    document["reply"] = text
    found = leak_in_document(document, Generation)
    return None if found is None else found[1]


def refused_under_reply(text: str, kind: Kind | None) -> None:
    """One cell: the record with `text` as its reply is refused under the reply field by `kind`, or packs where `kind` is None."""

    document = GENERATED.model_dump(mode="json")
    document["reply"] = text

    assert leak_in_document(document, Generation) == (
        None if kind is None else ("reply", kind)
    )


def wrapped_cells(
    rows: Sequence[tuple[str, str, Kind | None]],
    wrapper: str,
    wrap: Callable[[str], str],
) -> Iterator[tuple[str, Callable[[], None]]]:
    """Every row in one wrapper as a cell: the row's name and the check that the wrapped text is refused by the kind expected of it, a recorded false refusal's kind where one is recorded."""

    return (
        (
            name,
            partial(
                refused_under_reply, wrap(text), RECORDED.get((name, wrapper), kind)
            ),
        )
        for name, text, kind in rows
    )


@pytest.mark.parametrize(
    ("wrapper", "wrap"), WRAPPERS, ids=[wrapper for wrapper, _ in WRAPPERS]
)
def test_every_leak_is_refused_in_every_wrapper(
    wrapper: str, wrap: Callable[[str], str]
) -> None:
    """The product pin's acceptance, one item per wrapper: each leak in the wrapper is refused under the reply field by its own kind, or by the kind RECORDED names where the wrapper changes the browser's reading.

    A new wrapper is one line in WRAPPERS and one item here, every leak a cell of it.
    """

    checked_cells(wrapped_cells(LEAKS, wrapper, wrap))


@pytest.mark.parametrize(
    ("wrapper", "wrap"), WRAPPERS, ids=[wrapper for wrapper, _ in WRAPPERS]
)
def test_a_path_glued_to_a_public_url_packs_in_every_wrapper(
    wrapper: str, wrap: Callable[[str], str]
) -> None:
    """The hub's price, pinned one item per wrapper: a path glued to a public URL with no whitespace between is the URL's own path to the browser and packs in the wrapper, where the hand rules cut the span and read a path."""

    checked_cells(wrapped_cells(GLUED, wrapper, wrap))


@pytest.mark.parametrize(
    ("wrapper", "wrap"), WRAPPERS, ids=[wrapper for wrapper, _ in WRAPPERS]
)
def test_prose_packs_in_every_wrapper(wrapper: str, wrap: Callable[[str], str]) -> None:
    """The product pin's other half, one item per wrapper: a public URL, bare, in typographic quotes, with a tab inside its path or before a glued em dash, the regex in a string literal and a plain word pair pack in the wrapper but for the recorded cells.

    The recorded false refusals, each fail closed: the /help sentence, a lone /word followed by a
    relative pair, and the regex literal with an escape and a semicolon after it, paths in every
    wrapper; a word pair struck through, snake-case or not, a home path in the tildes wrapper; a URL
    and, at the start of the next line, an address with an at sign, a credential in every wrapper;
    the ports sentence, the addresses 0.0.1.187 and 0.0.0.80 to the parser, a private host in every
    wrapper; a bare public host closed by `]`, outside the URL form in the two bracket wrappers.
    """

    checked_cells(wrapped_cells(PROSE, wrapper, wrap))


# Every leak of the table but the paths, which inside a public URL's path are the URL's own, and the one the browser reads no URL from.
COMPOSED_LEAKS = [
    (name, text, kind)
    for name, text, kind in LEAKS
    if kind not in (None, "a path", OUTSIDE)
]


def held_as(text: str, kind: Kind, candidate: str) -> None:
    """One composition against the bound: the reply field's kind under `text` holds the leak's own, or the floor's where the browser reads no URL from the glued candidate."""

    assert held(leak_kind_of(text), kind, candidate)


@pytest.mark.parametrize(
    ("then", "suffix"), SUFFIXES, ids=[then for then, _ in SUFFIXES]
)
def test_every_leak_but_a_path_is_refused_at_least_as_gravely_in_every_composition(
    then: str, suffix: str
) -> None:
    """The composition property over the whole table, one item per boundary: a leak after a public URL and before the boundary is refused at least as gravely as alone, or as outside the URL form where the browser reads no URL from the glued leak.

    The places are a public URL's authority, path, query, fragment and link target; the boundaries a
    closer, a separator, a bracket, an at sign and a mark IDNA2008 disallows.

    Before the form `[link](https://example.com/http://localhost)example.org` packed, the public
    host `localhost)example.org` the longest ending the parser read; the house step now reads
    `localhost` from it.
    """

    checked_cells(
        (cell, partial(held_as, text, kind, candidate))
        for cell, text, kind, candidate in compositions(
            COMPOSED_LEAKS, ENCODINGS[:1], [(then, suffix)]
        )
    )


# The ASCII letter classes the leak table may hold, each ASCII by its own definition and none a name character:
# a URL scheme's letters, a drive or option letter, and the token bodies of the credential shapes.
ASCII_CLASSES = {
    "[A-Za-z]",
    "[A-Za-z0-9+.-]",
    "[A-Za-z0-9_-]",
    "[A-Za-z0-9._~+/=-]",
    "[A-Za-z0-9+/=]",
    "[A-Za-z0-9]",
    "[_A-Za-z0-9]",
    "[A-Za-z0-9-]",
    "[0-9A-Za-z_-]",
    "[A-Za-z0-9_\\-%.=+]",
}


def class_literals(pattern: str) -> list[str]:
    """Every character class literal of a compiled pattern's source, parsed as the regex engine reads it, escapes honoured, the Unicode class ranges dropped so the ASCII part stands alone."""

    found: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        if char != "[":
            index += 1
            continue
        end = index + 1
        if pattern[end : end + 1] == "^":
            end += 1
        if pattern[end : end + 1] == "]":
            end += 1
        while end < len(pattern) and pattern[end] != "]":
            end += 2 if pattern[end] == "\\" else 1
        literal = pattern[index : end + 1]
        found.append(re.sub(r"\\U[0-9A-F]{8}(?:-\\U[0-9A-F]{8})?", "", literal))
        index = end + 1

    return found


def patterns_in(value: object) -> list[re.Pattern[str]]:
    """Every compiled pattern reachable from a value: the pattern itself, or those inside a tuple, a list, a set or a dict's values, a named tuple among the tuples."""

    if isinstance(value, re.Pattern):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (tuple, list, set, frozenset)):
        return [pattern for item in value for pattern in patterns_in(item)]
    return []


def test_the_leak_table_names_every_boundary_by_its_one_class() -> None:
    """The one boundary: the module's regexes spell letters, digits and joiners outright and never use the regex engine's word boundary or word class.

    Those count an underscore as a letter; without them a Markdown delimiter glued to a token is a
    boundary everywhere. The ASCII letter classes left, read off every compiled pattern reachable
    from the module's namespace and from its lazily built shapes, are the listed ones, each ASCII by
    its own definition, so no ASCII class stands for a name character and an opener reads any
    script; an unlisted pattern added to the walk fails the check, the negative control.
    """

    source = Path(leaks.__file__).read_text(encoding="utf-8")
    reachable = [
        pattern for value in vars(leaks).values() for pattern in patterns_in(value)
    ] + patterns_in(leaks.shapes())

    assert len(reachable) >= 8
    assert re.findall(r"\\[bwW]", source) == []
    found = {
        literal
        for pattern in reachable
        for literal in class_literals(pattern.pattern)
        if "A-Za-z" in literal
    }
    assert found <= ASCII_CLASSES
    control = {
        literal
        for pattern in [*reachable, re.compile(r"[A-Za-z0-9_]")]
        for literal in class_literals(pattern.pattern)
        if "A-Za-z" in literal
    }
    assert not control <= ASCII_CLASSES


def test_every_credential_shape_reads_every_key_of_the_one_table() -> None:
    """One key table: each key of SECRET_KEYS is a credential in the long assignment, the flag, the YAML and JSON forms, and the quoted form with a value too short for a token."""

    token = "abcdefghijklmnop"
    for key in sorted(leaks.SECRET_KEYS):
        for text in (
            f"{key}={token}",
            f"--{key}={token}",
            f"{key}: {token}",
            f'"{key}": "{token}"',
            f"'{key}': 'abc1234'",
        ):
            assert leaks.leak_kind(text) == "a credential", text
