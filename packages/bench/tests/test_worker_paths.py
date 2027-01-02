"""Every filesystem path a worker receives is absolute by the time the worker starts.

A worker runs from the package's root, so a relative path reaching it as given resolved there and
not against the caller's directory. A request's path field refuses a relative path as the request
is built, by the field and the kind; a Path among the launch arguments is made absolute in the one
launch function; the table of request fields below is held to the request models, so a field added
tomorrow is classified here before it lands.
"""

from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from pydantic import BaseModel

from thirdviewbench.contracts.classify import (
    ClassifyRequest,
    PredicateQuestion,
)
from thirdviewbench.contracts.draft import DraftRequest
from thirdviewbench.contracts.embed import EmbedRequest
from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.render import RenderRequest
from thirdviewbench.contracts.root import WorkerPath
from thirdviewbench.contracts.sessions import SessionsRequest
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.workers import launch_args

# Every request a worker reads, each field a worker-bound path or a plain value: the models are held to this table.
PATHS: dict[type[BaseModel], set[str]] = {
    SessionsRequest: {"path"},
    ClassifyRequest: {"images"},
    RenderRequest: set(),
    EmbedRequest: set(),
    DraftRequest: set(),
}
PLAIN: dict[type[BaseModel], set[str]] = {
    SessionsRequest: set(),
    ClassifyRequest: {"state", "questions"},
    RenderRequest: {"text"},
    EmbedRequest: {"dimensions", "id", "model", "texts"},
    DraftRequest: {
        "id",
        "max_tokens",
        "messages",
        "model",
        "reasoning",
        "reply_schema",
    },
}


# A relative path as a caller that forgot to resolve would hand one: the refusal names the field and the kind and none of it.
PLANTED = "planted-folder/planted-log.jsonl"


def worker_path_fields(model: type[BaseModel]) -> set[str]:
    """The model's fields typed as a worker path, alone or in a list."""

    hints = get_type_hints(model, include_extras=True)

    return {
        name
        for name in model.model_fields
        if hints[name] == WorkerPath or get_args(hints[name]) == (WorkerPath,)
    }


def test_every_request_field_is_classified_and_the_path_fields_alone_are_worker_paths() -> (
    None
):
    """A request field added tomorrow without a row here fails, and a row that says path without the type, or the type without the row, fails too: the inventory of worker-bound paths cannot drift from the models."""

    for model, paths in PATHS.items():
        assert set(model.model_fields) == paths | PLAIN[model], model.__name__
        assert worker_path_fields(model) == paths, model.__name__


def test_an_absolute_path_in_a_request_reads_back_as_given_and_a_relative_one_is_refused_by_field_and_kind() -> (
    None
):
    """A log path or an image path reads back as given once absolute, no link followed and nothing normalized, and a relative one is refused as the request is built, by the field and the kind with the value in no line.

    A caller that forgot to resolve fails in its own test, never in the worker's reading against
    the package's root.
    """

    question = PredicateQuestion(type="predicate", name="pushback", instructions="x")
    images = ["/example/renders/a.png", "/example/renders/../b.png"]

    sessions = SessionsRequest(path="/example/logs/session.jsonl")
    classify = ClassifyRequest(
        state={"reply": "x"}, images=images, questions=[question]
    )

    assert sessions.path == "/example/logs/session.jsonl"
    assert classify.images == images

    with pytest.raises(RefusalError) as sessions_refused:
        validated({"path": PLANTED}, SessionsRequest)
    with pytest.raises(RefusalError) as classify_refused:
        validated(
            {
                "state": {"reply": "x"},
                "images": [images[0], PLANTED],
                "questions": [question.model_dump()],
            },
            ClassifyRequest,
        )

    assert str(sessions_refused.value) == "path: is not absolute"
    assert str(classify_refused.value) == "images.1: is not absolute"


def test_a_path_among_the_launch_arguments_is_made_absolute_in_the_launch_function_and_a_word_passes_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one launch function makes every Path absolute against the caller's directory and passes every str as given, so a caller hands a Path and cannot pass a relative one through."""

    monkeypatch.chdir(tmp_path)

    args = launch_args(["--relay-patterns", Path("relay.json"), "--window", "4"])

    assert args == ["--relay-patterns", str(tmp_path / "relay.json"), "--window", "4"]
