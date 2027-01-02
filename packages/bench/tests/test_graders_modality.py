"""The two modalities one set of graders runs under: image, the renders attached, and text, the reply's Markdown in the prompt with nothing rendered, so a run under each over one reply measures the modality alone.

Pinned: a vote and a header refuse render settings off their modality and a vote a full page
under text, and a modality that is neither is refused; an image answer and a text answer of one
request are two keys; the production set names no modality in any text, a candidate naming one in
a text, under Markdown emphasis or as a class name is refused by place, and a word that merely
begins with one passes; a pair whose replies differ in parts is two requests under its two
orders, each part listed by reply and place; the text modality's requests carry the reply's text
after the frame line, a pair's two texts labelled A and B, and attach nothing; the prompts are equal across the
modalities, entry by entry in the prompt's order, apart from what follows the frame line, and the
query precedes the reply under both; the text modality starts no render worker, leaves no
renders/, never reads the render scratch and prints nothing of either reply; and the image
modality is the default and its requests are the same with the flag given.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from helpers.audit import STAND_IN_SETTINGS, question_document, question_file
from helpers.code import CODE
from helpers.contracts import place_among
from helpers.endpoint import grouped
from helpers.graders import (
    BASE,
    BASELINE,
    FACTS,
    FACTS_FILE,
    GUIDE,
    LINES,
    PRODUCTION,
    PROMPTS,
    QUERY,
    READER,
    REPLY,
    a_rendered,
    expected_votes,
    grade_argv,
    profile_file,
    query_line,
    ran,
    reader_line,
    reworded,
    sent,
    sha,
    votes_in,
)
from pydantic import BaseModel

import thirdviewbench.data.audit.call.retry as retry_module
from thirdviewbench.arguments import SCRATCH_VARIABLE
from thirdviewbench.contracts.votes import StoreHeader, Vote
from thirdviewbench.profile.graders import checklist, facts, skim
from thirdviewbench.profile.graders.questions import MODALITY_WORD, GraderSet
from thirdviewbench.profile.graders.records import Ask, Given, Written
from thirdviewbench.profile.graders.store import answer_key
from thirdviewbench.readers import question_sets
from thirdviewbench.workers import PACKAGE

# The state entries the reply, or the pair, follows: the frame line, and under the text modality the text after it.
FRAME_ENTRIES = ("reply", "replies")

# The words the census reads the production set for: those that name a modality, which the contract refuses, and beyond them the words that lean one way, which the contract leaves to the set's author.
MODALITY_WORDS = [
    "image",
    "images",
    "screenshot",
    "screenshots",
    "attach",
    "attached",
    "attaching",
    "attachment",
    "attachments",
    "render",
    "rendered",
    "rendering",
    "renders",
    "shown",
    "as shown",
    "text",
    "texts",
    "textual",
    "picture",
    "pictures",
    "pixel",
    "pixels",
    "png",
    "visual",
    "visually",
    "display",
    "displayed",
    "see",
    "seeing",
    "read",
    "reads",
    "reading",
    "font",
    "colour",
    "color",
]

# A token of the reply alone and one of the baseline alone, which no line of the command's output may carry.
REPLY_TOKENS = ("| Size |", "file by file")

REPLY_TEXT = REPLY.read_text(encoding="utf-8")

BASELINE_TEXT = BASELINE.read_text(encoding="utf-8")

# A header as an image run writes one, which each refusal case below changes in one place.
IMAGE_HEADER = {
    "kind": "header",
    "key_scheme": "endpoint-model-modality-request-images-by-name",
    "reply": sha(REPLY_TEXT),
    "baseline": None,
    "profile_hash": "0" * 64,
    "modality": "image",
    "settings_hash": STAND_IN_SETTINGS,
    "questions_sha256": PRODUCTION.sha256,
    "prompts_sha256": PROMPTS.sha256,
    "code": CODE.model_dump(),
}


def frame_of(ask: Ask) -> str:
    """The state entry the reply or the pair follows."""

    state = ask.request.state
    if "replies" in state:
        return state["replies"]

    return state["reply"]


def frame_line_of(name: str, value: str) -> str:
    """A state entry's value as it is compared across the modalities: the frame entry cut to its first line, the frame line itself, every other entry whole."""

    if name in FRAME_ENTRIES:
        return value.split("\n", 1)[0]

    return value


def every_text(document: dict[str, object]) -> Iterator[tuple[str, str]]:
    """Every text of a set's document a judge reads, with its place: the template's lines, each section's questions, and each choice's class names and descriptions, which the prompt lists side by side."""

    template: dict[str, str] = document["template"]
    for field, text in template.items():
        yield f"template.{field}", text

    for section in ("skim", "facts", "checklist"):
        texts: dict[str, dict[str, object]] = document[section]
        for name, text in texts["questions"].items():
            yield f"{section}.questions.{name}", str(text)

        choices: dict[str, dict[str, str]] = texts.get("choices", {})
        for name, classes in choices.items():
            for cls, text in classes.items():
                yield f"{section}.choices.{name} class {cls}", cls
                yield f"{section}.choices.{name}.{cls}", text


def starting(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The worker scripts started from here on, by name in start order, recorded at the one seam the run starts every worker through."""

    starts: list[str] = []
    original = retry_module.run_worker

    def recorded(script: Path, *rest: object, **named: object) -> object:
        starts.append(script.name)
        return original(script, *rest, **named)

    monkeypatch.setattr(retry_module, "run_worker", recorded)

    return starts


@pytest.mark.parametrize(
    ("model", "record", "changes", "reason"),
    [
        (
            Vote,
            expected_votes(["judge-1"], PRODUCTION)[0],
            {"modality": "text"},
            "names render settings under the text modality",
        ),
        (
            Vote,
            expected_votes(["judge-1"], PRODUCTION)[0],
            {"settings_hash": None},
            "names no render settings under the image modality",
        ),
        (
            Vote,
            expected_votes(["judge-1"], PRODUCTION, modality="text")[0],
            {
                "asked": {
                    **expected_votes(["judge-1"], PRODUCTION)[0]["asked"],
                    "full_pages": [True, True],
                }
            },
            "sends a full page under the text modality",
        ),
        (
            Vote,
            expected_votes(["judge-1"], PRODUCTION)[0],
            {"modality": "picture"},
            "modality",
        ),
        (
            StoreHeader,
            IMAGE_HEADER,
            {"modality": "text"},
            "names render settings under the text modality",
        ),
        (
            StoreHeader,
            IMAGE_HEADER,
            {"settings_hash": None},
            "names no render settings under the image modality",
        ),
    ],
    ids=[
        "a text vote with render settings",
        "an image vote without render settings",
        "a text vote with a full page",
        "a modality that is neither",
        "a text header with render settings",
        "an image header without render settings",
    ],
)
def test_a_record_refuses_render_settings_off_its_modality(
    model: type[BaseModel],
    record: dict[str, object],
    changes: dict[str, object],
    reason: str,
) -> None:
    """A text vote under render settings, or an image vote under none, would say the judge saw what it read or read what it saw: render settings go under image alone, no full page under text, and a modality that is neither is refused."""

    model.model_validate(record)
    with pytest.raises(ValueError, match=re.escape(reason)):
        model.model_validate({**record, **changes})


def test_an_image_answer_and_a_text_answer_of_one_request_are_two_keys() -> None:
    """A text rerun carrying an image run's answer would publish what a judge saw as what it read: the modality is part of the answer's identity, so one judge, question and request are two keys under the two modalities and one under one."""

    ask = checklist.asks(a_rendered("sample"), LINES, READER, PRODUCTION.texts)[0]
    judge = grouped("judge-1")

    keys = [
        answer_key(judge, modality, ask.asked, ask.request)
        for modality in ("image", "text", "text")
    ]

    assert (keys[0] != keys[1], keys[1] == keys[2]) == (True, True)


def test_the_production_set_names_no_modality_in_any_text() -> None:
    """A question that says image or text reads differently to a judge that sees the reply and to one that reads it, and that difference would pass as the modality's.

    No template line, question, class name or class description of the production set holds a
    word that names a modality or leans one way: a list wider than the contract's, read apart
    from it with the contract's boundaries, a letter or digit of any script on neither side, so
    a loosened contract, a leaning word and a word under emphasis all show here.
    """

    document = question_document(PRODUCTION.path)

    found = [
        (where, word)
        for where, text in every_text(document)
        for word in MODALITY_WORDS
        if re.search(rf"(?<![^\W_]){re.escape(word)}(?![^\W_])", text, re.IGNORECASE)
    ]

    assert (len(list(every_text(document))) > 10, found) == (True, [])


# The shipped graders' set as a document, for the places the refusal cases name.
GRADERS = question_document(PRODUCTION.path)


@pytest.mark.parametrize(
    ("place", "where", "text"),
    [
        (("template", "one"), "template.one", "The reply is shown below."),
        (
            ("template", "pair"),
            "template.pair",
            "Two replies are attached: reply A, then reply B.",
        ),
        (
            ("skim", "questions", "winner"),
            f"skim.questions {place_among(GRADERS['skim']['questions'], 'winner')}",
            "Which reply would this reader get the point of faster, as each is rendered?",
        ),
        (
            ("facts", "questions", "present"),
            f"facts.questions {place_among(GRADERS['facts']['questions'], 'present')}",
            "Is this fact in the text? The fact: {fact}",
        ),
        (
            ("checklist", "questions", "line"),
            f"checklist.questions {place_among(GRADERS['checklist']['questions'], 'line')}",
            "Answer this about the images, yes or no: {line}",
        ),
        (
            ("skim", "choices", "answer_sits", "first_screen"),
            f"skim.choices {place_among(GRADERS['skim']['choices'], 'answer_sits')}, {place_among(GRADERS['skim']['choices']['answer_sits'], 'first_screen')}",
            "On the screenshot of reply A's first screen.",
        ),
        (
            ("skim", "questions", "answer_sits"),
            f"skim.questions {place_among(GRADERS['skim']['questions'], 'answer_sits')}",
            "Where does the answer to the request sit in reply A's _image_?",
        ),
        (
            ("facts", "questions", "placed"),
            f"facts.questions {place_among(GRADERS['facts']['questions'], 'placed')}",
            "Does this fact sit where this reader would look in the *screenshot*? The fact: {fact}",
        ),
    ],
    ids=[
        "the one-reply line",
        "the pair line",
        "a skim question",
        "a facts question",
        "the checklist question",
        "a class description",
        "a word under underscore emphasis",
        "a word under asterisk emphasis",
    ],
)
def test_a_candidate_naming_a_modality_is_refused_by_place(
    place: tuple[str, ...], where: str, text: str, tmp_path: Path
) -> None:
    """A candidate asked under both modalities with a modality in its words would make its votes incomparable across them: the set's contract refuses the text by its place, a key by its position, and the reason, never its words, wherever it sits."""

    document = question_document(PRODUCTION.path)
    reworded(document)
    holder: dict[str, object] = document
    for key in place[:-1]:
        holder = holder[key]
    holder[place[-1]] = text
    candidate = question_file(tmp_path / "candidate.yaml", document)

    with pytest.raises(ValueError, match=re.escape(f"{where}: ")) as refused:
        question_sets.read_set(candidate, GraderSet)

    assert ("names a modality" in str(refused.value), text in str(refused.value)) == (
        True,
        False,
    )


def test_a_class_named_for_a_modality_is_refused_by_place(tmp_path: Path) -> None:
    """The judge reads a class's name beside its description, so a class called image names the modality where every text keeps quiet: the set's contract refuses the name at the class's place, by position, never by its text."""

    document = question_document(PRODUCTION.path)
    reworded(document)
    choices: dict[str, dict[str, str]] = document["skim"]["choices"]
    classes = choices["answer_sits"]
    classes["image"] = classes.pop("first_screen")
    candidate = question_file(tmp_path / "candidate.yaml", document)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"skim.choices {place_among(choices, 'answer_sits')}, {place_among(classes, 'image')}: "
        ),
    ) as refused:
        question_sets.read_set(candidate, GraderSet)

    assert (
        "names a modality" in str(refused.value),
        "image" in str(refused.value),
    ) == (
        True,
        False,
    )


def test_a_word_that_merely_begins_with_a_modality_word_passes(tmp_path: Path) -> None:
    """A matcher over word stems refused textbook and context beside text, words that name no modality: a candidate holding them is read, the words left as written."""

    document = question_document(PRODUCTION.path)
    reworded(document)
    questions: dict[str, str] = document["facts"]["questions"]
    questions["present"] = (
        "Is this fact in the reply, as a textbook or its pr\u00e9image states it, in context? "
        "The fact: {fact}"
    )
    candidate = question_file(tmp_path / "candidate.yaml", document)

    read = question_sets.read_set(candidate, GraderSet)

    assert "textbook" in read.texts.facts.questions["present"]


def test_a_pair_whose_replies_differ_in_parts_is_two_requests_under_the_two_orders() -> (
    None
):
    """With no image captions, the three attachments of a two-part sample beside a one-part baseline read alike under both orders, so a judge could not tell where reply A ended.

    What follows the frame line is listed in order, each part by its reply and its place among
    that reply's parts, in words that name no modality, so the two orders are two requests.
    """

    sample, baseline = a_rendered("sample", page_height=1200), a_rendered("baseline")

    asked = skim.asks(sample, baseline, READER, QUERY, PRODUCTION.texts)

    replies = [asked[0].request.state["replies"], asked[3].request.state["replies"]]
    assert asked[0].request.state != asked[3].request.state
    assert [entry.split("\n")[-1] for entry in replies] == [
        "What follows, in order: reply A, part 1 of 2; reply A, part 2 of 2; reply B, part 1 of 1.",
        "What follows, in order: reply A, part 1 of 1; reply B, part 1 of 2; reply B, part 2 of 2.",
    ]
    assert [MODALITY_WORD.search(entry) for entry in replies] == [None, None]


def test_the_text_modality_puts_the_reply_after_the_frame_line_and_attaches_nothing() -> (
    None
):
    """A judge reading the reply gets its Markdown where a judge seeing it gets the images: under text the reply follows the frame line in the state, nothing is attached, and the vote says no full page went."""

    texts = PRODUCTION.texts
    reply = (
        f"{texts.template.one}\n\nWhat follows, in order: the reply, part 1 of 1."
        f"\n\nThe reply, part 1 of 1:\n{REPLY_TEXT}"
    )
    state = {"reader": reader_line(), "reply": reply}

    asked = [
        *facts.asks(Written(REPLY_TEXT), FACTS, READER, QUERY, texts),
        *checklist.asks(Written(REPLY_TEXT), LINES, READER, texts),
    ]

    assert [(ask.request.state, ask.request.images) for ask in asked] == [
        ({**state, "query": query_line()}, [])
    ] * 6 + [(state, [])] * 2
    assert {(ask.asked.reply, ask.asked.full_page) for ask in asked} == {
        (sha(REPLY_TEXT), False)
    }


def test_the_pairs_two_texts_follow_the_frame_line_labelled_a_and_b() -> None:
    """Two texts in one prompt with no label would leave the judge guessing which is reply A: under text each follows the pair's frame line under its side's label, the sample first as A and then as B, nothing attached, no full page on the vote."""

    texts = PRODUCTION.texts

    asked = skim.asks(Written(REPLY_TEXT), Written(BASELINE_TEXT), READER, QUERY, texts)

    def replies(a: str, b: str) -> str:
        return (
            f"{texts.template.pair}\n\nWhat follows, in order: reply A, part 1 of 1; "
            f"reply B, part 1 of 1.\n\nReply A, part 1 of 1:\n{a}\n\nReply B, part 1 of 1:\n{b}"
        )

    assert [
        (
            ask.asked.sample,
            ask.request.state["replies"],
            ask.request.images,
            ask.asked.full_pages,
        )
        for ask in asked
    ] == [("A", replies(REPLY_TEXT, BASELINE_TEXT), [], [False, False])] * 3 + [
        ("B", replies(BASELINE_TEXT, REPLY_TEXT), [], [False, False])
    ] * 3


def test_the_prompts_are_equal_across_the_modalities_apart_from_what_follows_the_frame_line() -> (
    None
):
    """A second difference between the two modalities' prompts would be measured as the modality's.

    The prompt lays the state out entry by entry in the request's order, so for every grader the
    identity on the vote, the questions and the state's entries in that order are the same under
    both, the frame line included; what differs is what follows the frame line, the text in the
    state or the images attached. The query, which every grader carries when the run has one,
    precedes the frame entry, so it precedes the reply under either modality: after the frame
    the text follows in the state and the images after the prompt.
    """

    texts = PRODUCTION.texts

    def asks_under(sample: Given, other: Given) -> list[Ask]:
        return [
            *skim.asks(sample, other, READER, QUERY, texts),
            *facts.asks(sample, FACTS, READER, QUERY, texts),
            *checklist.asks(sample, LINES, READER, texts, QUERY),
        ]

    def apart_from_the_frame(ask: Ask) -> tuple[object, ...]:
        entries = [
            (name, frame_line_of(name, value))
            for name, value in ask.request.state.items()
        ]
        questions = [question.model_dump() for question in ask.request.questions]
        return ask.asked.model_dump(mode="json"), entries, questions

    seen = asks_under(a_rendered(REPLY_TEXT), a_rendered(BASELINE_TEXT))
    read = asks_under(Written(REPLY_TEXT), Written(BASELINE_TEXT))

    pairs = list(zip(seen, read, strict=True))
    assert [apart_from_the_frame(ask) for ask in seen] == [
        apart_from_the_frame(ask) for ask in read
    ]
    assert [list(ask.request.state) for ask in read] == (
        [["reader", "query", "replies"]] * 6 + [["reader", "query", "reply"]] * 8
    )
    assert [
        (
            frame_of(r).startswith(f"{frame_of(s)}\n\n"),
            REPLY_TEXT in frame_of(r),
            len(s.request.images) > 0,
            r.request.images,
        )
        for s, r in pairs
    ] == [(True, True, True, [])] * 14


def test_the_text_modality_starts_no_render_worker_and_every_record_says_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text run that rendered would start a browser for nothing: under --modality text the render worker never starts and --out holds no renders/.

    Every request attaches nothing and carries the reply's text, every vote and kept answer says
    text with no render settings, and nothing of either reply reaches stdout or stderr.
    """

    started = starting(monkeypatch)
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    argv = grade_argv(
        tmp_path,
        profile,
        "--baseline",
        str(BASELINE),
        "--facts",
        str(FACTS_FILE),
        "--modality",
        "text",
    )

    code, out, err = ran(argv, tmp_path, monkeypatch)

    store = (tmp_path / "out" / "answers.jsonl").read_text(encoding="utf-8")
    header, *answers = [json.loads(line) for line in store.splitlines()]
    assert (
        code,
        started,
        (tmp_path / "out" / "renders").exists(),
        (tmp_path / "counts" / "renders.jsonl").exists(),
        [token for token in REPLY_TOKENS if token in out + err],
    ) == (0, [], False, False, [])
    assert [
        (request["images"], REPLY_TEXT in "\n".join(request["state"].values()))
        for request in sent(tmp_path)
    ] == [([], True)] * 14
    assert votes_in(tmp_path / "out") == expected_votes(
        ["judge-1"], PRODUCTION, modality="text"
    )
    assert (header["modality"], header["settings_hash"]) == ("text", None)
    assert [answer["modality"] for answer in answers] == ["text"] * 14


def test_the_text_modality_never_reads_the_render_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A text run renders nothing, so a render scratch the environment names, one an image run refuses, must not stop it: under one variable naming a tracked folder the image run exits 2 before any worker, and the text run publishes with no renders/."""

    monkeypatch.setenv(SCRATCH_VARIABLE, str(PACKAGE / "src" / "grade-scratch"))
    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})

    image, _, err = ran(
        grade_argv(tmp_path, profile, query=False), tmp_path, monkeypatch
    )
    text, _, _ = ran(
        grade_argv(tmp_path, profile, "--modality", "text", query=False),
        tmp_path,
        monkeypatch,
    )

    assert (
        image,
        f"{SCRATCH_VARIABLE}:" in err,
        text,
        (tmp_path / "out" / "renders").exists(),
        len(votes_in(tmp_path / "out")),
    ) == (2, True, 0, False, 2)


def test_the_image_modality_is_the_default_and_its_requests_are_the_same_with_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default other than image would make every earlier run another modality's: a run with --modality image and one without send the same request lines byte for byte, the renders attached, and publish the same votes, each saying image."""

    profile = profile_file(tmp_path, {"base.yaml": BASE, "guide.yaml": GUIDE})
    inputs = [
        "--baseline",
        str(BASELINE),
        "--facts",
        str(FACTS_FILE),
        "--scratch",
        str(tmp_path / "scratch"),
    ]

    plain, _, _ = ran(grade_argv(tmp_path, profile, *inputs), tmp_path, monkeypatch)
    flagged, _, _ = ran(
        grade_argv(
            tmp_path,
            profile,
            *inputs,
            "--modality",
            "image",
            "--out",
            str(tmp_path / "flagged"),
        ),
        tmp_path,
        monkeypatch,
    )

    # The lines as the stand-in read them, compared whole: a decoded dict would hide a change of entry order.
    lines = (tmp_path / "counts" / "requests.jsonl").read_text(encoding="utf-8")
    sent_lines = lines.splitlines()
    attached = [Path(image).name for image in sent(tmp_path)[0]["images"]]
    assert (plain, flagged, len(sent_lines), sent_lines[:14] == sent_lines[14:]) == (
        0,
        0,
        28,
        True,
    )
    assert attached == [
        f"{sha(REPLY_TEXT)}-first.png",
        f"{sha(BASELINE_TEXT)}-first.png",
    ]
    assert votes_in(tmp_path / "flagged") == votes_in(tmp_path / "out")
    assert {
        (vote["modality"], vote["settings_hash"]) for vote in votes_in(tmp_path / "out")
    } == {("image", STAND_IN_SETTINGS)}
