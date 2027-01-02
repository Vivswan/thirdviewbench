"""The attribution table: every row caught on its example, the reader's own words passing, the public tier's removed paragraphs refused in a scratch copy, the tip passing, and a planted line refused by place and kind."""

import random
import re
import shutil
from pathlib import Path

import pytest
from helpers.profile import run

from thirdviewbench.contracts.root import short_form
from thirdviewbench.profile import attribution
from thirdviewbench.profile.attribution import (
    ACTIVITY_PHRASES,
    ACTIVITY_STEMS,
    ACTIVITY_WORDS,
    ANCHOR_STEMS,
    ANCHOR_WORDS,
    APOSTROPHES,
    AUXILIARIES,
    MARKERS,
    NOT_FOR_A_PROMPT,
    POSSESSIVE,
    RESTRICTION_PHRASES,
    RESTRICTION_STEMS,
    RESTRICTION_WORDS,
    SANCTIONED,
    STEM_LETTERS,
    TABLE,
    normalised,
    tokens,
    words,
)
from thirdviewbench.profile.check import check_profile
from thirdviewbench.workers import ROOT

# The public tier's general reader, whose guide and rules files once carried the two paragraphs below.
GENERAL = ROOT / "profiles" / "public" / "general"

# The two paragraphs 359b8d88 removed from the public rule blocks, as written, and the rows each holds; a bare parenthesised name is no credit, so the GOV.UK paragraph's publisher in brackets earns no row of its own.
GOV_UK = "From the GOV.UK writing guidelines (Government Digital Service), excerpts, verbatim. Contains public sector information licensed under the Open Government Licence v3.0."
GOV_UK_ROWS = (
    "a source opening",
    "a licence statement",
    "a provenance or fidelity word",
)
ARCHIVES = "From the US National Archives, Top 10 Principles for Plain Language, verbatim. A work of the United States federal government, in the public domain."
ARCHIVES_ROWS = (
    "a source opening",
    "a public-domain statement",
    "a provenance or fidelity word",
)

# The words of the two paragraphs no refusal may carry.
QUOTED = ("GOV.UK", "Government Digital Service", "National Archives", "Plain Language")

# One hand-written example per row, by the row's name in the table's order: the census every row is held to.
EXAMPLES = {
    "a source opening": "From the Example Office writing guidelines, 2024.",
    "a licence statement": "Contains public sector information licensed under the Open Government Licence v3.0.",
    "a public-domain statement": "A work of the United States federal government, in the public domain.",
    "a copyright line": "Copyright (c) 2021 Example Consortium (Example Institute, Example Lab).",
    "a provenance or fidelity word": "excerpts, verbatim",
    "a URL": "Licence: https://licences.example.org/by-nc-sa/4.0/",
    "an author or publisher credit": "by Home Office Digital",
    "a reuse-terms sentence": "The document states no reuse licence, so this part is a close summary in the guide's own order.",
    "a changes notice": "Copied word for word, apart from the items on colours and buttons, which a chat reply cannot act on.",
}

# Lines in a reader's own words, which no row catches: the public guide's sanctioned phrase and three lines near a row, openings
# with From or By, deadlines, (c) items, bracketed names, negated instructions and bare prohibitions with no terms anchor, a persona
# paragraph and an instruction bullet in the shape of a licensed note's own lines, omitted alone, and reuse lines naming the
# document by an ordinary noun.
OWN_WORDS = (
    "  - active: for example, start them with a verb when possible, like 'Apply for a driving licence' rather than 'You can apply for a driving licence'",
    "  - when the writing is more user-centred: for example, 'You'll be told what you need to do when you apply' rather than 'The Home Office will tell you what you need to do when you apply'",
    "  - do not reuse the same link text to link to different pages",
    "  For example, research into use of specialist legal language in legal documents found:",
    "From the first line, lead with the answer.",
    "By default, lead with the answer.",
    "Reply by Monday, in bullets.",
    "Reply by Friday with the summary.",
    "Reply by New York time.",
    "(c) keep each step to one action",
    "(c) Keep the first line short.",
    "Use title case for headings (Getting Started).",
    "Name the country in full (United States).",
    "Lead with the answer (Plain English, not jargon).",
    "Reply based on the facts given.",
    "Do not copy the question into the reply.",
    "Do not paste documentation into the reply.",
    "Do not add a note before user input.",
    "Do not ask for permission before using a tool.",
    "Copy the terms into the sidebar.",
    "Do not use sharp language in the terms.",
    "Only use a sharp pencil to mark the terms.",
    "Only include copious notes under the terms.",
    "The terms' consensus is to copy the format.",
    "Do not write by hand.",
    "Write by hand when possible.",
    "Write by Friday.",
    "Keep the terms' notes shallow, then copy them.",
    "Use a delimiter between copied terms.",
    "Use only chartreuse under the terms.",
    "The terms forbid chartreuse.",
    "Subject lines in the guide copy are short.",
    "Once per reply, cite the guide.",
    "Never repeat what I said.",
    "Do not copy [1]",
    "Do not copy \u0442\u0435\u043a\u0441\u0442",
    "Do not copy \u4f8b.",
    "Do not copy 3.",
    "Do not copy.",
    "Please do not copy.",
    "Don't copy.",
    "**Do not copy.**",
    "__Do not copy__",
    "_Do not reuse._",
    "1. Do not re-use!",
    "Confidential: do not distribute.",
    "Do not photocopy or re-distribute.",
    "No copying.",
    "No-copying policy applies.",
    "Copying\u2014never.",
    "Copying is banned.",
    "Reproductions are prohibited.",
    "Reuse is restricted.",
    "Republishing is forbidden.",
    "Copying is permitted.",
    "Permission required.",
    "For personal use only.",
    "Coping strategies only, per the terms.",
    "Copy the banner text under the terms.",
    "Copy the public enemies list into the terms.",
    "Use bullets only for lists.",
    "Where the content has steps, is no step left out?",
    "likes plain text",
    "The Example Guide by Example Press.",
    "A reader who could not say why she forgets things and copies the key points of a long document or web page into a list.",
    "A reader who does not share a long document before she has its key points.",
    "  - instructions placed before or next to the field, broken into steps, so that steps are not omitted, clear and concise, with examples",
    "Some sections were omitted.",
    "The document may not be reproduced.",
    "The guide allows no copying.",
    "The notes are not to be redistributed.",
    "The post is not for reuse.",
    "The poster may not be reproduced.",
    "The publishers prohibit copying.",
    "Universities may not redistribute it.",
)

# Sentences in a form's own shape rather than an example's words, each with the row that catches it: five reads' reproducers, two
# under the indent YAML keeps past the block's, one with two spaces inside, the reuse row's one sentence per anchor of the licence
# family and the changes row's one per phrase.
SHAPES = {
    "Source: Example Handbook, 2024.": "a source opening",
    "Licence: CC0 1.0 Universal": "a licence statement",
    "Apache-2.0.": "a licence statement",
    "Apache 2.0": "a licence statement",
    "GPLv3": "a licence statement",
    "GPL v3": "a licence statement",
    "BSD 3-Clause": "a licence statement",
    "Released under MIT.": "a licence statement",
    "Licensing terms apply.": "a licence statement",
    "This is a public-domain work.": "a public-domain statement",
    "(c) 2025 Example Press": "a copyright line",
    "(c) Example Press": "a copyright line",
    "(c) Example and Example Press.": "a copyright line",
    "(c) Example, Inc.": "a copyright line",
    "(c) Example, 2024": "a copyright line",
    "(c) Example-Digital": "a copyright line",
    "(c) ExampleCo": "a copyright line",
    "(c) Example Digital": "a copyright line",
    "\u00a9 2025 Example Press": "a copyright line",
    "All rights reserved.": "a copyright line",
    "Copyrighted material.": "a copyright line",
    "Reproduced from the Example Press style guide.": "a provenance or fidelity word",
    "Reprinted from the Example Handbook.": "a provenance or fidelity word",
    "Reprinted  from the Example Handbook.": "a provenance or fidelity word",
    "Derived from the Example Handbook.": "a provenance or fidelity word",
    "Based on the Example Handbook.": "a provenance or fidelity word",
    "Republished from the Example Handbook.": "a provenance or fidelity word",
    "See www.example.org/guide for the rest.": "a URL",
    "Published by Example Press.": "an author or publisher credit",
    "Published by the US National Archives.": "an author or publisher credit",
    "Written by the Example Press team.": "an author or publisher credit",
    "By the Office of Example Publications.": "an author or publisher credit",
    "By the Department of the Example Archive.": "an author or publisher credit",
    "By ExampleCo.": "an author or publisher credit",
    "Reproduced by Example Press.": "an author or publisher credit",
    "Reproduction under the terms requires agreement.": "a reuse-terms sentence",
    "Permission is required for reproduction.": "a reuse-terms sentence",
    "Use of this text is restricted by the terms.": "a reuse-terms sentence",
    "The terms forbade reuse.": "a reuse-terms sentence",
    "Under the terms, this text is for personal use only.": "a reuse-terms sentence",
    "The terms forbid sharing this text.": "a reuse-terms sentence",
    "You can't reproduce this under the terms.": "a reuse-terms sentence",
    "You can\u2019t copy the poster under the terms.": "a reuse-terms sentence",
    "Copyright limits copying.": "a reuse-terms sentence",
    "Duplicating the guide is not permitted by the terms.": "a reuse-terms sentence",
    "The terms say copying is banned.": "a reuse-terms sentence",
    "Re-use of the guide is barred by copyright.": "a reuse-terms sentence",
    "You mustn't copy the guide under the terms.": "a reuse-terms sentence",
    "Copying this copyrighted document is illegal.": "a reuse-terms sentence",
    "The university's terms prohibit redistribution.": "a reuse-terms sentence",
    "No copying of the university\u2019s logo under the terms.": "a reuse-terms sentence",
    "These guides aren't for republication under the terms.": "a reuse-terms sentence",
    "This poster isn\u2019t for redistribution under the terms.": "a reuse-terms sentence",
    "The publishers' terms: no sharing.": "a reuse-terms sentence",
    "Copying the guide is allowed by the terms.": "a reuse-terms sentence",
    "Copying the guide is permitted under the terms.": "a reuse-terms sentence",
    "The terms limit a _copy's_ circulation.": "a reuse-terms sentence",
    "The terms limit a __copy\u2019s__ circulation.": "a reuse-terms sentence",
    "Copying under these terms falls in the __ban\u2019s__ scope.": "a reuse-terms sentence",
    "You oughtn't to copy this poster under the terms.": "a reuse-terms sentence",
    "These notes mightn\u2019t be shared under the terms.": "a reuse-terms sentence",
    "Resharing the guide is not allowed by its terms.": "a reuse-terms sentence",
    "Do not reshare the poster's copyrighted notes.": "a reuse-terms sentence",
    "Do not re-use this poster under the terms.": "a reuse-terms sentence",
    "Do not re\u2010use this poster under the terms.": "a reuse-terms sentence",
    "Do not re\u2011use this poster under the terms.": "a reuse-terms sentence",
    "The _publisher's_ guide may not be re-used under its terms.": "a reuse-terms sentence",
    "The guide's notes are not re-usable under copyright.": "a reuse-terms sentence",
    "This guide is not for re-use, per the terms.": "a reuse-terms sentence",
    "Re-use is forbidden by the university's terms.": "a reuse-terms sentence",
    "No re-using this document under the terms.": "a reuse-terms sentence",
    "Re-usability of the notes is restricted by the terms.": "a reuse-terms sentence",
    "Re-printing the notes is barred by the terms.": "a reuse-terms sentence",
    "This copyrighted document may not be re-used commercially.": "a reuse-terms sentence",
    "Re-using these notes needs consent under the terms.": "a reuse-terms sentence",
    "The terms forbid re\u2011use.": "a reuse-terms sentence",
    "Only these posters are re-usable under the terms.": "a reuse-terms sentence",
    "Re-use is barred by the terms.": "a reuse-terms sentence",
    "Under the terms these guides may be copied solely for classroom instruction.": "a reuse-terms sentence",
    "Photocopies of these notes need prior copyright clearance.": "a reuse-terms sentence",
    "These notes are exclusively for copying by staff under the terms.": "a reuse-terms sentence",
    "Copy the guide strictly within the terms.": "a reuse-terms sentence",
    "Copying the guide needs prior written agreement from the copyright holder.": "a reuse-terms sentence",
    "Reprinting the notes is subject to the terms.": "a reuse-terms sentence",
    "Copying the poster needs written assent under the terms.": "a reuse-terms sentence",
    "The university reserves the right to copy the notes under its terms.": "a reuse-terms sentence",
    "We reserve the right to copy the guide under the terms.": "a reuse-terms sentence",
    "Copying the guide is conditional on the terms.": "a reuse-terms sentence",
    "Copying is void without the terms.": "a reuse-terms sentence",
    "Neither copying nor sharing under the terms.": "a reuse-terms sentence",
    "The notes may be copied once per term.": "a reuse-terms sentence",
    "The terms proscribe copying.": "a reuse-terms sentence",
    "Proscription of copying is in the terms.": "a reuse-terms sentence",
    "Copying of the guide was revoked under the terms.": "a reuse-terms sentence",
    "No-re-use policy in the guide's terms.": "a reuse-terms sentence",
    "Non-re-usable notes under the terms.": "a reuse-terms sentence",
    "Copying of the poster is revocable under the terms.": "a reuse-terms sentence",
    "The terms forbid copying.": "a reuse-terms sentence",
    "The first term: no reprints.": "a reuse-terms sentence",
    "Reproduction needs permission.": "a reuse-terms sentence",
    "Copying permissions were never granted.": "a reuse-terms sentence",
    "Copying under this licence is restricted.": "a reuse-terms sentence",
    "Copying under this license is restricted.": "a reuse-terms sentence",
    "Copyright forbids copying.": "a reuse-terms sentence",
    "The university's terms allow copying for personal, non-commercial use only and ask written permission for more.": "a reuse-terms sentence",
    "No\u2014copying, say the terms.": "a reuse-terms sentence",
    "Reprints\u2014only with the copyright holder's approval.": "a reuse-terms sentence",
    "Changes made: omitted the diagrams.": "a changes notice",
    "Modified from the original.": "a changes notice",
    "The parts about colour are left out.": "a changes notice",
    "The parts about colour were left out.": "a changes notice",
    "The examples were run into one line.": "a changes notice",
    "Written straight, with no headings.": "a changes notice",
    "Copied, apart from the items on buttons.": "a changes notice",
    "  From Example Press, 2025.": "a source opening",
    "  Changes from the original: the colour items are left out.": "a changes notice",
}

# A reader's base, its reader line once planted with a URL, and a file over it whose rule's third line is a copyright line, its sources line citing by design.
BASE = b"reader: a reader who skims\nconditions: [adhd]\ncheck:\n  - is it short\n"
PLANTED_BASE = BASE.replace(
    b"who skims\n", b"who skims, see https://style.example.com/reader\n"
)
RULE_ALONE = b"rule: Reply.\n"
PLANTED_RULE = (
    b"rule: |\n"
    b"  Reply.\n"
    b"  Short lines.\n"
    b"  Copyright (c) 2024 Example Consortium.\n"
    b"sources:\n"
    b"  - Example guide, 2024, https://example.com/guide\n"
)

# The words of the two plants no line may carry.
PLANTED_WORDS = ("style.example.com", "Example Consortium", "example.com/guide")


def rows_in(line: str) -> list[str]:
    """The names of the rows the line holds, read as the walk reads it, normalised, in the table's order."""

    return [form.name for form in TABLE if form.holds(normalised(line))]


# Five reads' named forms over the reuse row, each a whole word or a word holding a stem, by the set it belongs to, at least one
# per table entry: the independent proof beside the dressed sets, so a dropped entry goes red here. The markers are typed in
# their apostrophe forms, the generated set's independent proof.
ACTIVITY_FORMS = (
    "reproductions",
    "republications",
    "distributes",
    "redistributions",
    "reprintings",
    "reusable",
    "reusability",
    "reproducible",
    "reproducibility",
    "distributable",
    "photocopying",
    "duplicated",
    "sharing",
    "copies",
    "photocopy",
    "photocopied",
    "reshares",
    "reshared",
    "reuses",
    "share",
    "shares",
    "shareable",
    "republished",
    "duplication",
)
RESTRICTION_FORMS = (
    "forbade",
    "restricting",
    "restrictive",
    "restrictiveness",
    "prohibiting",
    "prohibitions",
    "prohibitive",
    "forbidding",
    "permitting",
    "permissions",
    "permissible",
    "permissibility",
    "impermissible",
    "allowing",
    "allowable",
    "disallowed",
    "consents",
    "consented",
    "consenting",
    "nonconsensual",
    "requiring",
    "requirements",
    "licensing",
    "licensor",
    "sublicensing",
    "unlicensed",
    "noncommercial",
    "commercialisation",
    "banned",
    "barred",
    "unauthorised",
    "unauthorized",
    "limited",
    "proscriptions",
    "allow",
    "allows",
    "bans",
    "banning",
    "bar",
    "bars",
    "barring",
    "disallow",
    "disallows",
    "disallowing",
    "limitation",
    "limitations",
    "limiting",
    "permit",
    "permits",
    "unlawful",
    "approval",
    "proscribing",
    "revoking",
    "revocation",
)
MARKER_FORMS = (
    "cannot",
    "can't",
    "couldn't",
    "daren't",
    "didn't",
    "doesn't",
    "don't",
    "hadn't",
    "hasn't",
    "haven't",
    "needn't",
    "shan't",
    "shouldn't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't",
    "isn't",
    "aren't",
    "mustn't",
    "mightn't",
    "oughtn't",
    "never",
)

# What the construction test dresses a stem in: a wrapper of emphasis, underscores, quotes of three scripts or brackets, and random letters either side.
WRAPPERS = (
    ("", ""),
    ("**", "**"),
    ("_", "_"),
    ("__", "__"),
    ("`", "`"),
    ("\u201c", "\u201d"),
    ("\u300c", "\u300d"),
    ("(", ")"),
    ("*", "*\u2026"),
)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
REUSE = "a reuse-terms sentence"


def dressed(stem: str, chance: random.Random) -> str:
    """The stem inside a word with a random prefix of up to four letters and a random tail of up to ten, inside a random wrapper."""

    prefix = "".join(chance.choice(LETTERS) for _ in range(chance.randint(0, 4)))
    tail = "".join(chance.choice(LETTERS) for _ in range(chance.randint(0, 10)))
    opening, closing = chance.choice(WRAPPERS)

    return f"{opening}{prefix}{stem}{tail}{closing}"


def wrapped(word: str, chance: random.Random) -> str:
    """A whole word inside a random wrapper, no letter added: a word family is read whole."""

    opening, closing = chance.choice(WRAPPERS)

    return f"{opening}{word}{closing}"


# The one cost of reading every whole-word family in every contiguous join of a word's hyphenated parts: a compound holding a family word yields that word.
HYPHEN_COST = (
    "Copy-edit the terms only when asked.",
    "Do not copy-paste the licence text.",
)


def caught(line: str) -> bool:
    """Whether the reuse row holds the line."""

    return REUSE in rows_in(line)


# The mechanism's steps, each named with the form that skips it: the straight-apostrophe possessive alone, the possessive
# kept, the apostrophes kept, the typed markers without the generated contractions, the cut view alone and the joined view
# alone for the whole-word families, the stems in the cut view, the case kept, the sanctioned phrase kept, the whitespace
# kept, and a stem read across the whole line. Each must turn a pin red, so a step with no pin of its own cannot land.
MUTATIONS = {
    "a straight-apostrophe possessive alone": (
        "POSSESSIVE",
        re.compile(r"(?<=[^\W_])'s(?=[\W_]|$)"),
    ),
    "the possessive kept": ("POSSESSIVE", re.compile(r"(?!)")),
    "the apostrophes kept": ("APOSTROPHES", str.maketrans("", "", "")),
    "the typed markers alone": (
        "MARKERS",
        frozenset(word for word in MARKERS if word[:-2] not in AUXILIARIES),
    ),
    "the cut view alone for the families": ("joins", tokens),
    "the joined view alone for the families": ("joins", words),
    "the stems in the cut view": ("words", tokens),
    "the case kept": (
        "folded",
        lambda text: POSSESSIVE.sub("", text).translate(APOSTROPHES),
    ),
    "the sanctioned phrase kept": ("SANCTIONED", re.compile(r"(?!)")),
    "the whitespace kept": ("normalised", lambda line: SANCTIONED.sub("", line)),
    "a stem read across the line": (
        "holds_stem",
        lambda found, stems: any(stem in "".join(found) for stem in stems),
    ),
}


def pins() -> dict[str, str]:
    """Every positive pin with its row: the shapes, the examples, and the named, marker and activity forms in their sentences."""

    found = {**SHAPES, **{example: name for name, example in EXAMPLES.items()}}
    found.update(
        (f"Copying under the terms is {word}.", REUSE) for word in RESTRICTION_FORMS
    )
    found.update(
        (f"The terms say {word} is not permitted.", REUSE) for word in ACTIVITY_FORMS
    )
    found.update(
        (f"Copying under the terms {word} happen.", REUSE) for word in MARKER_FORMS
    )

    return found


@pytest.mark.parametrize("step", list(MUTATIONS))
def test_every_step_of_the_mechanism_has_a_pin_that_goes_red_without_it(
    step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one step of the mechanism replaced by the form that skips it, at least one positive pin is missed or one negative refused, the table read through the module so the patch takes.

    A normalisation step with no pin of its own, the read of round 15's hold, goes red here rather than in a reader's
    mutation control.
    """

    name, replacement = MUTATIONS[step]
    monkeypatch.setattr(attribution, name, replacement)

    def rows(line: str) -> list[str]:
        return [
            form.name
            for form in attribution.TABLE
            if form.holds(attribution.normalised(line))
        ]

    missed = [line for line, row in pins().items() if row not in rows(line)]
    refused = [line for line in OWN_WORDS if rows(line)]

    assert len(missed) + len(refused) >= 1


def test_the_reuse_row_needs_all_three_sets_however_each_is_dressed() -> None:
    """The reuse row holds a line with an activity, a restriction and a terms anchor however a stem is dressed, the named forms and the typed markers alike, holds no line with two of the three, and keeps every containment stem at STEM_LETTERS or more.

    The dressed sets derive from the implementation's own tables, a stem with random letters either
    side and a whole word in a wrapper alone, so they prove only that the row reads its tables however a
    word is dressed; a dropped entry is caught by the named forms and the SHAPES and OWN_WORDS pins
    alone, which are the independent proof. A stem under the length rule, a marker no
    longer read as a whole token, or the row firing without one of its three sets goes red here.
    """

    stems = (*ACTIVITY_STEMS, *RESTRICTION_STEMS, *ANCHOR_STEMS)
    assert [stem for stem in stems if len(stem) < STEM_LETTERS] == []

    chance = random.Random(20270101)
    activities = [dressed(stem, chance) for stem in ACTIVITY_STEMS for _ in range(5)]
    activities.extend(wrapped(word, chance) for word in sorted(ACTIVITY_WORDS))
    activities.extend(" ".join(phrase) for phrase in ACTIVITY_PHRASES)
    activities.extend(ACTIVITY_FORMS)
    restrictions = [
        dressed(stem, chance) for stem in RESTRICTION_STEMS for _ in range(5)
    ]
    restrictions.extend(wrapped(word, chance) for word in sorted(MARKERS))
    restrictions.extend(wrapped(word, chance) for word in sorted(RESTRICTION_WORDS))
    restrictions.extend(" ".join(phrase) for phrase in RESTRICTION_PHRASES)
    restrictions.extend(RESTRICTION_FORMS)
    anchors = [dressed(stem, chance) for stem in ANCHOR_STEMS for _ in range(5)]
    anchors.extend(wrapped(word, chance) for word in sorted(ANCHOR_WORDS))
    plain_restrictions = [
        word
        for word in restrictions
        if word not in ANCHOR_WORDS and not any(stem in word for stem in ANCHOR_STEMS)
    ]
    plain_anchors = [
        word
        for word in anchors
        if word not in MARKERS and not any(stem in word for stem in RESTRICTION_STEMS)
    ]

    assert {
        word: caught(f"The terms say {word} is not permitted.") for word in activities
    } == dict.fromkeys(activities, True)
    assert {
        word: caught(f"Copying under the terms is {word}.") for word in restrictions
    } == dict.fromkeys(restrictions, True)
    assert {
        word: caught(f"Copying is not allowed, says the {word}.") for word in anchors
    } == dict.fromkeys(anchors, True)
    assert {word: caught(f"{word} is not allowed.") for word in activities} == (
        dict.fromkeys(activities, False)
    )
    assert {word: caught(f"Copying is {word}.") for word in plain_restrictions} == (
        dict.fromkeys(plain_restrictions, False)
    )
    assert {word: caught(f"The terms are {word}.") for word in restrictions} == (
        dict.fromkeys(restrictions, False)
    )
    assert {word: caught(f"Copying, says the {word}.") for word in plain_anchors} == (
        dict.fromkeys(plain_anchors, False)
    )
    assert {line: caught(line) for line in HYPHEN_COST} == dict.fromkeys(
        HYPHEN_COST, True
    )
    assert {
        word: caught(f"Copying under the terms {word} happen.") for word in MARKER_FORMS
    } == dict.fromkeys(MARKER_FORMS, True)
    assert {
        word: caught(f"Under the terms it {word} happen.") for word in MARKER_FORMS
    } == dict.fromkeys(MARKER_FORMS, False)


def test_every_row_has_an_example_its_pattern_catches_and_the_readers_own_words_pass() -> (
    None
):
    """Every row of the table has one example here and catches it, each shape sentence is caught by its row, and no row catches a line in the reader's own words, the public guide's sanctioned licence phrase among them.

    A row added without an example, a pattern that knows an example's words and not its family, or one
    that drifts onto the reader's words, goes red here.
    """

    assert list(EXAMPLES) == [form.name for form in TABLE]
    assert {name: name in rows_in(example) for name, example in EXAMPLES.items()} == (
        dict.fromkeys(EXAMPLES, True)
    )
    assert {line: row in rows_in(line) for line, row in SHAPES.items()} == (
        dict.fromkeys(SHAPES, True)
    )
    assert {line: rows_in(line) for line in OWN_WORDS} == {
        line: [] for line in OWN_WORDS
    }


@pytest.mark.parametrize("stem", ["guide", "rules"])
@pytest.mark.parametrize(
    ("paragraph", "rows"),
    [(GOV_UK, GOV_UK_ROWS), (ARCHIVES, ARCHIVES_ROWS)],
    ids=["the GOV.UK paragraph", "the Archives paragraph"],
)
def test_the_public_files_pass_and_refuse_a_removed_paragraph_put_back(
    stem: str, paragraph: str, rows: tuple[str, ...], tmp_path: Path
) -> None:
    """The public guide and rules files pass on the tip, and a scratch copy with a removed paragraph put back after the rule's line one is refused at rule line 3 by every row the paragraph holds, none of its words said.

    The gap integration read 30 found: a restored paragraph passing every guard into the replay's prompt.
    """

    clean = check_profile(GENERAL / f"{stem}.yaml")
    assert (clean.problems, clean.profile is not None) == ([], True)

    scratch = tmp_path / "profiles" / "tier" / "general"
    shutil.copytree(GENERAL, scratch)
    file = scratch / f"{stem}.yaml"
    line_one = f"  {short_form(clean.profile.rule)}\n"
    text = file.read_text(encoding="utf-8")
    assert text.count(line_one) == 1
    file.write_text(
        text.replace(line_one, f"{line_one}\n  {paragraph}\n"), encoding="utf-8"
    )

    refused = check_profile(file)

    assert (refused.profile, refused.problems) == (
        None,
        [f"rule line 3: {row}, {NOT_FOR_A_PROMPT}" for row in rows],
    )
    assert not any(word in line for word in QUOTED for line in refused.problems)


@pytest.mark.parametrize(
    ("base", "file", "out", "err"),
    [
        (
            PLANTED_BASE,
            RULE_ALONE,
            [
                "reader: from base.yaml",
                "conditions: from base.yaml",
                "rule: in the file",
                "check: from base.yaml",
                "sources: absent",
            ],
            [f"reader line 1: a URL, {NOT_FOR_A_PROMPT}"],
        ),
        (
            BASE,
            PLANTED_RULE,
            [
                "reader: from base.yaml",
                "conditions: from base.yaml",
                "rule: in the file",
                "check: from base.yaml",
                "sources: in the file",
            ],
            [f"rule line 3: a copyright line, {NOT_FOR_A_PROMPT}"],
        ),
    ],
    ids=["a URL in the base's reader line", "a copyright line in the file's rule"],
)
def test_a_planted_line_in_a_prompt_bearing_field_is_refused_by_place_and_kind(
    base: bytes,
    file: bytes,
    out: list[str],
    err: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A form planted in the base's reader line, which the file inherits, or in the file's rule refuses the file through profile check: the origins, exit 1, one line by the field, the line's number and the row, no word of the plant on either stream.

    The sources line's URL cites by design and earns no line.
    """

    folder = tmp_path / "reader"
    folder.mkdir()
    (folder / "base.yaml").write_bytes(base)
    path = folder / "named.yaml"
    path.write_bytes(file)

    code, found_out, found_err = run("check", [str(path)], capsys)

    assert (code, found_out, found_err) == (
        1,
        out,
        [*err, f"1 problem(s) in {path}"],
    )
    assert not any(
        word in line for word in PLANTED_WORDS for line in [*found_out, *found_err]
    )


def test_the_fragment_itself_is_refused_on_its_planted_reader_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fragment itself, base.yaml under profile check, gets the table over its reader line as every sibling does: the planted URL earns the fragment's three lines, one problem and exit 1, never exit 0 while each sibling exits 1."""

    folder = tmp_path / "reader"
    folder.mkdir()
    path = folder / "base.yaml"
    path.write_bytes(PLANTED_BASE)

    code, out, err = run("check", [str(path)], capsys)

    assert (code, out, err) == (
        1,
        [
            "base.yaml: a fragment, the fields the files beside it share, no hash",
            "reader: in the file",
            "conditions: in the file",
            "check: in the file",
        ],
        [f"reader line 1: a URL, {NOT_FOR_A_PROMPT}", f"1 problem(s) in {path}"],
    )
    assert not any(word in line for word in PLANTED_WORDS for line in [*out, *err])
