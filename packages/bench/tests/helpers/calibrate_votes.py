"""The votes three example judges cast over the stored replies of the example under tests/data/calibrate, as grade would publish them, and what the gate holds them to.

Every answer is hand-written from the example's truth in helpers.calibrate; no model is called.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from helpers.audit import STAND_IN_SETTINGS
from helpers.calibrate import (
    PAIRS,
    REPLIES,
    REPLY_IDS,
    Cell,
    named_profiles,
    pair_of,
    replies_of,
    truth,
)
from helpers.endpoint import GROUP, grouped
from helpers.graders import (
    NO,
    NOT_FOUND,
    PRODUCTION,
    SITS_CLASSES,
    WINNER_CLASSES,
    YES,
)

from thirdviewbench.contracts.refusal import Given
from thirdviewbench.contracts.votes import Modality, Vote
from thirdviewbench.data.audit.call.classify import shipped as classify_shipped
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.profile.graders.records import NamedProfile
from thirdviewbench.readers.question_sets import SetSource
from thirdviewbench.score.calibrate_agreement import (
    AskedNames,
    Current,
    PlacedVote,
    Replies,
    StoredReply,
)

# The three example judges on the group example. judge-1 is honest but on the rows WRONG_LINES and WRONG_FACTS name;
# judge-2 is the contrarian, the opposite of the truth and always reply A; judge-3 is honest but on one pair's skim.
JUDGES = ("judge-1", "judge-2", "judge-3")
HONEST, CONTRARIAN, STRAYING = JUDGES
STRAY_PAIR = PAIRS[6]

# The query and the one fact every facts vote is about.
QUERY = "What did the run show?"
FACT = "The run passed on the second attempt."

# The example profiles resolved once, in PROFILE_FILES' order, and their check lines by text.
GUIDE_NAMED, CONTROL_NAMED, NEUTRAL_NAMED = named_profiles()
GUIDE_LINES = list(GUIDE_NAMED.profile.check or [])
CONTROL_LINE = (CONTROL_NAMED.profile.check or [])[0]
NEUTRAL_LINE = (NEUTRAL_NAMED.profile.check or [])[0]

# The rows where the panel of all three goes wrong, judge-1 joining the contrarian: on a check line by its text, so a reordered list keeps each line's rows, and on the facts grader by the profile's name.
WRONG_LINES: dict[str, frozenset[str]] = {
    GUIDE_LINES[0]: frozenset({"r10"}),
    GUIDE_LINES[1]: frozenset({"r05"}),
    NEUTRAL_LINE: frozenset({"r03", "r08"}),
}
WRONG_FACTS: dict[str, frozenset[str]] = {GUIDE_NAMED.name: frozenset({"r13"})}

# The skim questions beside the winner, answered the same way on every pair.
OTHER_SKIM = (
    ("first_screen_enough", None, NO),
    ("answer_sits", SITS_CLASSES, NOT_FOUND),
)
FACT_QUESTIONS = ("present", "placed", "reachable")


def stored_replies(folder: Path = REPLIES) -> Replies:
    """The stored replies under `folder` as the gate holds them: each pair folder's files by stem, hashed and word-counted."""

    texts = {
        (pair.name, file.stem): file.read_text(encoding="utf-8")
        for pair in sorted(folder.iterdir())
        for file in sorted(pair.glob("*.md"))
    }
    found = [
        StoredReply(reply_id, pair, text_hash(text), len(text.split()))
        for (pair, reply_id), text in texts.items()
    ]

    return Replies(
        {reply.id: reply for reply in found},
        {reply.text_hash: reply for reply in found},
    )


def with_words(replies: Replies, words: Mapping[str, int]) -> Replies:
    """The replies with some word counts changed, for the word-count baseline."""

    changed = {
        reply_id: StoredReply(
            reply.id, reply.pair, reply.text_hash, words.get(reply_id, reply.words)
        )
        for reply_id, reply in replies.by_id.items()
    }

    return Replies(changed, {reply.text_hash: reply for reply in changed.values()})


def flipped(cell: Cell) -> Cell:
    """The other of yes and no."""

    return "no" if cell == "yes" else "yes"


def yes_or_no(judge: str, reply: str, wrong: bool) -> Mapping[str, object]:
    """A judge's answer to a yes-or-no question about the reply: the truth, the contrarian's opposite, and judge-1's opposite on a row the panel goes wrong on."""

    says = truth(reply)
    if judge == CONTRARIAN or (judge == HONEST and wrong):
        says = flipped(says)

    return YES if says == "yes" else NO


def picked(judge: str, a: str, b: str) -> str:
    """The side a judge names faster between the replies shown as A and B: the contrarian A, the others the even reply, judge-3 the odd one on STRAY_PAIR."""

    if judge == CONTRARIAN:
        return "A"

    even = a if int(a[1:]) % 2 == 0 else b
    faster = even
    if judge == STRAYING and pair_of(a) == STRAY_PAIR:
        faster = b if even == a else a

    return "A" if faster == a else "B"


def winner_answer(side: str) -> dict[str, object]:
    """A choice of `side` on the winner question, the other classes low."""

    probabilities = dict.fromkeys(WINNER_CLASSES, 0.1)
    probabilities[side] = 0.8

    return {
        "type": "choice",
        "choice": side,
        "probabilities": probabilities,
        "confidence": None,
    }


def vote_of(
    judge: str,
    named: NamedProfile,
    modality: Modality,
    source: SetSource[GraderSet],
    asked: Mapping[str, object],
    offered: list[str] | None,
    answer: Mapping[str, object],
) -> Vote:
    """One vote as grade would publish it: the judge on the group example, the profile, the modality with the stand-in's render settings under image, and the set's hash."""

    return Vote.model_validate(
        {
            "asked": asked,
            "judge": judge,
            "endpoint": GROUP,
            "model": f"{judge}-stand-in",
            "profile": named.name,
            "profile_hash": named.hash,
            "modality": modality,
            "settings_hash": STAND_IN_SETTINGS if modality == "image" else None,
            "questions_sha256": source.sha256,
            "prompts_sha256": classify_shipped().sha256,
            "offered": offered,
            "answer": answer,
        }
    )


def run_votes(
    judge: str,
    named: NamedProfile,
    reply: StoredReply,
    replies: Replies,
    modality: Modality,
    source: SetSource[GraderSet],
) -> list[Vote]:
    """One judge's votes in the grade run over one reply under one profile: every check line, every facts question of the one fact, and for the odd reply of a pair skim over both orders against the even one."""

    votes = []
    for place, line in enumerate(named.profile.check or []):
        asked = {
            "grader": "checklist",
            "name": "line",
            "line": place,
            "reply": reply.text_hash,
            "query": text_hash(QUERY),
            "full_page": False,
        }
        wrong = reply.id in WRONG_LINES.get(line, frozenset())
        votes.append(
            vote_of(
                judge,
                named,
                modality,
                source,
                asked,
                None,
                yes_or_no(judge, reply.id, wrong),
            )
        )
    for name in FACT_QUESTIONS:
        asked = {
            "grader": "facts",
            "name": name,
            "fact": 0,
            "fact_hash": text_hash(FACT),
            "reply": reply.text_hash,
            "query": text_hash(QUERY),
            "full_page": False,
        }
        wrong = reply.id in WRONG_FACTS.get(named.name, frozenset())
        votes.append(
            vote_of(
                judge,
                named,
                modality,
                source,
                asked,
                None,
                yes_or_no(judge, reply.id, wrong),
            )
        )
    if int(reply.id[1:]) % 2 == 0:
        return votes

    other = replies.by_id[replies_of(reply.pair)[1]]
    for a, b, sample in ((reply, other, "A"), (other, reply, "B")):
        pair = {
            "replies": [a.text_hash, b.text_hash],
            "sample": sample,
            "query": text_hash(QUERY),
            "full_pages": [False, False],
        }
        asked = {"grader": "skim", "name": "winner", **pair}
        answer = winner_answer(picked(judge, a.id, b.id))
        votes.append(
            vote_of(judge, named, modality, source, asked, WINNER_CLASSES, answer)
        )
        for name, offered, fixed in OTHER_SKIM:
            asked = {"grader": "skim", "name": name, **pair}
            votes.append(vote_of(judge, named, modality, source, asked, offered, fixed))

    return votes


def votes_for(
    profiles: Sequence[NamedProfile],
    replies: Replies,
    judges: Sequence[str] = JUDGES,
    modality: Modality = "image",
    source: SetSource[GraderSet] = PRODUCTION,
) -> dict[tuple[str, str], list[Vote]]:
    """By profile name and reply id, the votes of that reply's grade run under the profile, judge by judge."""

    return {
        (named.name, reply_id): [
            vote
            for judge in judges
            for vote in run_votes(
                judge, named, replies.by_id[reply_id], replies, modality, source
            )
        ]
        for named in profiles
        for reply_id in REPLY_IDS
    }


def placed(runs: Mapping[tuple[str, str], Sequence[Vote]]) -> list[PlacedVote]:
    """Every vote of the runs with its folder, by profile and reply, and its line."""

    return [
        PlacedVote(Given(f"{name}/{reply}"), line, vote)
        for (name, reply), votes in runs.items()
        for line, vote in enumerate(votes, 1)
    ]


def current(
    judges: Sequence[str] = JUDGES,
    modality: Modality = "image",
    source: SetSource[GraderSet] = PRODUCTION,
) -> Current:
    """What the gate holds the votes to: the judges on the group example, the set's hash, the classify prompts file's hash, and the modality."""

    return Current(
        tuple(grouped(judge) for judge in judges),
        questions_sha256=source.sha256,
        prompts_sha256=classify_shipped().sha256,
        modality=modality,
        asked=AskedNames.of(source.texts),
    )
