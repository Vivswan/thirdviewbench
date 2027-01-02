"""The gate's reductions over the stored votes: each column's agreement with the labels under the current panel, question file and modality, skim in both orders beside the word-count baseline, and the verdict per profile.

The pass line is the shared module's, score/pass_lines, read through its one seam, yes_of: per
judge, yes from a probability of one half; then the majority of the panel, an even split failing.
A question with no majority, a refusing panel or no vote among them, has no verdict, and no
verdict agrees with no label; facts and a check line
reduce a reply's questions, every one the set asks, to yes when all have a majority of yes and to
no when one has a majority of no. Skim reads the winner question of each pair whose skim cells
name the faster reply, under both role assignments, and a pair with one order present is
refused. A row is a stored reply, or for skim and the outcome a stored pair, with a label; a row
with no current vote has no verdict and counts against, and the outcome column is reported and
enters no row set and no verdict.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field

from thirdviewbench.contracts.calibration_gate import (
    Agreement,
    Cell,
    CheckColumn,
    GatedColumn,
    GateRecord,
    LabelsFile,
    LabelsRow,
    ProfileGate,
    Skim,
    SkimLeftOut,
    reaches,
)
from thirdviewbench.contracts.refusal import Given, Place, given_place, line_place
from thirdviewbench.contracts.score import SCORING_VERSION
from thirdviewbench.contracts.votes import (
    FactQuestion,
    Modality,
    Side,
    SkimQuestion,
    StrictChoiceAnswer,
    StrictPredicateAnswer,
    Vote,
    VoteAnswer,
)
from thirdviewbench.data.build.folder.hashes import text_hash
from thirdviewbench.profile.graders.questions import GraderSet
from thirdviewbench.profile.graders.records import NamedProfile
from thirdviewbench.profile.graders.run import VOTES_FILE
from thirdviewbench.score.calibrate_labels import CalibrateError
from thirdviewbench.score.pass_lines import (
    PASS_LINES,
    TIE,
    WINNER,
    reduced_class,
    yes_of,
)
from thirdviewbench.workers import GroupedModel

# What a judge said on one question: yes or no, a class, or None for a refusal, which picks nothing.
type Said = str | None

# The judges' answers to one question instance, by judge on its group and question name.
type Answers = dict[tuple[GroupedModel, str], VoteAnswer]

# A pair's order as shown: the replies' ids, A then B.
type Ordered = tuple[str, str]

# A skim instance's key: the order shown and the side the sample held, which tells an identical pair's two orders apart.
type Shown = tuple[str, str, Side]


@dataclass(frozen=True)
class StoredReply:
    """One reply of the replies folder.

    Attributes:
        id: the reply's id, its file's stem.
        pair: the pair's id, its folder's name.
        text_hash: sha256 of the reply's text, which every vote names it by.
        words: the reply's words, which the word-count baseline compares.
    """

    id: str
    pair: str
    text_hash: str
    words: int


@dataclass(frozen=True)
class Replies:
    """The stored replies, by id and by text hash."""

    by_id: Mapping[str, StoredReply]
    by_hash: Mapping[str, StoredReply]

    def pairs(self) -> dict[str, tuple[str, ...]]:
        """Each pair's replies by id, the pairs and the replies in id order."""

        members: dict[str, list[str]] = defaultdict(list)
        for reply_id in sorted(self.by_id):
            members[self.by_id[reply_id].pair].append(reply_id)

        return {pair: tuple(members[pair]) for pair in sorted(members)}

    def pair_positions(self) -> dict[str, int]:
        """Each pair's position among the pairs sorted by id, from one: how a line names a pair."""

        return {pair: position for position, pair in enumerate(self.pairs(), 1)}

    def reply_place(self, reply_id: str) -> str:
        """How a line names a stored reply: its pair's position and its own among the pair's replies, as the replies reader counts them."""

        reply = self.by_id[reply_id]
        entry = self.pairs()[reply.pair].index(reply_id) + 1

        return f"pair folder {self.pair_positions()[reply.pair]}, entry {entry}"


@dataclass(frozen=True)
class PlacedVote:
    """A vote with where a refusal names it: its run folder as the command line gave it, and its line in that folder's votes file.

    Attributes:
        folder: the run folder's spelling as typed.
        line: the vote's line in votes.jsonl, from one.
        vote: the vote.
    """

    folder: Given
    line: int
    vote: Vote


def place_of(placed: PlacedVote) -> Place:
    """Where a line names the vote: the votes file under its folder as given, and the line, as the renderer's makers spell them."""

    return line_place(given_place(placed.folder, VOTES_FILE), placed.line)


@dataclass(frozen=True)
class AskedNames:
    """The questions the current set asks per grader, by name: every one a reply needs a majority on."""

    facts: tuple[str, ...]
    checklist: tuple[str, ...]

    @classmethod
    def of(cls, texts: GraderSet) -> AskedNames:
        """The names the set's facts and checklist sections ask, in the set's order."""

        return cls(tuple(texts.facts.questions), tuple(texts.checklist.questions))


@dataclass(frozen=True)
class Current:
    """What every vote counted is held to; a vote under another judge, question set, classify prompts file or modality is stale.

    Attributes:
        panel: the judges, each as NAME:model.
        questions_sha256: sha256 of the question set's file.
        prompts_sha256: sha256 of the classify prompts file.
        modality: how the judges were given the replies.
        asked: the questions the set asks per grader, which every reduction runs over.
    """

    panel: tuple[GroupedModel, ...]
    _: KW_ONLY
    questions_sha256: str
    prompts_sha256: str
    modality: Modality
    asked: AskedNames

    def judges(self) -> frozenset[str]:
        """The panel as NAME:model strings."""

        return frozenset(str(judge) for judge in self.panel)

    def holds(self, vote: Vote) -> bool:
        """Whether the vote is current: by a judge of the panel, under the question set, the classify prompts file and the modality."""

        return (
            judge_of(vote) in self.panel
            and vote.questions_sha256 == self.questions_sha256
            and vote.prompts_sha256 == self.prompts_sha256
            and vote.modality == self.modality
        )


@dataclass
class Voted:
    """The current votes under one profile, grouped by what each is about, and the stale ones counted.

    Attributes:
        checks: by reply id and line place, the answers to the check line.
        facts: by reply id and fact index, the answers to the fact's questions.
        skim: by the two replies' ids in the order shown and the sample's side, the answers to the pair.
        fact_identity: per facts instance, the fact's and the query's hashes its first vote named, which every later one must.
        skim_identity: per skim instance, the query's hash its first vote named.
        check_identity: per check line instance, the query's hash its first vote named, or None under a run with no query.
        stale: the votes left out.
    """

    checks: dict[tuple[str, int], Answers] = field(default_factory=dict)
    facts: dict[tuple[str, int], Answers] = field(default_factory=dict)
    skim: dict[Shown, Answers] = field(default_factory=dict)
    fact_identity: dict[tuple[str, int], tuple[str, str]] = field(default_factory=dict)
    skim_identity: dict[Shown, str] = field(default_factory=dict)
    check_identity: dict[tuple[str, int], str | None] = field(default_factory=dict)
    stale: int = 0


@dataclass(frozen=True)
class Labeled:
    """The labels by reply and by check column, for the lookups the columns make; a reply with no row, or a line with no column, is not applicable throughout."""

    rows: Mapping[str, LabelsRow]
    columns: Mapping[str, int]

    @classmethod
    def of(cls, labels: LabelsFile) -> Labeled:
        """The lookups over a labels file."""

        rows = {row.reply: row for row in labels.rows}
        columns = {column.text_hash: at for at, column in enumerate(labels.columns)}

        return cls(rows, columns)

    def check(self, reply: str, line_hash: str) -> Cell:
        """The reply's cell under the line's column."""

        row = self.rows.get(reply)
        at = self.columns.get(line_hash)
        if row is None or at is None:
            return "na"

        return row.checks[at]

    def skim(self, reply: str) -> Cell:
        """The reply's skim cell."""

        row = self.rows.get(reply)
        return "na" if row is None else row.skim

    def facts(self, reply: str) -> Cell:
        """The reply's facts cell."""

        row = self.rows.get(reply)
        return "na" if row is None else row.facts

    def outcome(self, reply: str) -> Cell:
        """The reply's outcome cell."""

        row = self.rows.get(reply)
        return "na" if row is None else row.outcome


@dataclass
class Tally:
    """A column's count so far: the labeled rows, the agreeing ones, and those with no vote to judge them."""

    rows: int = 0
    agreed: int = 0
    unvoted: int = 0

    def count(self, label: str, verdict: Said, voted: bool = True) -> None:
        """One row: left out when its label is not applicable, else counted, agreeing when the verdict is the label; no verdict agrees with none, and a row with no vote is counted among the unvoted too."""

        if label == "na":
            return

        self.rows += 1
        self.agreed += verdict == label
        self.unvoted += not voted

    def agreement(self) -> Agreement:
        """The count as the record carries it."""

        return Agreement(rows=self.rows, agreed=self.agreed, rate=rate_of(self))

    def gated(self) -> GatedColumn:
        """The count as a gated column, passing at the share."""

        return GatedColumn(
            rows=self.rows,
            agreed=self.agreed,
            rate=rate_of(self),
            passes=reaches(self.agreed, self.rows),
        )


@dataclass
class LeftOut:
    """The pairs skim leaves out so far, by kind."""

    identical: int = 0
    no_preference: int = 0

    def record(self) -> SkimLeftOut:
        """The counts as the record carries them."""

        return SkimLeftOut(identical=self.identical, no_preference=self.no_preference)


def rate_of(tally: Tally) -> float | None:
    """The share agreed over rows, None over no row; the record's Rate rounds it."""

    if tally.rows == 0:
        return None

    return tally.agreed / tally.rows


def judge_of(vote: Vote) -> GroupedModel:
    """The vote's judge on its group, as --judges names one."""

    return GroupedModel(vote.endpoint, vote.judge)


def majority(answers: Answers, name: str, panel: int) -> Said:
    """The panel's verdict on the question `name` through the shared pass lines: a yes-or-no question by the probability line in force, a choice by the class majority; None when no side has the majority, a refusing panel, or no vote.

    The judges who gave nothing count as such up to the panel's size.
    """

    given = [answer for (_, asked), answer in answers.items() if asked == name]
    missing: list[None] = [None] * (panel - len(given))
    if any(isinstance(answer, StrictPredicateAnswer) for answer in given):
        probabilities = [
            answer.probability if isinstance(answer, StrictPredicateAnswer) else None
            for answer in given
        ]
        return yes_of([*probabilities, *missing])

    classes = [
        answer.choice if isinstance(answer, StrictChoiceAnswer) else None
        for answer in given
    ]
    return reduced_class([*classes, *missing])


def verdict_of(
    instances: Sequence[Answers], names: Sequence[str], current: Current
) -> Cell | None:
    """Facts' and a check line's reduction over every question the set asks: no when some question of some instance has a majority of no; yes when every one has a majority of yes; None otherwise, a question with no majority or no vote among them."""

    panel = len(current.panel)
    found = [majority(answers, name, panel) for answers in instances for name in names]
    if "no" in found:
        return "no"

    if found and all(verdict == "yes" for verdict in found):
        return "yes"

    return None


def stored(place: Place, replies: Replies, reply_hash: str) -> StoredReply:
    """The stored reply a vote names by its text hash.

    Raises:
        CalibrateError: no stored reply has the hash.
    """

    reply = replies.by_hash.get(reply_hash)
    if reply is None:
        raise CalibrateError(f"{place}: names a reply none of the stored replies is")

    return reply


def instance_of(
    place: Place,
    vote: Vote,
    under: Voted,
    lines: int,
    replies: Replies,
) -> Answers:
    """The question instance the vote belongs to under its profile, made when first seen.

    Raises:
        CalibrateError: the vote names a reply none of the stored replies is, two replies of no one pair, a line past the profile's check list, or another fact or query than an earlier vote of its instance, a check line's query included.
    """

    asked = vote.asked
    if isinstance(asked, SkimQuestion):
        a, b = (stored(place, replies, reply_hash) for reply_hash in asked.replies)
        if a.pair != b.pair:
            raise CalibrateError(f"{place}: shows two replies of no one pair")

        key = (a.id, b.id, asked.sample)
        if under.skim_identity.setdefault(key, asked.query) != asked.query:
            raise CalibrateError(
                f"{place}: names another query than an earlier vote on the pair"
            )

        return under.skim.setdefault(key, {})

    reply = stored(place, replies, asked.reply)
    if isinstance(asked, FactQuestion):
        at = (reply.id, asked.fact)
        identity = (asked.fact_hash, asked.query)
        if under.fact_identity.setdefault(at, identity) != identity:
            raise CalibrateError(
                f"{place}: names another fact or query than an earlier vote at the position"
            )

        return under.facts.setdefault(at, {})

    if asked.line >= lines:
        raise CalibrateError(f"{place}: names a line past the profile's check list")

    at = (reply.id, asked.line)
    if under.check_identity.setdefault(at, asked.query) != asked.query:
        raise CalibrateError(
            f"{place}: names another query than an earlier vote at the line"
        )

    return under.checks.setdefault(at, {})


def grouped(
    profiles: Mapping[str, NamedProfile],
    votes: Sequence[PlacedVote],
    replies: Replies,
    current: Current,
) -> dict[str, Voted]:
    """The votes grouped under each profile by hash, the current ones by what they are about and the stale ones counted.

    Raises:
        CalibrateError: a vote under a profile none of those given resolves to, one naming a reply none of the stored replies is, two replies of no one pair or a line past the check list, or one a judge already cast on the question; each by its place.
    """

    voted = {profile_hash: Voted() for profile_hash in profiles}
    for placed in votes:
        place = place_of(placed)
        vote = placed.vote
        under = voted.get(vote.profile_hash)
        if under is None:
            raise CalibrateError(
                f"{place}: names a profile none of --profile resolves to"
            )

        if not current.holds(vote):
            under.stale += 1
            continue

        lines = len(profiles[vote.profile_hash].profile.check or [])
        answers = instance_of(place, vote, under, lines, replies)
        key = (judge_of(vote), vote.asked.name)
        if key in answers:
            raise CalibrateError(
                f"{place}: a vote the judge already cast on the question"
            )

        answers[key] = vote.answer

    return voted


def check_tally(
    place: int,
    line: str,
    voted: Voted,
    labeled: Labeled,
    replies: Replies,
    current: Current,
) -> Tally:
    """One check line against its column of the labels: every stored reply a row, labeled where its cell under the line's text hash is yes or no, its verdict over the votes on the line, none without them."""

    line_hash = text_hash(line)
    tally = Tally()
    for reply_id in sorted(replies.by_id):
        answers = voted.checks.get((reply_id, place))
        verdict = None
        if answers is not None:
            verdict = verdict_of([answers], current.asked.checklist, current)
        tally.count(labeled.check(reply_id, line_hash), verdict, answers is not None)

    return tally


def facts_tally(
    voted: Voted, labeled: Labeled, replies: Replies, current: Current
) -> Tally:
    """Facts against its column: every stored reply a row, labeled where its facts cell is yes or no, its verdict over every fact and every question the set asks, none without a vote.

    The fact indices come from the votes: the facts file is no input of the gate, so a fact no
    vote names is not missed here, only a question of the set.
    """

    by_reply: dict[str, list[Answers]] = defaultdict(list)
    for (reply_id, _), answers in sorted(voted.facts.items()):
        by_reply[reply_id].append(answers)

    tally = Tally()
    for reply_id in sorted(replies.by_id):
        instances = by_reply.get(reply_id, [])
        verdict = verdict_of(instances, current.asked.facts, current)
        tally.count(labeled.facts(reply_id), verdict, bool(instances))

    return tally


def skim_by_order(voted: Voted, replies: Replies) -> tuple[dict[Ordered, Answers], int]:
    """The skim instances by the order shown, every pair with votes under both of its orders and each order once, and the identical pairs, one reply shown as both sides, counted and left out.

    Raises:
        CalibrateError: a pair with one order present, or an order present under both sample sides, by the pair's position among the stored pairs.
    """

    by_pair: dict[str, Counter[Ordered]] = defaultdict(Counter)
    by_order: dict[Ordered, Answers] = {}
    identical: set[str] = set()
    for (a, b, _), answers in sorted(voted.skim.items()):
        if a == b:
            identical.add(a)
            continue

        by_pair[replies.by_id[a].pair][a, b] += 1
        by_order[a, b] = answers

    positions = replies.pair_positions()
    for pair in sorted(by_pair):
        orders = by_pair[pair]
        if any(count > 1 for count in orders.values()):
            raise CalibrateError(
                f"--votes: pair folder {positions[pair]}: a skim order given under both sides"
            )

        if len(orders) != 2:
            raise CalibrateError(
                f"--votes: pair folder {positions[pair]}: one skim order missing"
            )

    return by_order, len(identical)


def preferred(labeled: Labeled, a: str, b: str) -> Side | None:
    """The side the reader gets faster under this order, from the pair's skim cells: one yes and one no; None when the cells name no side."""

    cells = (labeled.skim(a), labeled.skim(b))
    if cells == ("yes", "no"):
        return "A"

    if cells == ("no", "yes"):
        return "B"

    return None


def shorter(a: StoredReply, b: StoredReply) -> str:
    """The word-count baseline's pick: the side with fewer words, a tie at equal counts."""

    if a.words < b.words:
        return "A"

    if b.words < a.words:
        return "B"

    return TIE


@dataclass
class SkimTallies:
    """Skim's counts: per order by the faster side, the baseline, and the pairs left out."""

    orders: dict[Side, Tally] = field(
        default_factory=lambda: {"A": Tally(), "B": Tally()}
    )
    baseline: Tally = field(default_factory=Tally)
    left: LeftOut = field(default_factory=LeftOut)

    def record(self) -> Skim:
        """The counts as the record carries them, passing at the share and above the baseline."""

        whole = Tally(
            rows=self.orders["A"].rows + self.orders["B"].rows,
            agreed=self.orders["A"].agreed + self.orders["B"].agreed,
        )

        return Skim(
            **whole.agreement().model_dump(),
            faster_as_a=self.orders["A"].agreement(),
            faster_as_b=self.orders["B"].agreement(),
            word_count_baseline=self.baseline.agreement(),
            left_out=self.left.record(),
            passes=reaches(whole.agreed, whole.rows)
            and whole.agreed > self.baseline.agreed,
        )

    @property
    def unvoted(self) -> int:
        """The orders with no vote."""

        return self.orders["A"].unvoted + self.orders["B"].unvoted


def skim_tallies(
    voted: Voted, labeled: Labeled, replies: Replies, current: Current
) -> SkimTallies:
    """Skim over the stored pairs: every pair whose skim cells name the faster reply gives one row per order, the panel's winner against it, none without votes, the word-count baseline on the same rows; a pair without a preference is left out and counted.

    Raises:
        CalibrateError: a pair with one order present, or an order given under both sides.
    """

    tallies = SkimTallies()
    by_order, tallies.left.identical = skim_by_order(voted, replies)
    panel = len(current.panel)
    for members in replies.pairs().values():
        x, y = members
        side = preferred(labeled, x, y)
        if side is None:
            tallies.left.no_preference += 1
            continue

        other: Side = "B" if side == "A" else "A"
        for key, faster in (((x, y), side), ((y, x), other)):
            answers = by_order.get(key)
            verdict = None if answers is None else majority(answers, WINNER, panel)
            tallies.orders[faster].count(faster, verdict, answers is not None)
            tallies.baseline.count(faster, shorter(*(replies.by_id[r] for r in key)))

    return tallies


def met(
    voted: Voted, reply_id: str, lines: int, current: Current
) -> tuple[Cell | None, bool]:
    """The panel's verdict over every check line of the profile for one reply, and whether every line has a current vote: no verdict and nothing voted unless all do, a profile with no lines included."""

    instances = {
        at: answers
        for (reply, at), answers in voted.checks.items()
        if reply == reply_id
    }
    if lines == 0 or len(instances) != lines:
        return None, False

    return verdict_of(list(instances.values()), current.asked.checklist, current), True


def outcome_tally(
    voted: Voted, labeled: Labeled, replies: Replies, lines: int, current: Current
) -> Tally:
    """The reader's verdict on each pair against the panel's, which finds every check line met by a reply or not: reported, never gated.

    Every stored pair is a row, labeled where both outcome cells are yes or no, whatever the
    profile's lines, agreeing when the panel passes exactly the replies the reader passed; a
    reply with no vote on some line, or no line to judge it, has no verdict, and such a pair
    counts among the unvoted.
    """

    tally = Tally()
    for members in replies.pairs().values():
        labels = [labeled.outcome(reply_id) for reply_id in members]
        if "na" in labels:
            continue

        found = [met(voted, reply_id, lines, current) for reply_id in members]
        agreed = all(verdict == label for (verdict, _), label in zip(found, labels))
        voted_all = all(any_vote for _, any_vote in found)
        tally.count("yes", "yes" if agreed else "no", voted_all)

    return tally


def profile_gate(
    named: NamedProfile,
    voted: Voted,
    labeled: Labeled,
    replies: Replies,
    current: Current,
) -> ProfileGate:
    """One profile's gate: every column against the labels, the rows with no vote counted, and the verdict.

    Raises:
        CalibrateError: a pair with one skim order present.
    """

    lines = named.profile.check or []
    tallies = [
        check_tally(place, line, voted, labeled, replies, current)
        for place, line in enumerate(lines)
    ]
    checks = [
        CheckColumn(
            **tally.gated().model_dump(), place=place, text_hash=text_hash(line)
        )
        for place, (line, tally) in enumerate(zip(lines, tallies))
    ]
    skim = skim_tallies(voted, labeled, replies, current)
    facts = facts_tally(voted, labeled, replies, current)
    outcome = outcome_tally(voted, labeled, replies, len(lines), current)
    skim_record = skim.record()
    passing = (
        skim_record.passes
        and reaches(facts.agreed, facts.rows)
        and all(c.passes for c in checks)
    )

    return ProfileGate(
        profile=named.name,
        profile_hash=named.hash,
        stale=voted.stale,
        unvoted=sum(tally.unvoted for tally in tallies)
        + facts.unvoted
        + skim.unvoted
        + outcome.unvoted,
        skim=skim_record,
        facts=facts.gated(),
        checks=checks,
        outcome=outcome.agreement(),
        verdict="calibrated" if passing else "greyed",
    )


def unmatched(labels: LabelsFile, profiles: Sequence[NamedProfile]) -> int:
    """How many check columns of the labels no line of the profiles carries."""

    carried = {
        text_hash(line) for named in profiles for line in named.profile.check or []
    }

    return sum(column.text_hash not in carried for column in labels.columns)


def each_profile_once(profiles: Sequence[NamedProfile]) -> None:
    """Refuse two profiles given that resolve to one profile, by hash, or to one name, the two kept apart so a profile whose name is its own hash is no twin of itself.

    Raises:
        CalibrateError: by the two files' positions among those given.
    """

    hashes: dict[str, int] = {}
    names: dict[str, int] = {}
    for position, named in enumerate(profiles, 1):
        for seen, key in ((hashes, named.hash), (names, named.name)):
            if key in seen:
                raise CalibrateError(
                    f"--profile: file {seen[key]} and file {position} resolve to one profile"
                )

            seen[key] = position


def gate(
    profiles: Sequence[NamedProfile],
    votes: Sequence[PlacedVote],
    replies: Replies,
    labels: LabelsFile,
    current: Current,
) -> GateRecord:
    """The gate's record over the inputs: per profile given, sorted by name, every column against the labels under the current panel, question set and modality, and the verdict.

    Raises:
        CalibrateError: two profiles resolving to one, a labels row naming a reply none of the stored replies is, a stored reply with no labels row, a vote the grouping refuses, or a pair with one skim order present; each by its place.
    """

    each_profile_once(profiles)
    for number, row in enumerate(labels.rows, 1):
        if row.reply not in replies.by_id:
            raise CalibrateError(
                f"--labels: row {number} names a reply none of the stored replies is"
            )

    labeled = Labeled.of(labels)
    for members in replies.pairs().values():
        for reply_id in members:
            if reply_id not in labeled.rows:
                raise CalibrateError(
                    f"--labels: {replies.reply_place(reply_id)}: no label row"
                )

    by_hash = {named.hash: named for named in profiles}
    voted = grouped(by_hash, votes, replies, current)

    return GateRecord(
        panel=sorted(current.judges()),
        questions_sha256=current.questions_sha256,
        prompts_sha256=current.prompts_sha256,
        modality=current.modality,
        labels_sha256=labels.sha256,
        pass_line=PASS_LINES,
        scoring_version=SCORING_VERSION,
        unmatched_columns=unmatched(labels, profiles),
        profiles=[
            profile_gate(named, voted[named.hash], labeled, replies, current)
            for named in sorted(profiles, key=lambda named: named.name)
        ],
    )
