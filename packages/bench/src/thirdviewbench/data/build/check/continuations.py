"""The continuations gate: every continuation row against the session it summarises, its trajectory's facts and the tier file's continuation spec, by the fill's own reading of a current row, so a row root continue would write again is a line here.

The covered line ends with the measurement column read back, per compactor: the largest count
ratio, the provider's prompt count over the tier's count of the same request, among the posts at
or above the cap row's floor, beside the table's figure, then the largest ratio overall with its
post's tier count and the largest provider count seen against the row's limit; a compactor the
table lacks keeps the largest ratio over its posts alone. A post is the table's to answer for when
its tier count is within the current effective window: such a post with a provider count over
the row's limit is a problem line, while one beyond the window, made under a previous window,
prints in the line and is no problem line; a ratio at or above the floor over the table's figure
is a problem line whenever the post was made; posts below the floor are counted, never compared,
since the cap binds at large posts and a small post's ratio runs high.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import BaseModel

from thirdviewbench.contracts.root import WINDOW_CAPS, Cap, cap_key
from thirdviewbench.contracts.store import (
    CONTINUATIONS_FILE,
    TASKS_FILE,
    Checkpoint,
    ContinuationRow,
    TaskRow,
)
from thirdviewbench.data.build.check.records import (
    CONTINUATIONS,
    Outcome,
    Tables,
    earlier_row,
)
from thirdviewbench.data.build.check.tier_file import declared_of
from thirdviewbench.data.build.continuations.continuations import (
    NO_FACTS,
    Facts,
    facts_of,
    stale_fields,
)
from thirdviewbench.data.build.folder.listing import Listing, Relative

# How a file of continuations stands with no spec in tier.yaml to hold its rows' prompts to, how the rows stand with no tier.yaml read to hold them to, and how the gate stands with no continuations file under sources/.
NO_SPEC = "tier.yaml pins no continuation spec"
NO_TIER_FILE = "no tier.yaml read to hold them to"
NO_FILE = "no continuations file under sources/"

# How the covered line opens the measured ratios, and how a compactor the cap table lacks is named, by its position among those.
RATIOS = "largest count ratio, the provider's over the tier's"
OUTSIDE = "outside the cap table"


@dataclass(frozen=True)
class Post:
    """One checkpoint's post whose reply reported a count, as a problem line places it: its row's file and position, its number in the row, and its two counts, the tier's of the request and the provider's."""

    relative: Relative
    row: int
    number: int
    posted: int
    provider: int

    @property
    def ratio(self) -> float:
        """The provider's count over the tier's."""

        return self.provider / self.posted


@dataclass
class Peak:
    """The largest of one figure over the posts it was read on: the figure, the post that set it, and how many posts were read."""

    figure: float | None = None
    post: Post | None = None
    posts: int = 0

    def meet(self, figure: float, post: Post) -> None:
        """Read one post's figure: one more post, and the figure with its post when it is the largest so far."""

        self.posts += 1
        if self.figure is None or figure > self.figure:
            self.figure = figure
            self.post = post


def provider_words(cap: Cap, largest: Post) -> str:
    """The largest provider count against the row's limit: of the limit when at or under it; over it with the post's tier count when above, and `under a previous window` when that post is beyond the current window."""

    if largest.provider <= cap.limit:
        return f"largest provider count {largest.provider} of the limit {cap.limit}"

    words = (
        f"largest provider count {largest.provider} over the limit {cap.limit} "
        f"at {largest.posted} tier tokens"
    )
    if largest.posted > cap.window:
        words = f"{words}, under a previous window"

    return words


@dataclass
class Measured:
    """What one compactor's posts measured under its cap row, None for one the table lacks: the largest ratio at or above the floor, the largest overall, the largest provider count overall and within the window, and the unreported posts.

    A post is the table's to answer for when its tier count is within the current effective
    window: such a post with a provider count over the row's limit is a problem line, while one
    beyond the window, made under a previous window, prints in the line and is no problem line.
    A ratio at or above the floor over the table's figure is a problem line whenever the post
    was made. Posts below the floor are counted, never compared: the cap binds at large posts,
    and a small post's ratio runs high.
    """

    cap: Cap | None
    at_floor: Peak = field(default_factory=Peak)
    overall: Peak = field(default_factory=Peak)
    provider: Peak = field(default_factory=Peak)
    within: Peak = field(default_factory=Peak)
    unreported: int = 0

    def measure(
        self, checkpoint: Checkpoint, relative: Relative, row: int, number: int
    ) -> None:
        """Count the checkpoint's post: one more unreported when its reply carried no count; else its ratio overall and, at or above the floor, at the floor's peak, and its provider count overall and, within the window, at the window's peak."""

        if checkpoint.provider_tokens is None:
            self.unreported += 1
            return

        post = Post(
            relative, row, number, checkpoint.posted_tokens, checkpoint.provider_tokens
        )
        self.overall.meet(post.ratio, post)
        self.provider.meet(post.provider, post)
        if self.cap is None:
            return

        if post.posted >= self.cap.floor:
            self.at_floor.meet(post.ratio, post)
        if post.posted <= self.cap.window:
            self.within.meet(post.provider, post)

    def figures(self) -> str:
        """The figures as the line says them: the measured words, then the unreported posts when there are any."""

        words = self.measured_words()
        if self.unreported:
            words = f"{words}, {self.unreported} unreported"

        return words

    def measured_words(self) -> str:
        """The measured figures: for a compactor the table lacks, the largest ratio over its posts; for one it holds, the largest at or above the floor, the table's figure, the largest overall at its tier count and the largest provider count.

        `no post measured` when no reply reported a count.
        """

        top = self.overall.post
        largest = self.provider.post
        if self.cap is None:
            if top is None:
                return "no post measured"

            return f"{top.ratio:.4f} over {self.overall.posts} post(s)"

        table = "unmeasured"
        if self.cap.ratio is not None:
            table = f"{self.cap.ratio.figure:.4f}"
        if top is None or largest is None:
            return f"no post measured, table {table}"

        floored = f"no post at or above the floor {self.cap.floor}"
        highest = self.at_floor.post
        if highest is not None:
            floored = (
                f"{highest.ratio:.4f} over {self.at_floor.posts} post(s) "
                f"at or above the floor {self.cap.floor}"
            )

        return (
            f"{floored}, table {table}, largest overall {top.ratio:.4f} at "
            f"{top.posted} tier tokens, {provider_words(self.cap, largest)}"
        )

    def overruns(self, key: str) -> list[str]:
        """The problem lines the posts earn under the cap row, each at its post's place: the largest ratio at or above the floor over the table's figure, with its pair, and the largest provider count within the window over the limit.

        The method names of this module are unique in the build's scope, since its census
        resolves a method by its name alone.
        """

        if self.cap is None:
            return []

        lines = []
        highest = self.at_floor.post
        table = self.cap.ratio
        if highest is not None and table is not None and highest.ratio > table.figure:
            lines.append(
                f"{highest.relative}: row {highest.row}: checkpoint {highest.number}: "
                f"{key}'s provider count {highest.provider} over {highest.posted} tier "
                f"tokens is {highest.ratio:.4f}, over the table's {table.figure:.4f}"
            )

        inside = self.within.post
        if inside is not None and inside.provider > self.cap.limit:
            lines.append(
                f"{inside.relative}: row {inside.row}: checkpoint {inside.number}: "
                f"{key}'s provider count {inside.provider} over the limit "
                f"{self.cap.limit} at {inside.posted} tier tokens, within the window "
                f"{self.cap.window}"
            )

        return lines


def measured_of(
    placed: Iterable[tuple[Relative, int, ContinuationRow]],
) -> tuple[dict[str, Measured], dict[str, Measured]]:
    """What each compactor's posts measured: the compactors the cap table holds by the table's key, a gateway-prefixed id under its plain id's key, and those the table lacks by the model id after the group's name."""

    table: dict[str, Measured] = {}
    outside: dict[str, Measured] = {}
    for relative, position, row in placed:
        model_id = row.compactor_model.partition(":")[2]
        key = cap_key(model_id)
        if key is None:
            entry = outside.setdefault(model_id, Measured(None))
        else:
            entry = table.setdefault(key, Measured(WINDOW_CAPS[key]))
        for number, checkpoint in enumerate(row.checkpoints, 1):
            entry.measure(checkpoint, relative, position, number)

    return table, outside


def ratio_lines(
    placed: Iterable[tuple[Relative, int, ContinuationRow]],
) -> tuple[str, list[str]]:
    """The measured ratios as the covered line carries them, empty with no row, and the problem lines the cap rows earn.

    Each compactor the cap table holds is named by the table's own key, in the table's order, its
    figures after it; each compactor the table lacks by its position among those, sorted by id,
    never by its id.
    """

    table, outside = measured_of(placed)
    parts = []
    problems = []
    for key in WINDOW_CAPS:
        entry = table.get(key)
        if entry is None:
            continue

        parts.append(f"{key} {entry.figures()}")
        problems.extend(entry.overruns(key))

    for position, model_id in enumerate(sorted(outside), 1):
        name = f"model {position} of {len(outside)} {OUTSIDE}"
        parts.append(f"{name} {outside[model_id].figures()}")

    if not parts:
        return "", problems

    return f"; {RATIOS}: {'; '.join(parts)}", problems


def facts_held(
    listing: Listing,
    tables: Tables,
    source: str,
    trajectories: list[TaskRow] | None,
) -> dict[str, Facts] | None:
    """The trajectory facts of the source's sessions by session id, what a row's facts hash is held to, a session with no trajectory held to none.

    None, the hashes held to nothing, when the source's tasks file is there and the reader
    refused it, which the layout names.
    """

    if trajectories is None and tables.table_path(source, TASKS_FILE) in listing.files:
        return None

    return facts_of(trajectories or [])


def continuations(
    listing: Listing,
    records: dict[Relative, BaseModel],
    tables: Tables,
) -> Outcome:
    """Every continuation row against the tier and tier.yaml: one row per session, its session stored under its source, and each row current by the fill's reading of its three hashes and its style; the covered line ends with the measured count ratios.

    Skipped, and said, with no continuations file under sources/; a file the reader refused is the
    layout's line, counted among the files here with no rows read from it. A file of rows under a
    tier.yaml that pins no spec is one line per file; with no tier.yaml read, the file missing or
    refused, which the layout names, the rows' prompt hashes are held to nothing and the line says
    so; a source whose tasks file the reader refused holds its rows' facts hashes to nothing.
    A session stored nowhere compares with nothing past its own line. A ratio at or above the
    cap row's floor over the table's figure, or a provider count over the limit on a post the
    current window admits, is a problem line.
    """

    files = listing.files_matching(CONTINUATIONS)
    if not files:
        return Outcome("continuations", f"skipped, {NO_FILE}", [])

    declared = declared_of(records)
    spec = declared.continuations if declared is not None else None
    held = tables.held()
    problems = []
    count = 0
    sources = 0
    placed: list[tuple[Relative, int, ContinuationRow]] = []
    for source, held_tables in tables.by_source.items():
        rows = held_tables.continuations
        if rows is None:
            continue

        sources += 1
        count += len(rows)
        relative = tables.table_path(source, CONTINUATIONS_FILE)
        placed.extend((relative, number, row) for number, row in enumerate(rows, 1))
        if rows and declared is not None and spec is None:
            problems.append(f"{relative}: {len(rows)} row(s) and {NO_SPEC}")

        facts = facts_held(listing, tables, source, held_tables.tasks)
        first_row: dict[str, int] = {}
        for number, row in enumerate(rows, 1):
            place = f"{relative}: row {number}"
            earlier = earlier_row(first_row, row.session_sha256, number)
            if earlier is not None:
                problems.append(f"{place}: repeats the session of row {earlier}")
                continue

            session = held.get((source, row.session_sha256))
            if session is None:
                problems.append(f"{place}: names a session its source lacks")
                continue

            held_facts = None
            if facts is not None:
                held_facts = facts.get(row.session_sha256, NO_FACTS)

            problems.extend(
                f"{place}: {words}"
                for words in stale_fields(row, session.session_model, spec, held_facts)
            )

    standing = "against the tier file's spec"
    if declared is None:
        standing = NO_TIER_FILE
    elif spec is None:
        standing = NO_SPEC
    ratios, over = ratio_lines(placed)
    problems.extend(over)
    covered = (
        f"{count} continuation(s) under {sources} source(s) in {len(files)} file(s), "
        f"{standing}{ratios}"
    )

    return Outcome("continuations", covered, problems)
