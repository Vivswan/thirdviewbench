"""The count ratios a root continue run's posts measured, per compactor, against the cap table: root continue's closing lines and its problem lines over the run's own posts, the build's telemetry that no table carries.

Per compactor the cap table holds, by the table's key: the largest count ratio, the provider's
prompt count over the tier's count of the same request, among the posts at or above the cap
row's floor, beside the table's figure, then the largest ratio overall with its post's tier count
and the largest provider count seen against the row's limit; a compactor the table lacks keeps
the largest ratio over its posts alone, named by its position among those, never by its id. A
post is the table's to answer for when its tier count is within the current effective window:
such a post with a provider count over the row's limit is a problem line, while one beyond the
window, made under a previous window, prints in the line and is no problem line; a ratio at or
above the floor over the table's figure is a problem line whenever the post was made; posts
below the floor are counted, never compared, since the cap binds at large posts and a small
post's ratio runs high.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from thirdviewbench.contracts.continuations import MeasuredPost
from thirdviewbench.contracts.root import WINDOW_CAPS, Cap, cap_key

# How a closing line opens, and how a compactor the cap table lacks is named, by its position among those.
RATIO_LINE = "count ratio, the provider's over the tier's"
OUTSIDE = "outside the cap table"


def ratio_of(post: MeasuredPost) -> float:
    """The provider's count over the tier's, of a post whose reply reported one."""

    assert isinstance(post.provider, int)

    return post.provider / post.posted


@dataclass
class Peak:
    """The largest of one figure over the posts it was read on: the figure, the post that set it with the place a problem line says it at, and how many posts were read."""

    figure: float | None = None
    post: MeasuredPost | None = None
    place: str = ""
    posts: int = 0

    def meet(self, figure: float, place: str, post: MeasuredPost) -> None:
        """Read one post's figure: one more post, and the figure with its post and place when it is the largest so far."""

        self.posts += 1
        if self.figure is None or figure > self.figure:
            self.figure = figure
            self.post = post
            self.place = place


def provider_words(cap: Cap, largest: MeasuredPost) -> str:
    """The largest provider count against the row's limit: of the limit when at or under it; over it with the post's tier count when above, and `under a previous window` when that post is beyond the current window."""

    assert isinstance(largest.provider, int)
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
    """What one compactor's posts measured under its cap row, None for one the table lacks: the largest ratio at or above the floor, the largest overall, the largest provider count overall and within the window, and the unreported posts."""

    cap: Cap | None
    at_floor: Peak = field(default_factory=Peak)
    overall: Peak = field(default_factory=Peak)
    provider: Peak = field(default_factory=Peak)
    within: Peak = field(default_factory=Peak)
    unreported: int = 0

    def measure(self, place: str, post: MeasuredPost) -> None:
        """Count the post at its place: one more unreported when its reply carried no count under the contract; else its ratio overall and, at or above the floor, at the floor's peak, and its provider count overall and, within the window, at its peak."""

        if not isinstance(post.provider, int):
            self.unreported += 1
            return

        ratio = ratio_of(post)
        self.overall.meet(ratio, place, post)
        self.provider.meet(post.provider, place, post)
        if self.cap is None:
            return

        if post.posted >= self.cap.floor:
            self.at_floor.meet(ratio, place, post)
        if post.posted <= self.cap.window:
            self.within.meet(post.provider, place, post)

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

            return f"{ratio_of(top):.4f} over {self.overall.posts} post(s)"

        table = "unmeasured"
        if self.cap.ratio is not None:
            table = f"{self.cap.ratio.figure:.4f}"
        if top is None or largest is None:
            return f"no post measured, table {table}"

        floored = f"no post at or above the floor {self.cap.floor}"
        highest = self.at_floor.post
        if highest is not None:
            floored = (
                f"{ratio_of(highest):.4f} over {self.at_floor.posts} post(s) "
                f"at or above the floor {self.cap.floor}"
            )

        return (
            f"{floored}, table {table}, largest overall {ratio_of(top):.4f} at "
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
        if (
            highest is not None
            and table is not None
            and ratio_of(highest) > table.figure
        ):
            lines.append(
                f"{self.at_floor.place}: {key}'s provider count {highest.provider} over "
                f"{highest.posted} tier tokens is {ratio_of(highest):.4f}, over the "
                f"table's {table.figure:.4f}"
            )

        inside = self.within.post
        if inside is not None and isinstance(inside.provider, int):
            over_limit = inside.provider > self.cap.limit
        else:
            over_limit = False
        if over_limit:
            assert inside is not None
            lines.append(
                f"{self.within.place}: {key}'s provider count {inside.provider} over "
                f"the limit {self.cap.limit} at {inside.posted} tier tokens, within "
                f"the window {self.cap.window}"
            )

        return lines


def measured_of(
    placed: Iterable[tuple[str, MeasuredPost]],
) -> tuple[dict[str, Measured], dict[str, Measured]]:
    """What each compactor's posts measured, each post with the place a problem line says it at: the compactors the cap table holds by the table's key, a gateway-prefixed id under its plain id's key, and those the table lacks by their id."""

    table: dict[str, Measured] = {}
    outside: dict[str, Measured] = {}
    for place, post in placed:
        key = cap_key(post.compactor)
        if key is None:
            entry = outside.setdefault(post.compactor, Measured(None))
        else:
            entry = table.setdefault(key, Measured(WINDOW_CAPS[key]))
        entry.measure(place, post)

    return table, outside


def count_lines(
    placed: Iterable[tuple[str, MeasuredPost]],
) -> tuple[list[str], list[str]]:
    """The closing lines of a run, one per compactor, and the problem lines the cap rows earn, each at the place given beside its post, the fill's row and checkpoint words.

    Each compactor the cap table holds is named by the table's own key, in the table's order,
    its figures after it; each compactor the table lacks by its position among those, sorted by
    id, never by its id.
    """

    table, outside = measured_of(placed)
    lines = []
    problems = []
    for key in WINDOW_CAPS:
        entry = table.get(key)
        if entry is None:
            continue

        lines.append(f"{RATIO_LINE}: {key} {entry.figures()}")
        problems.extend(entry.overruns(key))

    for position, model_id in enumerate(sorted(outside), 1):
        name = f"model {position} of {len(outside)} {OUTSIDE}"
        lines.append(f"{RATIO_LINE}: {name} {outside[model_id].figures()}")

    return lines, problems
