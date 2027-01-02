"""The root check's entry: the root and the profiles tier beside its store walked once each, every check over them in order, the phase read off the root's files and said on the first line, and each outcome with its covered text and problems on one line."""

from thirdviewbench.arguments import GivenFolder, placed_at
from thirdviewbench.contracts.build import Phase
from thirdviewbench.data.build.check.continuations import continuations
from thirdviewbench.data.build.check.embeddings import (
    dropped_of,
    embeddings,
    rows_per_model,
    stores_of,
)
from thirdviewbench.data.build.check.ignore import ignored
from thirdviewbench.data.build.check.layout import layout
from thirdviewbench.data.build.check.notices import notice_problems
from thirdviewbench.data.build.check.readers import one_line, parsed_files
from thirdviewbench.data.build.check.records import (
    PROFILES_FOLDER,
    PUBLIC_TIER,
    TASKS,
    Checked,
    Models,
    Outcome,
    ProfilesTier,
)
from thirdviewbench.data.build.check.sessions import sessions
from thirdviewbench.data.build.check.siblings import (
    breach_of_rule,
    overlap,
    siblings_in_rule,
    siblings_of,
    unsayable,
)
from thirdviewbench.data.build.check.tables import tables_of
from thirdviewbench.data.build.check.tier_file import (
    embedder_of,
    profiles_of,
    threshold_of,
    tier_file,
)
from thirdviewbench.data.build.check.trajectories import trajectories
from thirdviewbench.data.build.folder.listing import Listing, listing_of
from thirdviewbench.profile.resolve import profiles_tier
from thirdviewbench.readers.unread import is_folder_at


def on_one_line(outcome: Outcome) -> Outcome:
    """The outcome with its covered text and each problem on one line, whatever a file's text put into them."""

    return Outcome(
        outcome.name,
        one_line(outcome.covered),
        [one_line(problem) for problem in outcome.problems],
    )


def profiles_beside(tier: GivenFolder) -> ProfilesTier:
    """The profiles tier beside the root's store, profiles_tier's place, walked once and listed under profiles/, nothing where no folder sits there.

    Raises:
        PlacedError: the profiles tier cannot be walked, placed as the tier's own, never by its path.
    """

    root = profiles_tier(tier.path)
    with placed_at(f"under the profiles tier of {tier.given}"):
        if not is_folder_at(root):
            return ProfilesTier(root, Listing([], [], []))

        listing = listing_of(root)

    return ProfilesTier(root, listing.under(PROFILES_FOLDER))


def phase_of(listing: Listing) -> Phase:
    """The phase the root is in, read off its files: sessions until a tasks file sits under a source, trajectories from then on."""

    if listing.files_matching(TASKS):
        return "trajectories"

    return "sessions"


def phase_line(phase: Phase, listing: Listing) -> Outcome:
    """The phase as the first line says it, with what it was read off: the tasks files under sources/ by count, or none yet."""

    files = listing.files_matching(TASKS)
    if phase == "sessions":
        return Outcome("phase", "sessions, no tasks file under sources/ yet", [])

    return Outcome(
        "phase", f"trajectories, {len(files)} tasks file(s) under sources/", []
    )


def check(tier: GivenFolder, near_duplicate: float | None = None) -> Checked:
    """Every check over the root and the profiles tier beside its store, in order: the phase, layout, with the notices guard's lines among its problems, sessions, trajectories, continuations, ignored, overlap, embeddings, tier file.

    Every line that names the tier names it as given. A data root R at
    <X>/store/data/<tier> has its profiles tier at <X>/profiles/<tier>, listed under profiles/ so a line
    names a profile file as profiles/<reader>/<file>.yaml.

    Args:
        tier: the tier, store/data/<tier>, as given and resolved; the files are read under the resolved path and no line carries it.
        near_duplicate: --near-duplicate as given, None to take tier.yaml's cosine, or check no pair.

    Returns:
        The phase, the cosine the pairs were checked above, one Outcome per check, each with the problems it found, every line one line, and the sessions the near-duplicate pairs drop.

    Raises:
        OSError: a folder under the root, beside it or under its profiles tier cannot be listed, or a file cannot be read.
    """

    root = tier.path
    with placed_at(f"under {tier.given}"):
        listing = listing_of(root)
    listed_profiles = profiles_beside(tier)
    phase = phase_of(listing)
    records, refusals = parsed_files(root, listing)
    tables = tables_of(root, listing)
    profiles, refused, profile_refusals = profiles_of(listed_profiles)
    notices = notice_problems(listed_profiles, profiles, refused)
    siblings, beside_rule = siblings_in_rule(siblings_of(tier))
    breach = breach_of_rule(listing)
    threshold = threshold_of(near_duplicate, records)
    embedder = embedder_of(records)
    named = {embedder} if embedder is not None else set()
    stores = stores_of(tables)
    models = Models(sorted(set(rows_per_model(stores)) | named))

    # The two checks that label a row by a source name and a session id run over names in rule alone.
    if breach is None:
        paired, near, pairs_checked = embeddings(
            root, listing, siblings, tables, models, threshold, phase
        )
        beside = overlap(tier, tables, siblings)
    else:
        paired, near, pairs_checked = unsayable("embeddings", breach), [], False
        beside = unsayable("overlap", breach)
    outcomes = [
        phase_line(phase, listing),
        layout(
            root,
            listing,
            listed_profiles,
            [*refusals, *tables.problems, *profile_refusals, *beside_rule],
            notices,
            tables,
        ),
        sessions(records, tables),
        trajectories(tables),
        continuations(listing, records, tables),
        ignored(tier, listing, listed_profiles),
        beside,
        paired,
        tier_file(
            root,
            listing,
            records,
            tables,
            rows_per_model(stores),
        ),
    ]

    public = root.resolve().name == PUBLIC_TIER
    outcomes = [on_one_line(outcome) for outcome in outcomes]

    return Checked(
        phase,
        threshold,
        outcomes,
        dropped_of(near, public),
        root.resolve().name,
        pairs_checked,
    )
