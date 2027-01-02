"""The queue builder: one deduplicated, diversity-ordered queue per bucket from the staged shortlist, the artifact the draft consumes.

The input is the whole shortlist as the sessions-first build staged it: every source's
shortlist.json for the candidates and their quality rank, the staged tiers' sessions tables for
each session's id, the run it was picked as and its domain, read off those columns alone through
the store's reader, their embeddings tables for its vector, and root check's sessions-phase
report of every staged tier for the sessions the near-duplicate pass dropped: one report covers its own tier's pairs and the
cross-tier pairs, never a sibling's own, so each tier given needs its report, and the drops are
the union. A candidate goes to the bucket of its tier and pillar, the
private research pillar's to the bucket of its domain, the dropped ones to none.

Inside a bucket the split by relative weight with water-filling gives each source its share of
the quota, the private research pillar's quota split over the domains by their weights first,
and farthest-first traversal orders every survivor: the top-ranked survivor first, then at each
step the one whose nearest chosen neighbour is farthest by cosine, a tie going to the earlier
by shortlist rank, source order and session id, each source eligible while under its share and
the rest following once every share is met. The order is a function of the inputs alone.
"""

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from thirdviewbench.contracts.build import CheckReport, LeftOut, Queue, Queues
from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.root import (
    DOMAINS,
    SHA256_HEX,
    SOURCE_NAME,
    TIER_NAMES,
    Domain,
    Pillar,
    TierName,
)
from thirdviewbench.contracts.store import (
    EMBEDDINGS_FILE,
    SESSIONS_FILE,
    SOURCES_FOLDER,
)
from thirdviewbench.contracts.survey.shortlist import Shortlist
from thirdviewbench.data.build.check.records import IdentityLines
from thirdviewbench.data.build.draft.split import CAP, Pool, split
from thirdviewbench.data.build.embed.embeddings import unit_vectors
from thirdviewbench.data.store import (
    EMBEDDINGS_TABLE,
    SESSIONS_TABLE,
    StoreError,
    column_values,
    read_rows,
)
from thirdviewbench.data.survey.outputs.outputs import SHORTLIST
from thirdviewbench.data.survey.sources.records import PUBLIC_REGISTRY, Source
from thirdviewbench.readers.json_line import JsonLineError, loaded_json
from thirdviewbench.readers.strict_yaml import validated
from thirdviewbench.readers.unread import found_at, is_file_at, is_folder_at

# The columns of a staged sessions table the queues read, in the order staged_rows yields them: the row's identity and its domain, never its messages.
STAGED_COLUMNS = ("session_sha256", "raw_session_sha256", "source_id", "domain")

# The owner's quotas per bucket: the public dev split's five counts, and the private tier's targets, the research pillar's split over its five domains by their weights.
QUOTAS: dict[tuple[TierName, Pillar], int] = {
    ("public", "coding"): 6,
    ("public", "research"): 6,
    ("public", "data"): 4,
    ("public", "assistant"): 2,
    ("public", "chat"): 2,
    ("private", "coding"): 300,
    ("private", "research"): 300,
    ("private", "data"): 200,
    ("private", "assistant"): 100,
    ("private", "chat"): 100,
}

# The one ordering the queues are built under.
ALGORITHM = "farthest_first"

# A check report's session reference, whole: <source>/<id> under the report's root tier, or <tier>:<source>/<id> under its own, the source and the id in the tier's own grammars.
REFERENCE = re.compile(
    rf"^(?:(?P<tier>{'|'.join(TIER_NAMES)}):)?(?P<source>{SOURCE_NAME})/(?P<session>{SHA256_HEX})$"
)

# A staged session as the check report and the queues name one: its tier, its source and its session id;
# the staged sessions are keyed by the run they were picked as in the id's place.
type Reference = tuple[TierName, str, str]


class QueuesError(ValueError):
    """What stops the build of the queues, by a position and fixed words: a staged tier, shortlist or store the builder cannot read whole, a report of another phase, a candidate the staging lacks, or a source no registry names."""


@dataclass(frozen=True)
class Candidate:
    """One shortlisted session as the queues see it: its source, the source's order among the sources, its session in the staged tier, its shortlist rank, its tier, pillar and domain, and its unit vector."""

    source: str
    order: int
    session_sha256: str
    rank: int
    tier: TierName
    pillar: Pillar
    domain: Domain | None
    vector: tuple[float, ...]

    @property
    def reference(self) -> Reference:
        """The session as the check report names it, with its tier."""

        return (self.tier, self.source, self.session_sha256)

    @property
    def bucket(self) -> tuple[TierName, Pillar, Domain | None]:
        """The bucket the candidate goes to: its tier and pillar, the domain beside them on the private research pillar."""

        if self.tier == "private" and self.pillar == "research":
            return (self.tier, self.pillar, self.domain)

        return (self.tier, self.pillar, None)

    @property
    def place(self) -> tuple[int, int, str]:
        """Where the candidate sorts before any distance: its rank, its source's order, its session id."""

        return (self.rank, self.order, self.session_sha256)


@dataclass(frozen=True)
class StagedSession:
    """One staged session as its row's columns name it, keyed by the run it was picked as: its id and its domain."""

    session_sha256: str
    domain: Domain | None


@dataclass(frozen=True)
class Identity:
    """One row's identity fields as the identity lines read them: the source id, and the run the session was picked as."""

    source_id: str
    raw_session_sha256: str | None


@dataclass(frozen=True)
class Staged:
    """The staged tiers as the queues read them: the sessions keyed by tier, source and the run each was picked as, the vectors by tier, source and session, the one model the stores hold, and the tiers' identities in the order given."""

    metas: Mapping[Reference, StagedSession]
    vectors: Mapping[Reference, tuple[float, ...]]
    embedder: str
    # The tiers' identities in the order given, each by its resolved folder's name.
    names: tuple[TierName, ...]


@dataclass(frozen=True)
class Report:
    """What one check report drops: the tier it covers, the sessions by reference, and the sha256 of the report's bytes."""

    tier: TierName
    references: frozenset[Reference]
    digest: str


@dataclass(frozen=True)
class Dropped:
    """What every check report drops together: the sessions by reference, the union over the tiers, and each report's sha256 by the tier it covers."""

    references: frozenset[Reference]
    digests: Mapping[TierName, str]


@dataclass(frozen=True)
class Options:
    """One build of the queues: the staged tiers, the survey folder, the check reports (one per staged tier), the registries' sources, the quotas, the domains' weights and where the artifact goes."""

    tiers: Sequence[Path]
    survey: Path
    reports: tuple[Path, ...]
    sources: Mapping[str, Source]
    quotas: Mapping[tuple[TierName, Pillar], int]
    domain_weights: Mapping[Domain, float]
    out: Path


def tier_of(source: Source) -> TierName:
    """The tier a source's sessions build: public for the public registry's, private for every --sources-dir registry's."""

    if source.origin.registry == PUBLIC_REGISTRY:
        return "public"

    return "private"


def staged_rows(
    path: Path,
) -> Iterator[tuple[int, str, str | None, str, Domain | None]]:
    """Every row of the sessions table at `path` by its number, its session id, the run it was picked as, its source id and its domain, read off those four columns alone through the store's reader, one row group at a time.

    Raises:
        StoreError: the file is no table the reader takes, or a value is outside its field's contract, in the reader's words.
        OSError: the file cannot be opened or read.
    """

    columns = [column_values(path, SESSIONS_TABLE, column) for column in STAGED_COLUMNS]
    for number, found in enumerate(zip(*columns, strict=True), 1):
        session, raw_session_sha256, source_id, domain = (
            value for value, _, _ in found
        )
        yield (
            number,
            str(session),
            None if raw_session_sha256 is None else str(raw_session_sha256),
            str(source_id),
            cast("Domain | None", domain),
        )


def embedder_of(models: set[str], widths: set[int]) -> str:
    """The one embedding model the stores hold, once they hold one model and one vector width.

    Raises:
        QueuesError: stores under two models or two vector widths, by the counts.
    """

    if len(models) != 1:
        raise QueuesError(
            f"the stores hold {len(models)} embedding models, one is wanted"
        )

    if len(widths) != 1:
        raise QueuesError(
            f"the stores hold vectors of {len(widths)} widths, one is wanted"
        )

    (embedder,) = models

    return embedder


def read_staged(tiers: Sequence[Path]) -> Staged:
    """The staged tiers' sessions and vectors, keyed by tier, source and the raw session hash or the session, and the one model the stores hold.

    Raises:
        QueuesError: a tier folder not named for a tier, a sessions table or a store the reader refuses, a source id or a raw session hash a row names again under its tier and source across the roots, a session a row names again,
            or stores under two models or two vector widths, each by position and kind.
    """

    metas: dict[Reference, StagedSession] = {}
    vectors: dict[Reference, tuple[float, ...]] = {}
    models: set[str] = set()
    widths: set[int] = set()
    # One row per tier, source and identity field across every root given: two roots resolving to
    # one tier name are one tier here, so a repeat across them is refused like one within a file; a
    # row picked from no run is staged and never joined.
    names: list[TierName] = []
    identities = IdentityLines()
    # One vector per (tier, source, session) across every root and store, the same rule: a repeat is
    # refused by row positions, never read as the last row's vector.
    rows_at: dict[Reference, tuple[int, int, int]] = {}
    for position, root in enumerate(tiers, 1):
        # The identity is the resolved folder's name, as root check names it: a link's own name is display.
        tier = root.resolve().name
        if tier not in TIER_NAMES:
            raise QueuesError(f"tier {position}: the folder is not named for a tier")

        names.append(tier)

        # A file under sources/ is no source: its table's read fails loudly by the OS's kind.
        for place, folder in enumerate(sorted((root / SOURCES_FOLDER).iterdir()), 1):
            where = f"tier {position}, source {place}, {SESSIONS_FILE}"
            # A repeated identity is refused at insertion by both positions, never read as the last
            # row's session.
            try:
                for (
                    number,
                    session,
                    raw_session_sha256,
                    source_id,
                    domain,
                ) in staged_rows(folder / SESSIONS_FILE):
                    repeat = identities.repeat_of(
                        (tier, folder.name),
                        Identity(source_id, raw_session_sha256),
                        f"tier {position}, source {place}, row {number}",
                    )
                    if repeat is not None:
                        raise QueuesError(f"{where}, row {number}: {repeat}")

                    if raw_session_sha256 is None:
                        continue

                    metas[tier, folder.name, raw_session_sha256] = StagedSession(
                        session, domain
                    )
            except StoreError as error:
                refuse(QueuesError(f"{where}: {error}"))

            store = folder / EMBEDDINGS_FILE
            if not is_file_at(store):
                continue

            try:
                rows = read_rows(store, EMBEDDINGS_TABLE)
            except StoreError as error:
                refuse(
                    QueuesError(
                        f"tier {position}, source {place}, {EMBEDDINGS_FILE}: {error}"
                    )
                )

            for index, row in enumerate(rows, 1):
                models.add(row.embed_model)
                widths.add(len(row.vector))
                key = (tier, folder.name, row.session_sha256)
                if key in rows_at:
                    first_tier, first_source, first_row = rows_at[key]
                    raise QueuesError(
                        f"tier {position}, source {place}, {EMBEDDINGS_FILE}, row {index}: a vector for the session of tier {first_tier}, source {first_source}, row {first_row}"
                    )

                rows_at[key] = (position, place, index)
                vectors[key] = tuple(row.vector)

    return Staged(metas, vectors, embedder_of(models, widths), tuple(names))


def reference_of(named: str, tier: TierName, position: int) -> Reference:
    """A report's session reference as the queues key one: <tier>:<source>/<id> by its own tier, <source>/<id> under the report's root tier, the whole text under the reference grammar.

    Raises:
        QueuesError: a reference outside the two forms: another spelling of a tier or an empty one, a source or an id outside its grammar, or anything beyond the id.
    """

    found = REFERENCE.fullmatch(named)
    if found is None:
        raise QueuesError(
            f"check report {position}: a dropped session outside the reference form"
        )

    return (found["tier"] or tier, found["source"], found["session"])


def read_report(path: Path, position: int = 1) -> Report:
    """The sessions root check's sessions-phase report dropped, by reference, with the tier it covers and the report's sha256; `position` is the report's place among those given, 1 first, the place every refusal names.

    Raises:
        QueuesError: a report that is no JSON or outside its contract, of another phase than sessions, or whose pair check did not run, each by kind; the tier is the report's own, never the typed root's name.
    """

    data = path.read_bytes()
    try:
        report = validated(loaded_json(data), CheckReport)
    except (JsonLineError, RefusalError) as error:
        refuse(QueuesError(f"check report {position}: {error}"))

    if report.phase != "sessions":
        raise QueuesError(f"check report {position}: the phase is not sessions")

    if not report.pairs_checked:
        raise QueuesError(f"check report {position}: the pair check did not run")

    tier = report.tier
    references = frozenset(
        reference_of(entry.session, tier, position) for entry in report.dropped
    )

    return Report(tier, references, hashlib.sha256(data).hexdigest())


def read_reports(paths: Sequence[Path], names: Sequence[TierName]) -> Dropped:
    """Every check report read, one per staged tier: the drops united and each report's sha256 by its tier.

    One root check covers its own tier's pairs and the cross-tier pairs, never a sibling tier's
    own, so a tier given without its report would keep its own duplicates: every staged tier
    needs the report that covers it, and no report may cover a tier not staged or one twice.

    Raises:
        QueuesError: as read_report raises; a report covering no staged tier or the tier of an earlier report, by the reports' positions; a staged tier no report covers, by the tier's position.
    """

    covered: dict[TierName, tuple[int, Report]] = {}
    for position, path in enumerate(paths, 1):
        report = read_report(path, position)
        if report.tier not in names:
            raise QueuesError(f"check report {position}: covers no staged tier")

        if report.tier in covered:
            # The earlier report's position, a figure bound before the line: the census reads a
            # mapping read by a record's field as a stored value.
            earlier, _ = covered[report.tier]
            raise QueuesError(
                f"check report {position}: covers the tier of check report {earlier}"
            )

        covered[report.tier] = (position, report)

    for position, name in enumerate(names, 1):
        if name not in covered:
            raise QueuesError(f"tier {position}: no check report covers it")

    references = frozenset().union(
        *(report.references for _, report in covered.values())
    )

    return Dropped(
        references, {tier: report.digest for tier, (_, report) in covered.items()}
    )


def shortlisted(
    survey: Path, sources: Mapping[str, Source], staged: Staged
) -> tuple[list[Candidate], str]:
    """Every shortlisted candidate across the survey folder's sources with its staged session and vector, joined by the run it was picked as, and the sha256 over the shortlist files read in source order.

    Raises:
        QueuesError: a survey folder for a source no registry names, a shortlist outside its contract, a pick that a pick before it already named, or a pick the staging holds no session row or no vector for, each by position and kind.
    """

    order = {name: position for position, name in enumerate(sources)}
    digest = hashlib.sha256()
    candidates = []
    # A file under the survey folder is no source: its shortlist read fails loudly by the OS's kind.
    for position, folder in enumerate(sorted(survey.iterdir()), 1):
        source = sources.get(folder.name)
        if source is None:
            raise QueuesError(f"survey folder {position}: a source no registry names")

        data = (folder / SHORTLIST).read_bytes()
        digest.update(data)
        try:
            shortlist = validated(loaded_json(data), Shortlist)
        except (JsonLineError, RefusalError) as error:
            refuse(QueuesError(f"survey folder {position}, {SHORTLIST}: {error}"))

        tier = tier_of(source)
        picked: set[str] = set()
        for rank, pick in enumerate(shortlist.trajectory_candidates.picks, 1):
            # The staged row that was picked as this run, never the one sharing its source id:
            # two runs under one upstream, one staged, once gave the other's rank to it.
            meta = staged.metas.get((tier, source.name, pick.raw_session_sha256))
            if meta is None:
                raise QueuesError(
                    f"survey folder {position}, pick {rank}: no session row in the staged tier"
                )

            if meta.session_sha256 in picked:
                raise QueuesError(
                    f"survey folder {position}, pick {rank}: a session picked already"
                )

            vector = staged.vectors.get((tier, source.name, meta.session_sha256))
            if vector is None:
                raise QueuesError(
                    f"survey folder {position}, pick {rank}: no vector in the staged tier"
                )

            picked.add(meta.session_sha256)
            candidates.append(
                Candidate(
                    source.name,
                    order[source.name],
                    meta.session_sha256,
                    rank,
                    tier,
                    source.pillar,
                    meta.domain,
                    vector,
                )
            )

    return candidates, digest.hexdigest()


def traversal(survivors: Sequence[Candidate], shares: Mapping[str, int]) -> list[int]:
    """The farthest-first order over the survivors, sorted by place already, as indices.

    The first survivor comes first, then at each step the eligible one whose largest cosine to the
    chosen is smallest, a tie to the earlier; a source is eligible while under its share, and
    every survivor once each share is met.
    """

    if not survivors:
        return []

    vectors = unit_vectors([survivor.vector for survivor in survivors])
    room = dict(shares)
    nearest = np.full(len(survivors), -2.0)
    taken = [False] * len(survivors)
    order = []
    for _ in survivors:
        under = [
            i
            for i, s in enumerate(survivors)
            if not taken[i] and room.get(s.source, 0) > 0
        ]
        eligible = under or [i for i in range(len(survivors)) if not taken[i]]
        pick = (
            eligible[0] if not order else min(eligible, key=lambda i: (nearest[i], i))
        )

        taken[pick] = True
        order.append(pick)
        if room.get(survivors[pick].source, 0) > 0:
            room[survivors[pick].source] -= 1
        nearest = np.maximum(nearest, np.clip(vectors @ vectors[pick], -1.0, 1.0))

    return order


def queue_of(
    tier: TierName,
    pillar: Pillar,
    domain: Domain | None,
    quota: int,
    members: Sequence[Candidate],
    dropped: int,
    sources: Mapping[str, Source],
) -> Queue:
    """One bucket's queue under its contract: its members sorted by place, each source's share of the quota by the split, and the farthest-first order under the shares.

    Raises:
        QueuesError: a queue the contract refuses, by the bucket and the contract's words.
    """

    survivors = sorted(members, key=lambda candidate: candidate.place)
    pools: dict[str, int] = {}
    for survivor in survivors:
        pools[survivor.source] = pools.get(survivor.source, 0) + 1
    counts = split(
        quota, {name: Pool(sources[name].weight, size) for name, size in pools.items()}
    )
    order = traversal(survivors, counts)
    document = {
        "tier": tier,
        "pillar": pillar,
        "domain": domain,
        "quota": quota,
        "dropped": dropped,
        "shares": {
            name: {"weight": sources[name].weight, "chosen": counts[name]}
            for name in pools
        },
        "items": [
            {
                "source": survivors[i].source,
                "session_sha256": survivors[i].session_sha256,
                "rank": survivors[i].rank,
            }
            for i in order
        ],
    }

    try:
        return validated(document, Queue)
    except RefusalError as error:
        bucket = "/".join(part for part in (tier, pillar, domain) if part is not None)
        refuse(QueuesError(f"bucket {bucket}: {error}"))


def domain_quotas(
    quota: int, members: Iterable[Candidate], domain_weights: Mapping[Domain, float]
) -> dict[Domain, int]:
    """The private research quota over the five domains by their weights, a domain's pool its survivors, water-filled across them."""

    pools = dict.fromkeys(DOMAINS, 0)
    for member in members:
        if member.domain is not None:
            pools[member.domain] += 1

    return split(
        quota,
        {domain: Pool(domain_weights[domain], pools[domain]) for domain in DOMAINS},
    )


def queues_of(
    candidates: Sequence[Candidate],
    dropped: Dropped,
    sources: Mapping[str, Source],
    quotas: Mapping[tuple[TierName, Pillar], int],
    domain_weights: Mapping[Domain, float],
) -> tuple[list[Queue], list[LeftOut]]:
    """Every bucket's queue in the quotas' order, and every survivor no queue holds, listed with its reason.

    The candidates less the dropped are bucketed, each bucket split and ordered; the private
    research pillar gets one queue per domain under its share of the pillar's quota. A survivor
    whose tier and pillar no quota names, or a private research survivor whose row carries no
    domain, is listed and never dropped in silence.

    Raises:
        QueuesError: as queue_of raises.
    """

    survivors = [c for c in candidates if c.reference not in dropped.references]
    excluded: dict[tuple[TierName, Pillar, Domain | None], int] = {}
    for candidate in candidates:
        if candidate.reference in dropped.references:
            excluded[candidate.bucket] = excluded.get(candidate.bucket, 0) + 1

    left_out = []
    for survivor in survivors:
        if (survivor.tier, survivor.pillar) not in quotas:
            left_out.append(
                LeftOut(
                    source=survivor.source,
                    session_sha256=survivor.session_sha256,
                    reason="no quota",
                )
            )
        elif survivor.bucket == ("private", "research", None):
            left_out.append(
                LeftOut(
                    source=survivor.source,
                    session_sha256=survivor.session_sha256,
                    reason="no domain",
                )
            )

    queues = []
    for (tier, pillar), quota in quotas.items():
        members = [c for c in survivors if c.tier == tier and c.pillar == pillar]
        if tier == "private" and pillar == "research":
            by_domain = domain_quotas(quota, members, domain_weights)
            for domain in DOMAINS:
                bucket = (tier, pillar, domain)
                queues.append(
                    queue_of(
                        tier,
                        pillar,
                        domain,
                        by_domain[domain],
                        [c for c in members if c.domain == domain],
                        excluded.get(bucket, 0),
                        sources,
                    )
                )
            continue

        queues.append(
            queue_of(
                tier,
                pillar,
                None,
                quota,
                members,
                excluded.get((tier, pillar, None), 0),
                sources,
            )
        )

    return queues, left_out


def built(options: Options) -> Queues:
    """The queues artifact from the staging under its contract: the tiers read, the reports read, the candidates joined, every bucket queued.

    Raises:
        QueuesError: anything the readers or the contracts refuse, by position and kind.
    """

    staged = read_staged(options.tiers)
    dropped = read_reports(options.reports, staged.names)
    candidates, shortlist_hash = shortlisted(options.survey, options.sources, staged)
    queues, left_out = queues_of(
        candidates, dropped, options.sources, options.quotas, options.domain_weights
    )
    document = {
        "version": 1,
        "algorithm": ALGORITHM,
        "cap": float(CAP),
        "embedder": staged.embedder,
        "shortlist": shortlist_hash,
        "check_reports": dict(dropped.digests),
        "left_out": [item.model_dump() for item in left_out],
        "queues": [queue.model_dump() for queue in queues],
    }

    try:
        return validated(document, Queues)
    except RefusalError as error:
        refuse(QueuesError(f"queues: {error}"))


def same_file(path: Path, other: Path) -> bool:
    """Whether the two paths name one existing file by identity, its device and inode, through the house's stat: a hard link or a symbolic link to it says yes, a path that is not there says no.

    Every other stat refusal, a failing disk read or a stale handle among them, is no answer
    and stops the build by its errno's kind: absence alone is a difference.

    Raises:
        StatRefusedError: the system refused a stat for a reason other than absence.
    """

    first = found_at(path)
    if first is None:
        return False

    second = found_at(other)
    if second is None:
        return False

    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def inputs_of(options: Options) -> Iterator[tuple[Path, str]]:
    """Every file the build reads, each with the words a refusal names it by, the check reports first: then each tier's sessions tables and stores, then each survey folder's shortlist.

    Lazy, so the report is judged before any listing; a tier whose resolved name is no tier, or
    without a sources folder, is skipped here and refused by read_staged in its own words, and a
    survey path that is no folder by the shortlist read's.
    """

    for position, report in enumerate(options.reports, 1):
        yield report, f"names check report {position}"
    for position, tier in enumerate(options.tiers, 1):
        sources = tier / SOURCES_FOLDER
        if tier.resolve().name not in TIER_NAMES or not is_folder_at(sources):
            continue

        for folder in sorted(sources.iterdir()):
            yield folder / SESSIONS_FILE, f"names a sessions file of tier {position}"
            yield folder / EMBEDDINGS_FILE, f"names a store of tier {position}"

    if is_folder_at(options.survey):
        for folder in sorted(options.survey.iterdir()):
            yield folder / SHORTLIST, "names a shortlist file"


def out_refusal(options: Options) -> str | None:
    """Why --out may not be written, or None: it names an input the build reads by identity, a hard or symbolic link included, or it resolves under a staged tier or the survey folder.

    Said by kind and position, never by path; an --out that is not there yet is no input, a
    dangling link elsewhere included.
    """

    for path, words in inputs_of(options):
        if same_file(options.out, path):
            return f"--out: {words}"

    resolved = options.out.resolve()
    for position, tier in enumerate(options.tiers, 1):
        if resolved.is_relative_to(tier.resolve()):
            return f"--out: sits under tier {position}"

    if resolved.is_relative_to(options.survey.resolve()):
        return "--out: sits under the survey folder"

    return None


def written(options: Options) -> Queues:
    """The queues built and written at options.out as JSON, once --out is no input of the build.

    Raises:
        QueuesError: --out naming an input by identity or resolving under a root, before any build or write; then as built raises.
        OSError: the artifact cannot be written.
    """

    refusal = out_refusal(options)
    if refusal is not None:
        raise QueuesError(refusal)

    queues = built(options)
    options.out.write_text(queues.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return queues
