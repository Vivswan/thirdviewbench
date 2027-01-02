"""What a draft run reads before its first call and counts as it runs.

The sessions under the input counted and refused (Census); the door a staged pick passes; the
sessions selected and the estimate held to --max-calls (Started); and the tally the report
counts, kept by the writing thread (Tallied).
"""

import threading
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import assert_never

from thirdviewbench.arguments import placed_at
from thirdviewbench.contracts.audit import RefusedLog
from thirdviewbench.contracts.build import BuildRecord, Queue, Queued, TierFacts
from thirdviewbench.contracts.classify import Hold
from thirdviewbench.contracts.draft import DraftPrompts
from thirdviewbench.contracts.refusal import (
    known_place,
)
from thirdviewbench.contracts.root import SessionId
from thirdviewbench.contracts.survey.hub import HubCommit, Revision
from thirdviewbench.data.audit.call.parallel import Ended, Ramp, say
from thirdviewbench.data.audit.call.retry import Called, Held, Notice
from thirdviewbench.data.audit.call.tokens import Counter, counter_of
from thirdviewbench.data.audit.run import hold_line
from thirdviewbench.data.audit.walk.walk import Aside, Log, aside_line
from thirdviewbench.data.build.check.records import IdentityLines
from thirdviewbench.data.build.draft.candidates import (
    CandidatesWrite,
)
from thirdviewbench.data.build.draft.cost import (
    cost_lines,
    estimate,
    overheads_of,
    session_tokens_of,
)
from thirdviewbench.data.build.draft.input import (
    STAGING,
    UNREGISTERED,
    Intake,
    Picks,
    QueuesFile,
    Session,
    pick_sessions,
    queue_digest,
    read_picks,
    read_queues,
    sessions_in,
    staged_roots,
)
from thirdviewbench.data.build.draft.logs import set_logs
from thirdviewbench.data.build.draft.options import (
    DIRECTORY_SOURCE,
    ENCODE_THREADS,
    SCRUB_LIST,
    STORE_LINE,
    Options,
    SessionKey,
    UnfitKey,
    Version,
    key_of,
    settings_of,
    tier_facts_of,
)
from thirdviewbench.data.build.draft.pipeline import (
    Drafted,
    Outcome,
)
from thirdviewbench.data.build.draft.records import (
    BucketRecord,
    CapMove,
    Cost,
    DraftedSession,
    Dropped,
    DropReason,
    Failed,
    Identity,
    Needle,
    PickKind,
    PicksReport,
    PickTally,
    RampReport,
    RefusedSession,
    Report,
    Settings,
    StackedSession,
    Unmatched,
    identity,
    scorer_failures_of,
)
from thirdviewbench.data.build.draft.sidecar import SidecarWrite
from thirdviewbench.data.build.draft.stages import (
    Problem,
)
from thirdviewbench.data.build.draft.staging import (
    Staged,
    StagedSource,
    staged_input,
    staged_session,
    staged_sessions,
    tier_sources,
)
from thirdviewbench.data.build.draft.writer import (
    Done,
    Hit,
    Reader,
    RecordsWrite,
    existing,
    gate,
    gate_candidates,
    refuse_other_settings,
)
from thirdviewbench.data.build.text.boilerplate import Seen
from thirdviewbench.data.build.text.truncation import REFERENCE, truncated_messages
from thirdviewbench.data.survey.rules.rules import message_tokens
from thirdviewbench.data.survey.sources.records import Source, session_id
from thirdviewbench.data.survey.sources.registry import NAME as PUBLIC_REGISTRY
from thirdviewbench.data.survey.sources.registry import SOURCES
from thirdviewbench.data.survey.worker.scrub import Replacements, read_replacements
from thirdviewbench.readers.needles import (
    IDENTIFIER_KINDS,
    NEEDLES,
    Needles,
    read_needles,
)
from thirdviewbench.workers import (
    generated_current,
)


@dataclass
class Census:
    """What the first pass found under the input, by session key: the version that stands for each session, every version seen of it, the logs the worker refused, and the sessions the door refused.

    Of two versions of one session, two copies or a log grown between two reads, the one with more
    messages stands, since a later copy extends the earlier; equal, the first seen. Of two keys
    whose standing versions are one session by their messages, the first met stands. A
    refusal stands under the session's key, and under the picks input the pick's list beside
    it: a copy the door refused beside a copy that stands for the same pick is no refusal,
    two refused copies of one pick are one, and a run picked in both lists is counted on each
    side, as a line or a problem.

    Attributes:
        source: the input's one source, the logs' reader or the picks' source, which a refusal naming no source of its own is under; None under the staging input, whose refusals each name theirs.
        done: what the records file holds already, whose retained lines own their keys: a pick under a retained key that is not that line's own is a problem, whatever the walk's order.
        holding: whether the standing session itself is kept for the writing pass: under the picks input, whose source is read once; the logs are read again and none is kept.
        versions: per session key, the version that stands.
        kept: per session key, the standing session itself in the walk's order, under holding alone.
        seen: per session key, the session ids of every version the walk met.
        refused: the logs the sessions worker refused.
        unfit: per session key, and per pick under the picks input, with no version standing for it, why the door refused it.
    """

    source: str | None = None
    done: Done = field(default_factory=lambda: Done(frozenset(), frozenset(), 0, 0))
    holding: bool = False
    versions: dict[SessionKey, Version] = field(default_factory=dict)
    kept: dict[SessionKey, Session] = field(default_factory=dict)
    seen: dict[SessionKey, set[str]] = field(default_factory=dict)
    refused: list[RefusedLog] = field(default_factory=list)
    unfit: dict[UnfitKey, RefusedSession] = field(default_factory=dict)

    def key_for(self, refused: RefusedSession) -> UnfitKey:
        """The key the refusal stands under: its own source, or the input's one source, and its source id, each as given and never as written, since the census reconciles the copies of a session by their text; then the pick's run id and list.

        Raises:
            ValueError: a refusal naming no source under an input of many, which no door writes.
        """

        source = self.source if refused.source is None else refused.source.given
        if source is None:
            raise ValueError(
                "a refusal under an input of many sources names its source"
            )

        return (
            (source, refused.source_id.given),
            refused.raw_session_sha256,
            refused.pick,
        )

    def retained(self, key: SessionKey, version: Version) -> bool:
        """Whether a retained line of another pick owns the key: the records file holds a line under it whose pick's identity is not this version's."""

        return key in self.done.keys and version.identity not in self.done.settled

    def named(self, key: SessionKey) -> Identity | None:
        """The source a refusal the census writes names: the key's, through identity(), under an input of many; None under an input of one, whose lines name none."""

        return identity(key[0], self.done.needles) if self.source is None else None

    def met(self, session: Session) -> None:
        """Take one session the walk met: a longer version stands in place of a shorter, and a refusal of another copy of it stands no more.

        Under the picks input a second run under a key that stands, or under a key a retained
        line of another pick owns, is a problem, never a second standing session: the writer keys
        a session by its source and source id and refuses a second line under one, so the
        retained line's pick keeps its key whatever order the walk meets the picks in.
        """

        key = key_of(session)
        version = Version(
            session.id,
            session.tokens,
            len(session.run.messages),
            session.drafted,
            None if session.picked is None else session.picked.identity,
            None if session.picked is None else session.picked.kind,
            session.log,
            oversize=session.oversize,
        )
        self.seen.setdefault(key, set()).add(session.id)
        standing = self.versions.get(key)
        taken = standing is not None and standing.session != version.session
        if version.pick is not None and (taken or self.retained(key, version)):
            self.unfit[version.key(key)] = RefusedSession(
                source_id=identity(key[1], self.done.needles),
                source=self.named(key),
                reason="another pick stands under the same source id in its source",
                raw_session_sha256=version.session,
                pick=version.pick,
            )
            return

        self.unfit.pop(version.key(key), None)
        if standing is None or version.messages > standing.messages:
            self.versions[key] = version
            if self.holding:
                # Popped first, so a longer version takes the place the walk met it at, where the second pass hands it out.
                self.kept.pop(key, None)
                self.kept[key] = session

    def refuse(self, refused: RefusedSession) -> None:
        """Take one session the door refused: listed once per pick, and not at all beside a copy that stands for the same pick."""

        key = self.key_for(refused)
        standing = self.versions.get(key[0])
        if standing is None or standing.key(key[0]) != key:
            self.unfit.setdefault(key, refused)

    def refuse_duplicates(self) -> None:
        """Refuse every key whose standing version hashes as an earlier key's does, one log copied under another id, the earlier key unsaid: the writer keys a trajectory by the hash, as the done check reads a written hash under any id."""

        standing: dict[str, SessionKey] = {}
        for key, version in list(self.versions.items()):
            first = standing.setdefault(version.session, key)
            if first == key:
                continue

            del self.versions[key]
            self.kept.pop(key, None)
            self.unfit[version.key(key)] = RefusedSession(
                source_id=identity(key[1], self.done.needles),
                source=self.named(key),
                reason="the same messages as an earlier session, which stands for it",
                raw_session_sha256=None if version.pick is None else version.session,
                pick=version.pick,
            )

    def standing(self) -> dict[SessionId, SessionKey]:
        """Per session id, the session key whose standing version hashes to it: the key a queue's item is matched to a session by."""

        return {version.session: key for key, version in self.versions.items()}


@dataclass
class Tallied:
    """What the run wrote, let go, saw and waited out so far, kept by the one thread that writes the records file; the calls paid are the ledger's.

    Attributes:
        tier: the tier facts every written record carries.
        needles: the entries read from the run's needle file, which no written record may carry; None without a file.
        kept: the sessions written with a trajectory, by source id, in order.
        stacked: the picks written as session lines with no trajectory and no call, the haystack picks and under --sessions-only every pick, by source id, in order.
        dropped: the sessions dropped, counted per source, by name or by its sha256 when a needle is met in it, and per reason; the sidecar is the list.
        failed: the sessions a call ended, in order.
        refused: the logs the second walk found refused, beyond the first walk's.
        holds: the budget holds the run paused on, in order.
        problems: by name, what a model did short of a failure, counted as each is seen.
    """

    tier: TierFacts
    needles: Needles | None = None
    kept: list[Identity] = field(default_factory=list)
    stacked: list[Identity] = field(default_factory=list)
    dropped: dict[Identity, dict[DropReason, int]] = field(default_factory=dict)
    failed: list[Failed] = field(default_factory=list)
    refused: list[RefusedLog] = field(default_factory=list)
    holds: list[Hold] = field(default_factory=list)
    problems: dict[str, int] = field(default_factory=dict)
    ended: set[SessionKey] = field(default_factory=set)

    def record_of(self, outcome: Drafted) -> BuildRecord | None:
        """The writer's record a kept or a stacked session writes, None for a drop or a failure."""

        match outcome.result:
            case DraftedSession() | StackedSession() as ended:
                return ended.build_record(self.tier)

        return None

    def needled(self, session: Session, outcome: Drafted, hit: Hit) -> Drafted:
        """The session's end once the gate refused its record or a line of its candidates: dropped for a needle, under its derived identity, the needle named by kind and id with the place it was met.

        No candidate is kept, so nothing of the text or the identity reaches any line.
        """

        dropped = Dropped(
            source=identity(session.source.name, self.needles),
            source_id=identity(session.run.source_id, self.needles),
            session_sha256=session.id,
            drop=Needle(kind=hit.kind, id=hit.id, place=hit.place),
        )

        return replace(outcome, result=dropped, candidates=[])

    def drop_of(self, outcome: Drafted, item: Queued | None) -> Dropped | None:
        """The sidecar's line for a dropped session, None for every other end: under the queues door the drop carries the item's identity, the queued source beside the session id."""

        match outcome.result:
            case Dropped() as dropped if item is not None:
                source = identity(item.source, self.needles)
                return dropped.model_copy(update={"source": source})
            case Dropped() as dropped:
                return dropped

        return None

    def noted(self, session: Session, outcome: Drafted) -> None:
        """A session's end counted and said, once its line, its candidates and its sidecar line are written: kept, stacked, dropped or failed."""

        match outcome.result:
            case DraftedSession() as line:
                self.kept.append(identity(line.run.source_id, self.needles))
                self.ended.add(key_of(session))
                say(
                    f"session {session.id}: kept, {len(line.trajectory.queries)} queries, "
                    f"{sum(len(q.facts) for q in line.trajectory.queries)} facts"
                )
            case StackedSession() as stacked:
                self.stacked.append(identity(stacked.run.source_id, self.needles))
                self.ended.add(key_of(session))
                say(f"session {session.id}: stacked, no call")
            case Dropped() as dropped:
                self.ended.add(key_of(session))
                say(f"session {session.id}: dropped, {dropped.drop.words}")
            case Failed() as failed:
                self.failed.append(failed)
                self.ended.add(key_of(session))
                say(f"session {session.id}: failed, {failed.error}")

    def take(
        self,
        session: Session,
        outcome: Outcome | Ended,
        sink: RecordsWrite,
        candidates: CandidatesWrite,
        drops: SidecarWrite,
        item: Queued | None = None,
    ) -> Outcome | Ended:
        """Gate a kept session's record, write its candidates, then a dropped session's sidecar line, then its records line, made durable last, and count and say its end; count a problem seen, keep and say a hold once, say a notice.

        The one place a session's end is taken, so every end without a kept line that is a drop
        is one sidecar line, counted per source and reason, and a failed session is listed in
        the report alone. The needle gate runs before the append under every door, over the
        record and over every candidate line the log would take: a session whose record or
        candidate carries a needle of the run's file is dropped for a needle, its candidates
        left unwritten, and nothing of the hit reaches any line; every identity a line carries
        passed identity() at its record's making, so a needle that is a session's identity
        reaches neither. The order is the rule: the
        candidates first, so no records line ever stands, visible to the resume, whose
        candidates the log lacks (a candidates write the system refuses ends the run before the
        line, and a rerun appends another attempt); the sidecar line next; the records line
        last, synced and, at the first session's end, the part moved into the records file's
        place, so a kill after this step loses nothing of the session. A new sink added to a
        session's end goes before the records line, by this order.

        Returns:
            The end as taken, the gate's drop in place of a record it refused, which the queues
            door's cursor counts; an interim outcome or an Ended as it came.
        """

        if isinstance(outcome, Drafted):
            record = self.record_of(outcome)
            gated = None if record is None else gate(record, self.needles)
            if isinstance(gated, Hit):
                outcome = self.needled(session, outcome, gated)
                gated = None
            hit = gate_candidates(outcome.candidates, self.needles)
            if hit is not None:
                outcome = self.needled(session, outcome, hit)
                gated = None
            try:
                candidates.write(
                    "".join(
                        candidate.model_dump_json() + "\n"
                        for candidate in outcome.candidates
                    )
                )
                dropped = self.drop_of(outcome, item)
                if dropped is not None:
                    drops.dropped(dropped)
                    reasons = self.dropped.setdefault(dropped.source, {})
                    reasons[dropped.drop.reason] = (
                        reasons.get(dropped.drop.reason, 0) + 1
                    )
                if gated is not None:
                    sink.write(gated)
                    sink.ended()
            except BaseException:
                # A write of this end failed: before the first end the part is discarded, so a resume that drops lines leaves the file as it was.
                sink.broke()
                raise
            self.noted(session, outcome)
            return outcome

        match outcome:
            case Problem(name=name):
                self.problems[name] = self.problems.get(name, 0) + 1
            case Held(hold=hold, left=left):
                self.holds.append(hold)
                say(hold_line(hold, left))
            case Notice():
                say(outcome.said)
            case Called() | Ended():
                pass

        return outcome

    def aside(self, aside: Aside, listed: Sequence[RefusedLog]) -> None:
        """Say what the second walk handed back, and keep a log refused that the first walk did not list."""

        say(aside_line(aside))
        if isinstance(aside, RefusedLog) and aside not in [*listed, *self.refused]:
            self.refused.append(aside)


@dataclass(frozen=True)
class Pull:
    """One queued item a cursor may pull: its session's key, its source's name and its source id, and the staged session it is read from, None for a personal session read again from its log under the input."""

    key: SessionKey
    staged: Staged | None
    item: Queued


@dataclass
class Cursor:
    """One bucket's queue under consumption, from where an earlier run left it: the items that run ended skipped with the kept counted, the unmatched set aside before any call, and the rest pulled in queue order while the quota has room.

    The quota has room while the kept count and the items in flight together are under it, so
    every item in flight may keep and the kept never pass the quota: nothing is drafted past it.

    Attributes:
        queue: the bucket's queue as the artifact names it.
        digest: the sha256 over the queue's session ids in order.
        kept_before: the items an earlier run kept, each by its source and session id, the queue's own identity of an item.
        done: the items an earlier run ended, kept or dropped.
        unmatched: the items no session under the input hashes to.
        pending: the items left to pull, in queue order, each with the door it is read through.
        pulled: the items this run pulled off pending.
        in_flight: the items pulled whose session has not ended.
        kept: this run's kept items, each by its source and session id, in the order they ended.
        dropped: this run's drops, counted per reason; the sidecar lists them.
        failed: this run's failures, in the order they ended.
        refused: the items refused when read again, in order.
    """

    queue: Queue
    digest: str
    kept_before: frozenset[tuple[str, str]]
    done: int
    unmatched: list[Unmatched]
    pending: list[Pull]
    pulled: int = 0
    in_flight: int = 0
    kept: list[tuple[str, str]] = field(default_factory=list)
    dropped: dict[DropReason, int] = field(default_factory=dict)
    failed: list[Failed] = field(default_factory=list)
    refused: list[RefusedSession] = field(default_factory=list)

    @property
    def kept_count(self) -> int:
        """The bucket's kept over every run."""

        return len(self.kept_before) + len(self.kept)

    @property
    def room(self) -> bool:
        """Whether the cursor pulls another item now: an item is left, and the quota has room past the kept and the items in flight."""

        return (
            self.pulled < len(self.pending)
            and self.kept_count + self.in_flight < self.queue.quota
        )

    def pull(self) -> Pull:
        """The next item, in flight from now until its session ends."""

        item = self.pending[self.pulled]
        self.pulled += 1
        self.in_flight += 1

        return item

    def base_path(self) -> list[Pull]:
        """The items this run drafts when none drops: the first pending ones, up to the quota's room."""

        room = max(0, self.queue.quota - self.kept_count)

        return list(self.pending[:room])

    def took(
        self, result: DraftedSession | Dropped | Failed | RefusedSession, item: Queued
    ) -> None:
        """Keep a pulled item's end: kept under the item's own identity, its source and session id, dropped, failed, or refused when read again."""

        match result:
            case DraftedSession():
                self.kept.append((item.source, item.session_sha256))
            case Dropped():
                reason = result.drop.reason
                self.dropped[reason] = self.dropped.get(reason, 0) + 1
            case Failed():
                self.failed.append(result)
            case RefusedSession():
                self.refused.append(result)
            case _:
                assert_never(result)

    def settled(self) -> None:
        """Free a pulled item's slot once its session's thread is over, so the next item may be pulled."""

        self.in_flight -= 1

    def record(self) -> BucketRecord:
        """The bucket's record: the queue by its hash and length, the kept over every run in queue order, this run's ends, the stop position and the shortfall once the queue ran out."""

        kept = {*self.kept_before, *self.kept}
        spent = self.pulled >= len(self.pending) and self.in_flight == 0

        return BucketRecord(
            id=self.queue.id,
            quota=self.queue.quota,
            queue_hash=self.digest,
            length=len(self.queue.items),
            done=self.done,
            kept=[
                item.session_sha256
                for item in self.queue.items
                if (item.source, item.session_sha256) in kept
            ],
            dropped=dict(self.dropped),
            failed=list(self.failed),
            refused=list(self.refused),
            unmatched=list(self.unmatched),
            position=self.done + len(self.unmatched) + self.pulled,
            shortfall=max(0, self.queue.quota - self.kept_count) if spent else 0,
        )


def ramp_report(ramp: Ramp) -> RampReport:
    """Where the ramp went, as the report records it: the calls over every window, the open one included."""

    return RampReport(
        start=ramp.start,
        floor=ramp.floor,
        ceiling=ramp.ceiling,
        end=ramp.width,
        peak=ramp.peak,
        windows=ramp.windows,
        halved=ramp.halved,
        at_floor=ramp.at_floor,
        calls=ramp.calls + ramp.window.calls,
        pressed=ramp.pressed + ramp.window.pressed,
        cap_changes=[
            CapMove(window=move.window, before=move.before, after=move.after)
            for move in ramp.cap_changes
        ],
    )


@dataclass(frozen=True)
class Door:
    """Which door the input comes through: the picks when the input is a survey's, None for the session logs, and the picks the records file holds a line of already.

    A settled pick is one by its provenance record's hash, which the picks door settles without
    a problem when its rows are gone. The needles are the run's file, which every refusal a door
    hands back names its identities through.
    """

    picks: Picks | None
    settled: frozenset[str]
    queues: QueuesFile | None = None
    tiers: Mapping[str, Mapping[str, StagedSource]] = field(default_factory=dict)
    logs: Sequence[Log] = ()
    needles: Needles | None = None


@dataclass(frozen=True)
class Started:
    """What every run reads before its first call: the settings, the words it drafts under, and the rest of what one run holds before its first call.

    It holds the settings, the words it drafts under, the scrub list, the counter, what the
    records file holds, the door with the picks when the input is a survey's, the census, and
    the sessions selected with the estimate said.
    """

    settings: Settings
    prompts: DraftPrompts
    scrub: Replacements
    counter: Counter
    done: Done
    door: Door
    census: Census
    selected: list[SessionKey]
    estimate: Cost
    cursors: tuple[Cursor, ...] = ()

    @property
    def staged_sessions(self) -> int:
        """The staged sessions the queues name under the input: every matched item of a public or private bucket, ended before or waiting, which no census of the logs counts."""

        return sum(
            cursor.done + len(cursor.pending)
            for cursor in self.cursors
            if cursor.queue.tier != "personal"
        )

    @property
    def staged_done(self) -> int:
        """The staged sessions an earlier run ended, by the public and private buckets' cursors."""

        return sum(
            cursor.done for cursor in self.cursors if cursor.queue.tier != "personal"
        )

    @property
    def picks(self) -> Picks | None:
        """The picks when the input is a survey's, None under the logs input."""

        return self.door.picks

    def tally(self, picks: Picks, kind: PickKind, lines: int | None) -> PickTally:
        """One list's figures: its picks, the lines of its kind in the file after the run, None when the file could not be read back, and the picks of it the door refused."""

        problems = sum(1 for r in self.census.unfit.values() if r.pick == kind)

        return PickTally(picks=picks.count(kind), lines=lines, problems=problems)

    def picks_report(
        self, lines: tuple[int, int] | None, unread: str | None
    ) -> PicksReport | None:
        """The picks report over the run so far, None under the logs input: the lines per list are `lines`, read back from the records file on disk, never from what the run meant to write.

        `lines` is None with `unread`, the kind of the failure, when the file could not be read
        back.
        """

        picks = self.picks
        if picks is None:
            return None

        trajectories, haystack = lines if lines is not None else (None, None)

        return PicksReport(
            trajectories=self.tally(picks, "trajectory", trajectories),
            haystack=self.tally(picks, "haystack", haystack),
            caps=picks.caps,
            sessions_only=picks.sessions_only,
            redone=self.done.redone,
            unread=unread,
        )

    def unreached(
        self, tallied: Tallied, changed: dict[SessionKey, str]
    ) -> list[RefusedSession]:
        """The selected sessions that reached no end, each refused by its id: changed since the census, both hashes in their fields, or not found again."""

        refused = []
        for key in self.selected:
            if key in tallied.ended:
                continue

            source = self.census.named(key)
            source_id = identity(key[1], self.done.needles)
            if key in changed:
                refused.append(
                    RefusedSession(
                        source_id=source_id,
                        source=source,
                        reason="changed since the census",
                        before=self.census.versions[key].session,
                        after=changed[key],
                    )
                )
                continue

            refused.append(
                RefusedSession(
                    source_id=source_id,
                    source=source,
                    reason="not found again after the census",
                )
            )

        return refused

    def report(
        self,
        tallied: Tallied,
        measured: Cost,
        seconds: float,
        lines: tuple[int, int] | None,
        refused_sessions: Sequence[RefusedSession] = (),
        interrupted: bool = False,
        unread: str | None = None,
        ramp: Ramp | None = None,
    ) -> Report:
        """The report over the run so far, its lines per list `lines` as the records file holds them on disk, or None with `unread`, the kind of the failure that kept the run from reading the file back, and where `ramp` went when sessions flew.

        Every identity the report names passed identity() at its record's making.
        """

        done = {
            key
            for key, version in self.census.versions.items()
            if self.done.holds(key, version)
        }

        return Report(
            settings=self.settings,
            logs=len(self.door.logs),
            sessions=len(self.census.versions) + self.staged_sessions,
            done=len(done) + self.staged_done,
            selected=[identity(key[1], tallied.needles) for key in self.selected],
            kept=list(tallied.kept),
            stacked=list(tallied.stacked),
            dropped={
                source: dict(reasons) for source, reasons in tallied.dropped.items()
            },
            failed=list(tallied.failed),
            scorer_failures=scorer_failures_of(tallied.failed),
            refused=[*self.census.refused, *tallied.refused],
            refused_sessions=[
                *refused_sessions,
                *(refused for cursor in self.cursors for refused in cursor.refused),
            ],
            unfit=list(self.census.unfit.values()),
            buckets=[cursor.record() for cursor in self.cursors],
            problems=dict(tallied.problems),
            estimate=self.estimate,
            measured=measured,
            holds=list(tallied.holds),
            ramp=None if ramp is None else ramp_report(ramp),
            seconds=seconds,
            interrupted=interrupted,
            picks=self.picks_report(lines, unread),
        )


def within_budget(session: Session, options: Options, counter: Counter) -> Session:
    """The session with its stored form under the reference cut the build keeps, the messages as the models read them through the boilerplate strip and under the run's own cut, and its budget verdict.

    The stored form is the run's messages under the reference cut, what the record holds and
    root build stores, so a staged cut stays as stored and, under the logs door, the id is the
    hash of that form; the flags never shape it. The door stripped the stored form first, stored
    cuts included, into `seen`; the flags' cut comes after it here, over that stripped form, so
    no cut can split a scope the strip would then miss, and the count stays the door's. The
    session as it came when no output was over the reference cut, no cut moved a message and no
    other message counts more than the flags' threshold; else its tokens counted again over the
    messages as read, and oversize when a message the cut never touches, a human, assistant or
    system message, still counts more than the threshold, so it ends dropped before any call.
    """

    truncation = options.truncation
    messages = truncated_messages(session.run.messages, REFERENCE, options.tokenizer)
    cut = any(
        after is not before
        for after, before in zip(messages, session.run.messages, strict=True)
    )
    read = truncated_messages(session.seen.turns, truncation, options.tokenizer)
    recut = any(
        after is not before
        for after, before in zip(read, session.seen.turns, strict=True)
    )
    changed = cut or recut
    counts = message_tokens(read, counter) if changed else None
    tokens = session.tokens if counts is None else sum(counts)

    oversize = False
    if tokens > truncation.threshold:
        counts = message_tokens(read, counter) if counts is None else counts
        oversize = any(
            count > truncation.threshold
            for count, message in zip(counts, read, strict=True)
            if message.kind != "tool_result"
        )

    if not changed and not oversize:
        return session

    if not changed:
        return replace(session, oversize=True)

    run = session.run.model_copy(update={"messages": messages}) if cut else session.run
    # The logs door names a session by its messages as stored, the hash root build and the resume read off the record; a pick keeps the survey's run id and a staged session the tier's.
    walked = session.picked is None and session.log is not None
    name = session_id(messages) if walked and cut else session.id

    return replace(
        session,
        id=name,
        run=run,
        tokens=tokens,
        seen=Seen(read, session.seen.lines),
        oversize=oversize,
    )


def budgeted(
    handed: Iterator[Session | Aside | RefusedSession],
    options: Options,
    counter: Counter,
) -> Iterator[Session | Aside | RefusedSession]:
    """Every session a door hands out under the run's cut, whatever the door; what else the door hands back passes as it came."""

    for item in handed:
        if isinstance(item, Session):
            yield within_budget(item, options, counter)
        else:
            yield item


def sessions_of(
    options: Options,
    scrub: Replacements,
    counter: Counter,
    stop: threading.Event,
    door: Door,
) -> Iterator[Session | Aside | RefusedSession]:
    """The door the pipeline takes its input through: a survey's picks re-read from their source when the input is one, else the paths under the adapter --log-format names.

    The paths are session logs read through the sessions worker, or staged tiers read
    in-process under an adapter no worker reads. A pick whose line the records file holds
    already is no problem when its row is gone.
    """

    return budgeted(opened(options, scrub, counter, stop, door), options, counter)


def opened(
    options: Options,
    scrub: Replacements,
    counter: Counter,
    stop: threading.Event,
    door: Door,
) -> Iterator[Session | Aside | RefusedSession]:
    """The door's own sessions, before the budget: the picks re-read from their source, the staged tiers under the paths, or the set's logs through the sessions worker."""

    if door.picks is not None:
        return pick_sessions(
            door.picks,
            options.retry,
            scrub,
            counter,
            door.settled,
            options.workers,
            door.needles,
        )

    if options.reading is not None and not options.reading.adapter.worker:
        return staged_sessions(options.paths, counter, door.needles)

    return sessions_in(
        door.logs,
        options.scripts.sessions,
        options.logs(),
        options.retry,
        options.clock,
        stop,
        Intake(scrub, counter, door.needles),
    )


def one_source(options: Options, door: Door) -> str | None:
    """The input's one source, which every refusal of the logs and picks doors is under: --source as given, or the picks' source; None under the staging input, whose refusals each name theirs."""

    if door.picks is not None:
        return door.picks.named.name

    if options.reading is not None and options.reading.adapter.worker:
        return options.source

    return None


def census_of(
    options: Options, scrub: Replacements, counter: Counter, door: Door, done: Done
) -> Census:
    """The first pass over the input, sending nothing: every session by its key with the version that stands, one id per session by its messages, and under the picks input the standing sessions themselves, since their source is read once.

    A log refused is said and kept, a notice said, and the sessions the door refused are said
    once the pass is whole, each once by its place among them and its reason; the ids are the
    report's.
    """

    census = Census(one_source(options, door), done, holding=door.picks is not None)
    if door.queues is not None and not options.walks_logs:
        return census

    for handed in sessions_of(options, scrub, counter, threading.Event(), door):
        if isinstance(handed, Session):
            census.met(handed)
        elif isinstance(handed, RefusedSession):
            census.refuse(handed)
        else:
            say(aside_line(handed))
            if isinstance(handed, RefusedLog):
                census.refused.append(handed)

    census.refuse_duplicates()
    count = len(census.unfit)
    for position, refused in enumerate(census.unfit.values(), 1):
        say(f"session refused, {position} of {count}: {refused.reason}")

    return census


def chosen(
    options: Options,
    census: Census,
    selected: Sequence[SessionKey],
    changed: dict[SessionKey, str],
    scrub: Replacements,
    counter: Counter,
    stop: threading.Event,
    door: Door,
) -> Generator[Session | Aside]:
    """The second pass: each selected session once, in walk order, in the version the census chose.

    Under the picks input the census holds the standing sessions from its one read of the source,
    and nothing changed since; the logs are read again, where a version the census never saw is
    a change since, noted in `changed` by session key, a shorter copy the census saw passes in
    silence, and a log refused and a notice are handed on.
    """

    wanted = {key: census.versions[key].session for key in selected}
    if census.holding:
        for key, session in census.kept.items():
            if key in wanted:
                yield session
        return

    handed_out: set[SessionKey] = set()
    for handed in sessions_of(options, scrub, counter, stop, door):
        if isinstance(handed, RefusedSession):
            continue

        if not isinstance(handed, Session):
            yield handed
            continue

        key = key_of(handed)
        if key not in wanted or key in handed_out:
            continue

        if handed.id == wanted[key]:
            handed_out.add(key)
            yield handed
        elif handed.id not in census.seen[key]:
            changed[key] = handed.id


def revision_words(revision: Revision) -> str:
    """The revision as the plan says it: the commit, a figure, or files on disk."""

    if isinstance(revision, HubCommit):
        return f"commit {revision.commit}"

    return "files on disk"


def source_words(source: Source) -> str:
    """The words for a source outside the public registry: one a --sources-dir registry loaded, named by its origin and never by its name, else an unregistered one."""

    origin = source.origin
    if origin is not None and origin.registry != PUBLIC_REGISTRY:
        return DIRECTORY_SOURCE

    return UNREGISTERED


def plan_line(picks: Picks, census: Census, needles: Needles | None) -> str:
    """The plan's own line before the estimate: the source by its registry name through identity(), the revision, the picks of each list, and the picks the door refused."""

    source = known_place(picks.source.name, SOURCES, source_words(picks.source))
    source = identity(source, needles)
    refused = sum(1 for r in census.unfit.values() if r.pick is not None)
    fate = "to write without a trajectory" if picks.sessions_only else "to draft"

    return (
        f"plan: source {source}, revision {revision_words(picks.revision)}, "
        f"{picks.count('trajectory')} trajectory pick(s) {fate}, "
        f"{picks.count('haystack')} haystack pick(s) to write, "
        f"{refused} pick(s) refused at the door"
    )


def within_cap(cost: Cost, max_calls: int | None, dry_run: bool) -> None:
    """Hold the estimate to --max-calls before any call: a plan past the cap is refused with the calls and the cap, a dry run says the same and goes on.

    Raises:
        ValueError: the estimate's calls exceed the cap, under a run.
    """

    calls = sum(model.calls for model in cost.models.values())
    if max_calls is None or calls <= max_calls:
        return

    if not dry_run:
        raise ValueError(f"the plan's {calls} calls exceed --max-calls {max_calls}")

    say(f"plan: {calls} calls exceed --max-calls {max_calls}, which a run refuses")


def cursor_of(
    queue: Queue, done: Done, standing: dict[SessionId, SessionKey]
) -> Cursor:
    """The bucket's cursor at the run's start: the items earlier runs ended skipped, the unmatched set aside, and the rest waiting in queue order by the source id of their standing session.

    An item whose session a line of the records file holds is skipped with the kept counted; one
    the sidecar lists as dropped is skipped uncounted. The queue names a session by the id its
    messages hash to, so a record credits the one item with that id, whichever source id the
    record names and whichever copy the walk met first.
    """

    kept_before: set[tuple[str, str]] = set()
    pending: list[Pull] = []
    unmatched: list[Unmatched] = []
    ended = 0
    for item in queue.items:
        queued = (item.source, item.session_sha256)
        if queued in done.items:
            kept_before.add(queued)
            ended += 1
            continue

        if done.lists_dropped(item.source, item.session_sha256):
            ended += 1
            continue

        key = standing.get(item.session_sha256)
        if key is None or key[0] != item.source:
            source = identity(item.source, done.needles)
            unmatched.append(
                Unmatched(source=source, session_sha256=item.session_sha256)
            )
            continue

        pending.append(Pull(key, None, item))

    return Cursor(
        queue, queue_digest(queue), frozenset(kept_before), ended, unmatched, pending
    )


def staged_cursor_of(
    queue: Queue, done: Done, sources: Mapping[str, StagedSource]
) -> Cursor:
    """The bucket's cursor over a staged tier: the items earlier runs ended skipped, the ones with no row under their source set aside unmatched, and the rest waiting in queue order.

    Each pending item is read from its stored row through the staging door's own reader, at
    the estimate when it is selected and again at its pull.

    An item is known by one identity throughout, the queue's own: its source and session id, which
    the record keeps as its source and trajectory id and the sidecar as its source, through
    identity(), and session. One a record holds is skipped with the kept counted, one the sidecar
    lists is skipped uncounted, each before the staging is consulted, so an item kept and gone from
    the staging since stays credited.
    """

    kept_before: set[tuple[str, str]] = set()
    pending: list[Pull] = []
    unmatched: list[Unmatched] = []
    ended = 0
    for item in queue.items:
        # The item's identity is the queue's, its source and session id, as the record and the sidecar keep it: a kept or dropped item is credited before the staging is consulted.
        queued = (item.source, item.session_sha256)
        if queued in done.items:
            kept_before.add(queued)
            ended += 1
            continue

        if done.lists_dropped(item.source, item.session_sha256):
            ended += 1
            continue

        source = sources.get(item.source)
        found = None if source is None else source.rows.get(item.session_sha256)
        if source is None or found is None:
            source = identity(item.source, done.needles)
            unmatched.append(
                Unmatched(source=source, session_sha256=item.session_sha256)
            )
            continue

        staged = Staged(source, found)
        pending.append(Pull(staged.key, staged, item))

    return Cursor(
        queue, queue_digest(queue), frozenset(kept_before), ended, unmatched, pending
    )


def estimated_tokens(
    pulls: Sequence[Pull], census: Census, options: Options, counter: Counter
) -> list[int]:
    """The tokens of the selected items the run would draft, for the estimate, each under the run's cut: a personal item's as its standing version counts them, a staged item's read now from its stored row, which its pull reads again.

    An item over the budget, which ends dropped before any call, counts none; a staged item
    its read refuses counts none either, its refusal the pull's to say.
    """

    tokens = []
    for pull in pulls:
        if pull.staged is None:
            version = census.versions[pull.key]
            if not version.oversize:
                tokens.append(version.tokens)
            continue

        read = staged_session(pull.staged, counter, census.done.needles)
        if isinstance(read, Session):
            read = within_budget(read, options, counter)
            if not read.oversize:
                tokens.append(read.tokens)

    return tokens


def selected_of(cursors: Sequence[Cursor], limit: int | None) -> list[Pull]:
    """The items the run drafts when none drops: every bucket's base path in the artifact's order, capped by --limit."""

    selected = [pull for cursor in cursors for pull in cursor.base_path()]

    return selected[:limit]


def cursors_of(
    queues: QueuesFile,
    done: Done,
    census: Census,
    tiers: Mapping[str, Mapping[str, StagedSource]],
) -> list[Cursor]:
    """Every bucket's cursor in the artifact's order: a personal bucket's over the census of the logs, another tier's over its staged tier.

    Raises:
        ValueError: a public or private queue with items whose tier has no --staging root, by the queue's position; an empty bucket needs none.
    """

    standing = census.standing()
    cursors = []
    for position, queue in enumerate(queues.queues.queues, 1):
        if not queue.items:
            # An empty bucket, a tier the producer had no staging for, needs no root: nothing to pull.
            cursors.append(Cursor(queue, queue_digest(queue), frozenset(), 0, [], []))
            continue

        if queue.tier == "personal":
            cursors.append(cursor_of(queue, done, standing))
            continue

        sources = tiers.get(queue.tier)
        if sources is None:
            raise ValueError(
                f"queue {position}: no {STAGING} root is given for its tier"
            )

        cursors.append(staged_cursor_of(queue, done, sources))

    return cursors


@dataclass(frozen=True)
class Prepared:
    """What a run has before the records file is read: the picks when the input is a survey's, the settings, held already to the report beside the file, and the needle file read once.

    That one reading is where both the settings' hash and the gate's entries come from.
    """

    picks: Picks | None
    settings: Settings
    queues: QueuesFile | None = None
    needles: Needles | None = None


def prepared(options: Options, dry_run: bool) -> Prepared:
    """Everything before the records file is read: generated/ current, the picks read whole under the picks input, the settings made and held to the report beside the file.

    Raises:
        StaleGeneratedError: a schema module under generated/ is missing or behind the contracts.
        ValueError: a patterns file or a scrub list under the staging input, the report beside the records file missing or naming other settings, a picks file outside its contract, or a needle file line that is no entry, by number and kind.
        OSError: the report, a picks file or the needle file cannot be read.
    """

    generated_current()
    if options.reading is not None and not options.reading.adapter.worker:
        staged_input(options.reading, options.scrub_list)
    picks = None if options.picks is None else read_picks(options.picks)
    queues = None if options.queues is None else read_queues(options.queues)
    needles = None
    if options.needles is not None:
        kinds = (
            IDENTIFIER_KINDS if options.needle_kinds is None else options.needle_kinds
        )
        with placed_at(NEEDLES):
            needles = read_needles(options.needles, kinds)
    settings = settings_of(options, dry_run, picks, queues, needles)
    refuse_other_settings(options.out, settings)

    return Prepared(picks, settings, queues, needles)


def one_source_of(options: Options) -> str | None:
    """The one source every record of the file is under, --source as given, under the plain logs input alone.

    None where a file holds many sources by design, the queues door's staged tiers among them,
    and under the picks input, whose source is the survey's.
    """

    if options.walks_logs and options.queues is None:
        return options.source

    return None


def records_read(options: Options, before: Prepared, whole: Reader) -> Done:
    """The records file read whole and reconciled against the picks, before anything is written.

    Raises:
        ValueError: a line is no JSON or outside the writer's contract, a record is under other tier facts, or the file changed under the read.
        OSError: the records file cannot be read.
    """

    return existing(
        options.out,
        tier_facts_of(options, None if before.queues is None else before.queues.digest),
        before.picks,
        whole,
        one_source_of(options),
        before.needles,
    )


def unread_report(before: Prepared, seconds: float, unread: str) -> Report:
    """The report of a run refused at the records file's read: its settings, nothing selected or sent, interrupted, and under the picks input the picks' counts with no lines and the read's kind, as the readback after a write says it."""

    picks = before.picks
    picked = None
    if picks is not None:
        picked = PicksReport(
            trajectories=PickTally(
                picks=picks.count("trajectory"), lines=None, problems=0
            ),
            haystack=PickTally(picks=picks.count("haystack"), lines=None, problems=0),
            caps=picks.caps,
            sessions_only=picks.sessions_only,
            redone=0,
            unread=unread,
        )

    return Report(
        settings=before.settings,
        logs=0,
        sessions=0,
        done=0,
        selected=[],
        kept=[],
        stacked=[],
        dropped={},
        failed=[],
        scorer_failures={},
        refused=[],
        refused_sessions=[],
        unfit=[],
        problems={},
        estimate=Cost(models={}),
        measured=Cost(models={}),
        holds=[],
        ramp=None,
        seconds=seconds,
        interrupted=True,
        picks=picked,
    )


def started(options: Options, before: Prepared, done: Done, dry_run: bool) -> Started:
    """Everything after the records file is read and before the first paid call: the input walked and counted, the sessions selected, the plan and the estimate said, the estimate held to the cap.

    Raises:
        ValueError: the replacement list is malformed, the tokenizer is no encoding tiktoken knows, or the estimate exceeds --max-calls.
        OSError: the replacement list cannot be read.
    """

    picks, settings = before.picks, before.settings
    scrub: Replacements = ()
    if options.scrub_list is not None:
        with placed_at(SCRUB_LIST):
            scrub = read_replacements(options.scrub_list)
    counter = counter_of(options.tokenizer, ENCODE_THREADS)

    tiers: dict[str, Mapping[str, StagedSource]] = {}
    if before.queues is not None:
        # One row per source and source id across every root given, the staging reader's rule.
        lines_at = IdentityLines()
        tiers = {
            tier: tier_sources(root, position, lines_at)
            for position, (tier, root) in enumerate(
                staged_roots(options.staging).items(), 1
            )
        }
    logs: list[Log] = []
    if options.walks_logs:
        given = options.logs()
        logs = set_logs(given.logs, given.reading)
        say(f"set: {len(logs)} log(s)")
    door = Door(picks, done.settled, before.queues, tiers, logs, before.needles)
    census = census_of(options, scrub, counter, door, done)
    cursors: tuple[Cursor, ...] = ()
    if before.queues is not None:
        cursors = tuple(cursors_of(before.queues, done, census, tiers))
        pulls = selected_of(cursors, options.limit)
        selected = [pull.key for pull in pulls]
        tokens = estimated_tokens(pulls, census, options, counter)
    else:
        pending = [
            key
            for key, version in census.versions.items()
            if not done.holds(key, version)
        ]
        selected = pending[: options.limit]
        tokens = [
            census.versions[key].tokens
            for key in selected
            if census.versions[key].drafted and not census.versions[key].oversize
        ]
    cost = estimate(
        settings,
        tokens,
        overheads_of(options.prompts.texts, settings.candidates, counter),
    )
    if picks is not None:
        say(plan_line(picks, census, before.needles))
    if picks is not None and picks.store is not None:
        say(STORE_LINE)
    say(session_tokens_of(settings, tokens))
    for line in cost_lines("estimate", cost):
        say(line)
    within_cap(cost, options.max_calls, dry_run)
    if done.redone:
        fate = "would drop" if dry_run else "dropped"
        say(f"picks: {done.redone} line(s) of no current pick, {fate}")

    return Started(
        settings,
        options.prompts.texts,
        scrub,
        counter,
        done,
        door,
        census,
        selected,
        cost,
        cursors,
    )
