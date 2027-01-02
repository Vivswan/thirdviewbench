"""The draft run's flags as one record and the settings they become.

Every default the command line names; Options, read whole by the command; Version and the
key a session is done under; and the Settings, the drafting record and the tier facts a
run derives from them.
"""

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

from thirdviewbench.arguments import GivenFile, GivenFolder, placed_at
from thirdviewbench.contracts.build import TierFacts
from thirdviewbench.contracts.code import RunCode
from thirdviewbench.contracts.root import (
    SOURCE_NAME,
    Drafting,
    Reasoning,
    SessionId,
    Thresholds,
    Truncation,
)
from thirdviewbench.data.audit.call.retry import Clock, Retry
from thirdviewbench.data.audit.call.tokens import REFERENCE
from thirdviewbench.data.audit.walk.walk import Log, Reading
from thirdviewbench.data.build.draft.input import (
    LogsInput,
    Picks,
    PicksInput,
    QueuesFile,
    Session,
)
from thirdviewbench.data.build.draft.logs import LOG_FOLDER, LOG_LIST, LogSet
from thirdviewbench.data.build.draft.prompts import Prompts, shipped
from thirdviewbench.data.build.draft.records import (
    PickKind,
    PicksSettings,
    Settings,
    drafter_records,
    identity,
)
from thirdviewbench.data.build.draft.stages import (
    Models,
    Scripts,
)
from thirdviewbench.data.build.draft.staging import NO_SOURCE
from thirdviewbench.data.build.text import truncation
from thirdviewbench.readers.needles import KINDS, NeedleKind, Needles
from thirdviewbench.workers import (
    Endpoints,
    GroupedModel,
    refuse_ungrouped,
)

# The plan line's words for a source a --sources-dir registry holds: its name is the registry's own, never printed.
DIRECTORY_SOURCE = "a --sources-dir source"

# The line said beside the plan when the picks came from the survey's atif store, so a run's log tells the door it took.
STORE_LINE = "picks: read from the atif store under --picks, no row of the source read"

# The reasoning effort every drafter runs under when --reasoning names none; the models themselves have no default.
DEFAULT_REASONING: Reasoning = "medium"

# Candidate queries per drafter per call, and candidate facts per drafter per query.
DEFAULT_CANDIDATES = 3

# Kept per session, one of them asking for full detail, and the least facts per query.
DEFAULT_QUERIES = 5
DEFAULT_FACTS = 2

# The redraft rounds while a session or a query is short.
DEFAULT_REDRAFT = 1

# Sessions in flight at once, and the requests in flight at once within one session per worker.
DEFAULT_WORKERS = 4
DEFAULT_WINDOW = 4

# Sessions in flight when the ramp starts, capped at --workers, and the width no halving passes, --workers if lower.
DEFAULT_RAMP_START = 8
RAMP_FLOOR = 4

# tier.yaml's seed, the survey's too.
DEFAULT_SEED = 0

# The report's and the candidates file's names beside a records file, the file's own suffix replaced: records.jsonl, records.report.json and records.candidates.jsonl.
REPORT_SUFFIX = ".report.json"
CANDIDATES_SUFFIX = ".candidates.jsonl"

# The dropped-sessions sidecar's name beside a records file, the file's own suffix replaced: records.jsonl and records.dropped.jsonl.
DROPPED_SUFFIX = ".dropped.jsonl"

# The cap file's name beside a records file, the file's own suffix replaced: records.jsonl and records.cap; --cap-file names another.
CAP_SUFFIX = ".cap"

# How the staging format is refused under the queues door: a staged tier is read through --staging there, never as a positional path, whose re-read at the pull needs a log.
STAGING_FORMAT_UNDER_QUEUES = (
    "--log-format staging under --queues: the staged tiers go through --staging"
)

# The flag whose file a line names by its role, never by its path, when a read of it fails.
SCRUB_LIST = "--scrub-list"

# The folder rule a source's name is held to, SOURCE_NAME in words: the refusal's words at the parser and at the options alike.
NAME_RULE = "lowercase letters, digits, dots, dashes and underscores, the first a letter or digit"

# The flag a folder name comes from, the role its refusal names.
type NameFlag = Literal["--source"]

# The words a text outside the folder rule is refused by, per flag: the role and the rule, never the text; the parser says
# them after argparse's own flag prefix, the options after the flag.
NO_SOURCE_NAME = f"no source name: {NAME_RULE}"
NO_NAME: dict[NameFlag, str] = {"--source": NO_SOURCE_NAME}

# tiktoken's threads for the token counts: the sessions are counted one at a time on the walk's thread.
ENCODE_THREADS = 1

# The picks report's two lists by the field each has on the report and on the caps, the name a line carries.
LISTS = ("trajectories", "haystack")
# One session's identity across the input, as root build keys a session: its source's name and its source id, since two
# sources may publish one source id; the logs' versions of one session share theirs, and a second pick under one is a problem.
type SessionKey = tuple[str, str]

# The key a door refusal stands under in the census: the session's key, and under the picks input the pick's run id and list, so a run picked in both lists is refused on each side.
type UnfitKey = tuple[SessionKey, str | None, PickKind | None]


class FolderName(str):
    """A source's name within the folder rule root check holds it to, made by parsing the text a flag gave alone: a name in hand is within the rule, so no consumer checks it again."""

    __slots__ = ()

    def __new__(cls, text: str, flag: NameFlag) -> Self:
        """The text as the name `flag` gave, held to the rule.

        Raises:
            ValueError: a text outside the rule, by the flag and the rule's words, never the text.
        """

        if re.fullmatch(SOURCE_NAME, text) is None:
            raise ValueError(f"{flag}: {NO_NAME[flag]}")

        return super().__new__(cls, text)


class DoorError(ValueError):
    """An input through two doors or short of one, said by the flags and the kind, never by a value given: the command prints it whole as its usage error."""


@dataclass(frozen=True)
class Options:
    """One run's command line, with the dependencies a test replaces: the scripts and the draft call, the tokenizer, the clock.

    The models, the endpoint groups and the code have no default: a run names the models,
    each as NAME:model on one of the groups, and the command reads the code once at the start;
    the library reads no git. Under a picks input that is sessions only, which makes no call,
    the models are none and the groups empty, and nothing else is allowed. The records file is
    kept as given beside its resolved path: a line names it as the operator typed it, and the
    run reads and writes the resolved one. The input is the session logs under the paths, the
    folder `log_folder` or the list file `log_list`, or under `picks` a survey's picks and no
    path. Session logs read through a worker format name no source of their own, so `source`
    names the one every record is under; a survey's picks and a staged tier carry theirs, and
    take none.
    """

    paths: Sequence[Path]
    out: GivenFile
    score: float
    similarity: float
    drafters: Sequence[GroupedModel]
    scorers: Sequence[GroupedModel]
    embedder: GroupedModel | None
    endpoints: Endpoints
    code: RunCode
    pilot_scorers: Sequence[GroupedModel] = ()
    reading: Reading | None = None
    source: FolderName | None = None
    log_folder: GivenFolder | None = None
    log_list: GivenFile | None = None
    reasoning: Reasoning = DEFAULT_REASONING
    seed: int = DEFAULT_SEED
    candidates: int = DEFAULT_CANDIDATES
    queries: int = DEFAULT_QUERIES
    facts: int = DEFAULT_FACTS
    redraft: int = DEFAULT_REDRAFT
    limit: int | None = None
    workers: int = DEFAULT_WORKERS
    window: int = DEFAULT_WINDOW
    ramp_start: int = DEFAULT_RAMP_START
    cap_file: Path | None = None
    retry: Retry = field(default_factory=Retry)
    tokenizer: str = REFERENCE
    truncation: Truncation = truncation.REFERENCE
    scrub_list: Path | None = None
    needles: Path | None = None
    needle_kinds: frozenset[NeedleKind] | None = None
    prompts: Prompts = field(default_factory=shipped)
    picks: PicksInput | None = None
    max_calls: int | None = None
    queues: Path | None = None
    staging: Sequence[Path] = ()
    clock: Clock = field(default_factory=Clock)
    scripts: Scripts = field(default_factory=Scripts)

    def __post_init__(self) -> None:
        """Refuse what no run can start under.

        A window, a worker count or a ramp start below one, a cap below one, a
        source that is no FolderName, the one form parsed under the folder rule, the kinds of
        needle with no needle file to read them from, a drafter named twice, a scorer id named
        twice under any groups or in both lists, one scorer where two or more are averaged, a
        model on no group named, a code no run writes, the logs input without a reading or a
        source, and a source beside the picks or the staging input, whose sessions name their
        own.

        A sessions-only picks input, which makes no call, refuses a model, a group or a cap
        beside it; any other run is refused short of its drafters, its two scorers and its
        embedder.
        """

        if min(self.workers, self.window) < 1:
            raise ValueError("--workers and --window are one or more")

        if self.ramp_start < 1:
            raise ValueError("--ramp-start is one or more")

        self.refuse_bare_names()

        if self.max_calls is not None and self.max_calls < 1:
            raise ValueError("--max-calls is one or more")

        self.refuse_mixed_doors()

        if len(set(self.drafters)) < len(self.drafters):
            raise ValueError("--drafters names a model twice")

        if self.sessions_only:
            if (
                self.drafters
                or self.scorers
                or self.pilot_scorers
                or self.embedder
                or self.endpoints
            ):
                raise ValueError(
                    "--sessions-only makes no call: no model, no endpoint group"
                )
            if self.max_calls is not None:
                raise ValueError("--sessions-only makes no call: no --max-calls")
            return

        if not self.drafters or not self.scorers or self.embedder is None:
            raise ValueError("--drafters, --scorers and --embedder are required to run")

        if len(self.scorers) < 2:
            raise ValueError("--scorers names one model: two or more are averaged")

        # The author's scores and the drafting record key a scorer by its id alone, so one id under two groups would write one scorer over the other.
        judges = [*self.scorers, *self.pilot_scorers]
        ids = [judge.id for judge in judges]
        if len(set(ids)) < len(ids):
            raise ValueError("--scorers and --pilot-scorers name a model id twice")

        refuse_ungrouped(self.endpoints, [*self.drafters, *judges, self.embedder])

    def door_faults(self) -> Iterator[str]:
        """The words of each door rule the input breaks, in the rules' order: an input through two doors or short of one, every rule said by the flags and the kind, never by a value.

        --picks beside --queues, --staging without --queues, the staging format under --queues,
        whose staged tiers go through --staging, the kinds of needle without a needle file to
        read them from, --log-folder beside --log-list, session logs without their format or
        their source, a source where no session log is read through a worker format (the picks
        input, the staging format and a queues input with no log under it), and a folder or a
        list of logs under the staging format, whose paths are tier roots, or where no session
        log is read.
        """

        if self.queues is not None and self.picks is not None:
            yield "--queues and --picks are two doors: one of them"

        if self.staging and self.queues is None:
            yield "--staging needs --queues"

        staged = self.reading is not None and not self.reading.adapter.worker
        if self.queues is not None and staged:
            yield STAGING_FORMAT_UNDER_QUEUES

        if self.needle_kinds is not None and self.needles is None:
            yield "--kinds needs --needles"

        if self.log_folder is not None and self.log_list is not None:
            yield f"{LOG_FOLDER} and {LOG_LIST}: one of them"

        logs = self.queues is None or self.log_set.given
        if self.picks is None and self.reading is None and logs:
            yield "--log-format is required with session logs"

        yield from self.source_faults(staged)

        for flag, form, present in (
            (LOG_FOLDER, "folder", self.log_folder is not None),
            (LOG_LIST, "list", self.log_list is not None),
        ):
            if not present:
                continue

            # One fault per flag: the staging format walks no logs, so its words stand alone where both rules break.
            if staged:
                yield f"{flag}: no {form} of logs under --log-format staging, whose paths are tier roots"
            elif not self.walks_logs:
                yield f"{flag} needs session logs"

    def source_faults(self, staged: bool) -> Iterator[str]:
        """The words of each rule --source breaks, in order: none where session logs are read through a worker format, one under the staging format (`staged`), one where no session log is read."""

        if self.walks_logs and self.source is None:
            yield "--source is required with session logs"

        if self.source is not None and staged:
            yield NO_SOURCE

        if self.source is not None and not self.walks_logs:
            yield "--source needs session logs"

    def refuse_bare_names(self) -> None:
        """Refuse a source that is no FolderName, the one form parsed under the folder rule, so no unparsed name sits in a run's options.

        Raises:
            TypeError: the flag whose name is a bare str.
        """

        for flag, name in (("--source", self.source),):
            if name is not None and not isinstance(name, FolderName):
                raise TypeError(
                    f"{flag}: a FolderName, the name parsed under the folder rule, never a bare str"
                )

    def refuse_mixed_doors(self) -> None:
        """Refuse the first door rule the input breaks, door_faults' words as a DoorError: the one raise every rule goes through.

        Raises:
            DoorError: the first fault's words.
        """

        fault = next(self.door_faults(), None)
        if fault is not None:
            raise DoorError(fault)

    @property
    def log_set(self) -> LogSet:
        """The raw set as the line gives it: the paths named outright, --log-folder and --log-list."""

        return LogSet(self.paths, self.log_folder, self.log_list)

    @property
    def walks_logs(self) -> bool:
        """Whether the run walks session logs through a worker format: the logs door, or the personal logs under --queues; False under the picks door, the staging format and a queues line that names no log."""

        return (
            self.picks is None
            and self.reading is not None
            and self.reading.adapter.worker
            and (self.queues is None or self.log_set.given)
        )

    def logs(self) -> LogsInput:
        """The logs door as the flags name it, the reading, the source and the set, which the walk and a pulled item's re-read go through.

        Raises:
            ValueError: no session logs under the input, the picks door, the staging format or a queues line with no logs.
        """

        if not self.walks_logs or self.reading is None or self.source is None:
            raise ValueError("--log-format and --source are required with session logs")

        return LogsInput(self.reading, self.source, self.log_set)

    @property
    def sessions_only(self) -> bool:
        """Whether the run writes every pick as a session line and makes no call: the picks input's --sessions-only."""

        return self.picks is not None and self.picks.sessions_only

    def models(self) -> Models | None:
        """The roles' models on their groups, None under a sessions-only run, which drafts nothing."""

        if not self.scorers or self.embedder is None:
            return None

        return Models(
            self.drafters,
            self.scorers,
            self.pilot_scorers,
            self.embedder,
            self.endpoints,
        )


@dataclass(frozen=True)
class Version:
    """One session as a walk found it: the id its bytes hash to, its tokens, its messages, by which two versions of one session are told apart, whether the pipeline drafts it, and under the picks input the pick's identity and list."""

    session: SessionId
    tokens: int
    messages: int
    drafted: bool
    identity: str | None = None
    pick: PickKind | None = None
    log: Log | None = None
    oversize: bool = False

    def key(self, key: SessionKey) -> UnfitKey:
        """The key a door refusal of this version stands under: the session's key alone under the logs and staging inputs, the pick's run id and list beside it under the picks input."""

        if self.pick is None:
            return (key, None, None)

        return (key, self.session, self.pick)


def key_of(session: Session) -> SessionKey:
    """The session's key in the census: its source's name and its source id, as root build keys it."""

    return (session.source.name, session.run.source_id)


def settings_of(
    options: Options,
    dry_run: bool,
    picks: Picks | None = None,
    queues: QueuesFile | None = None,
    needles: Needles | None = None,
) -> Settings:
    """Every flag value, the replacement list, the prompts file and the needle file by sha256 with the kinds read, the run's code, and under --picks the source, the --sources-dir folders as typed, the revision, the store and the license text's hash.

    The needle file's hash is of the one reading the gate's entries come from too; --source and
    the picks' source name pass through identity() under it, so a name the file names stands as
    its sha256 here as in every written line.
    """

    scrub_list = None
    if options.scrub_list is not None:
        with placed_at(SCRUB_LIST):
            scrub_list = hashlib.sha256(options.scrub_list.read_bytes()).hexdigest()

    picked = None
    if picks is not None:
        picked = PicksSettings(
            source=identity(picks.source.name, needles),
            revision=picks.revision,
            license=picks.license,
            sources_dirs=list(picks.sources_dirs),
            atif_index=None if picks.store is None else picks.store.identity,
        )

    return Settings(
        seed=options.seed,
        drafters=[str(drafter) for drafter in options.drafters],
        reasoning=options.reasoning,
        candidates=options.candidates,
        scorers=[str(scorer) for scorer in options.scorers],
        pilot_scorers=[str(scorer) for scorer in options.pilot_scorers],
        embedder=None if options.embedder is None else str(options.embedder),
        endpoints=sorted(options.endpoints),
        score=options.score,
        similarity=options.similarity,
        queries=options.queries,
        facts=options.facts,
        redraft=options.redraft,
        tokenizer=options.tokenizer,
        tool_output_truncation=options.truncation,
        scrub_list=scrub_list,
        needles=None if needles is None else needles.sha256,
        needle_kinds=None
        if needles is None
        else [kind for kind in KINDS if kind in needles.kinds],
        log_format=None if options.reading is None else options.reading.log_format,
        relay_patterns=None if options.reading is None else options.reading.patterns,
        source=None if options.source is None else identity(options.source, needles),
        picks=picked,
        prompts=options.prompts.sha256,
        workers=options.workers,
        ramp_start=options.ramp_start,
        window=options.window,
        retries=options.retry.retries,
        backoff=options.retry.backoff,
        backoff_cap=options.retry.cap,
        limit=options.limit,
        max_calls=options.max_calls,
        queues=None if queues is None else queues.digest,
        dry_run=dry_run,
        code=options.code,
    )


def drafting_of(options: Options) -> Drafting | None:
    """The tier's drafting record, from the flags: the drafters on their groups at the one effort, the scorers in order, the pilot scorers, the embedder and the two cutoffs; None under --sessions-only, which drafts nothing.

    Each drafter names its group beside its id, so two groups serving one id stay two entries;
    the scorers and the embedder are named by the id alone, the group being the report's.
    """

    models = options.models()
    if models is None:
        return None

    return Drafting(
        drafters=drafter_records(models.drafters, options.reasoning),
        scorers=[scorer.id for scorer in models.scorers],
        pilot_scorers=[scorer.id for scorer in models.pilot_scorers],
        embedder=models.embedder.id,
        thresholds=Thresholds(score=options.score, similarity=options.similarity),
    )


def tier_facts_of(options: Options, queues: str | None = None) -> TierFacts:
    """The tier facts every record carries, from the flags, its drafting record among them, and two cuts.

    The reference cut is what the record's messages are stored under, which root build holds
    the tier to; the three flags' cut is what the drafters read under, which a run recuts the
    stored form to.
    """

    return TierFacts(
        seed=options.seed,
        tokenizer=options.tokenizer,
        tool_output_truncation=truncation.REFERENCE,
        drafted_truncation=options.truncation,
        drafting=drafting_of(options),
        queues_sha256=queues,
    )
