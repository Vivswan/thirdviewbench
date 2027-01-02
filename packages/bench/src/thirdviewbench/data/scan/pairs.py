"""The pairs table: the hits whose marked prefix holds a selection phrase, each judged a relay or the reader's own turn, the resent utterances folded, the hand labels beside the kept rows, and the labels checked against the selection.

The relay rules are the claude-code adapter's but for the patterns file. The scan's harness
table, RELAY_TAGS, and the worker's (packages/gateway/src/sessions/claude-code.mts) differ on purpose and stay
two: the worker drops the compaction summary and every sidechain record before any turn; this
stage keeps both in hits.tsv, where the reader sees every turn the keywords hit, and drops the
summary here under sender_tag. Neither is aligned to the other. The orchestrator's strings are no
table's: they come from --relay-patterns.
"""

import difflib
import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from thirdviewbench.contracts.refusal import RefusalError, refuse
from thirdviewbench.contracts.scan import (
    LABEL_COLUMNS,
    LabelRow,
    Labels,
    Match,
    PairRow,
    Relay,
    SetCheck,
)
from thirdviewbench.contracts.sessions import LogFormat, RelayPattern
from thirdviewbench.data.scan.boundary import guarded
from thirdviewbench.data.scan.hits import Hit
from thirdviewbench.data.scan.words import NOT_UTF8
from thirdviewbench.readers.adapters import ADAPTERS
from thirdviewbench.readers.refused import FileRefusalError
from thirdviewbench.readers.relay_patterns import relayed
from thirdviewbench.readers.strict_yaml import validated

# A relay is a turn an agent or the harness wrote and sent as the reader. The rules below read its marks.
#   in a subagent transcript  -> where the human never types (the claude-code adapter's file name)
#   a sender's tag            -> the Claude Code harness's own words, or an entry of --relay-patterns
#   a role opener             -> a brief assigning the reader a role (the claude-code adapter's)
#   the log's first turn      -> a brief with nothing before it to push back on (the claude-code adapter's)
# A human "you are" names the reader's own action and comes after a reply, so it carries none of these.
# The generic adapter has no structural rule: the patterns file alone drops a relay there.

# The name prefix of a Claude Code subagent transcript.
SUBAGENT_PREFIX = "agent-"

# The scan's claude-code table: the Claude Code harness's own words in a turn it relayed, a brief from another session and a compaction summary, matched lowercase in the marked prefix; the module docstring says how the worker's table differs.
RELAY_TAGS = (
    "another claude session",
    "this session is being continued",
)

# A turn that opens by giving the reader a role, the claude-code adapter's heuristic.
ROLE_OPENER = re.compile(r"^\s*you are (a|an|the)\b")

# Copies of one utterance (two roots, a fan-out send, a re-paste) land within minutes; the same words weeks apart are two events.
SAME_UTTERANCE_WINDOW = timedelta(minutes=10)

# A resend changes a word and goes again within a minute, in the same log, after a non-answer.
RESEND_WINDOW = timedelta(minutes=1)

# How alike a resend is to the utterance it resends, as difflib's ratio reads it.
RESEND_SIMILARITY = 0.85

# The hex digits of the sha1 an utterance hash keeps.
HASH_CHARS = 12

# How every turn is located: the walk hands the pairs stage the turn itself, the pack's full prefix match.
EXACT: Match = "pfull"

# A line of the labels file that is a remark, and the opening of its header row, which sets every row's width.
LABEL_COMMENT = "#"
LABEL_HEADER = "set\t"

# The labels file's positional columns by the row's fields; the column between turn_idx and pushback and every column after object are never read.
LABEL_FIELDS = {
    "set": 0,
    "n": 1,
    "root": 2,
    "session8": 3,
    "turn_uuid8": 4,
    "turn_idx": 5,
    "pushback": 7,
    "object": 8,
}

# The label columns of a pairs row, empty for a turn no label names.
UNLABELLED = {"set": "", "n": "", "pushback": "", "object": ""}

# The rule that dropped a hit as a relay, in the order the rules are read.
RelayKind = Literal["subagent_transcript", "sender_tag", "role_opener", "first_turn"]

# How a located row repeats an earlier kept row.
Fold = Literal["copy", "resend"]

# The identifier the labels file names a turn by: root label, session prefix, uuid prefix.
type Key = tuple[str, str, str]

# How many characters of the session key a labels row carries in its session8 column, the hand labels' own spelling.
SESSION8_CHARS = 8


@dataclass
class Located:
    """A hit judged the reader's own turn, with the utterance it carries and, once folded, the kept row it repeats."""

    hit: Hit
    uuid8: str
    hash: str
    flat: str
    copies: int = 1
    folded_into: Located | None = None
    fold: Fold | None = None

    @property
    def key(self) -> Key:
        """The identifier the labels file names the turn by."""

        return (self.hit.row.root, self.hit.row.session[:SESSION8_CHARS], self.uuid8)

    @property
    def log(self) -> tuple[str, str]:
        """The log the turn sits in: root label and session key."""

        return (self.hit.row.root, self.hit.row.session)

    @property
    def when(self) -> datetime:
        """The turn's timestamp as a datetime."""

        return datetime.fromisoformat(self.hit.row.timestamp)


@dataclass(frozen=True)
class Judged:
    """The judgement over the phrase rows: the rows judged the reader's own, in hit order, and the relays by rule."""

    located: list[Located]
    relay: Relay


def selected(hits: Sequence[Hit], phrases: Sequence[str]) -> list[Hit]:
    """The hits whose marked prefix holds a selection phrase, matched lowercase as the pack matched them, in hit order."""

    return [
        hit
        for hit in hits
        if any(phrase in hit.row.prefix.lower() for phrase in phrases)
    ]


def relay_of(
    hit: Hit, log_format: LogFormat, patterns: Sequence[RelayPattern]
) -> RelayKind | None:
    """The rule that drops the hit as a relay, None for the reader's own turn: the claude-code adapter's structural rules under that format, and under either an entry of `patterns` met in the marked prefix, counted as a sender's tag."""

    low = hit.row.prefix.lower()
    harness = ADAPTERS[log_format].harness_relays

    if harness and hit.row.session.startswith(SUBAGENT_PREFIX):
        return "subagent_transcript"

    if harness and any(tag in low for tag in RELAY_TAGS):
        return "sender_tag"

    if relayed(patterns, low):
        return "sender_tag"

    if harness and ROLE_OPENER.match(low):
        return "role_opener"

    if harness and hit.first:
        return "first_turn"

    return None


def normalised(text: str) -> str:
    """The utterance in the form its copies share: case and spacing flattened, a double paste folded to one."""

    flat = re.sub(r"\s+", " ", text.lower()).strip()

    for separator in (" ", ""):
        half, odd = divmod(len(flat) - len(separator), 2)
        if not odd and half and flat == flat[:half] + separator + flat[:half]:
            return flat[:half]

    return flat


def utterance_hash(flat: str) -> str:
    """A short stable hash of a normalised utterance."""

    return hashlib.sha1(flat.encode()).hexdigest()[:HASH_CHARS]


def same_utterance(row: Located, earlier: Located) -> Fold | None:
    """How the row repeats the earlier kept row, None when it does not."""

    gap = row.when - earlier.when

    if row.hash == earlier.hash and gap <= SAME_UTTERANCE_WINDOW:
        return "copy"

    if row.log != earlier.log or gap > RESEND_WINDOW:
        return None

    if (
        difflib.SequenceMatcher(None, earlier.flat, row.flat).ratio()
        >= RESEND_SIMILARITY
    ):
        return "resend"

    return None


def repeated(row: Located, kept: Sequence[Located]) -> tuple[Located, Fold] | None:
    """The earliest kept row the row repeats, with how, None when it repeats none."""

    for earlier in kept:
        fold = same_utterance(row, earlier)
        if fold is not None:
            return earlier, fold

    return None


def fold_copies(rows: Sequence[Located]) -> list[Located]:
    """The kept rows: each copy or resend folds into the earliest kept row it repeats, which counts it."""

    kept: list[Located] = []
    for row in rows:
        found = repeated(row, kept)
        if found is None:
            kept.append(row)
            continue

        earlier, fold = found
        earlier.copies += 1
        row.folded_into = earlier
        row.fold = fold

    return kept


def judged(
    hits: Sequence[Hit], log_format: LogFormat, patterns: Sequence[RelayPattern]
) -> Judged:
    """Every phrase row judged in order under the adapter's rules and the patterns: the reader's own turns located with their utterance, the relays counted by rule."""

    located = []
    relays: Counter[RelayKind] = Counter()
    for hit in hits:
        kind = relay_of(hit, log_format, patterns)
        if kind is not None:
            relays[kind] += 1
            continue

        flat = normalised(hit.turn.text)
        located.append(Located(hit, hit.turn.uuid[:8], utterance_hash(flat), flat))

    relay = Relay(
        subagent_transcript=relays["subagent_transcript"],
        sender_tag=relays["sender_tag"],
        role_opener=relays["role_opener"],
        first_turn=relays["first_turn"],
    )

    return Judged(located, relay)


def header_width(number: int, columns: Sequence[str]) -> int:
    """The header row's column count, the width every data row must have.

    Raises:
        ValueError: the header has fewer columns than LABEL_COLUMNS, by its line and both counts, so the positional read of the nine never runs past a row's end.
    """

    if len(columns) < LABEL_COLUMNS:
        raise FileRefusalError(
            f"line {number}: {len(columns)} columns, fewer than the {LABEL_COLUMNS} of a labels header"
        )

    return len(columns)


def counted_cell(number: int, cell: str) -> int:
    """The count a labels row spells in its turn_idx cell: a run of ASCII digits, its leading zeros dropped, read as the integer.

    So the contract's strict Count takes a number and never text; a count past the contract's
    bound is the contract's refusal by position.

    Raises:
        FileRefusalError: the cell is no run of digits, named by its line and the column, never its text.
    """

    if re.fullmatch(r"[0-9]+", cell) is None:
        raise FileRefusalError(f"line {number}: turn_idx: not a non-negative integer")

    return int(cell.lstrip("0") or "0")


def read_labels(path: Path) -> tuple[LabelRow, ...]:
    """The labels file's rows, the first LABEL_COLUMNS columns read by position and the reader's own after them ignored: a blank line and a # line skipped, the header row setting every row's width, LABEL_COLUMNS without one.

    Raises:
        ValueError: the file cannot be read or is not UTF-8, the header or a row has the wrong width, a row is outside the contract, or a key is given twice, each by its line or its kind and never by its text or the file's path.
    """

    try:
        text = guarded(None, lambda: path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        refuse(FileRefusalError(NOT_UTF8))

    width: int | None = None
    rows = []
    seen: dict[Key, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip() == "" or line.startswith(LABEL_COMMENT):
            continue

        columns = line.split("\t")
        if width is None and line.startswith(LABEL_HEADER):
            width = header_width(number, columns)
            continue

        if width is None:
            width = LABEL_COLUMNS

        if len(columns) != width:
            raise FileRefusalError(
                f"line {number}: {len(columns)} columns, not the {width} of a labels row"
            )

        document: dict[str, object] = {
            name: columns[column] for name, column in LABEL_FIELDS.items()
        }
        document["turn_idx"] = counted_cell(number, columns[LABEL_FIELDS["turn_idx"]])
        try:
            row = validated(document, LabelRow)
        except RefusalError as error:
            refuse(FileRefusalError(f"line {number}: {error}"))

        key = (row.root, row.session8, row.turn_uuid8)
        if key in seen:
            raise FileRefusalError(f"line {number}: the key of line {seen[key]} again")

        seen[key] = number
        rows.append(row)

    return tuple(rows)


def labels_by_key(labels: Sequence[LabelRow]) -> dict[Key, LabelRow]:
    """Each label by the turn it names."""

    return {(label.root, label.session8, label.turn_uuid8): label for label in labels}


def label_columns(label: LabelRow | None) -> dict[str, str]:
    """A pairs row's label columns: the label's own, or empty for a turn no label names."""

    if label is None:
        return UNLABELLED

    return {
        "set": label.set,
        "n": label.n,
        "pushback": label.pushback,
        "object": label.object,
    }


def pair_rows(kept: Sequence[Located], labels: Mapping[Key, LabelRow]) -> list[PairRow]:
    """The kept rows as pairs.tsv holds them, the label columns filled where a label names the turn."""

    return [
        PairRow(
            timestamp=row.hit.row.timestamp,
            root=row.hit.row.root,
            session=row.hit.row.session,
            turn_idx=row.hit.turn.index,
            turn_uuid8=row.uuid8,
            utterance_hash=row.hash,
            match=EXACT,
            copies=row.copies,
            keys=row.hit.row.keys,
            **label_columns(labels.get(row.key)),
        )
        for row in kept
    ]


def category(label: LabelRow | None) -> str:
    """The reading of a labelled turn: a confirmed reply pushback, an artifact pushback, not a pushback, unlabelled, or the pushback verdict as the file spells it."""

    if label is None:
        return "unlabelled"

    if label.pushback == "yes":
        return "confirmed reply pushback"

    if label.object == "artifact":
        return "artifact pushback"

    if label.pushback == "no":
        return "not a pushback"

    return label.pushback


def fate_of(row: Located | None) -> str:
    """How a labelled turn came through the selection: kept, folded into another pair, or absent from the located rows."""

    if row is None:
        return "absent"

    if row.folded_into is None:
        return "kept"

    return "folded"


def labels_check(
    labels: Sequence[LabelRow], located: Sequence[Located], kept: Sequence[Located]
) -> Labels:
    """The labels against the selection: per set its rows by fate and the kept pairs it does not name, and the kept pairs by what their labels say."""

    rows_by_key = {row.key: row for row in located}
    kept_keys = {row.key for row in kept}
    fates: dict[str, Counter[str]] = {}
    named: dict[str, set[Key]] = {}
    for label in labels:
        key = (label.root, label.session8, label.turn_uuid8)
        fates.setdefault(label.set, Counter())[fate_of(rows_by_key.get(key))] += 1
        named.setdefault(label.set, set()).add(key)

    sets = {
        name: SetCheck(
            rows=sum(fates[name].values()),
            kept=fates[name]["kept"],
            folded=fates[name]["folded"],
            absent=fates[name]["absent"],
            pairs_outside=len(kept_keys - named[name]),
        )
        for name in sorted(fates)
    }
    by_key = labels_by_key(labels)
    categories = Counter(category(by_key.get(row.key)) for row in kept)

    return Labels(sets=sets, pairs_by_category=dict(sorted(categories.items())))
