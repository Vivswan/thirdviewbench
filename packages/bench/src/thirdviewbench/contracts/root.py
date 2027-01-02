"""The files of one data tier, store/data/<tier>, and of its profiles tier, profiles/<tier>: a source's source.yaml, a drafted trajectory, a reader's profile files and the base they share, and tier.yaml, the tier's own record."""

import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self, TypeGuard, get_args

from pydantic import (
    ConfigDict,
    Field,
    RootModel,
    Strict,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from pydantic.functional_validators import AfterValidator, WrapValidator
from pydantic_core import InitErrorDetails, PydanticCustomError

from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    ContractMeta,
    ContractRules,
    Ordinal,
    Reason,
    RuleError,
    listed,
    ordinals,
    refuse,
)

# The text grammar of the stamp every contract holds a record to, which both runtimes decide by: pydantic renders it into the generated
# schema as the field's pattern, and Ajv enforces that text as written. The two parsers disagree outside it, so neither decides alone:
# datetime.fromisoformat admits a basic-format date, a week date and a comma fraction that ajv-formats refuses, and ajv-formats admits a
# lowercase z, a leap second and the year 0000 that datetime refuses. The uuid grammar beside it lives in contracts/sessions.py.
# RFC 3339's date-time, section 5.6: the full date, T, the time to the second, a fraction when written, Z or an offset; the year 0000 and the leap second left out, which datetime cannot hold.
DATE_TIME_FORM = r"^(?!0000)[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]+)?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$"


class FormReason(Reason):
    """Why a stamp, an id or a path is refused beyond being a string: the standard library read it and found it short of the contract's form."""

    NOT_AN_INSTANT = "is no ISO 8601 timestamp"
    NAIVE = "carries no time zone"
    NOT_RFC3339 = "is no RFC 3339 date-time"
    NOT_A_UUID = "is no uuid in its lowercase text form"
    NOT_ABSOLUTE = "is not absolute"


listed(FormReason)


def aware_instant(value: str) -> str:
    """The stamp as given, once datetime.fromisoformat reads it, it carries a time zone and it spells RFC 3339's date-time; refused by kind otherwise, the value in no line."""

    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        refuse(RuleError((), FormReason.NOT_AN_INSTANT))

    if moment.tzinfo is None:
        raise RuleError((), FormReason.NAIVE)

    if re.fullmatch(DATE_TIME_FORM, value) is None:
        raise RuleError((), FormReason.NOT_RFC3339)

    return value


def instant_key(value: str) -> tuple[datetime, str]:
    """The instant a validated stamp names, as instants compare.

    The whole seconds as the aware datetime in the stamp's own offset, which compares by instant
    and never converts to UTC, where the calendar's first and last days overflow, then the
    fraction's digits without their trailing zeros, which compare as the fraction does beyond the
    microsecond datetime keeps.
    """

    moment = datetime.fromisoformat(value).replace(microsecond=0)
    fraction = re.search(r"\.([0-9]+)", value)

    return moment, fraction.group(1).rstrip("0") if fraction else ""


# A timestamp as a log's record spells one: RFC 3339's date-time naming a day and a time of the calendar, never re-spelled.
Timestamp = Annotated[
    str,
    AfterValidator(aware_instant),
    Field(json_schema_extra={"pattern": DATE_TIME_FORM, "format": "date-time"}),
    TEXT_RULE,
]

# The data folder's tiers by their folder names, store/data/<tier>: the one declaration every record naming a tier shares, the run's plan read by the pack, the score and the archive among them.
TierName = Literal["public", "private", "personal"]
TIER_NAMES: tuple[TierName, ...] = get_args(TierName)

# The one transformation the build applies to a session's text, by name and version: an oversized tool output cut to its head and its tail, stored as the survey Message's structured form with the dropped count beside them.
# A tier under another name or version is not this build's: the contract refuses it, never reads it as this one. Version 1 stored the cut as text around a gap marker.
TruncationName = Literal["head_tail"]
(HEAD_TAIL,) = get_args(TruncationName)
HEAD_TAIL_VERSION = 2

# The version as tier.yaml carries it: a strict integer held to the one declared value, since a Literal reads the YAML boolean true as 1 where the generated schema refuses it.
TruncationVersion = Annotated[
    int, Strict(), Field(ge=HEAD_TAIL_VERSION, le=HEAD_TAIL_VERSION)
]

# A source's folder name, and the first half of a session reference, which splits on its one slash: at most 64 characters, so a line that names one by position never carries a text.
SOURCE_NAME = r"[a-z0-9][a-z0-9._-]{0,63}"

# A sha256 as hexdigest writes it, 64 lowercase hex digits: the one width of every hash id, a session's among them.
SHA256_HEX = r"[0-9a-f]{64}"


def absolute_path(path: str) -> str:
    """The path as given once it is absolute, no link followed and nothing normalized; refused by kind otherwise, the value in no line."""

    if not Path(path).is_absolute():
        raise RuleError((), FormReason.NOT_ABSOLUTE)

    return path


# A filesystem path a worker receives in a request, absolute as given: the worker runs from the package's root, not the caller's directory, and the walk and the launch resolve before a request is built, so a relative one here is a caller's slip.
WorkerPath = Annotated[str, AfterValidator(absolute_path), TEXT_RULE]

# 64 lowercase hex digits, as hexdigest writes them: the one spelling of a hash tier.yaml may hold.
Hash = Annotated[str, Field(pattern=rf"^{SHA256_HEX}$"), TEXT_RULE]

# A session's id, the sha256 over its messages' id bytes whole, the key of its row in sessions.parquet; the survey's run id and a pick's run id are this id.
SessionId = Hash

# <source>/<session id>: one session of the tier, unambiguous across its sources.
SessionRef = Annotated[str, Field(pattern=rf"^{SOURCE_NAME}/{SHA256_HEX}$"), TEXT_RULE]

# A source's name as the registry, the command line and the data folders use it: SOURCE_NAME, the name root check holds a source's folder to.
SourceName = Annotated[str, Strict(), Field(pattern=rf"^{SOURCE_NAME}$"), TEXT_RULE]

# The control characters as a character class body, which a source id never holds, so a problem names the id on one line.
CONTROL = r"\x00-\x1f\x7f"

# A source id's pattern on the field: a character neither blank nor control, with no control character around it.
SOURCE_ID = rf"^[^{CONTROL}]*[^\s{CONTROL}][^{CONTROL}]*$"

# The separators a source id is split on for its steps, / and \, so a .. step is found whichever system wrote the id.
SEPARATORS = re.compile(r"[/\\]")

# A drive prefix opening an id, a letter and a colon: the steps are judged on the text after it, so C:/x and C:../x are a path on another system, and C:x and the bare C: are names.
DRIVE_PREFIX = re.compile(r"[A-Za-z]:")


class SourceIdReason(Reason):
    """Why a source id under the pattern is refused, each member one fixed sentence: a form that is a machine's path rather than the dataset's own name for the run, which a line naming the id by the contract's form would print."""

    LEADING_BLANK = "an id opening with whitespace"
    ABSOLUTE = "an absolute path, on this system or another"
    PARENT_STEP = "a path with a .. step"


listed(SourceIdReason)


def relative_id(value: str) -> str:
    """The source id as given when it is the dataset's own relative name: no leading whitespace, no leading separator after any drive prefix, and no .. step, so a line naming it names no path of a machine.

    Raises:
        RuleError: leading whitespace, an absolute path by a leading separator after any drive prefix, or a .. step.
    """

    if value[:1].isspace():
        raise RuleError((), SourceIdReason.LEADING_BLANK)

    rest = value[2:] if DRIVE_PREFIX.match(value) else value
    if rest.startswith(("/", "\\")):
        raise RuleError((), SourceIdReason.ABSOLUTE)

    if ".." in SEPARATORS.split(rest):
        raise RuleError((), SourceIdReason.PARENT_STEP)

    return value


# A source id as every record gives it, the survey's run and its summaries, the tier's session row, the build's record and its report: refused empty as every empty text is, then under the pattern, the text rule, and relative.
SourceId = Annotated[
    str,
    Field(min_length=1, pattern=SOURCE_ID),
    TEXT_RULE,
    AfterValidator(relative_id),
]

# The whole rule as one reader, for an id read off a line outside the contract.
SOURCE_ID_RULE = TypeAdapter(SourceId)


# What a string must hold to say something: one character that is no whitespace.
NON_BLANK = r"\S"

# The line boundaries str.splitlines reads, one character each, CRLF being CR then LF: what short_form splits on, and what a joined rule's block loses at its end.
LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


# A string that says something: an id, url, license, prompt, task, repository or model that is empty or whitespace alone names nothing, before a scrub and after one alike.
NonEmpty = Annotated[str, Field(min_length=1, pattern=NON_BLANK), TEXT_RULE]


# One segment of a model's name, the hub's own: it opens with a letter or a digit, so a segment of dots alone, a parent or the folder itself, is none, and runs on in letters, digits, dots, underscores and dashes.
MODEL_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]*"

# The first segment, two characters or more as every hub name is, so a drive letter before a colon is no name; the same rule the wmo-dabstep adapter holds a span's request model to.
MODEL_HEAD = r"[A-Za-z0-9][A-Za-z0-9._-]+"

# A model's name in the hub's own form, the whole rule in one pattern, which the schema carries too: a name, or an organization and a name, and an optional tag after a colon; no slash to open it, no backslash, no drive prefix, no whitespace.
MODEL_NAME = rf"^{MODEL_HEAD}(?:/{MODEL_SEGMENT})?(?::{MODEL_SEGMENT})?$"

# A model's name in the hub's own form, where a model is declared for a source, refused by field and
# kind otherwise. A record's session model is not one: it is the text the dataset gives, a leaderboard's
# display name among them, NonEmpty and kept whole.
ModelName = Annotated[
    str, StringConstraints(min_length=1, pattern=MODEL_NAME), TEXT_RULE
]

# NonEmpty as a reader, the one judge of blank: pydantic's own engine reads the pattern, so a boundary's verdict and the contract's never differ on a code point one engine calls whitespace and another not.
NON_EMPTY = TypeAdapter(NonEmpty)

# The two errors NonEmpty raises for a blank string, empty or whitespace alone; any other error it raises (string_unicode for a lone surrogate) is the contract's to refuse by kind, never blankness.
BLANK_ERROR_TYPES = frozenset({"string_too_short", "string_pattern_mismatch"})

# An endpoint group's name, the shape --endpoint takes: an ASCII identifier of at most 32 characters, so a URL or a key where a group's name goes is refused by shape and never printed.
GROUP_NAME = r"[A-Za-z_][A-Za-z0-9_]{0,31}"
GroupName = Annotated[str, Field(pattern=rf"^{GROUP_NAME}$"), TEXT_RULE]

# A model's id as a route names it and a record carries it: no whitespace or control character, the slashes and colons of a route's own spelling kept, so a line that names a model by position never carries a text; its length is the route's to refuse.
MODEL_ID = r"[^\s\x00-\x1f\x7f]+"
ModelId = Annotated[str, Field(pattern=rf"^{MODEL_ID}$"), TEXT_RULE]

# A model under its group as the embeddings rows carry it, NAME:model: the group's name, a colon and the id, which may hold colons of its own.
GroupedId = Annotated[str, Field(pattern=rf"^{GROUP_NAME}:{MODEL_ID}$"), TEXT_RULE]

# The marker a grouped embeddings store carries in its Parquet schema metadata: the rows' model is NAME:model. A store without it is refused.
EMBEDDINGS_FORM_KEY = b"thirdviewbench.model"
EMBEDDINGS_FORM = b"NAME:model"


# A count, strict as the tier's seed is: lax mode reads true and "2" as integers while the schema says integer.
# The largest count any reader of the records holds exactly: a JSON reader in bun keeps an integer whole up to it, and a float carries it without loss, so a count read as a figure stays the count.
SAFE_COUNT = 2**53

Count = Annotated[int, Field(strict=True, ge=0, le=SAFE_COUNT)]

# A score or a cutoff from 0 to 1, strict so a boolean or a string never reads as a number.
Score = Annotated[float, Strict(), Field(ge=0, le=1)]

# The cosine two sessions' vectors may not pass: above zero, since zero would name every pair, and at most one.
Cosine = Annotated[float, Strict(), Field(gt=0, le=1)]

# A count the store writes as int32.
Int32 = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]

# A finite coordinate of a vector.
Coordinate = Annotated[float, Field(allow_inf_nan=False)]

# What a row embedded of its session: its human and assistant turns, joined in order, or those turns less the lines its source's sessions share.
Input = Literal[
    "human_and_assistant_turns", "human_and_assistant_turns_without_shared_lines"
]

# The families an agentic source may belong to, which a run fills a haystack from. A chat source's family is chat.
AgenticFamily = Literal["swe", "cli", "research", "tools", "data"]

# A source's family: the agentic families, or chat.
Family = AgenticFamily | Literal["chat"]

# The pillars an agentic source may belong to: agents working in a repository or a terminal, researching a question, working over data, or acting through tools for a person.
AgenticPillar = Literal["coding", "research", "data", "assistant"]

# The five pillars of the pool, the one fact a source's setting derives from: the four agentic pillars, and chat.
Pillar = Literal["coding", "research", "data", "assistant", "chat"]

# The pillars whose target splits in one level over their sources: every pillar but research, whose split goes by domain first. The contract test holds the two to Pillar's members together.
OneLevelPillar = Literal["coding", "data", "assistant", "chat"]

# The field of a research run's question, five closed words, on every research-pillar run and on no other: the survey's adapter reads it per run or its source declares one word for the set, and the session's index line carries it.
Domain = Literal["ml", "cs", "physics", "chemistry", "biology"]

# The five in the contract's order, which the research pick fills round by round and its per-domain counts list whole.
DOMAINS: tuple[Domain, ...] = get_args(Domain)

# The harness whose compaction prompt a session's continuation is written under, picked from the session model: the closed set a continuation row carries and the tier's continuation spec pins a prompt per member of.
Style = Literal["claude-code", "codex", "antigravity", "opencode"]
STYLES: tuple[Style, ...] = get_args(Style)

# The word tokens of a session model's id that pick a style, each a whole run of lowercase letters and digits, so a provider prefix or a display form around the family's word changes nothing; every other model, and a session with none, takes opencode.
STYLE_TOKENS: tuple[tuple[Style, frozenset[str]], ...] = (
    ("claude-code", frozenset({"claude"})),
    ("codex", frozenset({"gpt", "o1", "o3", "o4", "codex"})),
    ("antigravity", frozenset({"gemini"})),
)

# The provider's token count over the tier's for one request, 1.0 or more: strict, so a boolean or a string never reads as a ratio.
Ratio = Annotated[float, Strict(), Field(ge=1.0, allow_inf_nan=False)]


class CountRatio(Contract):
    """How far a provider counts above the tier: the provider's token count of one request over the tier's count of the same request, the largest measured on the model among posts at or above a tenth of the row's limit, with where it was read."""

    model_config = ConfigDict(extra="forbid")

    figure: Ratio = Field(
        description="The provider's count over the tier's, 1.0 or more."
    )
    source: NonEmpty = Field(
        description="Where the figure was read: the instrument, the text class and the date."
    )


class Cap(Contract):
    """One row of WINDOW_CAPS: the model's input limit in the provider's own count, the count ratio that turns it into tier tokens, none without a measurement, and the floor from which a post's ratio may set the row's.

    A row's ratio is the largest measured among posts at or above a tenth of its limit, the
    floor, where the cap binds; the largest ratio overall and the largest provider count seen
    are root check's line to print.
    """

    model_config = ConfigDict(extra="forbid")

    limit: Annotated[int, Strict(), Field(gt=0)] = Field(
        description="The input limit in the provider's own count."
    )
    ratio: CountRatio | None = Field(
        default=None,
        description="The largest count ratio measured on the model among posts at or above the floor; None for a model with no measurement, whose window is the limit alone.",
    )

    @property
    def window(self) -> int:
        """The most tier tokens one request may carry under the limit: the limit over the ratio's figure, floored, or the limit itself without a measurement."""

        if self.ratio is None:
            return self.limit

        return math.floor(self.limit / self.ratio.figure)

    @property
    def floor(self) -> int:
        """The tier count from which a post's ratio may set the row's, a tenth of the limit, where the cap binds.

        A row's ratio is the largest measured among posts at or above a tenth of its limit; a post
        below the floor reaches the limit only at a ratio above 10, which root check's largest
        provider count shows.
        """

        return self.limit // 10


# The cap of each model the fills post to, by the id the endpoint knows: its input limit in the provider's count and, where measured, the largest count ratio among posts at or above a tenth of it; window_cap's docstring names each limit's source.
WINDOW_CAPS: Mapping[str, Cap] = {
    "claude-opus-5.5": Cap(
        limit=1_000_000,
        ratio=CountRatio(
            figure=1_126_350 / 527_470,
            source="the refusal line `prompt is too long: 1126350 tokens > 1000000 maximum` on a post the route "
            "cut to 527,470 tier tokens, English and Kannada text with 5 percent code marks, the largest of "
            "nine held sessions (Latin-script text 1.38 to 1.84 on eight, Kannada or Bengali text 2.05 to "
            "2.14 on two), 2027-01-02; confirmed the same day over 9,276 checkpoints of three tiers, whose "
            "largest at or above the floor, 893,655 over 424,551 tier tokens, reads 2.1049 under it",
        ),
    ),
    "gemini-4-neon": Cap(
        limit=983_040,
        ratio=CountRatio(
            figure=212_624 / 119_599,
            source="the usage field's prompt_tokens 212,624 on a post of 119,599 tier tokens, the largest at or "
            "above the floor among 589 posts there, measured 2027-01-02 over 9,276 checkpoints of three tiers",
        ),
    ),
    "gpt-6.3-astra": Cap(
        limit=922_000,
        ratio=CountRatio(
            figure=145_261 / 134_521,
            source="the usage field's prompt_tokens 145,261 on a post of 134,521 tier tokens, the largest at or "
            "above the floor among 963 posts there, measured 2027-01-02 over 9,276 checkpoints of three tiers",
        ),
    ),
    "grok-4.7": Cap(limit=500_000),
    "text-embedding-3-small": Cap(limit=8_192),
}

# What a source's runs are: an agent's sessions, or chats. Derived from the pillar by setting_of, carried by no record.
Setting = Literal["agentic", "chat"]

# The ordering inside every queue, a closed set of one: farthest-first traversal from the top-ranked survivor over the embeddings, the shortlist rank the tie-break.
Ordering = Literal["farthest_first"]

# A registry entry's relative weight in the split of its pillar's target, the owner's three tiers: 2.0 for a frontier or hard set, 1.0 for a solid one, 0.5 for a general one; an entry declaring none weighs 1.0. Strict, so a boolean never reads as a weight.
Weight = Annotated[float, Strict(), Field(gt=0, allow_inf_nan=False)]

# The tier a source's data goes to by its license: public, under a license in PUBLIC_LICENSES, or private.
TierWord = Literal["public", "private"]

# The licenses a public source may come under, each as the card writes it: CC-BY in its versions, MIT, Apache-2.0 and ODC-By. No license, a non-commercial or share-alike clause, mixed terms or gated terms is outside the table, so reads private alone.
PUBLIC_LICENSES = frozenset(
    {
        "CC-BY-1.0",
        "CC-BY-2.0",
        "CC-BY-2.5",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "MIT",
        "Apache-2.0",
        "ODC-BY",
    }
)

# The splits a tier may define, a closed set: a run selects a split's trajectories by name in place of a count.
Split = Literal["dev", "test"]

# A condition a profile may name: a lowercase word, hyphens inside it, at most CONDITION_LIMIT characters. A file
# lists each once in alphabetical order, so one set of conditions has one spelling, one hash and one rank.
CONDITION_WORD = r"[a-z]+(?:-[a-z]+)*"
CONDITION_LIMIT = 32
Condition = Annotated[
    str,
    Strict(),
    Field(pattern=rf"^{CONDITION_WORD}$", max_length=CONDITION_LIMIT),
    TEXT_RULE,
]

# The fragment a reader folder's files are laid over, never a profile itself, and the fields it may hold, which a sibling may leave out to inherit.
BASE_STEM = "base"
BASE_FILE = f"{BASE_STEM}.yaml"
BASE_FIELDS = ("reader", "conditions", "check")

# The folder of a profiles tier whose files stand alone, no base among them.
BASELINES = "baselines"

# <folder>/<stem> under a profiles tier, profiles/<tier>/: a profile file's path there without its suffix.
PROFILE_NAME = rf"{SOURCE_NAME}/{SOURCE_NAME}"

# What joins a set's member names into the set's name: outside PROFILE_NAME, so the join is unambiguous.
PLUS = "+"


class TierReason(Reason):
    """Every reason a tier file is refused for by a rule of its contract, each one fixed sentence, a slot taking a position alone."""

    LINE_BREAK = "holds a line break, one line is wanted"
    BLANK = "is blank"
    SHORT_FORM_BLANK = "line one, the short form, is blank"
    REPEAT = "gives entry {0} again as entry {1}"
    CONDITIONS_ORDER = "must list each condition once, in alphabetical order"
    HUMAN_TURNS_EXCEED = "exceeds turns"
    NULL_OPTIONAL = "is null: leave the key out"
    DRAFTED_ROOMIER = (
        "keeps more than the stored cut on a side, which a run cannot restore"
    )
    NULL_BASE_FIELD = (
        "is null: give it a value, or leave the key out to take the base's"
    )
    NULL_REQUIRED = "is null: give it a value"
    EMBEDDER_ALONE = "comes with the near-duplicate cosine, or neither comes"
    QUEUES_APART = "names another queues artifact than the tier's queues_sha256"
    SPLIT_AGAIN = "names a trajectory again"
    SPLIT_SHARED = "names a trajectory another split names"
    PUBLIC_UNLISTED_LICENSE = "is public under a license outside the allow list"
    KEPT_EXCEEDS_THRESHOLD = "head and tail together exceed the threshold"
    CHOSEN_OVER_TARGET = "chooses more than the target"
    DOMAIN_UNSHARED = "gives some of the five domains no share"
    DOMAIN_SOURCE_UNKNOWN = "names a source the split lacks"
    DOMAIN_SUM_DISAGREES = "is not the sum of the source's counts over the domains"
    PILLAR_AGAIN = "names a pillar again"


listed(TierReason)


def style_of(session_model: str | None) -> Style:
    """The style a session's model picks: the first of STYLE_TOKENS whose tokens meet the word tokens of the lowercased id, opencode for every other model and for a session with none, a chat source's."""

    if session_model is None:
        return "opencode"

    tokens = set(re.findall(r"[a-z0-9]+", session_model.lower()))
    for style, words in STYLE_TOKENS:
        if tokens & words:
            return style

    return "opencode"


def cap_key(model_id: str) -> str | None:
    """The WINDOW_CAPS key the model matches: the id as the endpoint knows it, else its last slash segment, which a gateway's provider prefix sits before; None for a model the table lacks."""

    if model_id in WINDOW_CAPS:
        return model_id

    segment = model_id.rpartition("/")[2]
    if segment in WINDOW_CAPS:
        return segment

    return None


def window_cap(model_id: str) -> int | None:
    """The most tier tokens one request to the model may carry: its WINDOW_CAPS row, by cap_key, read as the limit over the count ratio, floored; None for a model the table lacks, which stays uncapped.

    A gateway's provider prefix sits before the slash segment, and a row with no measurement reads
    as its limit alone. Each limit is the most tokens one request may carry, in the provider's own count: the
    documented input limit where the provider states one; the context window less the max output
    where it states those two; and the measured limit, dated, with the provider's own line, where
    the route's refusal differs from the page; a provider that states none of these has no row, so
    its models stay uncapped. The pages were read 2027-01-02:
      Anthropic, "Claude Opus 5.5": context window 1M tokens, max output 128K; the route's
        refusals of 2027-01-01 and 2027-01-02 read `prompt is too long: N tokens > 1000000 maximum`,
        so the enforced limit is the window, 1,000,000; its page "Context windows", under
        "Context window overflow behavior", says the prompt-alone check is the one refusal on 4.5
        and newer, a prompt plus max_tokens over the window being accepted and, if generation then
        reaches the context window limit, the reply stopped with model_context_window_exceeded,
        and the route sends no max_tokens.
      Google, "Gemini Neon": context window 1,048,576, unified input and output, max output 65,536;
        the route's refusal of 2027-01-02 read `prompt token count of 1026985 exceeds the limit of
        983040`, the window less the max output, 983,040.
      OpenAI, "GPT-6.3 Astra": maximum input tokens 922,000 of a 1,050,000 context window;
        "Vector embeddings": text-embedding-3-small max input 8192, which no window reads today.
      xAI, "Grok 4.7": context window 500,000 tokens, and the page's model data names
        maxPromptLength 500000 for grok-4.7, so the window is the prompt limit.
    The route counts a request in the tier's tokenizer, o200k_base on every chat tier today, and a
    provider that counts the same text higher refuses a request the limit admits in the tier's
    count, so a row carries a count ratio the fleet measured between the two counts on that model,
    the provider's over the tier's, with its instrument, text class and date, and the window is the
    limit over it. A row's ratio is the largest measured among posts at or above a tenth of its
    limit, the row's floor, where the cap binds: a small post's ratio runs high (a 6,090-token post
    counted 68,574 by its provider, 11.26 times over, while no post near a limit passed 2.14) and a
    text class counts differently (gemini's code-heavy text ran near 1.0 to 1.15 against the row's
    1.78; claude's Latin-script text 1.38 to 1.84 against the row's 2.14 on Kannada or Bengali
    text), so a lower figure is a new measurement on the row, never a guess, and a larger
    measurement at or above the floor tomorrow changes that row's figure and source alone; the
    largest ratio overall and the largest provider count seen are root check's continuations line
    to print beside each row's figure, red on a floored ratio over the row's or a count over the
    limit on a post the window admits. A model with no measurement is capped at its limit alone,
    and the provider's own refusal holds the session as before. A route that posts a token window
    takes its cap through Compactor or this function, and root check's continuations line reads
    each row through cap_key; no other place reads the table.
    """

    key = cap_key(model_id)
    if key is None:
        return None

    return WINDOW_CAPS[key].window


def setting_of(pillar: Pillar) -> Setting:
    """The setting the pillar derives: chat for the chat pillar, agentic for the four others."""

    if pillar == "chat":
        return "chat"

    return "agentic"


def absent_when_none(dumped: dict[str, object], key: str) -> dict[str, object]:
    """The dumped record without the key when its value is None: a field added after records were written, read as None when absent, so those records write the same bytes."""

    if dumped.get(key) is None:
        dumped.pop(key, None)

    return dumped


def is_blank(text: str) -> bool:
    """Whether the text is empty or whitespace alone, read by the contract's own engine: the one rule, for a boundary that names the row before the contract sees it.

    Python's re, pydantic's engine and a JSON Schema reader part on the whitespace class at a
    few code points (U+001C, U+0085, U+FEFF among them); the contract's reading decides. An
    ill-formed string, a lone surrogate, is not blank: the contract refuses it by its own kind.
    """

    try:
        NON_EMPTY.validate_python(text)
    except ValidationError as error:
        return all(each["type"] in BLANK_ERROR_TYPES for each in error.errors())

    return False


def one_line(text: str) -> str:
    """The text when it is one line that says something: no line break of str.splitlines's set, CR and the Unicode separators included, and not blank.

    Raises:
        RuleError: the text holds a line break, or is blank.
    """

    if text.splitlines() != [text]:
        raise RuleError((), TierReason.LINE_BREAK)

    if is_blank(text):
        raise RuleError((), TierReason.BLANK)

    return text


def short_form(rule: str) -> str:
    """Line one of a rule, its short form, as str.splitlines reads lines: what short.txt holds, what a joined rule's line one is made of, and what a contradictions row reads."""

    return rule.splitlines()[0]


def short_form_said(text: str) -> str:
    """The rule when its line one, the short form, says something, the lines read as str.splitlines reads them.

    Raises:
        RuleError: line one is blank.
    """

    lines = text.splitlines()
    if not lines or is_blank(lines[0]):
        raise RuleError((), TierReason.SHORT_FORM_BLANK)

    return text


def repeats_among(entries: list[object]) -> list[tuple[Ordinal, Ordinal]]:
    """Every entry given again among the entries that are strings, each as its first position and the later one, counted from one through the renderer's counting, never the text, which is the file's own."""

    first_at: dict[str, Ordinal] = {}
    repeats = []
    for place, entry in ordinals(entries):
        if not isinstance(entry, str):
            continue

        earlier = first_at.setdefault(entry, place)
        if earlier != place:
            repeats.append((earlier, place))

    return repeats


def refused_whole(
    title: str, refusals: list[RuleError], value: object
) -> ValidationError:
    """One ValidationError carrying every refusal of a list judged whole, each as a validator's own error at the list itself, so pydantic puts the field's location before each."""

    return ValidationError.from_exception_data(
        title,
        [
            InitErrorDetails(
                type=PydanticCustomError(
                    "value_error", "Value error, {refusal}", {"refusal": refusal}
                ),
                loc=(),
                input=value,
            )
            for refusal in refusals
        ],
    )


def judged(
    value: object,
    handler: ValidatorFunctionWrapHandler,
    verdict: Callable[[list[object]], list[RuleError]],
) -> list[str]:
    """The list's items validated and the list judged whole in one run, so a malformed item never hides what the verdict finds among the well-formed ones: the items' own errors at their places, and the verdict's each as one more.

    Args:
        value: the list as given, or whatever else the file gave, which is the handler's one problem.
        handler: the items' own validation.
        verdict: what is wrong with a list, none when nothing: run over the converted items when every item passes, else over the items as given, at their given places, the ones that are no strings skipped.

    Raises:
        ValidationError: the items' errors with the verdict's added when both are found, or the verdict's alone when every item is well formed.
    """

    try:
        entries = handler(value)
    except ValidationError as error:
        if not isinstance(value, list):
            raise

        found = verdict(value)
        if not found:
            raise

        details = [*error.errors(), *refused_whole(error.title, found, value).errors()]
        refuse(
            ValidationError.from_exception_data(
                error.title,
                [
                    InitErrorDetails(
                        type=PydanticCustomError(
                            each["type"], each["msg"], each.get("ctx")
                        ),
                        loc=each["loc"],
                        input=each["input"],
                    )
                    for each in details
                ],
            )
        )

    found = verdict(list(entries))
    if found:
        raise refused_whole("list", found, value)

    return entries


def repeated(entries: list[object], place: tuple[str, ...] = ()) -> list[RuleError]:
    """The refusals of a list that gives an entry again, one per repeat by its two positions, each at `place`, none when none repeats; an item that is no string is skipped and keeps its place."""

    return [
        RuleError(place, TierReason.REPEAT, earlier, later)
        for earlier, later in repeats_among(entries)
    ]


def entries_once(entries: list[str], what: str) -> list[str]:
    """The entries when none repeats, else every repeat refused at once, in the form judged() raises.

    Args:
        entries: the list as given.
        what: the list's field, each refusal's place, where the location does not say it.

    Raises:
        ValidationError: an entry is given again, every repeat said by its two positions.
    """

    refusals = repeated(list(entries), (what,))
    if refusals:
        raise refused_whole(what, refusals, entries)

    return entries


def is_condition(value: object) -> TypeGuard[str]:
    """Whether the value is a condition word by the contract's own rule, CONDITION_WORD within CONDITION_LIMIT: what the verdict over a list with a malformed item judges, the well-formed ones alone."""

    return (
        isinstance(value, str)
        and len(value) <= CONDITION_LIMIT
        and re.fullmatch(CONDITION_WORD, value) is not None
    )


def out_of_order(conditions: list[object]) -> list[RuleError]:
    """The refusal of conditions not listed once each in alphabetical order, judged over the well-formed words, none when they are; never normalised, so one set of conditions has one spelling, one hash and one rank."""

    words = [condition for condition in conditions if is_condition(condition)]
    if words != sorted(set(words)):
        return [RuleError((), TierReason.CONDITIONS_ORDER)]

    return []


def once_and_well_formed(
    value: object, handler: ValidatorFunctionWrapHandler
) -> list[str]:
    """A list of lines or names: each item well formed, none given again, both judged in one run."""

    return judged(value, handler, repeated)


def once_and_sorted(value: object, handler: ValidatorFunctionWrapHandler) -> list[str]:
    """A list of conditions: each item a condition word, the well-formed ones once each in alphabetical order, both judged in one run."""

    return judged(value, handler, out_of_order)


# These aliases name their validators, so they sit below them rather than in the constants block.

# One line that says something: a reader line, a check line, a source line. A string alone, never a coerced value.
Line = Annotated[
    str, Strict(), Field(min_length=1), AfterValidator(one_line), TEXT_RULE
]

# A block whose line one, the rule's short form, says something.
Rule = Annotated[
    str, Strict(), Field(min_length=1), AfterValidator(short_form_said), TEXT_RULE
]

# A profile's conditions, each once in alphabetical order, a list alone, so a YAML !!set never passes in a per-process order, the malformed words and the order judged in one run.
Conditions = Annotated[list[Condition], Strict(), WrapValidator(once_and_sorted)]

# Lines given at all are at least one and none twice, the items and the repeats judged in one run: an empty list and an absent field would be two spellings of none.
Lines = Annotated[
    list[Line], Strict(), Field(min_length=1), WrapValidator(once_and_well_formed)
]


def session_ref(source: str, session: str) -> str:
    """A session reference as a pointer carries it, <source>/<id>: a record's own content, which no line carries."""

    return f"{source}/{session}"


class SourceBase(Contract):
    """What every source record states: its pillar, its family, where it is published, its license and the tier that license sends its data to, with the rule a public source keeps. ChatSource and AgenticSource narrow the pillar and the family."""

    model_config = ConfigDict(extra="forbid")

    pillar: Pillar = Field(
        description="The pillar the source belongs to, which its setting derives from: chat for chat, agentic for the four others."
    )
    family: Family = Field(
        description="The family the sessions belong to, which the run fills a haystack from; chat for a chat source."
    )
    source_url: NonEmpty = Field(description="Where the source is published.")
    license: NonEmpty = Field(
        description="The license the sessions come under, its text in LICENSE.md beside this file."
    )
    tier: TierWord = Field(
        description="The tier the source's data goes to by its license, public or private."
    )

    @property
    def setting(self) -> Setting:
        """The setting the pillar derives."""

        return setting_of(self.pillar)

    @model_validator(mode="after")
    def public_under_a_listed_license(self) -> Self:
        """A public source comes under a license of PUBLIC_LICENSES, so no license, a non-commercial or share-alike clause, mixed or gated terms never reads public.

        Raises:
            RuleError: the tier is public and the license outside the table.
        """

        if self.tier == "public" and self.license not in PUBLIC_LICENSES:
            raise RuleError(("tier",), TierReason.PUBLIC_UNLISTED_LICENSE)

        return self


class ChatSource(SourceBase):
    """A source of chats, of the chat pillar and the chat family, whose sessions name no session model."""

    pillar: Literal["chat"]
    family: Literal["chat"]


class AgenticSource(SourceBase):
    """A source of an agent's sessions, of one agentic pillar and one agentic family, whose sessions name the session model."""

    pillar: AgenticPillar
    family: AgenticFamily


class Source(
    ContractRules,
    RootModel[Annotated[ChatSource | AgenticSource, Field(discriminator="pillar")]],
    metaclass=ContractMeta,
):
    """sources/<source>/source.yaml: a chat source or an agentic one, told apart by pillar, so a chat source of an agentic family cannot be written."""


class Dataset(Contract):
    """A text the source itself ships."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dataset"]


class Human(Contract):
    """A text a person wrote."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["human"]


# The reasoning effort a drafter runs under: one the request sends as reasoning_effort, or none, which sends no effort.
type Reasoning = Literal["low", "medium", "high", "none"]

# What a query asks for: one more thing the session did, found or decided, or the one full account of what the session did.
type QueryKind = Literal["normal", "full_detail"]


class ModelRef(Contract):
    """One model with the reasoning effort it ran under: a drafter in the record, and the shape a model author adds its kind to."""

    model_config = ConfigDict(extra="forbid")

    id: ModelId = Field(description="The model's id, as its provider names it.")
    reasoning: Reasoning = Field(
        description="The reasoning effort the model ran under, none when no effort was asked of it."
    )


class Model(ModelRef):
    """A text one model drafted: the model with its effort, the kind that tells it from the dataset and a human, and per scorer the score that kept the text, so the dataset's and a person's text has no place for a score."""

    kind: Literal["model"]
    scores: dict[ModelId, Score] = Field(
        min_length=1,
        # Ajv reads patternProperties as a shape for matching keys and lets any other key through, so the map is closed.
        json_schema_extra={"additionalProperties": False},
        description="Per scorer, by its id as its provider names it, the score that kept the text; never empty.",
    )


class Drafter(ModelRef):
    """A drafter in the drafting record: the model with its effort and the endpoint group its calls went through, so two groups serving one id stay two entries."""

    endpoint: GroupName = Field(
        description="The endpoint group the drafter's calls went through, by the name --endpoint gave it, never its URL or key."
    )


# Who wrote a query or a fact, told apart by kind, never a magic string.
Author = Annotated[Dataset | Human | Model, Field(discriminator="kind")]


class Fact(Contract):
    """One fact a reply must hold, with who wrote it, a model author carrying its scores."""

    model_config = ConfigDict(extra="forbid")

    text: NonEmpty = Field(description="The fact as the grader reads it.")
    author: Author = Field(description="Who wrote the fact.")


class Query(Contract):
    """One query asked on the trajectory: what it asks for, who wrote it, a model author carrying its scores, and its facts."""

    model_config = ConfigDict(extra="forbid")

    prompt: NonEmpty = Field(description="The query as asked.")
    kind: QueryKind = Field(
        description="What the query asks for: normal, one more thing the session did, found or decided, or full_detail, a full account of what the session did."
    )
    author: Author = Field(description="Who wrote the query.")
    facts: Annotated[list[Fact], Strict(), Field(min_length=1)] = Field(
        description="The facts a reply is judged against, whose texts' hash is the list's key. Never empty, since an empty list grades nothing."
    )


class Thresholds(Contract):
    """The two cutoffs the pipeline kept a drafted text under: the least score, and the most similarity to one already kept."""

    model_config = ConfigDict(extra="forbid")

    score: Score = Field(description="The least score a candidate needed to stay.")
    similarity: Score = Field(
        description="The most similarity to a kept candidate a later one could have and stay."
    )


class Drafting(Contract):
    """How a tier's model-drafted queries and facts were drafted, once per tier: the drafters, the models that scored each candidate against the session, the embedding model that de-duplicated them top down, and the cutoffs."""

    model_config = ConfigDict(extra="forbid")

    drafters: Annotated[list[Drafter], Strict(), Field(min_length=1)] = Field(
        description="The models that wrote candidates, in order, each on the endpoint group its calls went through."
    )
    scorers: Annotated[list[ModelId], Strict(), Field(min_length=1)] = Field(
        description="The scoring models' ids, in order, the keys a model author's scores carry."
    )
    pilot_scorers: Annotated[list[ModelId], Strict()] = Field(
        default_factory=list,
        exclude_if=lambda scorers: not scorers,
        description="The models that scored every candidate beside the scorers, each score recorded under its id on the author and never averaged; empty, and left out of a written file, for none.",
    )
    embedder: ModelId = Field(description="The embedding model's id.")
    thresholds: Thresholds = Field(description="The cutoffs the selection ran under.")


class Trajectory(Contract):
    """A drafted trajectory, the draft's record of one task before the writer writes its row: its session by reference and its queries."""

    model_config = ConfigDict(extra="forbid")

    session: SessionRef = Field(
        description="The task's own session, as <source>/<id>, in this tier."
    )
    queries: Annotated[list[Query], Strict(), Field(min_length=1)] = Field(
        description="The queries asked, in order, each with its facts."
    )


class ProfileRecord(Contract):
    """What the two profile shapes share: a key given as null is refused at its own field, so an optional field has one written form, its absence, and a null's problem is reported beside every other field's."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def not_null(cls, value: object, info: ValidationInfo) -> object:
        """A field is given or left out, never given as null, the refusal saying which applies: an optional field is left out, a required one takes a value, and one a base may supply may be left out to take the base's."""

        if value is not None:
            return value

        name = str(info.field_name)
        if not cls.model_fields[name].is_required():
            raise RuleError((), TierReason.NULL_OPTIONAL)

        if name in BASE_FIELDS:
            raise RuleError((), TierReason.NULL_BASE_FIELD)

        raise RuleError((), TierReason.NULL_REQUIRED)


class ReaderBase(ProfileRecord):
    """profiles/<tier>/<reader>/base.yaml: what the reader's files share, any subset of the reader line, the conditions and the check lines, each laid under a sibling's own. A fragment, never a profile, so no rule and no sources."""

    reader: Line | None = Field(
        default=None,
        exclude_if=lambda reader: reader is None,
        description="One line naming the reader, for every sibling that names none.",
    )
    conditions: Conditions | None = Field(
        default=None,
        exclude_if=lambda conditions: conditions is None,
        description="The reader's conditions, for every sibling that lists none.",
    )
    check: Lines | None = Field(
        default=None,
        exclude_if=lambda check: check is None,
        description="The reader's check lines, for every sibling that gives none.",
    )


class Profile(ProfileRecord):
    """A reader profile resolved: a file's fields over the base beside it. Named by its path under its profiles tier, profiles/<tier>/, without the suffix, and hashed over its canonical JSON."""

    reader: Line = Field(description="One line naming the reader.")
    conditions: Conditions = Field(
        description="The reader's conditions, each a lowercase word, once in alphabetical order, empty for a general reader. The first ranks the profile among a set's members."
    )
    rule: Rule = Field(
        description="The rule, any length. Its first line is the short form."
    )
    check: Lines | None = Field(
        default=None,
        exclude_if=lambda check: check is None,
        description="The reader's criteria of a digestible reply, questions a judge answers yes or no, one per line, none twice. Left out when the profile has none.",
    )
    sources: Lines | None = Field(
        default=None,
        exclude_if=lambda sources: sources is None,
        description="The documents the rule was written from, one line each, none twice. Left out when there are none.",
    )


def member_rank(name: str, profile: Profile) -> tuple[int, str, str]:
    """A member's place in a set: by its first condition's word in alphabetical order, a member with none after every member with one, ties by the whole name."""

    if profile.conditions:
        return 0, profile.conditions[0], name

    return 1, "", name


def ordered(members: Mapping[str, Profile]) -> list[str]:
    """A set's members' names in the set's one order, member_rank's, whatever order the members came in."""

    return sorted(members, key=lambda name: member_rank(name, members[name]))


def set_name(members: Mapping[str, Profile]) -> str:
    """A set's name, never stored: its members' names joined by PLUS in ordered's order, so one set has one name whatever order its members came in."""

    return PLUS.join(ordered(members))


class Truncation(Contract):
    """The tool-output truncation a tier's sessions were written under, declared in tier.yaml beside the tokenizer whose tokens its sizes count.

    The transformation by name and version, and its three sizes as data, so the raw is reproducible
    from the source and a later value is a second tier, never a drift. Frozen, so a tier's sessions
    are held to one of these as to one tokenizer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: TruncationName = Field(
        description="The transformation: head_tail, an oversized tool output cut to its head and its tail, the dropped token count stored beside them and rendered as a marker at read."
    )
    version: TruncationVersion = Field(
        description="The transformation's version; a tier under another is not this build's."
    )
    threshold: Annotated[int, Field(strict=True, ge=1)] = Field(
        description="The most tokens a tool output keeps whole; one over it is cut."
    )
    head: Count = Field(
        description="The most tokens of a cut output's start that are kept."
    )
    tail: Count = Field(
        description="The most tokens of a cut output's end that are kept."
    )

    @model_validator(mode="after")
    def kept_within_threshold(self) -> Self:
        """The head and the tail together fit under the threshold, so what a cut keeps of an output is never more than an output keeps whole; the marker a renderer adds comes on top of the kept text.

        Raises:
            RuleError: head and tail together exceed the threshold.
        """

        if self.head + self.tail > self.threshold:
            raise RuleError((), TierReason.KEPT_EXCEEDS_THRESHOLD)

        return self

    def within(self, bound: Truncation) -> bool:
        """Whether this cut keeps no more than `bound` on any side: threshold, head and tail each at most the bound's, so a cut under this one is a recut of a cut under the bound and restores nothing."""

        return (
            self.threshold <= bound.threshold
            and self.head <= bound.head
            and self.tail <= bound.tail
        )


class Embedder(Contract):
    """The embedding model a tier's near-duplicate check ran under: the endpoint group its rows were filled through, by name, and the id the route was asked, the two fields the rows carry as NAME:model."""

    model_config = ConfigDict(extra="forbid")

    endpoint: GroupName = Field(
        description="The endpoint group, by the name --endpoint gave it, never its URL or key."
    )
    model: ModelId = Field(
        description="The embedding model's id, as the route names it."
    )

    def grouped(self) -> str:
        """The embedder as the rows carry it, NAME:model."""

        return f"{self.endpoint}:{self.model}"


class CompactionPrompt(Contract):
    """One style's compaction prompt as tier.yaml pins it: the harness product and version the prompt was edited from, and the sha256 of the edited text, which every continuation row of the style names as its prompt_sha256."""

    model_config = ConfigDict(extra="forbid")

    product: NonEmpty = Field(
        description="The harness product the prompt was edited from, as the product names itself."
    )
    version: NonEmpty = Field(
        description="The product's version the prompt was taken from, as the product spells it."
    )
    sha256: Hash = Field(
        description="The sha256 of the edited prompt's text, what a continuation row of the style names as its prompt_sha256."
    )


class ContinuationSpec(Contract):
    """How a tier's continuations were written, once per tier: per style the compaction prompt, every style of the closed set with its entry, and the reviewer prompt every continuation was held against."""

    model_config = ConfigDict(extra="forbid")

    prompts: dict[Style, CompactionPrompt] = Field(
        # The keys are the closed set and a mapping holds each once, so the count alone says every style has its prompt. Ajv lets a key outside an enum through unless the names are closed too.
        min_length=len(STYLES),
        json_schema_extra={"propertyNames": {"enum": list(STYLES)}},
        description="Per style, the compaction prompt the continuations of that style were written under; every style of the closed set has its entry.",
    )
    reviewer_prompt_sha256: Hash = Field(
        description="The sha256 of the reviewer prompt's text, the second stage every continuation passed, one for every style, which every continuation row names as its reviewer_prompt_sha256."
    )


class SourceShare(Contract):
    """One source in the split of its pillar's target: the weight the registry declared for it and the trajectories the split chose from it."""

    model_config = ConfigDict(extra="forbid")

    weight: Weight = Field(
        description="The relative weight the registry declared for the source."
    )
    chosen: Count = Field(
        description="The trajectories the split chose from the source: its share of the target by weight after the water-filling, or every one its pool held when the pool was short of its share."
    )


class DomainShare(Contract):
    """One domain in the research split: its weight among the five and the trajectories chosen from each source within it."""

    model_config = ConfigDict(extra="forbid")

    weight: Weight = Field(
        description="The domain's relative weight among the five, the first level of the research split."
    )
    chosen: dict[SourceName, Count] = Field(
        description="Per source with runs in the domain, the trajectories chosen from it there; a source with no run in the domain is left out."
    )


class SharesBase(Contract):
    """What the split of every pillar's target records: the pillar, the target, and every source's weight and count. PillarShares and ResearchShares narrow the pillar, the research pillar's split going by domain first."""

    model_config = ConfigDict(extra="forbid")

    pillar: Pillar = Field(description="The pillar whose target the split shared out.")
    target: Count = Field(description="The trajectories the pillar was to hold.")
    sources: dict[SourceName, SourceShare] = Field(
        description="Per source of the pillar, in the registry's order, its weight and the trajectories chosen from it."
    )

    @model_validator(mode="after")
    def chosen_within_target(self) -> Self:
        """The counts chosen sum to the target, or to less when every pool together held less.

        Raises:
            RuleError: the counts sum past the target.
        """

        if sum(share.chosen for share in self.sources.values()) > self.target:
            raise RuleError(("sources",), TierReason.CHOSEN_OVER_TARGET)

        return self


class PillarShares(SharesBase):
    """The split of a coding, data, assistant or chat pillar's target: one level, the sources by weight."""

    pillar: OneLevelPillar


class ResearchShares(SharesBase):
    """The split of the research pillar's target: the five domains by weight first, then each domain's sources by weight, water-filled within and across the domains."""

    pillar: Literal["research"]
    domains: dict[Domain, DomainShare] = Field(
        description="Per domain, every one of the five in the contract's order, its weight and the trajectories chosen from each source within it; a domain with no run reads an empty mapping."
    )

    @model_validator(mode="after")
    def every_domain_shared(self) -> Self:
        """Every one of the five domains has its share, so a hand-built record is never partial.

        Raises:
            RuleError: some of the five have no share.
        """

        if any(domain not in self.domains for domain in DOMAINS):
            raise RuleError(("domains",), TierReason.DOMAIN_UNSHARED)

        return self

    @model_validator(mode="after")
    def domains_sum_to_the_sources(self) -> Self:
        """Every source a domain names is among the sources, and a source's count is the sum of its counts over the domains.

        Raises:
            RuleError: a domain naming a source the split lacks, or a source whose count the domains sum otherwise, each by its key, which the renderer says by position among the mapping's keys.
        """

        for domain, share in self.domains.items():
            for name in share.chosen:
                if name not in self.sources:
                    raise RuleError(
                        ("domains", domain, "chosen", name),
                        TierReason.DOMAIN_SOURCE_UNKNOWN,
                    )

        for name, share in self.sources.items():
            by_domain = sum(d.chosen.get(name, 0) for d in self.domains.values())
            if by_domain != share.chosen:
                raise RuleError(
                    ("sources", name, "chosen"), TierReason.DOMAIN_SUM_DISAGREES
                )

        return self


# A pillar's split as tier.yaml records it, told apart by pillar, so a research split without its domains cannot be written.
Shares = Annotated[PillarShares | ResearchShares, Field(discriminator="pillar")]


class Selection(Contract):
    """How the tier's trajectories were chosen from the shortlist: the ordering inside every bucket by name, the cap, each pillar's split by relative weights, and the queues artifact the draft consumed, by its hash."""

    model_config = ConfigDict(extra="forbid")

    algorithm: Ordering = Field(
        description="The ordering inside every bucket: farthest-first traversal from the top-ranked survivor over the embeddings, the shortlist rank the tie-break."
    )
    cap: Score = Field(
        description="The most of a bucket's quota one source takes while another source can still take, as a fraction of the quota."
    )
    shares: Annotated[list[Shares], Strict()] = Field(
        description="Per pillar of the tier, its split: the target, each source's weight and the count chosen, the research pillar's by domain; no pillar twice."
    )
    queues: Hash = Field(
        description="The sha256 of the queues artifact the draft consumed, lowercase hex, which names the shortlist and the dedup report it was built from."
    )

    @model_validator(mode="after")
    def one_split_per_pillar(self) -> Self:
        """Every pillar's split is recorded once.

        Raises:
            RuleError: a split naming a pillar an earlier one names, by its place.
        """

        seen: set[str] = set()
        for index, split in enumerate(self.shares):
            if split.pillar in seen:
                raise RuleError(("shares", index), TierReason.PILLAR_AGAIN)

            seen.add(split.pillar)

        return self
