"""The public names a --sources-dir tree imports, re-exported from one module, so a sources tree outside this repository names this module alone and this tree moves its own modules freely behind it.

The members are the names a --sources-dir tree may import, frozen as data in
packages/bench/tests/data/adapters/members.txt by module and name: a member added or dropped is an edit of the
list and of this module together, and a public rename or move of a member turns
packages/bench/tests/test_facades.py red here, before any import in that tree breaks. Each
member keeps its public name, a module where the tree takes a module (parquet, hub, strict_yaml)
and a name where it takes a name; nothing is defined here.
"""

from thirdviewbench import code
from thirdviewbench.cli import build_parser
from thirdviewbench.contracts.claude_code import CLAUDE_CODE_MARKERS
from thirdviewbench.contracts.code import TreeCode
from thirdviewbench.contracts.refusal import RefusalError, RuleError
from thirdviewbench.contracts.root import (
    MODEL_ID,
    AgenticPillar,
    Domain,
    Pillar,
    Timestamp,
    is_blank,
)
from thirdviewbench.contracts.sessions import HarnessSessionId, uuid_text
from thirdviewbench.contracts.survey.companion import (
    Companion,
    CompanionRevision,
)
from thirdviewbench.contracts.survey.declared import (
    FileEntry,
    FolderEntry,
    GlobEntry,
    IntRange,
)
from thirdviewbench.contracts.survey.hub import DiskFiles, HubCommit
from thirdviewbench.contracts.survey.run import (
    DOMAIN_OUTSIDE_FIVE,
    PER_RUN,
    Arguments,
    EndKind,
    Grading,
    Message,
    OpenerPlace,
    Run,
    ToolCall,
    TurnKind,
)
from thirdviewbench.contracts.survey.tiers import FileTiers, TierRow, TiersFile
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.audit.call.tokens import WORDS
from thirdviewbench.data.survey import run
from thirdviewbench.data.survey.rules.filters import complete
from thirdviewbench.data.survey.rules.tiers import SHIPPED, read_table, shipped_tiers
from thirdviewbench.data.survey.run import Options, planned, survey
from thirdviewbench.data.survey.sources import companion
from thirdviewbench.data.survey.sources.declared import (
    OUTSIDE_DECLARED,
    Boundary,
    OutsideDeclaredError,
    RefusedError,
    declared_path,
    failure_kind,
    refusal,
    skipped,
)
from thirdviewbench.data.survey.sources.formats import (
    atif,
    atif_v1,
    claude_code,
    codex_exec,
    csv_conversations,
    dsh,
    harness_events,
    hub,
    jsonl,
    markup,
    openai_messages,
    openai_responses,
    parquet,
    provider_bodies,
    sse,
    zip_members,
)
from thirdviewbench.data.survey.sources.formats.atif import NO_STEPS
from thirdviewbench.data.survey.sources.formats.claude_code import (
    NO_STOP_REASON,
    NO_TURNS,
)
from thirdviewbench.data.survey.sources.formats.console_log import (
    BEFORE_MARKER,
    CONSOLE_TEXT,
    FAILED_JSON,
    ConsoleLog,
    Record,
    read_log,
    read_stream,
)
from thirdviewbench.data.survey.sources.formats.folder import (
    files_under,
    folder_above,
    folders_under,
    read_bytes,
    read_json,
    whole,
)
from thirdviewbench.data.survey.sources.formats.markup import QWEN3_XML, lifted
from thirdviewbench.data.survey.sources.formats.nebius_trajectory import (
    COLUMNS,
    trajectory_run,
)
from thirdviewbench.data.survey.sources.formats.openai_messages import (
    RESULT_ID,
    turn_of,
)
from thirdviewbench.data.survey.sources.formats.tar_zstd import (
    members_of,
)
from thirdviewbench.data.survey.sources.loader import package_name, registries
from thirdviewbench.data.survey.sources.records import (
    ARGUMENTS_MALFORMED,
    DOMAIN_OUTSIDE_TABLE,
    FIELD_ABSENT,
    PART_WITHOUT_WORDS,
    Call,
    CompanionField,
    CompanionFiles,
    ExcludedRowError,
    Reader,
    Row,
    RowGroup,
    RowShapeError,
    Source,
    Turn,
    Unparsed,
    agentic_source,
    category_of,
    chat_source,
    content_of,
    declared,
    domain_of,
    domained,
    marks_result,
    message_named,
    nonempty,
    number,
    outside_the_five,
    placed,
    registered,
    rendered,
    rendered_call,
    run_named,
    text_of,
    turns_of,
    typed,
)
from thirdviewbench.data.survey.sources.registry import NAME
from thirdviewbench.readers import strict_yaml
from thirdviewbench.readers.json_line import JsonLineError, every_line_of, loaded_json
from thirdviewbench.readers.json_text import (
    DIGITS,
    FLOAT_RANGE,
    LONG_INTEGER,
    MALFORMED,
    NESTED,
    NESTING,
    JSONTextError,
    dumps,
    json_value,
)
from thirdviewbench.readers.refused import why
from thirdviewbench.readers.unread import unread_kind
from thirdviewbench.workers import ROOT

__all__ = [
    "ARGUMENTS_MALFORMED",
    "BEFORE_MARKER",
    "CLAUDE_CODE_MARKERS",
    "COLUMNS",
    "CONSOLE_TEXT",
    "DIGITS",
    "DOMAIN_OUTSIDE_FIVE",
    "DOMAIN_OUTSIDE_TABLE",
    "FAILED_JSON",
    "FIELD_ABSENT",
    "FLOAT_RANGE",
    "LONG_INTEGER",
    "MALFORMED",
    "MODEL_ID",
    "NAME",
    "NESTED",
    "NESTING",
    "NO_STEPS",
    "NO_STOP_REASON",
    "NO_TURNS",
    "OUTSIDE_DECLARED",
    "PART_WITHOUT_WORDS",
    "PER_RUN",
    "QWEN3_XML",
    "RESULT_ID",
    "ROOT",
    "SHIPPED",
    "WORDS",
    "AgenticPillar",
    "Arguments",
    "Boundary",
    "Call",
    "Companion",
    "CompanionField",
    "CompanionFiles",
    "CompanionRevision",
    "ConsoleLog",
    "DiskFiles",
    "Domain",
    "EndKind",
    "ExcludedRowError",
    "FileEntry",
    "FileTiers",
    "FolderEntry",
    "GlobEntry",
    "Grading",
    "HarnessSessionId",
    "HubCommit",
    "IntRange",
    "JSONTextError",
    "JsonLineError",
    "Message",
    "OpenerPlace",
    "Options",
    "OutsideDeclaredError",
    "Pillar",
    "Reader",
    "Record",
    "RefusalError",
    "RefusedError",
    "Retry",
    "Row",
    "RowGroup",
    "RowShapeError",
    "RuleError",
    "Run",
    "Source",
    "TierRow",
    "TiersFile",
    "Timestamp",
    "ToolCall",
    "TreeCode",
    "Turn",
    "TurnKind",
    "Unparsed",
    "agentic_source",
    "atif",
    "atif_v1",
    "build_parser",
    "category_of",
    "chat_source",
    "claude_code",
    "code",
    "codex_exec",
    "companion",
    "complete",
    "content_of",
    "csv_conversations",
    "declared",
    "declared_path",
    "domain_of",
    "domained",
    "dsh",
    "dumps",
    "every_line_of",
    "failure_kind",
    "files_under",
    "folder_above",
    "folders_under",
    "harness_events",
    "hub",
    "is_blank",
    "json_value",
    "jsonl",
    "lifted",
    "loaded_json",
    "marks_result",
    "markup",
    "members_of",
    "message_named",
    "nonempty",
    "number",
    "openai_messages",
    "openai_responses",
    "outside_the_five",
    "package_name",
    "parquet",
    "placed",
    "planned",
    "provider_bodies",
    "read_bytes",
    "read_json",
    "read_log",
    "read_stream",
    "read_table",
    "refusal",
    "registered",
    "registries",
    "rendered",
    "rendered_call",
    "run",
    "run_named",
    "shipped_tiers",
    "skipped",
    "sse",
    "strict_yaml",
    "survey",
    "text_of",
    "trajectory_run",
    "turn_of",
    "turns_of",
    "typed",
    "unread_kind",
    "uuid_text",
    "whole",
    "why",
    "zip_members",
]
