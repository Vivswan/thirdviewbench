"""The provenance and licence forms no prompt-bearing line of a profile carries, a fixed table of form families over normalised lines, and the lines that refuse a profile holding one: by the field, the line's number and the family's name, never the text.

A profile's reader line opens every grader request and its rule is the text the replay and the skill carry
whole, so those two fields are walked. The check lines are the judge's questions, the sources lines cite by
design and profiles/NOTICES.md keeps the attributions, so those stay outside the walk.

The construction. Every line is normalised first: its whitespace runs collapsed to one space, the indent
YAML keeps past the block's gone with them, and the one sanctioned content example, GOV.UK's 'Apply for a
driving licence', taken out. Each row then matches a family of forms over that line, never the words of one
line the tiers once carried, case aside except where a capital is the signal (a From opening's title, the
name after by, the words after (c)); a family's verbs and nouns are read by their stems (licen, copyright,
republish, reproduc), so an inflection is inside by construction, and the credit row reads the participle
forms alone (written by, compiled by), never a stem an imperative shares. The guard's unit is the normalised
line: a line carrying two sentences is judged as one. The reuse row reads the line's words: the line
casefolded, a possessive 's taken off a word's end as a unit and the apostrophes left
dropped (university's reads university, can't reads cant), then cut on every run of characters that are
neither letters nor digits, so a dash, a slash, an underscore, an emphasis mark or a quote of any script
ends a word and nothing fuses; a stem is read in a word with its hyphenated parts joined (re-use reads
reuse), a phrase in the parts cut (use of, subject to), and a whole word of a family in every contiguous
join of a word's parts (no-re-use yields no and reuse), so no family depends on one cut, at one cost: a
hyphenated compound holding a family word (copy-edit, copy-paste) yields that word. It fires on the document-terms shape
alone, three sets in one line: a reuse activity (a stem such as reproduc, distribut, reprint, duplicate inside
one word, never across two, a whole word of the reuse, copy, photocopy and share families, or the phrase
use of or personal use), a restriction (a stem such as restrict, prohibit, forbid, permiss, licen,
unlawful, illegal, approv, clearance, proscribe, revoke inside one word, a whole word of the ban, bar, allow,
limit and permit families, a phrase such as subject to, prior written agreement, reserves the right, once
per, or a whole word among the negation and limit markers: no, not, never, without, nor, cannot, cant,
wont, only, solely, exclusively, strictly, and non as a prefix a hyphen cut off,
and every auxiliary with n't, isnt, arent, dont, mustnt, shouldnt and the rest, generated from one list),
and a terms anchor of the licence family alone (a whole word among terms, term, permission and
permissions, or the licence stems licen and copyright inside a word). A stem shorter than five letters is
never a containment stem but a whole-word family, since ban is inside banner, bar inside sidebar and shar
inside sharp, and so are allow, limit, permit and reuse, inside shallow, delimiter, permittee and
chartreuse, so the short containment stems left are licen, forbid and approv (licentious the one cost of
licen); terms and permission are whole words because containment of term would reach determine and
terminal, words a reader's own instruction uses; the licence stems appear in no reader instruction; reuse
is an activity and no anchor, since the public guide's own "do not reuse the same link text" is a reader's
instruction; the nouns a document is called by (document, guide, note, post, poster, publisher,
university) are no anchor, since a reader's persona paragraph names the documents she reads beside a
negation and a copy or a share, and a licensed quotation is no author's to reword. Precision over recall
for this row: a reader's own negated instruction (do not copy the question into the reply), a bare
prohibition and a reuse line naming the document alone carry no anchor and pass by design, since the other
eight rows catch the openings, the licence words, the URLs, the credits and the changes notices. The copyright row is the symbol, the word, all rights reserved, or (c) with a year, with
capitalised words and any run of connecting words before a holder token or a year, a comma allowed before
either, or with a capitalised name alone to the line's end. The credit row is an
attribution participle with by, or by and a name of two or more capitalised words with any run of
connecting words, opening a line or after a comma. The provenance row is a verb with from. The changes row names the
source or the change: a Changes opening, changes made, a change verb with from, or one of the phrases the
tiers' notices once carried (the parts about something are left out, run into one line, written straight,
apart from the items, which a chat reply cannot act on), its one literal list beside the family; omitted
alone, or a negation alone, is no notice, since a reader's instruction bullet says steps are not omitted. The gate prefers recall: an ordinary sentence refused costs the author a
rewording, an attribution line passed reaches a prompt. A new form widens its family here with an example
in the test, never a case in the walk; a stem the families lack tomorrow is one table entry.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from thirdviewbench.contracts.root import Profile, ReaderBase

# What a refusal closes with: the line holds the form the row names, and a prompt carries none.
NOT_FOR_A_PROMPT = "which no prompt carries"

# The one sanctioned content example, GOV.UK's own, taken out of a line before the match.
SANCTIONED = re.compile(r"apply for a driving licence", re.IGNORECASE)

# A capital kept under a row's IGNORECASE, and the connecting words a name or a holder may run through.
CAP = r"(?-i:[A-Z])"
CONNECTING = r"(?:of|the|and|for|de|du|van|von|&)"

# An organisation's name as a credit writes one: two or more capitalised words, any run of connecting words between them.
NAME = rf"{CAP}\w*(?: (?:{CONNECTING} )*{CAP}\w*)+"

# A year of the two centuries a notice dates itself by.
YEAR = r"(?:19|20)\d\d"

# A holder token after (c) in place of a year: the word a publisher's or a body's name ends in.
HOLDER = (
    r"(?:press|university|college|institute|foundation|consortium|archives?|association|society"
    r"|council|corporation|company|group|lab|laboratory|office|trust|publications|publishing"
    r"|publishers|museum|library|agency|department|ministry|authority|ltd|inc|llc|gmbh|plc)"
)

# The participles a credit puts before by, whole: a stem would take the imperative too (write by hand).
ATTRIBUTION_VERB = (
    r"(?:written|published|produced|reproduced|adapted|reprinted|compiled|edited|prepared"
    r"|maintained|issued|created|designed|developed|authored|translated)"
)

# A word of a line and a whole token of it, both runs of letters and digits of any script with the underscore no part of
# either: a word keeps its hyphenated parts together, a token cuts them. A possessive 's at a word's end goes as a unit
# before the cut, its end the tokenizer's (a character that is neither a letter nor a digit, the underscore among them),
# then every apostrophe left goes, so a contraction reads as one word.
WORD = re.compile(r"[^\W_]+(?:[-\u2010\u2011][^\W_]+)*")
TOKEN = re.compile(r"[^\W_]+")
HYPHEN = re.compile(r"[-\u2010\u2011]")
POSSESSIVE = re.compile(r"(?<=[^\W_])['\u2019]s(?=[\W_]|$)")
HYPHENS = str.maketrans("", "", "-\u2010\u2011")
APOSTROPHES = str.maketrans("", "", "'\u2019")

# The auxiliaries a contraction with n't is built on regularly; their negated forms join the markers, generated, never typed
# one by one. The three whose contraction is irregular (can't, won't, shan't) are typed among the markers as cant, wont, shant.
AUXILIARIES = (
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "has",
    "have",
    "had",
    "could",
    "would",
    "should",
    "must",
    "need",
    "ought",
    "might",
    "dare",
)

# The reuse row's three sets, the document-terms shape: a reuse activity, a restriction on it, and a terms anchor, all three in
# one line. A stem is read inside one word, never across two, and is five letters or longer; a shorter one, or one an
# ordinary word contains (allow in shallow), is a whole-word family, read whole in every contiguous join of a word's hyphenated parts; a
# phrase is a run of whole tokens; a marker is a whole-word family too, and the anchor is the licence family alone, its nouns whole.
ACTIVITY_STEMS = (
    "reproduc",
    "republish",
    "republicat",
    "distribut",
    "reprint",
    "duplicate",
    "duplicating",
    "duplication",
)
ACTIVITY_WORDS = frozenset(
    {
        "copy",
        "copies",
        "copied",
        "copying",
        "photocopy",
        "photocopies",
        "photocopied",
        "photocopying",
        "share",
        "shares",
        "shared",
        "sharing",
        "resharing",
        "reshare",
        "reshares",
        "reshared",
        "shareable",
        "reuse",
        "reuses",
        "reused",
        "reusing",
        "reusable",
        "reusability",
    }
)
ACTIVITY_PHRASES = (("use", "of"), ("personal", "use"))
RESTRICTION_STEMS = (
    "restrict",
    "prohibit",
    "forbid",
    "forbade",
    "permiss",
    "consent",
    "consensual",
    "require",
    "requiring",
    "licen",
    "commercial",
    "unlawful",
    "illegal",
    "authoris",
    "authoriz",
    "approv",
    "clearance",
    "proscribe",
    "proscribing",
    "proscription",
    "revoke",
    "revoking",
    "revocation",
    "revocable",
)
RESTRICTION_PHRASES = (
    ("prior", "written", "agreement"),
    ("subject", "to"),
    ("written", "assent"),
    ("reserves", "the", "right"),
    ("reserve", "the", "right"),
    ("conditional", "on"),
    ("once", "per"),
)
RESTRICTION_WORDS = frozenset(
    {
        "ban",
        "bans",
        "banned",
        "banning",
        "bar",
        "bars",
        "barred",
        "barring",
        "allow",
        "allows",
        "allowed",
        "allowing",
        "allowable",
        "disallow",
        "disallows",
        "disallowed",
        "disallowing",
        "limit",
        "limits",
        "limited",
        "limiting",
        "limitation",
        "limitations",
        "permit",
        "permits",
        "permitted",
        "permitting",
    }
)
MARKERS = frozenset(
    {
        "no",
        "not",
        "never",
        "without",
        "nor",
        "cannot",
        "cant",
        "wont",
        "shant",
        "only",
        "solely",
        "exclusively",
        "strictly",
        "non",
    }
    | {f"{auxiliary}nt" for auxiliary in AUXILIARIES}
)
ANCHOR_WORDS = frozenset({"terms", "term", "permission", "permissions"})
ANCHOR_STEMS = ("licen", "copyright")

# The shortest a containment stem may be: below it a stem is a whole-word family.
STEM_LETTERS = 5

# A licence as a notice names one: an SPDX-style family name with a version, such as Apache-2.0, Apache 2.0 or GPLv3, or a bare family name after under.
LICENCE_ID = (
    r"\b(?:apache|agpl|lgpl|gpl|mpl|epl|bsd|ofl)(?:-| |v| v)?\d[\w.-]*"
    r"|\bunder (?:the )?(?:mit|isc|bsd|apache|agpl|lgpl|gpl|mpl|epl|ofl|zlib|unlicense)\b"
)

# The verbs a provenance note puts before from, and the verbs a changes notice puts before from, read by their stems.
TAKEN = (
    r"(?:copied|quoted|reproduc\w*|reprint\w*|republish\w*|adapt\w*|taken|drawn|deriv\w*"
    r"|excerpt\w*|extract\w*|translat\w*|summari[sz]ed|transcrib\w*)"
)
CHANGED = r"(?:modif\w*|edit\w*|abridg\w*|condens\w*|shorten\w*|revis\w*|adapt\w*)"


@dataclass(frozen=True)
class Form:
    """One row of the table: the family's name, which a refusal prints in place of the line, and the test a normalised line holds a member by."""

    name: str
    holds: Callable[[str], bool]


def anywhere(pattern: str) -> Callable[[str], bool]:
    """A row's test: the pattern found anywhere in the line, whatever its case."""

    compiled = re.compile(pattern, re.IGNORECASE)

    def holds(line: str) -> bool:
        return compiled.search(line) is not None

    return holds


def folded(text: str) -> str:
    """The text casefolded, a possessive 's taken off each word's end and the apostrophes left dropped, so university's reads university and can't reads cant."""

    return POSSESSIVE.sub("", text.casefold()).translate(APOSTROPHES)


def words(text: str) -> list[str]:
    """The text's words for the stem read: each run of letters and digits, a hyphenated word's parts joined."""

    return [word.translate(HYPHENS) for word in WORD.findall(folded(text))]


def joins(text: str) -> list[str]:
    """Every contiguous join of each word's hyphenated parts, the single parts and the whole among them: what a whole-word family is read in, so re-use yields reuse, no-copying yields no and copying, and no-re-use yields no and reuse."""

    found = []
    for word in WORD.findall(folded(text)):
        parts = HYPHEN.split(word)
        count = len(parts)
        found.extend(
            "".join(parts[start:end])
            for start in range(count)
            for end in range(start + 1, count + 1)
        )

    return found


def tokens(text: str) -> list[str]:
    """The text's whole tokens for the word read: each run of letters and digits, a hyphen cutting as any other mark."""

    return TOKEN.findall(folded(text))


def holds_stem(found: Sequence[str], stems: Sequence[str]) -> bool:
    """Whether a stem sits inside one of the words, never across two."""

    return any(stem in word for word in found for stem in stems)


def holds_word(candidates: Sequence[str], family: frozenset[str]) -> bool:
    """Whether a word of the family stands whole among the candidates, every contiguous join of a word's hyphenated parts: chartreuse yields reuse in no join."""

    return any(candidate in family for candidate in candidates)


def holds_run(found: Sequence[str], run: Sequence[str]) -> bool:
    """Whether the run's words come consecutively among the tokens."""

    span = len(run)

    return any(
        list(found[start : start + span]) == list(run)
        for start in range(len(found) - span + 1)
    )


def reuse_terms(line: str) -> bool:
    """Whether the line states a document's reuse terms: a reuse activity, a restriction on it and a terms anchor, all three in the line, in any order and at any distance."""

    joined = words(line)
    cut = tokens(line)
    candidates = joins(line)
    activity = (
        holds_stem(joined, ACTIVITY_STEMS)
        or holds_word(candidates, ACTIVITY_WORDS)
        or any(holds_run(cut, phrase) for phrase in ACTIVITY_PHRASES)
    )
    restriction = (
        holds_stem(joined, RESTRICTION_STEMS)
        or holds_word(candidates, RESTRICTION_WORDS)
        or holds_word(candidates, MARKERS)
        or any(holds_run(cut, phrase) for phrase in RESTRICTION_PHRASES)
    )
    anchor = holds_stem(joined, ANCHOR_STEMS) or holds_word(candidates, ANCHOR_WORDS)

    return activity and restriction and anchor


# The table, in the order a line's forms are said. A From opening keeps its case: `From`, a title's
# capital, then a comma or a year, so a rule's own "From the first line, ..." is no row.
TABLE = (
    Form(
        "a source opening",
        anywhere(
            rf"^(?-i:From (?:the )?[A-Z].*(?:,|\b{YEAR}\b))"
            r"|^(?:sources?|attribution|credits?|courtesy|origin):"
        ),
    ),
    Form(
        "a licence statement",
        anywhere(
            rf"licen|\bCC[ -]BY\b|Creative Commons|{LICENCE_ID}"
            r"|\bspdx-license-identifier\b"
        ),
    ),
    Form(
        "a public-domain statement",
        anywhere(
            r"public[ -]domain|a work of the United States federal government|\bCC0\b"
            r"|no rights reserved"
        ),
    ),
    Form(
        "a copyright line",
        anywhere(
            rf"copyright|\u00a9|all rights reserved"
            rf"|\(c\) ?(?:(?:(?:{CAP}[\w-]*|{CONNECTING}),? )*(?:{YEAR}\b|{HOLDER}\b)"
            rf"|{CAP}[\w-]*(?:,? (?:{CONNECTING} )*{CAP}[\w-]*)*[.,;]?$)"
        ),
    ),
    Form(
        "a provenance or fidelity word",
        anywhere(
            rf"\bexcerpts?\b|\bverbatim\b|word for word|close summary|not a quotation"
            rf"|quoted under|\b{TAKEN} from\b|\bbased on (?:the )?{CAP}"
        ),
    ),
    Form("a URL", anywhere(r"https?://|\bwww\.\w|\bdoi\.org\b")),
    Form(
        "an author or publisher credit",
        anywhere(
            rf"\b{ATTRIBUTION_VERB} by\b|(?:^|[,;:] )by (?:the )?{NAME}"
            rf"|^by (?:the )?{CAP}\w*\.?$"
        ),
    ),
    Form("a reuse-terms sentence", reuse_terms),
    Form(
        "a changes notice",
        anywhere(
            rf"^Changes (?:from|made|to)\b|\bchanges made\b|\b{CHANGED} from\b"
            r"|\bthe parts about .* (?:are|were) left out|\brun into one line\b"
            r"|\bwritten straight\b|\bapart from the items\b"
            r"|which a chat reply cannot act on"
        ),
    ),
)


def normalised(line: str) -> str:
    """The line as the table reads it: every whitespace run one space, none at either end, and the sanctioned content example taken out."""

    return SANCTIONED.sub("", " ".join(line.split()))


def problems_in(fields: Iterable[tuple[str, str]]) -> list[str]:
    """One line per form of the table a line of the fields holds, in field, line, then table order: the field's name, the line's number from one and the form's name, never the line's text."""

    return [
        f"{field} line {number}: {form.name}, {NOT_FOR_A_PROMPT}"
        for field, text in fields
        for number, line in enumerate(text.splitlines(), 1)
        for form in TABLE
        if form.holds(normalised(line))
    ]


def attribution_problems(profile: Profile) -> list[str]:
    """The table's lines over a resolved profile's prompt-bearing fields: the reader line, then the rule."""

    return problems_in((("reader", profile.reader), ("rule", profile.rule)))


def fragment_problems(base: ReaderBase) -> list[str]:
    """The table's lines over a base fragment's one prompt-bearing field, the reader line every sibling without one takes; none when the fragment sets none."""

    if base.reader is None:
        return []

    return problems_in((("reader", base.reader),))
