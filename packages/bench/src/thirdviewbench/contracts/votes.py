"""One judge's answer to one grader question, as grade stores it: every vote alone, with no pass line and no reduction, which are scoring's; and one answered classification as grade keeps it between runs."""

from typing import Annotated, Literal, Self, get_args

from pydantic import ConfigDict, Field, TypeAdapter, model_validator

from thirdviewbench.contracts.classify import (
    ChoiceAnswer,
    Classification,
    PredicateAnswer,
    Refusal,
)
from thirdviewbench.contracts.code import Code
from thirdviewbench.contracts.questions import NAME
from thirdviewbench.contracts.refusal import (
    TEXT_RULE,
    Contract,
    Reason,
    RuleError,
    listed,
)
from thirdviewbench.contracts.root import GroupName, Hash, NonEmpty

# The graders, in the order grade asks them.
Grader = Literal["skim", "facts", "checklist"]
GRADERS: tuple[Grader, ...] = get_args(Grader)

# The side of a pair a reply held under one order.
Side = Literal["A", "B"]

# A question's or a class's name, as the set's contract names one.
Name = Annotated[str, Field(pattern=rf"^{NAME.pattern}$"), TEXT_RULE]

# The classes a choice question offered, in the set's order, two at least, the set's own floor.
Offered = Annotated[list[Name], Field(min_length=2)]

# Every record here is read back as written: a key the shape lacks and a value of another type than declared are refused, never recast.
STRICT = ConfigDict(extra="forbid", strict=True)

# How the judges are given a reply: its render, the first screen attached and the full page when the page needs it, or its Markdown in the prompt, nothing rendered.
Modality = Literal["image", "text"]
MODALITIES: tuple[Modality, ...] = get_args(Modality)

# How the store keys an answer: the judge as NAME:model, the modality, the question's identity on the vote, and the request's JSON with its images by file name. A header naming another scheme, an earlier code's included, or none, is refused whole.
KeyScheme = Literal["endpoint-model-modality-request-images-by-name"]
KEY_SCHEME: KeyScheme = "endpoint-model-modality-request-images-by-name"


class VoteReason(Reason):
    """Every reason a vote is refused for beyond its schema, each one fixed sentence: the contract's closed vocabulary, which a RuleError carries and nothing else."""

    ONE_HEIGHT = "sends the full page for one side of an identical pair, whose two sides are one text"
    CLASS_TWICE = "offers a class twice"
    CLASS_ON_PREDICATE = "answers a yes-or-no question with a class"
    PROBABILITY_ON_CHOICE = "answers a choice question with a probability"
    OTHER_CLASSES = "answers over other classes than offered, or in another order"
    NO_PROBABILITY = "chooses a class that has no probability"
    UNANSWERED = "keeps a failed or held classification, which carries nothing a rerun could keep"
    OTHER_JUDGE = "was answered by another judge than the one it is kept under"
    TEXT_WITH_SETTINGS = (
        "names render settings under the text modality, which renders nothing"
    )
    IMAGE_WITHOUT_SETTINGS = "names no render settings under the image modality, whose images were rendered under some"
    PAGE_UNDER_TEXT = (
        "sends a full page under the text modality, which attaches nothing"
    )


listed(VoteReason)


class GraderSetReason(Reason):
    """Every reason a graders' set is refused for beyond the shared checks, each one fixed sentence: the contract's closed vocabulary, which a RuleError carries and nothing else."""

    ASKS_NOTHING = "asks nothing"
    NO_READER_PLACE = "holds no {reader}, where the profile's reader goes"
    NO_QUERY_PLACE = "holds no {query}, where the reader's request goes"
    NAMES_A_MODALITY = "names a modality, and every text is asked under both, of a judge that sees the reply and of one that reads it"
    NO_FACT_PLACE = "holds no {fact}, where the fact goes"
    NO_LINE_PLACE = "holds no {line}, where the check line goes"


listed(GraderSetReason)


def settings_fit(modality: Modality, settings_hash: str | None) -> None:
    """Refuse render settings under the text modality, which renders nothing, and none under the image modality, whose images were rendered under some.

    Raises:
        RuleError: the settings hash is off the modality.
    """

    if modality == "text" and settings_hash is not None:
        raise RuleError(("settings_hash",), VoteReason.TEXT_WITH_SETTINGS)

    if modality == "image" and settings_hash is None:
        raise RuleError(("settings_hash",), VoteReason.IMAGE_WITHOUT_SETTINGS)


class StrictChoiceAnswer(ChoiceAnswer):
    """A choice answer as a vote keeps it: the classify contract's, read back as written, never recast."""

    model_config = STRICT


class StrictPredicateAnswer(PredicateAnswer):
    """A yes-or-no answer as a vote keeps it: the classify contract's, read back as written, never recast."""

    model_config = STRICT


class StrictRefusal(Refusal):
    """A refusal as a vote keeps it: the classify contract's, read back as written."""

    model_config = STRICT


# The answer as a vote keeps it, strict through to its probabilities.
VoteAnswer = Annotated[
    StrictChoiceAnswer | StrictPredicateAnswer | StrictRefusal,
    Field(discriminator="type"),
]


class SkimQuestion(Contract):
    """One skim question under one order of the pair."""

    model_config = STRICT

    grader: Literal["skim"] = Field(description="The grader.")
    name: Name = Field(description="The question, by its name in the set.")
    replies: list[Hash] = Field(
        min_length=2,
        max_length=2,
        description="The two replies' text hashes in the order shown, reply A first.",
    )
    sample: Side = Field(
        description="The side the sample reply held under this order, so a choice is read from the vote alone, an identical pair included."
    )
    query: Hash = Field(
        description="sha256 hex of the query's UTF-8 text, which the prompt carried beside the pair."
    )
    full_pages: list[bool] = Field(
        min_length=2,
        max_length=2,
        description="Per side, whether the full page went with the first screen: it does when the page is taller than the first screen and within the full-page cutoff the audit's images rule applies, and never under the text modality.",
    )

    @model_validator(mode="after")
    def one_text_one_height(self) -> Self:
        """Refuse an identical pair whose sides differ on the full page: one text renders to one height, so both sides send it or neither does."""

        same = self.replies[0] == self.replies[1]
        if same and self.full_pages[0] != self.full_pages[1]:
            raise RuleError(("full_pages",), VoteReason.ONE_HEIGHT)

        return self


class FactQuestion(Contract):
    """One facts question about one fact of the query."""

    model_config = STRICT

    grader: Literal["facts"] = Field(description="The grader.")
    name: Name = Field(description="The question, by its name in the set.")
    fact: int = Field(
        ge=0,
        description="The fact's place in the query's list, from zero, as queries[i].facts[j] counts.",
    )
    fact_hash: Hash = Field(description="sha256 hex of the fact's UTF-8 text.")
    reply: Hash = Field(description="The reply's text hash.")
    query: Hash = Field(
        description="sha256 hex of the query's UTF-8 text, which the prompt carried beside the fact."
    )
    full_page: bool = Field(
        description="Whether the full page went with the first screen: it does when the page is taller than the first screen and within the full-page cutoff the audit's images rule applies, and never under the text modality."
    )


class CheckQuestion(Contract):
    """One checklist question about one check line of the resolved profile, under the query when the run has one."""

    model_config = STRICT

    grader: Literal["checklist"] = Field(description="The grader.")
    name: Name = Field(description="The question, by its name in the set.")
    line: int = Field(
        ge=0, description="The line's place in the profile's check list, from zero."
    )
    reply: Hash = Field(description="The reply's text hash.")
    query: Hash | None = Field(
        description="sha256 hex of the query's UTF-8 text, which the prompt carried before the reply; None when the run has no query, whose prompt carried none."
    )
    full_page: bool = Field(
        description="Whether the full page went with the first screen: it does when the page is taller than the first screen and within the full-page cutoff the audit's images rule applies, and never under the text modality."
    )


Asked = Annotated[
    SkimQuestion | FactQuestion | CheckQuestion, Field(discriminator="grader")
]


def a_full_page_went(asked: Asked) -> bool:
    """Whether the full page went with the first screen for any reply the question is about."""

    if isinstance(asked, SkimQuestion):
        return any(asked.full_pages)

    return asked.full_page


class Vote(Contract):
    """One line of votes.jsonl: what was asked and of what, by which judge, under which profile, modality and question set, the classes offered, and the answer as classify gave it."""

    model_config = STRICT

    asked: Asked = Field(
        description="The grader, the question, and the reply, pair, fact or line it is about."
    )
    judge: NonEmpty = Field(
        description="The judge's model id, as the worker was asked for it: the part of --judges' NAME:model after the colon."
    )
    endpoint: GroupName = Field(
        description="The endpoint group the judge was asked through, the NAME of --judges' NAME:model in its shape, never its URL or key."
    )
    model: NonEmpty = Field(description="The model as the response reports it.")
    profile: NonEmpty = Field(
        description="The profile's name in its path form: <reader>/<file> under its profiles tier, profiles/<tier>/, or a standalone file's stem."
    )
    profile_hash: Hash = Field(
        description="sha256 of the resolved profile's canonical JSON, as profile check prints it."
    )
    modality: Modality = Field(
        description="How the judge was given the reply: image, its render attached, or text, its Markdown in the prompt."
    )
    settings_hash: Hash | None = Field(
        description="The render settings hash the reply's images were rendered under, as the render record carries it; None under the text modality, which renders nothing."
    )
    questions_sha256: Hash = Field(
        description="sha256 of the question set's file, byte for byte."
    )
    prompts_sha256: Hash = Field(
        description="sha256 of the classify prompts file, prompts/classify.yaml, whose lines the judge's request was wrapped in, byte for byte."
    )
    offered: Offered | None = Field(
        description="The classes the question offered, in the set's order, two at least and none twice; None for a yes-or-no question."
    )
    answer: VoteAnswer = Field(
        description="The answer as classify gave it: a class with its probabilities, the probability of yes, or a refusal, read back as written."
    )

    @model_validator(mode="after")
    def answer_fits_the_question(self) -> Self:
        """Refuse classes offered twice, an answer of the other kind than the question, probabilities over other classes than offered or in another order, or a chosen class without a probability, which the schema cannot say across fields.

        A refusal fits any question whose classes are well formed.
        """

        offered = self.offered
        if offered is not None and len(set(offered)) != len(offered):
            raise RuleError(("offered",), VoteReason.CLASS_TWICE)

        answered = self.answer.type
        if offered is None:
            if answered == "choice":
                raise RuleError(("answer",), VoteReason.CLASS_ON_PREDICATE)

            return self

        if answered == "predicate":
            raise RuleError(("answer",), VoteReason.PROBABILITY_ON_CHOICE)

        if not isinstance(self.answer, StrictChoiceAnswer):
            return self

        if list(self.answer.probabilities) != offered:
            raise RuleError(("answer",), VoteReason.OTHER_CLASSES)

        if self.answer.choice not in self.answer.probabilities:
            raise RuleError(("answer",), VoteReason.NO_PROBABILITY)

        return self

    @model_validator(mode="after")
    def given_under_its_modality(self) -> Self:
        """Refuse render settings off the modality, and a full page under text, which attaches nothing: what the schema cannot say across fields."""

        settings_fit(self.modality, self.settings_hash)
        if self.modality == "text" and a_full_page_went(self.asked):
            raise RuleError(("asked",), VoteReason.PAGE_UNDER_TEXT)

        return self


class StoreHeader(Contract):
    """The first line of answers.jsonl: the run every answer in it was bought under, the code it ran under and the scheme its keys follow, which a rerun must match in every part to carry one.

    The endpoint group a judge was asked through and the modality are part of the answer's
    identity: the key is over the judge as NAME:model and the modality, so a judge on another
    group, or the same request seen and read, is another answer, bought again. No URL enters the
    header or a line; the group's name is on each kept answer beside the backend that answered.
    A header of another code or another key scheme is refused by place.
    """

    model_config = STRICT

    kind: Literal["header"] = Field(description="The line's kind.")
    key_scheme: KeyScheme = Field(
        description="How the answers are keyed. A store keyed another way, an earlier code's included, is refused whole."
    )
    reply: Hash = Field(description="The reply's text hash.")
    baseline: Hash | None = Field(
        description="The baseline's text hash, None when skim does not run."
    )
    profile_hash: Hash = Field(
        description="sha256 of the resolved profile's canonical JSON."
    )
    modality: Modality = Field(
        description="How the judges were given the reply: image, its render attached, or text, its Markdown in the prompt."
    )
    settings_hash: Hash | None = Field(
        description="The render settings hash the images were rendered under; None under the text modality, which renders nothing."
    )
    questions_sha256: Hash = Field(description="sha256 of the question set's file.")
    prompts_sha256: Hash = Field(
        description="sha256 of the classify prompts file the answers were bought under: another wording is another run."
    )
    code: Code = Field(
        description="The code the run ran under, a clean clone by its tree id or an installed distribution by its version and hash: an answer bought under another code is another run's."
    )

    @model_validator(mode="after")
    def settings_under_the_modality(self) -> Self:
        """Refuse render settings off the modality, which the schema cannot say across fields."""

        settings_fit(self.modality, self.settings_hash)

        return self


class StoredAnswer(Contract):
    """One answered classification as grade keeps it in answers.jsonl under --out, under the key of what it answered, so a rerun carries it to that question alone; the file stays beside the published votes, the receipt that made the rerun free."""

    model_config = STRICT

    kind: Literal["answer"] = Field(description="The line's kind.")
    judge: NonEmpty = Field(
        description="The judge's model id, as the worker was asked for it: the part of --judges' NAME:model after the colon."
    )
    endpoint: GroupName = Field(
        description="The endpoint group the judge was asked through, the NAME of --judges' NAME:model in its shape, never its URL or key."
    )
    modality: Modality = Field(
        description="How the judge was given the reply, part of the key: an answer seen and one read are two answers."
    )
    key: Hash = Field(
        description="sha256 hex over the judge as NAME:model, the modality, the question's identity on the vote and the request's JSON, its images entering by file name, content-addressed, never by folder: what the answer answers."
    )
    classification: Classification = Field(
        description="The classification as the worker wrote it, answered by this judge."
    )

    @model_validator(mode="after")
    def answered_by_its_judge(self) -> Self:
        """Refuse a failed or held classification, which carries nothing a rerun could keep, and one another judge answered, which would be credited to this one."""

        if self.classification.model is None:
            raise RuleError(("classification",), VoteReason.UNANSWERED)

        if self.classification.requested_model != self.judge:
            raise RuleError(
                ("classification", "requested_model"), VoteReason.OTHER_JUDGE
            )

        return self


class StoreLine:
    """The two shapes a line of answers.jsonl takes, told apart by their kind, with one validator over both."""

    model = Annotated[StoreHeader | StoredAnswer, Field(discriminator="kind")]
    adapter: TypeAdapter[StoreHeader | StoredAnswer] = TypeAdapter(model)

    @classmethod
    def validate(cls, document: object) -> StoreHeader | StoredAnswer:
        """The document as the line it is, read strictly.

        Raises:
            ValidationError: the document fits neither shape.
        """

        return cls.adapter.validate_python(document, strict=True)
