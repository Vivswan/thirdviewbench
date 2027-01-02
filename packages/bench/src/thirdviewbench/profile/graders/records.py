"""The records the graders share: a question as it goes to the classify call with the vote it comes back as, the profile a run grades under, a reply as the judges are given it under either modality, and the list of what follows the frame line."""

from collections.abc import Sequence
from dataclasses import dataclass

from thirdviewbench.contracts.classify import ClassifyRequest
from thirdviewbench.contracts.render import Render
from thirdviewbench.contracts.root import Profile
from thirdviewbench.contracts.votes import Asked
from thirdviewbench.data.build.folder.hashes import text_hash

# The page height up to which the full page goes with the first screen: a cutoff chosen pending the first real run.
FULL_PAGE_LIMIT = 2048

# How a part that follows the frame line is named: the reply it belongs to and its place among that reply's parts, words that name no modality.
PART = "{reply}, part {number} of {count}"


@dataclass(frozen=True)
class Ask:
    """One grader question as it goes out and as its vote names it: a request of that one question under its wire name, so each answer is the route's own, independent of every other.

    Attributes:
        asked: what the vote names: the grader, the question's readable name, and the reply, pair, fact or line it is about.
        request: the classify request, its one question under the wire name.
    """

    asked: Asked
    request: ClassifyRequest

    @property
    def wire(self) -> str:
        """The one question's name on the wire, the key of its answer."""

        return self.request.questions[0].name

    @property
    def offered(self) -> list[str] | None:
        """The classes the one question offered, in order; None for a yes-or-no question."""

        (question,) = self.request.questions
        if question.type == "predicate":
            return None

        return [choice.value for choice in question.choices]


@dataclass(frozen=True)
class NamedProfile:
    """A profile file resolved, with what every vote carries of it.

    Attributes:
        name: the profile's name in its path form.
        profile: the resolved profile.
        hash: sha256 of its canonical JSON, as profile check prints it.
    """

    name: str
    profile: Profile
    hash: str


@dataclass(frozen=True)
class Rendered:
    """A reply as the judges see it, the image modality: its render, whose first screen and, when the page is taller and within the cutoff, full page are attached after the prompt, the frame line standing alone in the state.

    Attributes:
        render: the render record, the reply's text hash and the PNG files' paths on it.
    """

    render: Render

    @property
    def text_hash(self) -> str:
        """sha256 hex of the reply's UTF-8 text, which every vote and key names it by."""

        return self.render.text_hash

    @property
    def settings_hash(self) -> str | None:
        """The render settings hash the images were rendered under."""

        return self.render.settings_hash

    @property
    def images(self) -> list[str]:
        """The PNG files attached, in order: the first screen, and the full page when it goes."""

        images = [self.render.first_screen]
        if self.render.first_screen_height < self.render.page_height <= FULL_PAGE_LIMIT:
            images.append(self.render.full_page)

        return images

    @property
    def parts(self) -> int:
        """How many parts the reply follows the frame line in: one per image attached."""

        return len(self.images)

    def following(self, _name: str) -> str:
        """What the reply adds after the frame line in the state: nothing, the images following the prompt whatever the part's name."""

        return ""


@dataclass(frozen=True)
class Written:
    """A reply as the judges read it, the text modality: its Markdown as the model wrote it, following the frame line in the state, nothing rendered and nothing attached.

    Attributes:
        text: the reply's Markdown.
    """

    text: str

    @property
    def text_hash(self) -> str:
        """sha256 hex of the reply's UTF-8 text, as the render worker would name it."""

        return text_hash(self.text)

    @property
    def settings_hash(self) -> str | None:
        """No render settings: nothing was rendered."""

        return None

    @property
    def images(self) -> list[str]:
        """No image: nothing is attached."""

        return []

    @property
    def parts(self) -> int:
        """How many parts the reply follows the frame line in: its text, one."""

        return 1

    def following(self, name: str) -> str:
        """What the reply adds after the frame line in the state: a blank line, the part's name as the list gives it, and the text."""

        return f"\n\n{name[0].upper()}{name[1:]}:\n{self.text}"


# A reply as the judges are given it, by the run's modality.
type Given = Rendered | Written


def laid_out(frame: str, given: Sequence[tuple[str, Given]]) -> str:
    """The frame entry of a request: the frame line, one line listing what follows in order, each part by its reply and its place among that reply's parts, and under the text modality each reply's text under its part's name.

    So the boundary between two replies holds whichever the order and the counts, and the
    two orders of a pair whose replies differ in parts are two requests.
    """

    named = [
        (PART.format(reply=reply, number=number, count=one.parts), one)
        for reply, one in given
        for number in range(1, one.parts + 1)
    ]
    listed = "; ".join(name for name, _ in named)
    texts = "".join(one.following(name) for name, one in named)

    return f"{frame}\n\nWhat follows, in order: {listed}.{texts}"
