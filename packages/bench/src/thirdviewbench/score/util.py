"""What the score modules share: the refusal every one of them raises, said by place and kind, and the one a pass line raises over an answer it cannot read."""


class ScoreError(ValueError):
    """A refusal of the scoring said by place: a run as --runs gave it, a file by name, a line by number, a judge by its place among --judges, a flag, a figure and fixed words; never a path under a run, a reply, or a stored value."""


class HeldBackError(ScoreError):
    """A computation held back until the owner's word: named here so no caller can add it quietly, refused with the kind alone."""


class UnreadAnswerError(ValueError):
    """A stored answer a pass line cannot read, by kind alone: a refusal, a class where a probability is read, a probability where a class is read, or a class outside the question's three."""
