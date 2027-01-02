"""What the ATIF store's test modules share: the example source's name and a document's root trajectory read back through the bench's reader."""

from thirdviewbench.data.survey.sources.formats import atif

SOURCE = "example"


def read_back(document: bytes, where: str = "document") -> atif.ReadTrajectory:
    """The document's root trajectory through the bench's reader."""

    return atif.root_of(atif.document_in(document, SOURCE, where), SOURCE, where)
