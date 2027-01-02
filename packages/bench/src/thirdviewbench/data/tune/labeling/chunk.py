"""Split one batch's units file into labeling chunks of at most CAP rows, in file order, and render one brief per family of the panel per chunk from the pinned template.

Writes DIR/chunk-NN.jsonl (the rows, order kept), DIR/briefs/<family>-chunk-NN.md (the
template with its placeholders filled), DIR/families/ (empty, the labelers' outputs go there
as <family>-chunk-NN.jsonl) and DIR/chunks.json (every chunk's rows, sessions and sha256, the
template's sha256 as pinned). The panel is the names --families gives, PANEL_FLOOR or more and
odd, since an even panel could tie and a tie could only be settled positive, distinct, each a
family name under NAME_RULE, nothing baked in. Every input is read once, whole, and validated
before anything is written: the record as the JSON that pins the briefs, the template, looked up
by the name it resolves to and read as text with newlines translated, whose sha256 is the pinned
one, so a labeler never reads an edited brief, and the batch under the units' row shape; a
refusal names a file by its name alone, never its folder, and leaves nothing under --out.

    uv run python -m thirdviewbench.data.tune.labeling.chunk --batch units.jsonl --out DIR --families NAME [NAME ...] --template labeler-brief.md --record record.json [--cap 60]
"""

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from thirdviewbench.arguments import given_output_folder
from thirdviewbench.contracts.audit import SHA256
from thirdviewbench.contracts.classify import repeated
from thirdviewbench.data.tune.labeling.panel import (
    NAME_RULE,
    ODD_RULE,
    PANEL_FLOOR,
    check_panel_size,
    is_family_name,
)
from thirdviewbench.data.tune.labeling.util import (
    BatchUnit,
    GivenFile,
    Input,
    InputRefusalError,
    Parser,
    digest,
    existing_file,
    given,
    integer,
    made_folder,
    numbered_lines,
    parsed,
    read_batch,
    read_input,
    write_file,
)
from thirdviewbench.readers.json_text import dumps

# One row of the batch as chunk keeps it: its line as written, to copy into a chunk file, beside its unit.
Row = tuple[str, BatchUnit]


class PinnedBrief(BaseModel):
    """One brief the record pins: its sha256, the record's other words about it left unread."""

    model_config = ConfigDict(extra="ignore")

    sha256: Annotated[str, Field(pattern=SHA256)] = Field(
        description="The brief's sha256, lowercase hex."
    )


class BriefPins(BaseModel):
    """The record's briefs block, the one part chunk reads, the rest left unread."""

    model_config = ConfigDict(extra="ignore")

    briefs: dict[str, PinnedBrief] = Field(
        description="The pinned briefs by file name."
    )


def pinned_template(template: GivenFile, record: GivenFile) -> Input:
    """The template as read once, after its sha256 matched the one its record pins under the name the template resolves to; every refusal names the template as it was given, the value carrying no other name.

    Raises:
        InputRefusalError: the record pins no brief of the resolved name, or pins another sha256.
    """

    pins = parsed(BriefPins, read_input(record))
    pinned = pins.briefs.get(template.path.name)
    if pinned is None:
        raise InputRefusalError.at(record, f"pins no brief named {template.name}")

    source = read_input(template)
    if pinned.sha256 != source.sha256:
        raise InputRefusalError.at(
            template, "is not the brief the record pins, by sha256"
        )

    return source


def units_of(batch: Input) -> list[Row]:
    """The batch's rows in file order, each its line as written beside its unit."""

    lines = [line for _, line in numbered_lines(batch)]

    return list(zip(lines, read_batch(batch), strict=True))


def chunks_of(rows: list[Row], cap: int) -> list[list[Row]]:
    """The rows in consecutive pieces of at most cap rows."""

    return [rows[start : start + cap] for start in range(0, len(rows), cap)]


def panel_of(names: list[str]) -> tuple[str, ...]:
    """The panel --families names, in the given order.

    Raises:
        InputRefusalError: a name outside NAME_RULE, by its place and never its text, a name given twice, or a count under PANEL_FLOOR or even, each under the flag.
    """

    for number, name in enumerate(names, 1):
        if not is_family_name(name):
            raise InputRefusalError.under(
                "--families", f"name {number} is no family name: {NAME_RULE}"
            )

    twice = repeated(names)
    if twice:
        raise InputRefusalError.under(
            "--families", f"the family {twice[0]} is given twice"
        )

    check_panel_size(len(names))

    return tuple(names)


def written(
    out: Path, pieces: list[list[Row]], families: tuple[str, ...], template: str
) -> list[dict[str, object]]:
    """Write every piece as a chunk file with one brief per family under `out`, its folders made, and return the chunks' entries for chunks.json, each sha256 of the bytes written."""

    record: list[dict[str, object]] = []
    for number, piece in enumerate(pieces, start=1):
        name = f"chunk-{number:02d}"
        chunk_path = out / f"{name}.jsonl"
        data = ("\n".join(line for line, _ in piece) + "\n").encode("utf-8")
        write_file(chunk_path, data)
        sessions = {unit.session for _, unit in piece}
        for family in families:
            output = out / "families" / f"{family}-{name}.jsonl"
            text = (
                template.replace("{family}", family)
                .replace("{batch_file}", str(chunk_path))
                .replace("{output_file}", str(output))
            )
            write_file(out / "briefs" / f"{family}-{name}.md", text.encode("utf-8"))
        record.append(
            {
                "chunk": name,
                "rows": len(piece),
                "sessions": len(sessions),
                "sha256": digest(data),
            }
        )

    return record


def main(argv: list[str] | None = None) -> None:
    """Write the chunks, the briefs and the record under the command line, and exit with the refusal as one line when an input is refused, nothing written, or when a write is refused, by the output's name."""

    parser = Parser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=existing_file, required=True)
    parser.add_argument("--out", type=given_output_folder, required=True)
    parser.add_argument(
        "--cap", type=integer, default=60, help="the most rows a chunk holds, 1 or more"
    )
    parser.add_argument(
        "--families",
        required=True,
        nargs="+",
        metavar="NAME",
        help=f"the panel's family names, {PANEL_FLOOR} or more and {ODD_RULE}, distinct, each {NAME_RULE}; one brief per family per chunk, each naming the family's destination under families/",
    )
    parser.add_argument(
        "--template",
        type=existing_file,
        required=True,
        help="the labeler brief template, pinned in the record under the name it resolves to",
    )
    parser.add_argument(
        "--record",
        type=existing_file,
        required=True,
        help="the record that pins the template's sha256 under briefs/<name>/sha256",
    )
    args = parser.parse_args(argv)
    if args.cap < 1:
        parser.error(f"argument --cap: {args.cap} given, a cap is 1 or more")

    # The guard refuses an empty, tracked or file --out; the work and its lines keep the typed path, as before.
    out = Path(args.out.given)
    try:
        families = panel_of(args.families)
        template = pinned_template(given(args.template), given(args.record))
        batch = read_input(given(args.batch))
        rows = units_of(batch)
        for folder in (out, out / "briefs", out / "families"):
            made_folder(folder)
        record = written(out, chunks_of(rows, args.cap), families, template.text)
        pins = {
            "batch": str(args.batch),
            "batch_sha256": batch.sha256,
            "template_sha256": template.sha256,
            "cap": args.cap,
            "chunks": record,
        }
        write_file(
            out / "chunks.json",
            (dumps(pins, indent=2) + "\n").encode("utf-8"),
        )
    except InputRefusalError as error:
        raise SystemExit(f"chunk: {error}") from error

    print(
        f"{args.batch.name}: {len(rows)} rows in {len(record)} chunks of at most {args.cap}, briefs for {', '.join(families)}"
    )


if __name__ == "__main__":
    main()
