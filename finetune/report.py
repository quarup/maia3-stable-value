"""Writing generated tables into docs/results.md, between marker comments."""

from __future__ import annotations

from . import ROOT

DOC = ROOT / "docs" / "results.md"


def table(head: list[str], rows: list[list]) -> str:
    """A Markdown table."""
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return "\n".join([line(head), line(["---"] * len(head))] + [line(r) for r in rows])


def put(doc: str, marker: str, text: str) -> str:
    """`doc` with the lines between `<!-- marker:start ... -->` and `<!-- marker:end -->` replaced by `text`."""
    i, j = doc.index(f"<!-- {marker}:start"), doc.index(f"<!-- {marker}:end -->")
    return doc[:doc.index("\n", i) + 1] + text + "\n" + doc[j:]


def write(blocks: dict[str, str]) -> None:
    """Replace each marked block of docs/results.md."""
    doc = DOC.read_text()
    for marker, text in blocks.items():
        doc = put(doc, marker, text)
    DOC.write_text(doc)
    print(f"wrote {', '.join(blocks)} in {DOC}")
