"""The arm table at the top of docs/results.md, with cell colours.

The table is kept by hand as plain Markdown in docs/arms-table.md. This renders it as HTML with coloured cells
between the "arms-table" markers of docs/results.md (a Markdown table cannot colour a cell; GitHub drops the
colours, the VS Code preview shows them).

    python scripts/arms_table.py

Colours: inference cost, redder is more expensive (log scale); stability, green at the smallest value in the
column, white halfway, red at the largest; the two accuracy columns, white at 0, green for better than `released`
and red for worse, each scaled to the largest change in the column.
"""

from __future__ import annotations

import math
import re

from finetune import ROOT

SRC, DOC = ROOT / "docs/arms-table.md", ROOT / "docs/results.md"
START, END = "<!-- arms-table:start", "<!-- arms-table:end -->"
COST, STAB, VALUE, POLICY = 5, 7, 8, 9                    # columns
BETTER = {VALUE: -1, POLICY: +1}                          # the sign of a change that is an improvement


def number(cell: str) -> float | None:
    """The first number of a cell ("about 370", "†−0.43 (−0.54 to −0.32)", "1.9 (at about 75)"); None if it has none."""
    m = re.search(r"[−+-]?\d+(?:\.\d+)?", cell.replace(",", ""))
    return None if m is None else float(m.group().replace("−", "-"))


def shade(colour: str, t: float) -> str:
    """Red or green, more opaque the larger t in [0, 1]; white (no colour) at 0."""
    return "" if t < 0.02 else f"hsla({0 if colour == 'red' else 130}, 75%, 45%, {0.6 * min(t, 1.0):.2f})"


def main():
    lines = [l for l in SRC.read_text().split("\n") if l.startswith("|")]
    head, rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in (lines[0], *lines[2:])][0], \
        [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[2:]]
    col = lambda j: [number(r[j]) for r in rows]
    stab = [x for x in col(STAB) if x is not None]
    lo, hi = min(stab), max(stab)
    top_cost = max(col(COST))
    span = {}
    for j in BETTER:                                      # the first row is `released`, the reference at 0
        good = [x * BETTER[j] for x in col(j)[1:]]
        span[j] = (max(max(good), 1e-9), max(-min(good), 1e-9))
    code = lambda s: re.sub(r"`([^`]*)`", r"<code>\1</code>", s)
    out = ["<table>", "<tr>" + "".join(f"<th>{code(h)}</th>" for h in head) + "</tr>"]
    for i, r in enumerate(rows):
        cells = []
        for j, x in enumerate(r):
            v, c = number(x), ""
            if j == COST:
                c = shade("red", math.log(v) / math.log(top_cost))
            elif j == STAB and v is not None:
                t = (v - (lo + hi) / 2) / ((hi - lo) / 2)
                c = shade("red" if t > 0 else "green", abs(t))
            elif j in BETTER and i > 0:
                g = v * BETTER[j]
                c = shade("green", g / span[j][0]) if g > 0 else shade("red", -g / span[j][1])
            cells.append(f'<td style="background-color: {c}">{code(x)}</td>' if c else f"<td>{code(x)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    s = DOC.read_text()
    a, b = s.index(START), s.index(END)
    a = s.index("\n", a) + 1
    DOC.write_text(s[:a] + "\n".join(out) + "\n" + s[b:])
    print(f"{len(rows)} arms -> {DOC}")


if __name__ == "__main__":
    main()
