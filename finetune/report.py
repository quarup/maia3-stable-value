"""Background colours for the report tables, so a table can be read at a glance. One fixed scale per kind of number.

`dot` and `verdict` return a mark that goes in front of a cell's text; `table` turns the rows into an HTML table
whose marked cells carry the colour as their background. (A Markdown table cannot colour a cell. GitHub drops the
colours and shows the plain table; the VS Code preview shows them.)
"""

from __future__ import annotations

import re

# For the size (absolute value) of each kind of number: where the gradient is fully green and where fully red.
SCALE = {
    "tail": (0, 10),          # 10th or 90th percentile of the one-move step, points
    "median": (0, 4),         # median or mean of the one-move step, points
    "width": (1.5, 15),       # 10th to 90th percentile of the one-move step, points
    "mabs": (0.5, 5),         # mean absolute one-move step, points
    "share5": (0, 40),        # % of steps or changes of 5 points or more
    "share10": (0, 15),       # % of steps of 10 points or more
    "sd": (4.5, 9),           # sd of the change over the move played, points (the deep value is at 4.8)
    "corr": (0, 0.6),         # correlation of successive changes
    "drop": (0, 5),           # mean mover drop, points
    "bias": (0, 3),           # mover bias against game results, points
}

LEGEND = ("Cell colours run in a gradient from green (at the ideal) through yellow to red (far from it), on one fixed "
          "scale per column (`finetune/report.py`). On changes from `released`: green is better and red is worse with the 95% "
          "interval clear of zero; no colour means no clear change. The colours show in the VS Code preview, not on GitHub.")

_MARK = re.compile(r"^@@(.*?)@@")


def _css(t: float) -> str:
    """t in [0, 1]: 0 green, 0.5 yellow, 1 red. Half transparent, so the text reads on a light or a dark page."""
    return f"hsla({130 * (1 - t):.0f}, 75%, 45%, 0.5)"


def dot(x: float, kind: str) -> str:
    """The colour mark for a number of this kind."""
    lo, hi = SCALE[kind]
    return f"@@{_css(min(max((abs(x) - lo) / (hi - lo), 0.0), 1.0))}@@"


def verdict(interval) -> str:
    """For a change where lower is better: green if better, red if worse, no colour if the interval spans zero."""
    lo, hi = interval
    return f"@@{_css(0.0)}@@" if hi < 0 else f"@@{_css(1.0)}@@" if lo > 0 else ""


def table(head: list[str], rows: list[list]) -> list[str]:
    """The lines of a table: Markdown if no cell is marked, HTML with coloured cells otherwise."""
    rows = [[str(x) for x in r] for r in rows]
    if not any(_MARK.match(x) for r in rows for x in r):
        return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    out = ["<table>", "<tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for r in rows:
        cells = []
        for x in r:
            m = _MARK.match(x)
            cells.append(f'<td style="background-color: {m.group(1)}">{x[m.end():]}</td>' if m else f"<td>{x}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return out + ["</table>"]
