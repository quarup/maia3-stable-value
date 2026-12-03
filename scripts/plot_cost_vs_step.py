"""The figure in docs/results.md: value stability (one-move step width, top row; standard deviation of the change per
move, middle row) and value accuracy (typical error, bottom row) against inference cost, one column per model. Lower is
better in every row.

    python scripts/plot_cost_vs_step.py      -> docs/cost-vs-step.png

The two tree families are curves through their sizes, each starting at one evaluation from the arm that is
its value at the nodes (`released`, `history1-tree`). The one-evaluation arms
trained towards the tree are single points. Numbers are the cells of the report's tables (scripts/main_arms.py).
"""

from __future__ import annotations

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from finetune import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from main_arms import ARMS, MODELS, collect  # noqa: E402

MODELS = tuple(reversed(MODELS))   # 79M first, as in README.md

SIZES = (2, 4, 8, 15, 38, 75)
# (label, the arm at one evaluation, the tree arm at size n); colours: the first three categorical slots
CURVES = [("Tree Value: Tree of released predictions", "released", lambda n: f"tree-{n}", "#257de0"),
          ("Stable Value: Tree of smoothed predictions ‡", "history1-tree", lambda n: f"tree-{n}+history1", "#f47230")]
POINTS = ["all-tree"]               # one evaluation, every weight trained towards the tree (`head-tree` is about the same)
INK, MUTED, GRID, RED = "#191919", "#666666", "#e6e6e6", "#d0021b"


ROWS = [("width", "Value stability:\none-move step width, points\n(perfect = 0)"),
        ("sd", "Value stability:\nstandard deviation\nbetween moves, points"),
        ("acc", "Value accuracy error %")]


def first(cell):
    """The first number of a cell, with its sign ("−0.04 (−0.05 to −0.02)" -> -0.04); None if it has none."""
    m = re.search(r"[−+-]?\d+(?:\.\d+)?", cell or "")
    return None if m is None else float(m.group().replace("−", "-"))


def points(cells, arms, key):
    """[(inference cost, the arm's number in column `key`)] of the arms that have both."""
    out = []
    for a in arms:
        c = cells.get(a)
        if c and first(c[key]) is not None:
            out.append((first(c["cost"]), first(c[key])))
    return out


def main():
    cells = {m: collect(m, list(ARMS)) for m in MODELS}
    for c in cells.values():                               # the full tree's step was measured at eps 0.01: it is `tree-75`'s
        if c.get("tree-370", {}).get("width") and "tree-75" in c:
            c["tree-75"]["width"] = c["tree-370"]["width"]
    # the released model's typical error on the 10,000 positions of the tree runs ("0 (baseline 44.40; 44.46†)");
    # every change, the one-evaluation arms' (scored on 160,000) included, is drawn on top of it
    base = {m: float(re.findall(r"\d+\.\d+", cells[m]["released"]["acc"])[-1]) for m in MODELS}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 2, figsize=(10, 12), sharey="row", sharex=True)
    for (key, ylabel), row in zip(ROWS, axes):
        for ax, m in zip(row, MODELS):
            c = cells[m]
            for label, start, arm, colour in CURVES:
                xy = points(c, [start] + [arm(n) for n in SIZES], key)
                if key == "acc":                           # the change, put on the released model's typical error
                    xy = [(x, y + base[m]) for x, y in xy]
                ax.plot(*zip(*xy), color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label, zorder=3)
            (x, y), = points(c, ["released"], key)           # the released model itself, on the first point of its tree
            ax.plot(x, y + (base[m] if key == "acc" else 0), marker="s", ms=8, color=RED, mec="white", mew=1.5, zorder=4, ls="none")
            for a in POINTS:
                (x, y), = points(c, [a], key)
                y += base[m] if key == "acc" else 0
                ax.plot(x, y, marker="D", ms=6, color=MUTED, mec="white", mew=1.5, zorder=3, ls="none")
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 4, 8, 15, 38, 75])
            ax.set_xticklabels(["1", "2", "4", "8", "15", "38", "75"])
            ax.minorticks_off()
            ax.set_xlim(0.8, 110)
            ax.grid(True, color=GRID, lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelbottom=True)
            if key == "width":
                ax.set_ylim(0, 17)
            if key == "sd":
                ax.set_ylim(4, 9)
            if key == "acc":
                ax.set_xlabel("Inference cost (log scale)")
        row[0].set_ylabel(ylabel)
    for ax, m in zip(axes[0], MODELS):
        ax.set_title(f"{m.upper()} model", color=INK, fontsize=11, loc="left")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles = [plt.Line2D([], [], marker="s", ms=8, color=RED, mec="white", ls="none"),
               plt.Line2D([], [], marker="D", ms=6, color=MUTED, mec="white", ls="none")] + handles
    labels = ["Released model", "Distilled model towards tree values"] + labels
    fig.legend(handles, [l.replace("`", "") for l in labels], loc="lower center", ncol=1, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.095, 1, 1))
    out = ROOT / "docs/cost-vs-step.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
