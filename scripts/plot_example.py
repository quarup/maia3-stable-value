"""The chart in README.md: one stretch of a real game, move by move, with the released value head, Stable Value
(`tree-75+history1`: the tree at eps 0.01 with `history1-tree` at its nodes, 79M) and Stockfish's evaluation as a check
that the game is level.

    python scripts/plot_example.py      -> docs/example.png

Reads the 79M whole-game runs: maia3-tree-value's (data/report/deep-value/games) for the value head, this repo's
evals/results/games-79m-history1-tree for Stable Value, and data/report/example_stockfish.json.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from finetune import ROOT  # noqa: E402
from finetune.arms import deep_rows, rows_of  # noqa: E402

GAME, FIRST, LAST = "klZArXVF", 63, 74            # plies [63, 74): a level middlegame where the value head reverses on every ply
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "white"
LINES = [("zero_hop", "Maia-3 value prediction", "#257de0", 1.8), ("stable", "Stable Value", "#f47230", 2.4)]


def white_pct(wdl):
    """White's chance in percent: win + half of draws. maia3-tree-value stores (win, draw, loss) for White."""
    return 100 * (wdl[0] + wdl[1] / 2)


def main():
    rows = deep_rows("games")
    stable = rows_of(ROOT / "evals/results/games-79m-history1-tree")
    g = [{**rows[GAME, p], "stable": stable[GAME, p]["deep"]} for p in range(FIRST, LAST)]
    x = np.arange(len(g))
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.axhline(50, color=MUTED, lw=1)
    for key, label, colour, lw in LINES:
        ax.plot(x, [white_pct(r[key]) for r in g], "-o", color=colour, lw=lw, ms=4.5, mec=SURFACE, mew=1,
                label=label, zorder=3)
    ax.set_xticks(x, [f"{r['ply'] // 2 + 1}{'.' if r['white_to_move'] else '...'}{r['played']}" for r in g], fontsize=8)
    ax.set_xlabel("the move about to be played")
    ax.set_ylabel("White's win chance, % (win + half of draws)")
    ax.set_ylim(30, 70)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("One stretch of a game, move by move", loc="left", color=INK)
    handles, labels = ax.get_legend_handles_labels()
    sf = json.loads((ROOT / "data/report/example_stockfish.json").read_text())
    right = ax.twinx()                               # a check that the game is level, on its own axis
    right.plot(x, [sf["pawns"][str(r["ply"])] for r in g], "D", color=MUTED, ms=5, mec=SURFACE, mew=1, ls=(0, (2, 3)), lw=1,
               label=f"{sf['engine']}, depth {sf['depth']} (right axis)")
    right.set_ylim(-5, 5)                            # 0 pawns sits on the 50% line
    right.set_ylabel("Stockfish evaluation for White, pawns")
    right.spines[["top"]].set_visible(False)
    right.spines["right"].set_color(MUTED)
    h2, l2 = right.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, frameon=False, ncols=3, loc="upper left", fontsize=9)
    fig.tight_layout()
    out = ROOT / "docs/example.png"
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"-> {out}")
    for r in g:
        print(r["ply"], r["white_to_move"], r["played"], [round(white_pct(r[k])) for k, *_ in LINES])


if __name__ == "__main__":
    main()
