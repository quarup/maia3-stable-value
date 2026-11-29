"""A cheap test of feeding the value its own recent history: how much of the gap between the head and the tree
do the head's values at the previous k board states of the game explain?

On the 60 whole October games with a stored deep value: a linear fit of the full tree's value on the released
head's value now and at the k board states before (White's view, plus which side is to move and whether the ply
is 60 or later), fitted on five sixths of the games and scored on the rest, in turn. A linear fit is the floor of
what a network given the same inputs could do, not the ceiling.

    python scripts/history_fit.py
"""

from __future__ import annotations

import sys

import numpy as np

from finetune import DEEP, ROOT
from finetune.measures import stability_table

sys.path.insert(0, str(ROOT / "scripts"))
from compare import rows_of  # noqa: E402

val3 = lambda w: w[0] + 0.5 * w[1]


def main():
    rows = rows_of(DEEP / "evals/results/games-5m")
    keys = sorted(rows)
    gid, ply = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    head = np.array([val3(rows[q]["zero_hop"]) for q in keys])
    deep = np.array([val3(rows[q]["deep"]) for q in keys])
    small = np.array([val3(rows[q]["eps"]["0.1"]) for q in keys])
    res = np.array([rows[q]["result"] for q in keys])
    sign = np.where(np.array([rows[q]["white_to_move"] for q in keys]), 1.0, -1.0)
    games = np.unique(gid)
    fold = {g: i % 6 for i, g in enumerate(games)}
    f = np.array([fold[g] for g in gid])

    def lagged(k, base=None):
        base = head if base is None else base
        cols = [base]
        for j in range(1, k + 1):
            x = np.roll(base, j)
            same = np.roll(gid, j) == gid
            same[:j] = False
            cols.append(np.where(same, x, cols[-1]))          # before the game starts: repeat the earliest value
        return cols

    def report(name, v):
        s = stability_table(v, gid, ply, with_intervals=False)["all"]
        print(f"{name:42s} gap to tree {np.abs(v - deep).mean() * 100:5.2f}   sd {s['sd']:4.1f}  corr {s['corr']:+.2f}  "
              f"5+ {s['share5']:3.0f}%  drop {s['drop']:+.1f}   MSE x1000 {((v - res) ** 2).mean() * 1000:6.1f}")

    report("released head", head)
    for k in (0, 1, 2, 4, 8):
        X = np.column_stack([np.ones_like(head), sign, sign * (ply >= 60)] + lagged(k))
        out = np.empty_like(head)
        for i in range(6):
            w, *_ = np.linalg.lstsq(X[f != i], deep[f != i], rcond=None)
            out[f == i] = X[f == i] @ w
        report(f"head now and at the {k} states before", out)
        if k == 2:
            print("   weights (const, mover, mover late, now, -1, -2):", np.round(w, 3))
    for e, n in (("0.5", 2), ("0.2", 4), ("0.1", 8)):                      # option (c): a small tree, then the same history fit
        tree = np.array([val3(rows[q]["eps"][e]) for q in keys])
        report(f"tree, about {n} evaluations", tree)
        X = np.column_stack([np.ones_like(head), sign, sign * (ply >= 60)] + lagged(1, tree))
        out = np.empty_like(head)
        for i in range(6):
            w, *_ = np.linalg.lstsq(X[f != i], deep[f != i], rcond=None)
            out[f == i] = X[f == i] @ w
        report(f"   the same and at the 1 state before", out)
    report("full tree", deep)


if __name__ == "__main__":
    main()
