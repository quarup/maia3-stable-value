"""Option (c): the deep value with a history head's corrected value at every node, next to the plain deep value,
at every tree size (scripts/run_tree_history.sh makes the rows).

In the tree a node's "one ply earlier" is its parent, so the correction costs no model evaluation. The root's is
the board state before it in the game, which makes the value depend on how the position was reached.

    python scripts/tree_history.py [history1-tree]       -> results/step7c-tree-history.md
"""

from __future__ import annotations

import sys

import numpy as np

from finetune import DEEP, ROOT, TREE
from finetune.measures import paired, stability_table, value, value_losses

sys.path.insert(0, str(ROOT / "scripts"))
import compare as C  # noqa: E402
from compare import md, rows_of, say, step_cells  # noqa: E402
from finetune.report import LEGEND, verdict  # noqa: E402

SIZES = ["0.5", "0.2", "0.1", "0.05", "0.02", "0.01", "0.005", "0.002"]
val3 = lambda w: w[0] + 0.5 * w[1]


def at(r, e, run_eps):
    """White's (win, draw, loss) of a stored row at tree size `e`; None if the run did not go that deep."""
    if e == "head":
        return r["zero_hop"]
    if float(e) == run_eps:
        return r["deep"]
    return r["eps"].get(e)


def main():
    h = sys.argv[1] if len(sys.argv) > 1 else "history1-tree"
    plain = {"games": rows_of(DEEP / "evals/results/games-5m"), "main": rows_of(DEEP / "evals/results/main-5m")}
    hist = {"games": rows_of(ROOT / f"evals/results/games-5m-{h}"), "main": rows_of(ROOT / f"evals/results/main-5m-{h}")}
    nodes = {e: np.mean([r["eps_nodes"][e] for r in plain["main"].values()]) for e in SIZES[:-1]}
    nodes["0.002"] = np.mean([r["nodes"] for r in plain["main"].values()])
    n_of = lambda e: "1" if e == "head" else f"about {nodes[e]:.0f}"
    short = h.removesuffix("-tree")
    names = [("plain", "Released head at every node"), ("hist", f"History head `{h}` at every node")]
    arm = lambda e, tag: (("released" if tag == "plain" else h) if e == "head" else f"tree-{TREE[e]}" + ("" if tag == "plain" else f"+{short}"))

    say("# Step 7c: the deep value with the history head inside (`tree-<n>+history1`, option c)")
    say()
    say(f"The tree of the released 5M model at every size, valued twice: with the released value head at every node, and "
        f"with the corrected value of the history head `{h}` (the base value now and one ply earlier, where a node's "
        "earlier ply is its parent). Same board states, same trees, same inference cost (model evaluations per position). October 2026 games.")
    say()
    say(LEGEND)
    say()

    # ---- whole games
    keys = sorted(k for k in plain["games"] if k in hist["games"])
    gid, ply = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    say(f"## Stability on {len(set(gid))} whole games (change of the value over the move played)")
    say()
    rows = []
    for e in ["head"] + SIZES:
        for tag, nm in names:
            src = plain["games"] if tag == "plain" else hist["games"]
            v = [at(src[q], e, 0.002) for q in keys]
            if any(x is None for x in v):
                continue
            s = stability_table(np.array([val3(x) for x in v]), gid, ply)["all"]
            rows.append([arm(e, tag), n_of(e), nm, C.pm(s, "sd"), C.pm(s, "corr", 2, True), C.pm(s, "share5", 0), C.pm(s, "drop", 1, True)])
    md(["Arm", "Inference cost per position", "Value at the nodes", "Change per move, sd", "Correlation of successive changes",
        "Changes of 5 points or more (%)", "Mean mover drop"], rows)

    # ---- one-move step
    base = rows_of(ROOT / "evals/results/step-5m")
    avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])
    sets = {}
    for e in SIZES:
        a = base if e == "0.01" else rows_of(ROOT / f"evals/results/step-5m-tree-{TREE[e]}")
        b = rows_of(ROOT / f"evals/results/step-5m-tree-{TREE[e]}+{short}")
        if a and b:
            sets[e] = (a, b)
    one = rows_of(ROOT / f"evals/results/step-5m-{h}")
    sk = sorted(k for k in base if len(base[k]["p"]) > 1 and k in one and all(k in a and k in b for a, b in sets.values()))
    say(f"## One-move step on {len(sk)} board states (the value after the move, averaged over the legal moves, minus the value before; ideal 0)")
    say()
    say("With the history head the step includes part of the real news in the last move played, so its rows are not "
        "strictly comparable with the plain ones.")
    say()
    rows = [["released", "1", names[0][1]] + step_cells(np.array([avg(base[q], "v1") - base[q]["head"] for q in sk]) * 100),
            [h, "1", names[1][1]] + step_cells(np.array([avg(one[q], "v1") - one[q]["head"] for q in sk]) * 100)]
    for e, (a, b) in sets.items():
        for src, (tag, nm) in zip((a, b), names):
            rows.append([arm(e, tag), n_of(e), nm] + step_cells(np.array([avg(src[q], "vd") - src[q]["deep"] for q in sk]) * 100))
    md(["Arm", "Inference cost per position", "Value at the nodes", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "Mean",
        "Mean absolute", "5 points or more either way", "10 points or more"], rows)

    # ---- accuracy
    mk = sorted(k for k in plain["main"] if k in hist["main"])
    if mk:
        mg = np.array([k[0] for k in mk])
        res = np.array([plain["main"][q]["result"] for q in mk])
        se1, ce1 = value_losses(np.array([plain["main"][q]["zero_hop"] for q in mk]), res)
        full = np.array([val3(plain["main"][q]["deep"]) for q in mk])
        say(f"## Accuracy against game results on {len(mk)} board states of the main run")
        say()
        say("MSE ×1000 and cross-entropy are changes from the released head (one evaluation) with 95% intervals "
            "(resampling games). Distance is the mean absolute difference from the plain full tree, in points.")
        say()
        rows = [["released", "1", names[0][1], f"{se1.mean() * 1000:.2f}", f"{ce1.mean():.4f}",
                 f"{np.abs(np.array([val3(plain['main'][q]['zero_hop']) for q in mk]) - full).mean() * 100:.2f}"]]
        for e in ["head"] + SIZES:
            for tag, nm in names:
                if e == "head" and tag == "plain":
                    continue
                src = plain["main"] if tag == "plain" else hist["main"]
                w = [at(src[q], e, 0.002 if tag == "plain" else 0.01) for q in mk]
                if any(x is None for x in w):
                    continue
                w = np.array(w)
                se, ce = value_losses(w, res)
                a, b = paired(se * 1000, se1 * 1000, mg), paired(ce, ce1, mg)
                rows.append([arm(e, tag), n_of(e), nm, verdict(a["diff_ci"]) + f"{a['diff']:+.2f} ({a['diff_ci'][0]:+.2f} to {a['diff_ci'][1]:+.2f})",
                             verdict(b["diff_ci"]) + f"{b['diff']:+.4f} ({b['diff_ci'][0]:+.4f} to {b['diff_ci'][1]:+.4f})",
                             f"{np.abs(value(w) - full).mean() * 100:.2f}"])
        md(["Arm", "Inference cost per position", "Value at the nodes", "MSE ×1000", "Cross-entropy", "Distance to the plain full tree"], rows)
    (ROOT / "results/step7c-tree-history.md").write_text("\n".join(C.OUT) + "\n")


if __name__ == "__main__":
    main()
