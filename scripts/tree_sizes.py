"""The deep value of the released 5M model at every tree size, from one evaluation to the full tree.

Stability on the 60 whole games and accuracy on the 10,000 main-run board states come from rows already stored by
maia3-deep-value (each row holds the value at every eps); the one-move step needs scripts/run_step_sizes.sh.
`head-tree` (the distilled head, one evaluation) is added for comparison where its values exist.

    python scripts/tree_sizes.py            -> results/step6c-tree-sizes.md
"""

from __future__ import annotations

import sys

import numpy as np

from finetune import DEEP, ROOT, TREE
from finetune.data import load_table
from finetune.measures import paired, stability_table, value, value_losses, white_wdl

sys.path.insert(0, str(ROOT / "scripts"))
import compare as C  # noqa: E402
from compare import md, rows_of, say, step_cells  # noqa: E402
from finetune.report import LEGEND, verdict  # noqa: E402

SIZES = ["0.5", "0.2", "0.1", "0.05", "0.02", "0.01", "0.005"]          # eps, largest tree last; then the full tree (0.002)


def main():
    games, main_run = rows_of(DEEP / "evals/results/games-5m"), rows_of(DEEP / "evals/results/main-5m")
    nodes = {e: np.mean([r["eps_nodes"][e] for r in main_run.values()]) for e in SIZES}
    nodes["0.002"] = np.mean([r["nodes"] for r in main_run.values()])
    name = lambda e: f"`tree-{TREE[e]}`: eps {e}, about {nodes[e]:.0f} evaluations"
    pick = {"head": lambda r: r["zero_hop"], "one": lambda r: r["one_hop"], "0.002": lambda r: r["deep"],
            **{e: (lambda r, e=e: r["eps"][e]) for e in SIZES}}
    label = {"head": "`released`: 1 evaluation", "one": "One step ahead (1 evaluation per legal move)",
             **{e: name(e) for e in SIZES}, "0.002": name("0.002")}
    order = ["head", "one"] + SIZES + ["0.002"]
    val3 = lambda w: w[0] + 0.5 * w[1]

    say("# Step 6c: how small can the tree be?")
    say()
    say("The deep value of the released 5M model at every tree size, on October 2026 games. `eps` is the share of "
        "probability the tree may leave unexplored: larger means a smaller tree. Tree arms are named by their inference cost per position; `head-tree` is the distilled head.")
    say()
    say(LEGEND)
    say()

    # ---- stability on the 60 whole games
    keys = sorted(games)
    gid, ply = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    v = {k: np.array([val3(pick[k](games[q])) for q in keys]) for k in order}
    whole = load_table("oct_whole")
    try:
        arm = C.Arms("head-tree")
        w3b = dict(zip(zip(whole["ids"][whole["game"]].tolist(), whole["ply"].tolist()), value(arm.tuned(whole))))
        v["head-tree"] = np.array([w3b[q] for q in keys])
        label["head-tree"] = "`head-tree`: 1 evaluation"
    except Exception as e:                                                # the comparison row is optional
        print("no head-tree row:", e)
    say(f"## Stability on {len(set(gid))} whole games (change of the value over the move played)")
    say()
    rows = []
    for k in (["head", "head-tree"] if "head-tree" in v else ["head"]) + order[1:]:
        s = stability_table(v[k], gid, ply)["all"]
        rows.append([label[k], s["n"], C.pm(s, "sd"), C.pm(s, "corr", 2, True), C.pm(s, "share5", 0), C.pm(s, "drop", 1, True)])
    md(["Arm", "Moves", "Change per move, sd", "Correlation of successive changes", "Changes of 5 points or more (%)", "Mean mover drop"], rows)

    # ---- one-move step
    step = {"0.01": rows_of(ROOT / "evals/results/step-5m")}
    for e in SIZES:
        f = ROOT / f"evals/results/step-5m-tree-{TREE[e]}"
        if f.exists():
            step[e] = rows_of(f)
    sk = sorted(k for k in step["0.01"] if len(step["0.01"][k]["p"]) > 1 and all(k in s for s in step.values()))
    avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])
    say(f"## One-move step on {len(sk)} board states (the value after the move, averaged over the legal moves, minus the value before; ideal 0)")
    say()
    say("Each tree size is compared with itself: the same eps before and after the move.")
    say()
    rows = [[label["head"]] + step_cells(np.array([avg(step["0.01"][q], "v1") - step["0.01"][q]["head"] for q in sk]) * 100)]
    f3 = ROOT / "evals/results/step-5m-head-tree"
    if f3.exists():
        s3 = rows_of(f3)
        if all(q in s3 for q in sk):
            rows.append(["`head-tree`: 1 evaluation"] + step_cells(np.array([avg(s3[q], "v1") - s3[q]["head"] for q in sk]) * 100))
    for e in SIZES:
        if e in step:
            rows.append([label[e]] + step_cells(np.array([avg(step[e][q], "vd") - step[e][q]["deep"] for q in sk]) * 100))
    md(["Arm", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "Mean", "Mean absolute",
        "5 points or more either way", "10 points or more"], rows)

    # ---- accuracy on the main run
    mk = sorted(main_run)
    mg = np.array([k[0] for k in mk])
    res = np.array([main_run[q]["result"] for q in mk])
    wtm = np.array([main_run[q]["white_to_move"] for q in mk])
    sign = np.where(wtm, 1, -1)
    late = np.array([q[1] >= 60 for q in mk])
    w = {k: np.array([pick[k](main_run[q]) for q in mk]) for k in order}
    full = value(w["0.002"])
    se1, ce1 = value_losses(w["head"], res)
    say(f"## Accuracy against game results on {len(mk)} board states of the main run")
    say()
    say("MSE ×1000 and cross-entropy are changes from the released head with 95% intervals (resampling games). "
        "Distance to the full tree is the mean absolute difference in points. Bias is in points, positive over-rates the player to move.")
    say()
    rows = [[label["head"], f"{se1.mean() * 1000:.2f}", f"{ce1.mean():.4f}", f"{np.abs(value(w['head']) - full).mean() * 100:.2f}",
             f"{(sign * (value(w['head']) - res))[late].mean() * 100:+.1f}"]]
    for k in order[1:]:
        se, ce = value_losses(w[k], res)
        a, b = paired(se * 1000, se1 * 1000, mg), paired(ce, ce1, mg)
        rows.append([label[k], verdict(a["diff_ci"]) + f"{a['diff']:+.2f} ({a['diff_ci'][0]:+.2f} to {a['diff_ci'][1]:+.2f})",
                     verdict(b["diff_ci"]) + f"{b['diff']:+.4f} ({b['diff_ci'][0]:+.4f} to {b['diff_ci'][1]:+.4f})",
                     f"{np.abs(value(w[k]) - full).mean() * 100:.2f}", f"{(sign * (value(w[k]) - res))[late].mean() * 100:+.1f}"])
    om = load_table("oct_main")
    at = dict(zip(zip(om["ids"][om["game"]].tolist(), om["ply"].tolist()), range(len(om["ply"]))))
    if all(q in at for q in mk):
        w3 = C.Arms("head-tree").tuned(om)[[at[q] for q in mk]]
        se, ce = value_losses(w3, res)
        a, b = paired(se * 1000, se1 * 1000, mg), paired(ce, ce1, mg)
        rows.insert(1, ["`head-tree`: 1 evaluation", verdict(a["diff_ci"]) + f"{a['diff']:+.2f} ({a['diff_ci'][0]:+.2f} to {a['diff_ci'][1]:+.2f})",
                        verdict(b["diff_ci"]) + f"{b['diff']:+.4f} ({b['diff_ci'][0]:+.4f} to {b['diff_ci'][1]:+.4f})",
                        f"{np.abs(value(w3) - full).mean() * 100:.2f}", f"{(sign * (value(w3) - res))[late].mean() * 100:+.1f}"])
    md(["Arm", "MSE ×1000", "Cross-entropy", "Distance to the full tree", "Mover bias from ply 60 on"], rows)
    (ROOT / "results/step6c-tree-sizes.md").write_text("\n".join(C.OUT) + "\n")


if __name__ == "__main__":
    main()
