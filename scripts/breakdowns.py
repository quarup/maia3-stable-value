"""The appendix of docs/results.md: the 5M arms split by game stage, from the stored tables and result rows.

    python scripts/breakdowns.py         rewrites the tables between the "breakdowns" markers

Five tables: the change over the move played on the whole games, the one-move step, the value's accuracy and
mover bias on the large October set, the mover bias on the main run (with the trees), and the released policy
by month. Intervals are 95%, from resampling whole games. Nothing is run through a model.
"""

from __future__ import annotations

import numpy as np

from finetune import ROOT
from finetune.arms import Offset, deep_rows, in_tree_games, released_wdl, result_white, rows_of, table as load
from finetune.arms import trained_wdl
from finetune.measures import paired, stability_table, value, value_losses
from finetune.report import table, write

MODEL = "maia3-5m"
PLAYED = ["released", "offset", "head-results", "head-tree", "tower4-tree", "history1-tree", "tree-370", "tree-370-of-head-results"]
STEP = ["released", "offset", "head-results", "tree-370", "tree-370-of-head-results"]
LARGE = ["offset", "head-results", "head-results-100k", "head-tree", "head-mix", "history1-tree", "history1-results",
         "history1-tree-on-all-results"]

val3 = lambda w: w[0] + 0.5 * w[1]
name = lambda arm: f"`{arm}`"
minus = lambda s: s.replace("-", "−")


def ci(d: dict, k: str, digits: int = 1, sign: bool = False) -> str:
    """A value of a `paired` or `stability_table` result with its interval."""
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    c = d["ci" if k == "mean" else k + "_ci"]
    return minus(f"{f.format(d[k])} ({f.format(c[0])} to {f.format(c[1])})")


def step_cells(x: np.ndarray) -> list[str]:
    """A one-move step, in points: 10th percentile, median, 90th percentile, width, share of 5 points or more."""
    lo, mid, hi = np.percentile(x, [10, 50, 90])
    return [minus(f"{lo:+.1f}"), minus(f"{mid:+.1f}"), minus(f"{hi:+.1f}"), f"{hi - lo:.1f}", f"{(np.abs(x) >= 5).mean() * 100:.0f}%"]


def build() -> str:
    whole, main_t, large, jun = (load(n, MODEL) for n in ("oct_whole", "oct_main", "oct_large", "jun24_large"))
    offset = Offset(MODEL, whole)
    tree = {"tree-370": {r: deep_rows(f"{r}-5m") for r in ("games", "main")},
            "tree-370-of-head-results": {r: rows_of(ROOT / f"evals/results/{r}-5m-head-results") for r in ("games", "main")}}
    out = []

    def one_eval(arm, table_name, t):
        """White's value of a one-evaluation arm at each row of a table."""
        if arm == "offset":
            return offset.value(t)
        return value(released_wdl(t) if arm == "released" else trained_wdl(arm, table_name, t, MODEL))

    # ---- the change over the move played, on the whole games the tree runs cover
    wid, in60 = whole["ids"][whole["game"]], in_tree_games(whole)
    k60 = list(zip(wid[in60].tolist(), whole["ply"][in60].tolist()))
    rows = []
    for arm in PLAYED:
        v = np.array([val3(tree[arm]["games"][k]["deep"]) for k in k60]) if arm in tree else one_eval(arm, "oct_whole", whole)[in60]
        st = stability_table(v, wid[in60], whole["ply"][in60])
        for part, label in (("early", "ply under 60"), ("late", "ply 60 on"), ("all", "all")):
            s = st[part]
            rows.append([name(arm), label, f"{s['n']:,}", ci(s, "sd"), ci(s, "corr", 2, True), ci(s, "share5", 0), ci(s, "drop", 1, True)])
    out += [f"**The change of the value over the move played**, on {len(set(wid[in60]))} whole games.", "",
            table(["Arm", "Moves", "Count", "Change per move, sd (points)", "Correlation of successive changes",
                   "Changes of 5 points or more (%)", "Mean mover drop (points)"], rows), ""]

    # ---- the one-move step
    step_a, step_b = rows_of(ROOT / "evals/results/step-5m"), rows_of(ROOT / "evals/results/step-5m-head-results")
    keys = sorted(k for k in step_a if k in step_b and len(step_a[k]["p"]) > 1)
    avg = lambda r, kid: np.dot(r["p"], kid) / sum(r["p"])
    steps = {"released": [avg(step_a[k], step_a[k]["v1"]) - step_a[k]["head"] for k in keys],
             # after a move the opponent is to move: the offset applies to the opponent's value
             "offset": [avg(step_a[k], 1 - offset.mover(1 - np.array(step_a[k]["v1"]), step_a[k]["kid_pieces"]))
                        - offset.mover(step_a[k]["head"], step_a[k]["pieces"])[0] for k in keys],
             "tree-370": [avg(step_a[k], step_a[k]["vd"]) - step_a[k]["deep"] for k in keys],
             "head-results": [avg(step_b[k], step_b[k]["v1"]) - step_b[k]["head"] for k in keys],
             "tree-370-of-head-results": [avg(step_b[k], step_b[k]["vd"]) - step_b[k]["deep"] for k in keys]}
    ply = np.array([k[1] for k in keys])
    head = ["Arm", "Positions", "Count", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "5 points or more either way"]
    rows = [[name(arm), label, int(m.sum())] + step_cells(np.array(steps[arm])[m] * 100)
            for label, m in (("all", ply >= 0), ("ply under 60", ply < 60), ("ply 60 on", ply >= 60)) for arm in STEP]
    out += [f"**The one-move step** (points, for the player to move; ideal 0), on {len(keys)} positions. Every legal move is valued "
            "afresh: by the head for the one-evaluation arms, by a tree of about 75 evaluations (eps 0.01) for the two tree arms.", "",
            table(head, rows), ""]
    # the same for the two heads on the main run, from the one-hop and zero-hop values its rows store
    ids_main = main_t["ids"][main_t["game"]]
    run = np.array([all(k in tree[a]["main"] for a in tree) for k in zip(ids_main.tolist(), main_t["ply"].tolist())])
    head_main = one_eval("head-results", "oct_main", main_t)[run]
    main_t = {k: v if k == "ids" else v[run] for k, v in main_t.items()}        # the rows the two tree runs scored
    ids_main = ids_main[run]
    mkeys = list(zip(ids_main.tolist(), main_t["ply"].tolist()))
    mply = np.array([k[1] for k in mkeys])
    rows = []
    for arm, src in (("released", tree["tree-370"]["main"]), ("head-results", tree["tree-370-of-head-results"]["main"])):
        x = np.array([(val3(src[q]["one_hop"]) - val3(src[q]["zero_hop"])) * (1 if src[q]["white_to_move"] else -1) for q in mkeys]) * 100
        rows += [[name(arm), label, f"{int(m.sum()):,}"] + step_cells(x[m])
                 for label, m in (("all", mply >= 0), ("ply under 60", mply < 60), ("ply 60 on", mply >= 60))]
    out += [f"The same for the two heads on the {len(mkeys):,} positions of the main run:", "", table(head, rows), ""]

    # ---- value accuracy and mover bias on the large set
    lg, res = large["game"], result_white(large)
    sign = np.where(large["white_to_move"], 1, -1)
    late, far = large["late"], large["ply"] >= 60
    slices = [("all", np.ones(len(res), bool)), ("ply under 60, not late", ~far & ~late), ("ply 60 on, not late", far & ~late),
              ("ply 60 on, late", far & late), ("late, any ply", late)]
    w1 = released_wdl(large)
    se1, ce1 = value_losses(w1, res)
    rows = [[name("released"), label, f"{int(m.sum()):,}", f"{se1[m].mean() * 1000:.2f}", f"{ce1[m].mean():.4f}",
             ci(paired((sign * (value(w1) - res) * 100)[m], None, lg[m]), "mean", 1, True)] for label, m in slices]
    for arm in LARGE:
        if arm == "offset":                                # a scalar correction: no win, draw and loss, so no cross-entropy
            v = offset.value(large)
            se, ce = (v - res) ** 2, None
        else:
            w = trained_wdl(arm, "oct_large", large, MODEL)
            v, (se, ce) = value(w), value_losses(w, res)
        bias = sign * (v - res) * 100
        rows += [[name(arm), label, f"{int(m.sum()):,}", ci(paired(se[m] * 1000, se1[m] * 1000, lg[m]), "diff", 2, True),
                  "" if ce is None else ci(paired(ce[m], ce1[m], lg[m]), "diff", 4, True), ci(paired(bias[m], None, lg[m]), "mean", 1, True)]
                 for label, m in slices]
    out += [f"**Value accuracy and mover bias against game results**, on {len(res):,} positions of 20,000 games. MSE ×1000 and "
            "cross-entropy are those of `released` in its rows and the change from it in the others. Mover bias is in points; "
            "positive over-rates the player to move. Late means a player has been under 30 seconds.", "",
            table(["Arm", "Positions", "Count", "MSE ×1000", "Cross-entropy", "Mover bias"], rows), ""]

    # ---- mover bias on the main run, where the trees were run
    rm, gm = result_white(main_t), main_t["game"]
    vals = {"released": one_eval("released", "oct_main", main_t), "offset": offset.value(main_t),
            "tree-370": np.array([val3(tree["tree-370"]["main"][k]["deep"]) for k in mkeys]),
            "head-results": head_main,
            "tree-370-of-head-results": np.array([val3(tree["tree-370-of-head-results"]["main"][k]["deep"]) for k in mkeys])}
    late, far = main_t["late"], main_t["ply"] >= 60
    rows = []
    for label, m in (("ply under 60, not late", ~far & ~late), ("ply 60 on, not late", far & ~late), ("ply 60 on, late", far & late)):
        b = {k: np.where(main_t["white_to_move"], 1, -1) * (v - rm) * 100 for k, v in vals.items()}
        rows.append([label, f"{int(m.sum()):,}"] + [ci(paired(b[k][m], None, gm[m]), "mean", 1, True) for k in vals])
    out += [f"**Mover bias on the main run** ({len(rm):,} positions of {len(set(ids_main)):,} games), where the trees were run:", "",
            table(["Positions", "Count"] + [name(k) for k in vals], rows), ""]

    # ---- the released policy, a month inside the training period against the test month
    def pol(t, m):
        return paired(t["top1"][m] * 100.0, None, t["game"][m]), paired(t["nll"][m].astype(float), None, t["game"][m])
    elo = lambda t: (t["mover_elo"].astype(int) + t["oppo_elo"]) / 2
    rows = []
    for label, f in [("all from ply 8", lambda t: np.ones(len(t["ply"]), bool)), ("ply 20 on, not late (the paper's filter)", lambda t: (t["ply"] >= 20) & ~t["late"]),
                     ("ply 60 on", lambda t: t["ply"] >= 60), ("late", lambda t: t["late"]),
                     ("rated under 1600", lambda t: elo(t) < 1600), ("rated 1600 on", lambda t: elo(t) >= 1600)]:
        j, o = pol(jun, f(jun)), pol(large, f(large))
        rows.append([label] + [f"{p[0]['mean']:.2f}% ({p[0]['ci'][0]:.2f} to {p[0]['ci'][1]:.2f})" for p in (j, o)]
                    + [f"{j[1]['mean']:.4f}", f"{o[1]['mean']:.4f} ({o[1]['ci'][0]:.4f} to {o[1]['ci'][1]:.4f})"])
    out += ["**The policy of the released 5M model**, 20,000 games per month, 8 positions per game from ply 8:", "",
            table(["Positions", "Top-1, June 2024", "Top-1, October 2026", "Policy loss, June 2024", "Policy loss, October 2026"], rows)]
    return "\n".join(out)


if __name__ == "__main__":
    write({"breakdowns": build()})
