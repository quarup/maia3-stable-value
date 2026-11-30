"""Step 5: `released`, `offset`, `tree-370`, `head-results` and `tree-370-of-head-results` on the three measures.
Prints markdown and writes results/step5-head-results.md.

Reads   data/cache/*.npz                                   the tables of scripts/build_tables.py (released 5M)
        checkpoints/maia3-5m-value-head-results.pt         the fine-tuned head (head-results)
        ../maia3-deep-value/evals/results/{main,games}-5m  the deep value on the released 5M (tree-370)
        evals/results/{main,games}-5m-head-results         the deep value with the fine-tuned head (tree-370-of-head-results)

    python scripts/compare.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys

from finetune import CHECKPOINTS, DEEP, OCT_SAMPLE, ROOT
from finetune.data import load_table, read_games
from finetune.measures import (apply_offset, fit_offset, mover_bias, paired, softmax, stability_table, value,
                               value_losses, white_wdl)
from finetune.model import head_module
from finetune.report import LEGEND, dot, table, verdict

sys.path.insert(0, str(DEEP / "evals"))
from run_eval import balanced  # noqa: E402

MODEL = "maia3-5m"
OUT: list[str] = []


def say(s: str = ""):
    print(s, flush=True)
    OUT.append(s)


def md(head: list[str], rows: list[list]) -> None:
    for line in table(head, rows):
        say(line)
    say()


def rows_of(folder: Path) -> dict:
    out = {}
    for f in sorted(folder.glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            out[(r["game"], r["ply"])] = r
    return out


class Arms:
    """White's (win, draw, loss) of the one-evaluation arms on a table: released head, fine-tuned head, offset."""

    def __init__(self, head_name: str):
        state = torch.load(CHECKPOINTS / f"{MODEL}-value-{head_name}.pt", map_location="cpu", weights_only=True)
        self.head = head_module(state).double()
        self.w = None

    def released(self, t):
        return white_wdl(t["vlogits"], t["white_to_move"])

    def tuned(self, t):
        with torch.no_grad():
            z = self.head(torch.from_numpy(t["feat"]).double()).numpy()
        return white_wdl(z, t["white_to_move"])

    def fit(self, t, mask):
        """`offset`: the piece-count offset, fitted against results on the rows in `mask`."""
        mv = softmax(t["vlogits"])
        mv = mv[:, 2] + 0.5 * mv[:, 1]
        self.w = fit_offset(mv[mask], t["pieces"][mask], t["label"][mask] / 2)

    def offset_value(self, t):
        """White's value under `offset` (a scalar correction: it has no win/draw/loss split)."""
        mv = softmax(t["vlogits"])
        mv = apply_offset(self.w, mv[:, 2] + 0.5 * mv[:, 1], t["pieces"])
        return np.where(t["white_to_move"], mv, 1 - mv)


def step_cells(x: np.ndarray) -> list[str]:
    """The cells of a one-move-step row: 10th percentile, median, 90th, width, mean, mean absolute, shares."""
    lo, mid, hi = np.percentile(x, [10, 50, 90])
    s5, s10 = (np.abs(x) >= 5).mean() * 100, (np.abs(x) >= 10).mean() * 100
    return [dot(lo, "tail") + f"{lo:+.1f}", dot(mid, "median") + f"{mid:+.1f}", dot(hi, "tail") + f"{hi:+.1f}",
            dot(hi - lo, "width") + f"{hi - lo:.1f}", dot(x.mean(), "median") + f"{x.mean():+.1f}",
            dot(np.abs(x).mean(), "mabs") + f"{np.abs(x).mean():.1f}", dot(s5, "share5") + f"{s5:.0f}%",
            dot(s10, "share10") + f"{s10:.0f}%"]


def result_white(t):
    return np.where(t["white_to_move"], t["label"], 2 - t["label"]) / 2


def pm(d: dict, k: str, digits: int = 1, sign: bool = False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    s = (dot(d[k], k) if k in ("sd", "corr", "share5", "drop") else "") + f.format(d[k])
    if k + "_ci" in d:
        s += f" ({f.format(d[k + '_ci'][0])} to {f.format(d[k + '_ci'][1])})"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="head-results", help="the checkpoint shown as head-results")
    a = ap.parse_args()
    arms = Arms(a.head)
    whole, main_t, large = load_table("oct_whole"), load_table("oct_main"), load_table("oct_large")
    jun = load_table("jun24_large")

    # ---- the offset's fit: main-run board states of games that are not among the 200 whole games
    ids_main = main_t["ids"][main_t["game"]]
    fit_mask = ~np.isin(ids_main, whole["ids"])
    arms.fit(main_t, fit_mask)
    say(f"`offset` is fitted on {fit_mask.sum()} positions of {len(set(ids_main[fit_mask]))} October-sample games "
        f"outside the 200 whole games. Its shift of the mover's value at a level position: "
        + ", ".join(f"{n} pieces {float(apply_offset(arms.w, np.array([0.5]), np.array([n]))[0] * 100 - 50):+.1f} points" for n in (32, 26, 20, 14, 8, 4))
        + ".")
    say()

    # ---- deep-value runs
    deep_main = rows_of(DEEP / "evals/results/main-5m")
    deep_games = rows_of(DEEP / "evals/results/games-5m")
    ft_main = rows_of(ROOT / f"evals/results/main-5m-{a.head}")
    ft_games = rows_of(ROOT / f"evals/results/games-5m-{a.head}")

    # ================= stability =================
    wid = whole["ids"][whole["game"]]
    keys = list(zip(wid, whole["ply"].tolist()))
    v_whole = {"released": value(arms.released(whole)), "offset": arms.offset_value(whole), "head-results": value(arms.tuned(whole))}
    ids60 = {g["id"] for g in balanced(read_games(OCT_SAMPLE), 60)}          # the games evals/run_games.py takes
    in60 = np.isin(wid, list(ids60))
    assert len(set(wid[in60])) == 60
    val3 = lambda w: w[0] + 0.5 * w[1]
    v60 = {k: v[in60] for k, v in v_whole.items()}
    k60 = [k for k, m in zip(keys, in60) if m]
    deep_games = deep_games if all(k in deep_games for k in k60) else {}
    ft_games = ft_games if all(k in ft_games for k in k60) else {}
    if deep_games:
        v60["tree-370"] = np.array([val3(deep_games[k]["deep"]) for k in k60])
        d = np.abs(np.array([val3(deep_games[k]["zero_hop"]) for k in k60]) - v60["released"]).max()
        say(f"Cross-check: the released head on the {len(set(g for g, _ in k60))} whole games, this pipeline against the "
            f"stored zero-hop of games-5m: largest gap {d * 100:.3f} points (rows are stored to 4 decimals).")
    if ft_games:
        v60["tree-370-of-head-results"] = np.array([val3(ft_games[k]["deep"]) for k in k60])
        d = np.abs(np.array([val3(ft_games[k]["zero_hop"]) for k in k60]) - v60["head-results"]).max()
        say(f"Cross-check: the saved checkpoint run through the model (zero-hop of games-5m-{a.head}) against the "
            f"fine-tuned head on cached features: largest gap {d * 100:.3f} points.")
    say()
    stab60 = {k: stability_table(v, wid[in60], whole["ply"][in60]) for k, v in v60.items()}
    stab200 = {k: stability_table(v, wid, whole["ply"]) for k, v in v_whole.items()}

    # ================= value accuracy =================
    acc = {}
    # the main run: 2,000 games, 5 board states each
    mkeys = list(zip(ids_main, main_t["ply"].tolist()))
    # the board states both deep runs have scored, so every arm is compared on the same ones
    inmain = np.array([k in deep_main and (not ft_main or k in ft_main) for k in mkeys])
    res_m = result_white(main_t)
    wm = {"released": arms.released(main_t), "head-results": arms.tuned(main_t)}
    if deep_main:
        km = [k for k, m in zip(mkeys, inmain) if m]
        sub = {"released": wm["released"][inmain], "head-results": wm["head-results"][inmain], "tree-370": np.array([deep_main[k]["deep"] for k in km])}
        common = np.array([k in ft_main for k in km]) if ft_main else None
        g, r = ids_main[inmain], res_m[inmain]
        se1, ce1 = value_losses(sub["released"], r)
        for k, w in sub.items():
            se, ce = value_losses(w, r)
            acc[k] = {"mse": paired(se * 1000, se1 * 1000 if k != "released" else None, g),
                      "ce": paired(ce, ce1 if k != "released" else None, g), "n": len(r)}
        v_off = arms.offset_value(main_t)[inmain]
        acc["offset"] = {"mse": paired((v_off - r) ** 2 * 1000, se1 * 1000, g), "n": len(r)}
        if ft_main:
            w4 = np.array([ft_main[k]["deep"] for k, c in zip(km, common) if c])
            se, ce = value_losses(w4, r[common])
            acc["tree-370-of-head-results"] = {"mse": paired(se * 1000, se1[common] * 1000, g[common]), "ce": paired(ce, ce1[common], g[common]),
                        "n": int(common.sum())}
            se2, ce2 = value_losses(sub["tree-370"][common], r[common])
            acc["tree-of-head-vs-tree"] = {"mse": paired(se * 1000, se2 * 1000, g[common]), "ce": paired(ce, ce2, g[common])}
            d = np.abs(np.array([ft_main[k]["zero_hop"] for k, c in zip(km, common) if c]) - sub["head-results"][common]).max()
            say(f"Cross-check on {int(common.sum())} main-run board states: checkpoint through the model against the head "
                f"on cached features, largest gap in a probability {d:.1e}.")
        d = np.abs(np.array([deep_main[k]["zero_hop"] for k in km]) - sub["released"]).max()
        say(f"Cross-check on {len(km)} main-run board states: released head, this pipeline against main-5m zero-hop, "
            f"largest gap in a probability {d:.1e}.")
        say()
    # the large October set: 20,000 games, 8 board states each (one-evaluation arms only)
    lg, res_l = large["game"], result_white(large)
    wl = {"released": arms.released(large), "head-results": arms.tuned(large)}
    se1, ce1 = value_losses(wl["released"], res_l)
    se3, ce3 = value_losses(wl["head-results"], res_l)
    v_off = arms.offset_value(large)
    big = {"released": {"mse": paired(se1 * 1000, None, lg), "ce": paired(ce1, None, lg)},
           "offset": {"mse": paired((v_off - res_l) ** 2 * 1000, se1 * 1000, lg)},
           "head-results": {"mse": paired(se3 * 1000, se1 * 1000, lg), "ce": paired(ce3, ce1, lg)}}

    # ================= policy =================
    def pol(t, m=None):
        m = np.ones(len(t["top1"]), bool) if m is None else m
        return (paired(t["top1"][m] * 100.0, None, t["game"][m]), paired(t["nll"][m].astype(float), None, t["game"][m]), int(m.sum()))
    p_oct, p_jun = pol(large), pol(jun)

    # ================= the comparison table =================
    say(LEGEND)
    say()
    say("## Comparison (5M, October 2026 games)")
    say()
    names = {"released": "`released`: the value head as released", "offset": "`offset`: `released` with the piece-count offset",
             "tree-370": "`tree-370`: the deep value of the released model", "head-results": "`head-results`: the value head trained on game results",
             "tree-370-of-head-results": "`tree-370-of-head-results`: the deep value with the `head-results` head at its nodes"}
    evals = {"released": "1", "offset": "1", "head-results": "1", "tree-370": "about 370", "tree-370-of-head-results": "about 370"}
    rows = []
    for k in ("released", "offset", "tree-370", "head-results", "tree-370-of-head-results"):
        if k not in stab60:
            continue
        s, l = stab60[k]["all"], stab60[k]["late"]
        am = acc.get(k)
        if am is None:
            mse = ce = "not run"
        else:
            mse = ("" if k == "released" else verdict(am['mse']['diff_ci'])) + f"{am['mse']['mean']:.1f}" + ("" if k == "released" else f"; {am['mse']['diff']:+.2f} ({am['mse']['diff_ci'][0]:+.2f} to {am['mse']['diff_ci'][1]:+.2f})")
            ce = "n/a" if "ce" not in am else ("" if k == "released" else verdict(am['ce']['diff_ci'])) + f"{am['ce']['mean']:.4f}" + ("" if k == "released" else f"; {am['ce']['diff']:+.4f} ({am['ce']['diff_ci'][0]:+.4f} to {am['ce']['diff_ci'][1]:+.4f})")
        if k in big:
            b = big[k]["mse"]
            bm = ("" if k == "released" else verdict(b['diff_ci'])) + f"{b['mean']:.2f}" + ("" if k == "released" else f"; {b['diff']:+.2f} ({b['diff_ci'][0]:+.2f} to {b['diff_ci'][1]:+.2f})")
        else:
            bm = "not scored"
        rows.append([names[k], evals[k], dot(s['sd'], "sd") + f"{s['sd']:.1f}", dot(s['corr'], "corr") + f"{s['corr']:+.2f}",
                     dot(s['share5'], "share5") + f"{s['share5']:.0f}%",
                     dot(stab60[k]['early']['drop'], "drop") + f"{stab60[k]['early']['drop']:+.1f}", dot(l['drop'], "drop") + f"{l['drop']:+.1f}", mse, ce, bm,
                     f"{p_oct[0]['mean']:.1f}%", f"{p_oct[1]['mean']:.3f}"])
    md(["Arm", "Inference cost per position", "Change per move, sd (points)", "Correlation of successive changes",
        "Changes of 5 points or more", "Mean mover drop, ply under 60", "Mean mover drop, ply 60 on",
        "Value MSE ×1000; change from `released` (95%)", "Value cross-entropy; change from `released` (95%)",
        "Value MSE ×1000 on 20,000 games; change from `released`", "Policy top-1", "Policy loss"], rows)
    n60 = len(set(g for g, _ in k60))
    say(f"Stability columns: every board state of {n60} whole games ({in60.sum()} board states). Value MSE and cross-entropy: "
        f"the main run, {acc['released']['n'] if acc else 0} board states of {len(set(ids_main[inmain]))} games, the same for every arm"
        f". The 20,000-game column: {len(res_l)} board states of "
        f"games outside the 2,400-game sample. Policy: the same {len(res_l)} board states; every arm uses the released policy, "
        f"so the two policy columns are one measurement. Intervals resample whole games.")
    say()
    if "tree-of-head-vs-tree" in acc:
        d = acc["tree-of-head-vs-tree"]
        say(f"`tree-370-of-head-results` against `tree-370` on the same board states: MSE ×1000 {d['mse']['diff']:+.2f} ({d['mse']['diff_ci'][0]:+.2f} to "
            f"{d['mse']['diff_ci'][1]:+.2f}), cross-entropy {d['ce']['diff']:+.4f} ({d['ce']['diff_ci'][0]:+.4f} to {d['ce']['diff_ci'][1]:+.4f}).")
        say()

    # ================= detail: stability =================
    for title, stab, n in ((f"Stability on the {n60} whole games (all five arms)", stab60, n60), ("Stability on 200 whole games (one-evaluation arms)", stab200, 200)):
        say(f"## {title}")
        say()
        rows = []
        for k in ("released", "offset", "tree-370", "head-results", "tree-370-of-head-results"):
            if k not in stab:
                continue
            for part, label in (("early", "ply under 60"), ("late", "ply 60 on"), ("all", "all")):
                s = stab[k][part]
                rows.append([names[k], label, s["n"], pm(s, "sd"), pm(s, "corr", 2, True), pm(s, "share5", 0), pm(s, "drop", 1, True)])
        md(["Arm", "Moves", "Count", "Change per move, sd", "Correlation of successive changes", "Changes of 5 points or more (%)", "Mean mover drop"], rows)

    # ================= detail: the one-move step =================
    # The value after the move, averaged over the legal moves with the policy as weights, minus the value before it.
    # Both are stored by evals/run_eval.py (one_hop and zero_hop). For a consistent value it is 0 at every board state,
    # so unlike the change over the move played, all of its spread is the model's.
    if deep_main and ft_main:
        say("## One-move step: the value after the move, averaged over the legal moves, minus the value before it")
        say()
        say("Points, for the player to move; 0 at every board state for a consistent value.")
        say()
        step_a, step_b = rows_of(ROOT / "evals/results/step-5m"), rows_of(ROOT / f"evals/results/step-5m-{a.head}")
        both = sorted(k for k in step_a if k in step_b and len(step_a[k]["p"]) > 1)
        if both:
            def avg(r, kid):
                return np.dot(r["p"], kid) / sum(r["p"])
            def off(v, pieces):                                  # the offset on values given for the mover of that board state
                return apply_offset(arms.w, np.atleast_1d(np.asarray(v, float)), np.atleast_1d(pieces))
            steps = {"released": [avg(step_a[k], step_a[k]["v1"]) - step_a[k]["head"] for k in both],
                     # after a move the opponent is to move: the offset applies to the opponent's value
                     "offset": [avg(step_a[k], 1 - off(1 - np.array(step_a[k]["v1"]), step_a[k]["kid_pieces"]))
                            - off(step_a[k]["head"], step_a[k]["pieces"])[0] for k in both],
                     "tree-370": [avg(step_a[k], step_a[k]["vd"]) - step_a[k]["deep"] for k in both],
                     "head-results": [avg(step_b[k], step_b[k]["v1"]) - step_b[k]["head"] for k in both],
                     "tree-370-of-head-results": [avg(step_b[k], step_b[k]["vd"]) - step_b[k]["deep"] for k in both]}
            bply = np.array([k[1] for k in both])
            rows = []
            for label, m in (("all", bply >= 0), ("ply under 60", bply < 60), ("ply 60 on", bply >= 60)):
                for k in ("released", "offset", "tree-370", "head-results", "tree-370-of-head-results"):
                    x = np.array(steps[k])[m] * 100
                    lo, mid, hi = np.percentile(x, [10, 50, 90])
                    rows.append([names[k], label, int(m.sum())] + step_cells(x))
            say(f"All five arms, on {len(both)} board states from as many games (those of `evals/tail_deep.py` in "
                f"maia3-deep-value; `scripts/one_move_step.py`). Every legal move is valued afresh: by the head for `released`, "
                f"`offset` and `head-results`, by a tree of its own for the two tree arms (eps 0.01, about 75 evaluations, for the board state and for each move).")
            say()
            md(["Arm", "Slice", "Board states", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "Mean",
                "Mean absolute", "5 points or more either way", "10 points or more"], rows)
        say("`released` and `head-results` on the main run's board states (the stored one-hop minus zero-hop):")
        say()
        skeys = [k for k in mkeys if k in deep_main and k in ft_main]
        sply = np.array([k[1] for k in skeys])
        rows = []
        for k, src in (("released", deep_main), ("head-results", ft_main)):
            step = np.array([(val3(src[q]["one_hop"]) - val3(src[q]["zero_hop"])) * (1 if src[q]["white_to_move"] else -1)
                             for q in skeys]) * 100
            for label, m in (("all", sply >= 0), ("ply under 60", sply < 60), ("ply 60 on", sply >= 60)):
                x = step[m]
                lo, mid, hi = np.percentile(x, [10, 50, 90])
                rows.append([names[k], label, int(m.sum())] + step_cells(x))
        md(["Arm", "Slice", "Board states", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "Mean",
            "Mean absolute", "5 points or more either way", "10 points or more"], rows)

    # ================= detail: bias against results by stage =================
    say("## Mover bias against game results, by stage (points; positive over-rates the player to move)")
    say()
    def bias_rows(tab, vals, g):
        out = []
        r = result_white(tab)
        sl = [("Ply under 60, not late", (tab["ply"] < 60) & ~tab["late"]), ("Ply 60 on, not late", (tab["ply"] >= 60) & ~tab["late"]),
              ("Ply 60 on, late", (tab["ply"] >= 60) & tab["late"])]
        for nm, m in sl:
            row = [nm, int(m.sum())]
            for k, v in vals.items():
                b = np.where(tab["white_to_move"], 1, -1) * (v - r) * 100
                p = paired(b[m], None, g[m])
                row.append(dot(p['mean'], "bias") + f"{p['mean']:+.1f} ({p['ci'][0]:+.1f} to {p['ci'][1]:+.1f})")
            out.append(row)
        return out
    vals = {"released": value(wl["released"]), "offset": v_off, "head-results": value(wl["head-results"])}
    say(f"Large October set ({len(res_l)} board states of 20,000 games):")
    say()
    md(["Slice", "Board states"] + [names[k] for k in vals], bias_rows(large, vals, lg))
    if deep_main:
        sub_t = {k: v[inmain] for k, v in main_t.items() if k != "ids"}
        vals = {"released": value(sub["released"]), "offset": arms.offset_value(main_t)[inmain], "tree-370": value(sub["tree-370"]), "head-results": value(sub["head-results"])}
        if ft_main and common.all():
            vals["tree-370-of-head-results"] = value(w4)
        say(f"Main run ({len(km)} board states of {len(set(ids_main[inmain]))} games):")
        say()
        md(["Slice", "Board states"] + [names[k] for k in vals], bias_rows(sub_t, vals, sub_t["game"]))

    # ================= detail: accuracy by stage on the large set =================
    say("## Value accuracy by stage, large October set (MSE ×1000; change from `released` with 95% interval)")
    say()
    rows = []
    for nm, m in [("All", np.ones(len(res_l), bool)), ("Ply under 60, not late", (large["ply"] < 60) & ~large["late"]),
                  ("Ply 60 on, not late", (large["ply"] >= 60) & ~large["late"]), ("Late (a player has been under 30 s)", large["late"])]:
        p1 = paired(se1[m] * 1000, None, lg[m])
        pb = paired((v_off[m] - res_l[m]) ** 2 * 1000, se1[m] * 1000, lg[m])
        p3 = paired(se3[m] * 1000, se1[m] * 1000, lg[m])
        c1, c3 = paired(ce1[m], None, lg[m]), paired(ce3[m], ce1[m], lg[m])
        rows.append([nm, int(m.sum()), f"{p1['mean']:.2f}", verdict(pb['diff_ci']) + f"{pb['diff']:+.2f} ({pb['diff_ci'][0]:+.2f} to {pb['diff_ci'][1]:+.2f})",
                     verdict(p3['diff_ci']) + f"{p3['diff']:+.2f} ({p3['diff_ci'][0]:+.2f} to {p3['diff_ci'][1]:+.2f})", f"{c1['mean']:.4f}",
                     verdict(c3['diff_ci']) + f"{c3['diff']:+.4f} ({c3['diff_ci'][0]:+.4f} to {c3['diff_ci'][1]:+.4f})"])
    md(["Slice", "Board states", "`released` MSE", "`offset` change", "`head-results` change", "`released` cross-entropy", "`head-results` change"], rows)

    # ================= detail: policy =================
    say("## Policy of the released 5M model (used by every arm), 20,000 games per month, 8 board states per game from ply 8")
    say()
    rows = []
    for nm, f in [("All from ply 8", lambda t: np.ones(len(t["ply"]), bool)), ("Ply 20 on, not late (the paper's filter)", lambda t: (t["ply"] >= 20) & ~t["late"]),
                  ("Ply 60 on", lambda t: t["ply"] >= 60), ("Late", lambda t: t["late"]),
                  ("Rated under 1600", lambda t: (t["mover_elo"].astype(int) + t["oppo_elo"]) / 2 < 1600),
                  ("Rated 1600 on", lambda t: (t["mover_elo"].astype(int) + t["oppo_elo"]) / 2 >= 1600)]:
        j, o = pol(jun, f(jun)), pol(large, f(large))
        rows.append([nm, f"{j[0]['mean']:.2f}% ({j[0]['ci'][0]:.2f} to {j[0]['ci'][1]:.2f})", f"{o[0]['mean']:.2f}% ({o[0]['ci'][0]:.2f} to {o[0]['ci'][1]:.2f})",
                     f"{j[1]['mean']:.4f}", f"{o[1]['mean']:.4f} ({o[1]['ci'][0]:.4f} to {o[1]['ci'][1]:.4f})"])
    md(["Slice", "Top-1, June 2024", "Top-1, October 2026", "Policy loss, June 2024", "Policy loss, October 2026"], rows)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "step5-head-results.md").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
