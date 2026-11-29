"""One-evaluation heads side by side on the three measures (October 2026), for arms beyond scripts/compare.py.

For each named head (checkpoints/maia3-5m-value-<name>.pt), next to the released head:
stability on the 200 whole games, value accuracy and mover bias on the 20,000-game set, and the one-move step on
the 299 board states of scripts/one_move_step.py (run it with --head-only for each head first). The deep value
of the released model is added where it has been run (the 60 whole games; the one-move step).

    python scripts/eval_heads.py 3a 3b 3b-mix50 --out results/step6-3b.md
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from finetune import CHECKPOINTS, DEEP, OCT_SAMPLE, ROOT, history
from finetune.model import HISTORY
from finetune.data import load_table, read_games, table_path
from finetune.measures import paired, stability_table, value, value_losses, white_wdl

sys.path.insert(0, str(ROOT / "scripts"))
import compare as C  # noqa: E402
from compare import Arms, md, result_white, rows_of, say, step_cells  # noqa: E402
from finetune.report import LEGEND, dot, verdict  # noqa: E402

sys.path.insert(0, str(DEEP / "evals"))
from run_eval import balanced  # noqa: E402


# What each arm is: (trained towards, September board states it is trained on, why it is here)
ARMS = {
    "1": ("nothing: the head as released", "none", "the baseline"),
    "2": ("nothing: a tree of about 350 evaluations of the released model", "none", "the target for stability; not a head"),
    "3a": ("game results", "all 623,144", "step 5: does training on results remove the zig-zag?"),
    "3a-100k": ("game results", "the 100,001 that have a deep-value label", "control for 3b: the same board states, the other target"),
    "3b": ("the deep value, small tree (eps 0.05, 15 evaluations)", "100,001", "step 6: the main distillation arm"),
    "3b-mix50": ("half the loss on the small tree's value, half on the game result", "100,001", "does anchoring on results help?"),
    "3b-lr1e-3": ("the deep value, small tree", "100,001", "3b at ten times the learning rate"),
    "3b-20k": ("the deep value, small tree", "the 20,001 that also have a full-tree label", "pairs with 3b-20k-full: same board states, cheaper tree"),
    "3b-20k-full": ("the deep value, full tree (eps 0.002, 366 evaluations)", "20,001", "does a better target help?"),
    "3c": ("the deep value, small tree; a new path that reads all 64 squares, added to the released head", "100,001", "step 6b: is the mean over squares the limit?"),
    "3c-results": ("game results; the squares path", "100,001", "3c on the other target"),
    "3c-mix50": ("half small tree, half game result; the squares path", "100,001", "3c with results as anchor"),
    "3c-drop": ("the deep value, small tree; the squares path with dropout 0.3", "100,001", "3c with more regularisation"),
    "3d-k2": ("the deep value, small tree; a copy of the last 2 transformer blocks and the value head, all trained, used for the value only", "100,001", "is the frozen body the limit?"),
    "3d-k4": ("the deep value, small tree; the same with the last 4 blocks", "100,001", "does a deeper tower help?"),
    "3d-k2-300k": ("as 3d-k2", "300,000", "is the tower short of data?"),
    "3b-300k": ("as 3b", "300,000", "is the head short of data?"),
    "6-deep": ("the deep value, small tree; a history head: the released head's value now and at the 8 board states before, plus the 256 features", "300,001", "step 7: the value sees its own history"),
    "6-res": ("game results; the same history head", "300,001", "6-deep on the other target"),
    "6-mix50": ("half small tree, half game result; the same history head", "300,001", "history with results as anchor"),
    "6s-deep": ("the deep value, small tree; a history head that reads only the values, not the features", "300,001", "is the history alone enough?"),
    "6s-res": ("game results; values only", "300,001", "6s-deep on the other target"),
    "6s-deep-k1": ("the deep value, small tree; values only, 1 board state of history", "300,001", "is one ply of history enough?"),
    "6s-res-k1": ("game results; values only, 1 board state of history", "300,001", "the same on results"),
    "5-deep": ("the deep value, small tree, plus the move played: ALL weights train, so the policy changes", "300,001", "step 7: is the frozen body the limit?"),
    "5-res": ("game results plus the move played: all weights train", "300,001", "5-deep on the other target"),
    "5-mix50": ("half small tree, half game result, plus the move played: all weights train", "300,001", "whole model with results as anchor"),
    "3c-on-3b": ("the deep value, small tree; the squares path added to the distilled head of 3b", "100,001", "can the squares add to 3b?"),
}
# model evaluations per board state, where it is not 1
EVALS = {"2": "about 350", "3d-k2": "1 (of 1.25 times the size)", "3d-k2-300k": "1 (of 1.25 times the size)", "3d-k4": "1 (of 1.5 times the size)"}


def about(k: str) -> list:
    """Cheat-sheet cells of an arm; "<arm>-on-<base>" is a history head on top of a fine-tuned model."""
    if k in ARMS:
        return [EVALS.get(k, "1"), *ARMS[k]]
    if "-on-" in k:
        h, base = k.split("-on-")
        return ["1", f"as {h}, on top of the model of {base} instead of the released one", ARMS[h][1], "history and whole-model training together"]
    return ["1", "", "", ""]


def tuned(arm, head: str, name: str, table: dict) -> np.ndarray:
    """White's (win, draw, loss) of a head on a table. A head that is more than the four value-head tensors (arm 3c)
    cannot be run on cached features: its values come from a table built through the model
    (scripts/build_tables.py <name> --checkpoint ... --tag <head>)."""
    state = torch.load(CHECKPOINTS / f"{C.MODEL}-value-{head}.pt", map_location="cpu", weights_only=True)
    hist = {k[len(HISTORY):]: v for k, v in state.items() if k.startswith(HISTORY)}
    if hist:
        # a history head: its base values come from the released model, or from the fine-tuned model named after "-on-"
        model = C.MODEL if "-on-" not in head else f"{C.MODEL}-{head.split('-on-')[1]}"
        t = load_table(name, model)
        assert np.array_equal(t["ply"], table["ply"]) and np.array_equal(t["game"], table["game"]), name
        source = t if name == "oct_whole" else load_table(name + "_hist", model)
        return white_wdl(history.apply(hist, t, source), t["white_to_move"])
    p = table_path(name, f"{C.MODEL}-{head}")
    if not p.exists():
        return arm.tuned(table)
    t = load_table(name, f"{C.MODEL}-{head}")
    assert np.array_equal(t["ply"], table["ply"]) and np.array_equal(t["game"], table["game"]), name
    return white_wdl(t["vlogits"], t["white_to_move"])


def ci(p, k="diff", d=2):
    c = p["ci" if k == "mean" else k + "_ci"]
    mark = dot(p[k], "bias") if k == "mean" else verdict(c)
    return mark + f"{p[k]:+.{d}f} ({c[0]:+.{d}f} to {c[1]:+.{d}f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("heads", nargs="+")
    ap.add_argument("--out", default="results/heads.md")
    a = ap.parse_args()
    whole, large = load_table("oct_whole"), load_table("oct_large")
    arms = {h: Arms(h) for h in a.heads}
    label = {"1": "1. Released head", "2": "2. Deep value, released model", **{h: f"{h}" for h in a.heads}}

    # ---- stability on whole games
    wid = whole["ids"][whole["game"]]
    v = {"1": value(arms[a.heads[0]].released(whole)), **{h: value(tuned(arms[h], h, "oct_whole", whole)) for h in a.heads}}
    ids60 = {g["id"] for g in balanced(read_games(OCT_SAMPLE), 60)}
    in60 = np.isin(wid, list(ids60))
    deep_games = rows_of(DEEP / "evals/results/games-5m")
    k60 = [k for k, m in zip(zip(wid, whole["ply"].tolist()), in60) if m]
    say("## The arms")
    say()
    md(["Arm", "Model evaluations per board state", "Trained towards", "Training board states", "Why it is here"],
       [[label[k], *about(k)] for k in ["1", "2"] + a.heads])
    say("Every trained arm starts from the released 5M model, with a tenth of the September games held out to decide when "
        "to stop. The policy is the released one in all of them except names starting 5, where all weights train. "
        "Names starting 3a are trained on how the games ended, 3b on the deep value; 3c and 3d add weights for the value; "
        "names starting 6 give the value its own recent history, so their value depends on how the position was reached.")
    say()
    say(LEGEND)
    say()
    say("## Stability on whole October games (change of the value over the move played)")
    say()
    rows = []
    for k in v:
        st = stability_table(v[k], wid, whole["ply"])
        for part, name in (("all", "all"), ("early", "ply under 60"), ("late", "ply 60 on")):
            s = st[part]
            rows.append([label[k], "200 games", name, s["n"], C.pm(s, "sd"), C.pm(s, "corr", 2, True), C.pm(s, "share5", 0), C.pm(s, "drop", 1, True)])
    if all(k in deep_games for k in k60):
        val3 = lambda w: w[0] + 0.5 * w[1]
        v60 = {"1": v["1"][in60], "2": np.array([val3(deep_games[k]["deep"]) for k in k60]), **{h: v[h][in60] for h in a.heads}}
        for k in v60:
            s = stability_table(v60[k], wid[in60], whole["ply"][in60])["all"]
            rows.append([label[k], "60 games", "all", s["n"], C.pm(s, "sd"), C.pm(s, "corr", 2, True), C.pm(s, "share5", 0), C.pm(s, "drop", 1, True)])
    md(["Arm", "Games", "Moves", "Count", "Change per move, sd", "Correlation of successive changes", "Changes of 5 points or more (%)", "Mean mover drop"], rows)

    # ---- one-move step
    step = {"1": rows_of(ROOT / "evals/results/step-5m"), **{h: rows_of(ROOT / f"evals/results/step-5m-{h}") for h in a.heads}}
    keys = sorted(k for k in step["1"] if len(step["1"][k]["p"]) > 1 and all(k in step[h] for h in a.heads))
    if keys:
        say(f"## One-move step on {len(keys)} board states (the value after the move, averaged over the legal moves, minus the value before; ideal 0)")
        say()
        avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])
        st = {k: np.array([avg(step[k][q], "v1") - step[k][q]["head"] for q in keys]) * 100 for k in step}
        st["2"] = np.array([avg(step["1"][q], "vd") - step["1"][q]["deep"] for q in keys]) * 100
        ply = np.array([q[1] for q in keys])
        rows = []
        for name, m in (("all", ply >= 0), ("ply under 60", ply < 60), ("ply 60 on", ply >= 60)):
            for k in ["1", "2"] + a.heads:
                rows.append([label[k], name, int(m.sum())] + step_cells(st[k][m]))
        md(["Arm", "Slice", "Board states", "10th percentile", "Median", "90th percentile", "Width, 10th to 90th", "Mean", "Mean absolute",
            "5 points or more either way", "10 points or more"], rows)

    # ---- accuracy and bias on the large set
    lg, res = large["game"], result_white(large)
    se1, ce1 = value_losses(arms[a.heads[0]].released(large), res)
    sign = np.where(large["white_to_move"], 1, -1)
    sl = [("All", np.ones(len(res), bool)), ("Ply under 60, not late", (large["ply"] < 60) & ~large["late"]),
          ("Ply 60 on, not late", (large["ply"] >= 60) & ~large["late"]), ("Late (a player has been under 30 s)", large["late"])]
    say(f"## Value accuracy and mover bias against game results, {len(res)} board states of 20,000 October games")
    say()
    say("MSE ×1000 and cross-entropy are changes from the released head with 95% intervals (resampling games); bias is in points, positive over-rates the player to move.")
    say()
    rows = []
    b1 = sign * (value(arms[a.heads[0]].released(large)) - res) * 100
    for nm, m in sl:
        rows.append([label["1"], nm, int(m.sum()), f"{se1[m].mean() * 1000:.2f}", f"{ce1[m].mean():.4f}", ci(paired(b1[m], None, lg[m]), "mean", 1)])
    for h in a.heads:
        w = tuned(arms[h], h, "oct_large", large)
        se, ce = value_losses(w, res)
        b = sign * (value(w) - res) * 100
        for nm, m in sl:
            rows.append([label[h], nm, int(m.sum()), ci(paired(se[m] * 1000, se1[m] * 1000, lg[m])), ci(paired(ce[m], ce1[m], lg[m]), "diff", 4),
                         ci(paired(b[m], None, lg[m]), "mean", 1)])
    md(["Arm", "Slice", "Board states", "MSE ×1000", "Cross-entropy", "Mover bias"], rows)
    (ROOT / a.out).parent.mkdir(exist_ok=True)
    (ROOT / a.out).write_text("\n".join(C.OUT) + "\n")


if __name__ == "__main__":
    main()
