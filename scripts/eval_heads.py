"""One-evaluation heads side by side on the three measures (October 2026), for arms beyond scripts/compare.py.

For each named head (checkpoints/maia3-5m-value-<name>.pt), next to the released head:
stability on the 200 whole games, value accuracy and mover bias on the 20,000-game set, and the one-move step on
the 299 board states of scripts/one_move_step.py (run it with --head-only for each head first). The deep value
of the released model is added where it has been run (the 60 whole games; the one-move step).

    python scripts/eval_heads.py head-results head-tree head-mix --out results/step6-head-tree.md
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


# What each arm is: (what is trained, weights trained, trained towards, training positions, why it is here).
# Names read <what is trained>-<target>[-<variation>]; `tree-<n>` is a tree of about n model evaluations.
T15, T370, RES = "`tree-15` of the released model", "`tree-370` of the released model", "game results"
HEAD, SQ, HIST1, HIST8 = "the value head", "an added path that reads all 64 squares", \
    "a small head on the model's value now and 1 ply earlier", "a small head on the model's value now and at the 8 plies before"
ARMS = {
    "released": ("nothing", "0", "", "", "the baseline"),
    "tree-370": ("nothing: the deep value of the released model", "0", "", "", "the target for stability; not a head"),
    "head-results": (HEAD, "66,563", RES, "623,144", "step 5: does training on results remove the zig-zag?"),
    "head-results-100k": (HEAD, "66,563", RES, "100,001", "control for head-tree: the same positions, the other target"),
    "head-tree": (HEAD, "66,563", T15, "100,001", "step 6: the main distillation arm"),
    "head-mix": (HEAD, "66,563", "half " + T15 + ", half game results", "100,001", "does anchoring on results help?"),
    "head-tree-lr1e-3": (HEAD + ", at ten times the learning rate", "66,563", T15, "100,001", "a tuning variant"),
    "head-tree-20k": (HEAD, "66,563", T15, "20,001", "pairs with head-tree370-20k: same positions, cheaper tree"),
    "head-tree370-20k": (HEAD, "66,563", T370, "20,001", "does a better target help?"),
    "head-tree-300k": (HEAD, "66,563", T15, "300,001", "is the head short of data?"),
    "squares-tree": (SQ, "270,883", T15, "100,001", "step 6b: is the mean over squares the limit?"),
    "squares-results": (SQ, "270,883", RES, "100,001", "squares-tree on the other target"),
    "squares-mix": (SQ, "270,883", "half " + T15 + ", half game results", "100,001", "squares-tree with results as anchor"),
    "squares-tree-drop": (SQ + ", with dropout 0.3", "270,883", T15, "100,001", "squares-tree with more regularisation"),
    "squares-tree-on-head-tree": (SQ + ", on top of the head of head-tree", "270,883", T15, "100,001", "can the squares add to head-tree?"),
    "tower2-tree": ("a copy of the last 2 transformer blocks and the value head, used for the value only", "1,482,627", T15, "100,001", "is the frozen body the limit?"),
    "tower4-tree": ("the same with the last 4 blocks", "2,635,523", T15, "100,001", "does a deeper tower help?"),
    "tower2-tree-300k": ("as tower2-tree", "1,482,627", T15, "300,001", "is the tower short of data?"),
    "history8-features-tree": (HIST8 + ", plus the 256 features the value head reads", "18,883", T15, "300,001", "step 7: the value sees its own history"),
    "history8-features-results": ("as history8-features-tree", "18,883", RES, "300,001", "the same on the other target"),
    "history8-features-mix": ("as history8-features-tree", "18,883", "half " + T15 + ", half game results", "300,001", "history with results as anchor"),
    "history8-tree": (HIST8, "2,499", T15, "300,001", "is the history alone enough?"),
    "history8-results": (HIST8, "2,499", RES, "300,001", "history8-tree on the other target"),
    "history1-tree": (HIST1, "707", T15, "300,001", "is one ply of history enough?"),
    "history1-results": (HIST1, "707", RES, "300,001", "the same on results"),
    "all-tree": ("every weight, with the policy loss on the move played kept, so the policy changes", "5,230,084", T15, "300,001", "step 7: is the frozen body the limit?"),
    "all-results": ("every weight, with the policy loss kept", "5,230,084", RES, "300,001", "all-tree on the other target"),
    "all-mix": ("every weight, with the policy loss kept", "5,230,084", "half " + T15 + ", half game results", "300,001", "all weights with results as anchor"),
}
# inference cost (model evaluations per position), where it is not 1
COST = {"tree-370": "about 370", "tower2-tree": "1 (of a model 1.25 times the size)", "tower2-tree-300k": "1 (of a model 1.25 times the size)",
        "tower4-tree": "1 (of a model 1.5 times the size)"}
CHEAT = ["Arm", "What is trained", "Weights trained", "Trained towards", "Training positions", "Inference cost per position",
         "Value depends on the path", "Why it is here"]


def about(k: str) -> list:
    """Cheat-sheet cells of an arm; "<arm>-on-<base>" is a history head on top of a fine-tuned model."""
    path = "yes" if k.startswith("history") else "no"
    if k in ARMS:
        what, weights, towards, n, why = ARMS[k]
        return [what, weights, towards, n, COST.get(k, "1"), path, why]
    if "-on-" in k:
        h, base = k.split("-on-")
        what, weights, towards, n, _ = ARMS[h]
        return [f"as {h}, on top of the model of {base} instead of the released one", weights, towards, n, "1", path,
                "history and all-weights training together"]
    return ["", "", "", "", "1", path, ""]


def tuned(arm, head: str, name: str, table: dict) -> np.ndarray:
    """White's (win, draw, loss) of a head on a table. A head that is more than the four value-head tensors (the squares and tower arms)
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
    label = {k: f"`{k}`" for k in ["released", "tree-370"] + a.heads}

    # ---- stability on whole games
    wid = whole["ids"][whole["game"]]
    v = {"released": value(arms[a.heads[0]].released(whole)), **{h: value(tuned(arms[h], h, "oct_whole", whole)) for h in a.heads}}
    ids60 = {g["id"] for g in balanced(read_games(OCT_SAMPLE), 60)}
    in60 = np.isin(wid, list(ids60))
    deep_games = rows_of(DEEP / "evals/results/games-5m")
    k60 = [k for k, m in zip(zip(wid, whole["ply"].tolist()), in60) if m]
    say("## The arms")
    say()
    md(CHEAT, [[label[k], *about(k)] for k in ["released", "tree-370"] + a.heads])
    say("A name reads: what is trained, then what it is trained towards. `tree-<n>` is the deep value at about n model "
        "evaluations per position; `-tree` as a target means the labels of `tree-15`, `-results` how the game ended. "
        "Every trained arm starts from the released 5M model and trains on September 2026 positions, with a tenth of the "
        "games held out to decide when to stop. The policy is the released one in all of them except the `all-*` arms. "
        "The `history*` arms give the value its own recent history, so their value depends on how the position was reached.")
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
        v60 = {"released": v["released"][in60], "tree-370": np.array([val3(deep_games[k]["deep"]) for k in k60]), **{h: v[h][in60] for h in a.heads}}
        for k in v60:
            s = stability_table(v60[k], wid[in60], whole["ply"][in60])["all"]
            rows.append([label[k], "60 games", "all", s["n"], C.pm(s, "sd"), C.pm(s, "corr", 2, True), C.pm(s, "share5", 0), C.pm(s, "drop", 1, True)])
    md(["Arm", "Games", "Moves", "Count", "Change per move, sd", "Correlation of successive changes", "Changes of 5 points or more (%)", "Mean mover drop"], rows)

    # ---- one-move step
    step = {"released": rows_of(ROOT / "evals/results/step-5m"), **{h: rows_of(ROOT / f"evals/results/step-5m-{h}") for h in a.heads}}
    keys = sorted(k for k in step["released"] if len(step["released"][k]["p"]) > 1 and all(k in step[h] for h in a.heads))
    if keys:
        say(f"## One-move step on {len(keys)} board states (the value after the move, averaged over the legal moves, minus the value before; ideal 0)")
        say()
        avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])
        st = {k: np.array([avg(step[k][q], "v1") - step[k][q]["head"] for q in keys]) * 100 for k in step}
        st["tree-370"] = np.array([avg(step["released"][q], "vd") - step["released"][q]["deep"] for q in keys]) * 100
        ply = np.array([q[1] for q in keys])
        rows = []
        for name, m in (("all", ply >= 0), ("ply under 60", ply < 60), ("ply 60 on", ply >= 60)):
            for k in ["released", "tree-370"] + a.heads:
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
        rows.append([label["released"], nm, int(m.sum()), f"{se1[m].mean() * 1000:.2f}", f"{ce1[m].mean():.4f}", ci(paired(b1[m], None, lg[m]), "mean", 1)])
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
