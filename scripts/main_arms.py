"""The tables of arms in docs/results.md: every arm of the 5M and the 79M model on the headline measures,
from the stored tables and result rows (finetune/arms.py says where each is read from). Nothing is run through a model.

    python scripts/main_arms.py both     rewrites every arm that was run, one table per kind of value (between the
                                         "arms-*" markers of SECTIONS), with cell colours

Sources, with <m> the model:

    one-evaluation arms   tables oct_large_<m>, oct_whole_<m> (and those built through a checkpoint, and _hist)
    plain trees           the runs {games,main}[-5m] in evals/tree-value/results: the full tree and every smaller size
    trees with history    evals/results/{games,main}-<m>-history1-tree[-on-all-tree]
    one-move step         evals/results/step-<m>[-<arm>]; for 79M the released rows are deep-value's tail_deep

Typical error is 100 x the root of the MSE against game results; its change and interval are the MSE's,
converted (docs/results.md). An arm whose inputs are not there is left out.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np

from finetune import ROOT, TREE
from finetune import arms as A
from finetune.arms import Offset, deep_rows, in_tree_games, released_wdl, result_white, rows_of, trained_wdl
from finetune.measures import paired, stability_table, value, value_losses
from finetune.report import write

EPS = {n: e for e, n in TREE.items()}                     # tree-<n> -> its eps
ON_ALL = "+history1-on-all-tree"                           # a tree of the all-weights model, its own history head at every node
MODELS = ["5m", "79m"]
WEIGHTS = {"5m": ("66,563", "5,230,084"), "79m": ("1,052,675", "78,899,716")}       # the value head, the whole model

# Every arm, in the order of the table of every arm: (what is trained, weights trained on 5M, trained towards).
ARMS = {
    "released": ("nothing", "0", ""),
    "offset": ("an offset by piece count on the released value", "3", "results"),
    "head-results": ("the value head", "66,563", "results"),
    "head-results-100k": ("the value head", "66,563", "results"),
    "head-tree": ("the value head", "66,563", "tree labels"),
    "head-tree-300k": ("the value head", "66,563", "tree labels"),
    "head-tree-20k": ("the value head", "66,563", "tree labels"),
    "head-tree370-20k": ("the value head", "66,563", "labels of `tree-370`"),
    "head-mix": ("the value head", "66,563", "half tree labels, half results"),
    "squares-tree": ("an added path that reads all 64 squares", "270,883", "tree labels"),
    "squares-tree-on-head-tree": ("the same path, on top of `head-tree`", "270,883", "tree labels"),
    "tower2-tree": ("a copy of the last 2 blocks, for the value only", "1,482,627", "tree labels"),
    "tower2-tree-300k": ("the same", "1,482,627", "tree labels"),
    "tower4-tree": ("a copy of the last 4 blocks", "2,635,523", "tree labels"),
    "all-tree": ("every weight, policy loss kept", "5,230,084", "tree labels"),
    "all-tree-w0.1": ("as `all-tree`, the value loss weighted 0.1 instead of 1", "5,230,084", "tree labels"),
    "all-results": ("every weight, policy loss kept", "5,230,084", "results"),
    "history1-tree": ("a small head on the released values of this position and the previous one", "707", "tree labels"),
    "history1-results": ("the same", "707", "results"),
    "history8-tree": ("the same with 8 plies earlier", "2,499", "tree labels"),
    "history8-results": ("the same with 8 plies earlier", "2,499", "results"),
    "history8-features-tree": ("the same with 8 plies, plus the 256 features the value head reads", "18,883", "tree labels"),
    "history8-features-results": ("the same with 8 plies, plus the 256 features the value head reads", "18,883", "results"),
    "history8-features-mix": ("the same with 8 plies, plus the 256 features the value head reads", "18,883", "half tree labels, half results"),
    "history1-tree-on-all-tree": ("the 707-weight head, on top of `all-tree`", "707", "tree labels"),
    "history1-tree-on-all-results": ("the 707-weight head, on top of `all-results`", "707", "tree labels"),
    **{f"tree-{n}": ("", "0", "") for n in (2, 4, 8, 15, 38, 75, 149, 370)},
    "tree-370-of-head-results": ("", "66,563", "results"),
    **{f"tree-{n}+history1": ("", "707", "tree labels") for n in (2, 4, 8, 15, 38, 75)},
    **{f"tree-{n}{ON_ALL}": ("", "707", "tree labels") for n in (2, 4, 8, 15, 38, 75)},
}
_trees = lambda suffix="": [f"tree-{n}{suffix}" for n in (2, 4, 8, 15, 38, 75)]
# The tables of the report, by marker: every arm, one table per kind of value. Each table
# starts from `released` (the trees with history also from `history1-tree`, their value at the nodes).
SECTIONS = {
    "arms-board": ["released"] + [a for a in ARMS if a.split("-")[0] in ("offset", "head", "squares", "tower2", "tower4", "all")],
    "arms-history": ["released"] + [a for a in ARMS if a.startswith("history")],
    "arms-tree": ["released"] + _trees() + ["tree-149", "tree-370", "tree-370-of-head-results"],
    "arms-stable": ["released", "history1-tree"] + _trees("+history1") + _trees(ON_ALL),
}

val3 = lambda w: w[0] + 0.5 * w[1]                          # the value of a stored (win, draw, loss)
num = lambda x, d=2: f"{x:+.{d}f}".replace("-", "−")
width_of = lambda x: np.subtract(*np.percentile(x, [90, 10]))


def tree_of(arm: str) -> tuple[str, str]:
    """(where a tree arm's stored rows are: "plain", "hist", "on-all" or "head-results"; its eps as stored)."""
    if arm == "tree-370-of-head-results":
        return "head-results", "0.002"
    kind = "on-all" if arm.endswith(ON_ALL) else "hist" if "+" in arm else "plain"
    return kind, EPS[int(arm[5:].split("+")[0])]


def describe(arm: str) -> str:
    """One line on an arm: what is trained and towards what; for a tree, its eps and the value at its nodes."""
    if arm == "released":
        return "model as released"
    if arm.startswith("tree-"):
        kind, e = tree_of(arm)
        inside = {"plain": "", "hist": ", with `history1-tree` at every node", "head-results": ", with `head-results` at every node",
                  "on-all": ", with `history1-tree-on-all-tree` at every node"}[kind]
        return f"deep value tree{' of `all-tree`' if kind == 'on-all' else ''} at eps {e}{inside}"
    what, _, towards = ARMS[arm]
    return re.sub(r"^(the|a|an) ", "", what) + f", trained towards {towards}"


def at(r: dict, e: str, run_eps: float):
    """White's (win, draw, loss) of a stored tree row at size `e`; None if the run did not go that deep."""
    if float(e) == run_eps:
        return r["deep"]
    return r["eps"].get(e)


def collect(m: str, arms: list[str]) -> dict:
    """{arm: its cells} for model `m`, for each of `arms` that has any result."""
    model = f"maia3-{m}"
    sfx = "-5m" if m == "5m" else ""
    folder = lambda run, tag: ROOT / f"evals/results/{run}-{m}-{tag}"
    here = lambda run, tag: rows_of(folder(run, tag))
    kinds = {"hist": "history1-tree", "on-all": "history1-tree-on-all-tree", "head-results": "head-results"}
    stored = {"plain": {r: deep_rows(r + sfx) for r in ("games", "main")},
              **{k: {r: here(r, tag) for r in ("games", "main")} for k, tag in kinds.items()}}
    plain, hist = stored["plain"], stored["hist"]
    # how deep each stored run went: the plain trees to the full tree, the others as their run.json says
    run_eps = {("plain", "games"): 0.002, ("plain", "main"): 0.002}
    for k, tag in kinds.items():
        for r in ("games", "main"):
            f = folder(r, tag) / "run.json"
            run_eps[k, r] = json.loads(f.read_text())["eps"] if f.exists() else None

    def tree_values(arm, run, keys):
        """The arm's value (White's, 0 to 1) at each key of a stored run; None if the run does not have them all."""
        kind, e = tree_of(arm)
        src = stored[kind][run]
        w = [at(src[k], e, run_eps[kind, run]) if k in src else None for k in keys]
        return None if not src or any(x is None for x in w) else np.array([val3(x) for x in w])

    large, whole = A.table("oct_large", model), A.table("oct_whole", model)
    res = result_white(large)
    se1, _ = value_losses(released_wdl(large), res)
    base_large = 100 * np.sqrt(se1.mean())
    offset = Offset(model, whole) if m == "5m" and "offset" in arms else None

    def one_eval(arm, name, table):
        """White's (win, draw, loss) of a one-evaluation arm on a table, or None when the arm is not there."""
        if arm == "released":
            return released_wdl(table)
        return trained_wdl(arm, name, table, model) if A.available(arm, name, model) else None

    # ---- accuracy: change in typical error, with the MSE's interval converted
    def typical(se, se0, game):
        p = paired(se, se0, game)
        b = se0.mean()
        f = lambda d: 100 * (np.sqrt(b + d) - np.sqrt(b))
        return f(p["diff"]), f(p["diff_ci"][0]), f(p["diff_ci"][1])

    mk = sorted(k for k in plain["main"] if not hist["main"] or k in hist["main"])
    mg = np.array([k[0] for k in mk])
    mres = np.array([plain["main"][k]["result"] for k in mk])
    mse0 = (np.array([val3(plain["main"][k]["zero_hop"]) for k in mk]) - mres) ** 2
    base_main = 100 * np.sqrt(mse0.mean())

    def accuracy(arm):
        if arm == "released":
            return f"0 (baseline {base_large:.2f}; {base_main:.2f}†)"
        if arm.startswith("tree-"):
            v = tree_values(arm, "main", mk)
            if v is None:
                return None
            d, lo, hi = typical((v - mres) ** 2, mse0, mg)
            return f"{num(d)}† ({num(lo)} to {num(hi)})"
        if arm == "offset":
            se = None if offset is None else (offset.value(large) - res) ** 2
        else:
            w = one_eval(arm, "oct_large", large)
            se = None if w is None else value_losses(w, res)[0]
        if se is None:
            return None
        d, lo, hi = typical(se, se1, large["game"])
        return f"{num(d)} ({num(lo)} to {num(hi)})"

    def policy(arm):
        if arm == "released":
            return f"0 (baseline {large['top1'].mean() * 100:.2f}%)"
        tuned = next((a for a in (arm, arm.split("-on-")[-1]) if a.startswith("all-")), None)
        if tuned is None:
            return "0"
        p = paired(A.top1(tuned, model) * 100.0, large["top1"] * 100.0, large["game"])
        return f"{num(p['diff'])} ({num(p['diff_ci'][0])} to {num(p['diff_ci'][1])})"

    # ---- one-move step: the policy-weighted average value after the move minus the value before
    base_step = rows_of(ROOT / "evals/results/step-5m") if m == "5m" else deep_rows("tail_deep")
    step_rows = {"released": base_step}
    for arm in arms:
        if arm not in ("released", "offset", "tree-370", "tree-370-of-head-results"):
            step_rows[arm] = rows_of(ROOT / f"evals/results/step-{m}-{arm}")
    have = [a for a in step_rows if len(step_rows[a]) >= 290]
    sk = sorted(k for k in base_step if len(base_step[k]["p"]) > 1 and all(k in step_rows[a] for a in have))
    avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])

    def width(arm):
        if arm == "tree-370":                              # measured at eps 0.01, in the released model's rows
            x = np.array([avg(base_step[q], "vd") - base_step[q]["deep"] for q in sk]) * 100
            return f"{width_of(x):.1f} (tree at eps 0.01)"
        if arm == "tree-370-of-head-results":              # measured at eps 0.01, in the rows of `head-results`
            r = step_rows.get("head-results")
            if not r:
                return None
            x = np.array([avg(r[q], "vd") - r[q]["deep"] for q in sk]) * 100
            return f"{width_of(x):.1f} (at about 75)"
        if arm == "offset":                                # the released rows, the offset applied before and after the move
            if offset is None:
                return None
            # after a move the opponent is to move: the offset applies to the opponent's value
            x = np.array([np.dot(r["p"], 1 - offset.mover(1 - np.array(r["v1"]), r["kid_pieces"])) / sum(r["p"])
                          - offset.mover(r["head"], r["pieces"])[0] for r in (base_step[q] for q in sk)]) * 100
            return f"{width_of(x):.1f}"
        if arm not in have:
            return None
        r = step_rows[arm]
        tree = arm.startswith("tree-")
        x = np.array([avg(r[q], "vd" if tree else "v1") - r[q]["deep" if tree else "head"] for q in sk]) * 100
        return f"{width_of(x):.1f}"

    # ---- stability over the move played, on the whole games the tree runs cover
    wid = whole["ids"][whole["game"]]
    in60 = in_tree_games(whole)
    k60 = list(zip(wid[in60].tolist(), whole["ply"][in60].tolist()))

    def played(arm):
        if arm.startswith("tree-"):
            v = tree_values(arm, "games", k60)
        elif arm == "offset":
            v = None if offset is None else offset.value(whole)[in60]
        else:
            w = one_eval(arm, "oct_whole", whole)
            v = None if w is None else value(w)[in60]
        if v is None:
            return None, None
        s = stability_table(v, wid[in60], whole["ply"][in60], with_intervals=False)["all"]
        return f"{s['sd']:.1f}", num(s["corr"])

    def cost(arm):
        if not arm.startswith("tree-"):
            if arm.startswith("tower"):                    # one pass through a model with k of its 8 blocks doubled
                return f"1 (model {1 + int(arm[5]) / 8:g} times the size)"
            return "1 ‡" if arm.startswith("history") else "1"
        _, e = tree_of(arm)
        n = None
        for k in ("hist", "plain"):                        # the same trees either way; whichever run stored this size
            rows = list(stored[k]["main"].values())
            if rows and float(e) == run_eps[k, "main"]:
                n = np.mean([r["nodes"] for r in rows])
            elif rows and all(e in r.get("eps_nodes", {}) for r in rows):
                n = np.mean([r["eps_nodes"][e] for r in rows])
            if n:
                break
        return (f"about {n:.0f}" if n else "about " + arm[5:].split("+")[0].split("-")[0]) + (" ‡" if "+" in arm else "")

    def weights(arm):
        """Weights trained: the head's and the model's counts are this model's; the small heads are the same size."""
        w = ARMS[arm][1]
        return w if m == "5m" else dict(zip(WEIGHTS["5m"], WEIGHTS[m])).get(w, w if w in ("0", "3", "707") else "")

    cells = {}
    for arm in arms:
        acc, w, (sd, corr) = accuracy(arm), width(arm), played(arm)
        if acc is None and w is None and sd is None:
            continue
        cells[arm] = {"label": "`released` (baseline)" if arm == "released" else f"`{arm}`", "what": describe(arm),
                      "weights": weights(arm), "cost": cost(arm), "width": w, "acc": acc,
                      "policy": policy(arm) if acc else None, "sd": sd, "corr": corr}
    return cells


def number(cell: str) -> float | None:
    """The first number of a cell ("about 370", "−0.43† (−0.54 to −0.32)", "1.9 (at about 75)"); None if it has none."""
    m = re.search(r"[−+-]?\d+(?:\.\d+)?", cell.replace(",", ""))
    return None if m is None else float(m.group().replace("−", "-"))


def shade(colour: str, t: float) -> str:
    """Red or green, more opaque the larger t in [0, 1]; white (no colour) at 0."""
    return "" if t < 0.02 else f"hsla({0 if colour == 'red' else 130}, 75%, 45%, {0.6 * min(t, 1.0):.2f})"


GROUPS = [("weights", "Weights trained"), ("cost", "Inference cost per position"), ("width", "One-move step width (points; ideal 0)"),
          ("sd", "Change per move, sd (points)"), ("corr", "Correlation of successive changes"),
          ("acc", "Value: change in typical error, points (95% interval)"), ("policy", "Policy: change in top-1, points (95% interval)")]
BETTER = {"acc": -1, "policy": +1}                         # the sign of a change that is an improvement


def render(arms: list[str], cells: dict, groups: list) -> str:
    """A coloured HTML table of `arms` (rows) by `groups` (measures, a 5M and a 79M cell each).

    One colour scale per measure, shared by the two models and by every table (it spans every arm, not only `arms`). Cost: redder is more expensive (log scale). The three
    stability measures: green at the smallest size, white halfway, red at the largest. The two accuracy changes:
    green for better and red for worse, only where the 95% interval is clear of zero.
    """
    code = lambda s: re.sub(r"`([^`]*)`", r"<code>\1</code>", s)
    plain = ("what", "weights")                            # text, no colour
    shared = ("what", "cost")                              # shown once, for both models

    def size(k, m, a):
        x = number(cells[m][a][k]) if a in cells[m] and cells[m][a][k] else None
        return None if x is None else abs(x)

    span = {}
    for k, _ in groups:
        v = [] if k in plain else [x for m in MODELS for a in ARMS if (x := size(k, m, a)) is not None]
        span[k] = (min(v), max(v)) if v else None

    def colour(k, m, a):
        x, text = size(k, m, a), cells[m][a][k]
        if k in plain or x is None:
            return ""
        lo, hi = span[k]
        if k == "cost":
            return shade("red", math.log(x) / math.log(hi))
        if k in BETTER:
            n = [float(t.replace("−", "-")) for t in re.findall(r"[−+-]?\d+\.\d+", text.split("(")[-1])]
            if a == "released" or len(n) != 2 or n[0] <= 0 <= n[1]:
                return ""
            return shade("green" if number(text) * BETTER[k] > 0 else "red", x / hi)
        t = (x - (lo + hi) / 2) / ((hi - lo) / 2)
        return shade("red" if t > 0 else "green", abs(t))

    td = lambda text, c: f'<td style="background-color: {c}">{code(text)}</td>' if c else f"<td>{code(text)}</td>"
    out = ["<table>", '<tr><th rowspan="2">Arm</th>' + "".join(f'<th rowspan="2">{h}</th>' if k in shared else f'<th colspan="2">{h}</th>'
                                                                 for k, h in groups) + "</tr>",
           "<tr>" + "<th>5M</th><th>79M</th>" * sum(k not in shared for k, _ in groups) + "</tr>"]
    for a in arms:
        if not any(a in cells[m] for m in MODELS):
            continue
        row = f"<td>{code(next(cells[m][a]['label'] for m in MODELS if a in cells[m]))}</td>"
        for k, _ in groups:
            if k in shared:                                # the same for both models, or each with its model's name
                t = {m: cells[m][a][k] for m in MODELS if a in cells[m]}
                text = next(iter(t.values())) if len(set(t.values())) == 1 or k == "what" else ", ".join(f"{v} ({m.upper()})" for m, v in t.items())
                row += td(text, max((colour(k, m, a) for m in t), key=len))
                continue
            for m in MODELS:
                if a not in cells[m] or cells[m][a][k] is None:
                    row += "<td></td>"                     # not run on this model, or not measured
                else:
                    row += td(cells[m][a][k], colour(k, m, a))
        out.append(f"<tr>{row}</tr>")
    return "\n".join(out + ["</table>"])


def tables() -> dict:
    """{marker: the table}: every arm by kind of value, on the two models."""
    cells = {m: collect(m, list(ARMS)) for m in MODELS}
    for c in cells.values():                               # the step in the released rows was measured at eps 0.01: `tree-75`
        if "tree-370" in c and "tree-75" in c and c["tree-370"]["width"]:
            c["tree-75"]["width"], c["tree-370"]["width"] = c["tree-370"]["width"].split(" ")[0], None
    assert set(ARMS) == {a for arms in SECTIONS.values() for a in arms}, "an arm is in no table"
    return {marker: render(arms, cells, [("what", "Description")] + GROUPS)
            for marker, arms in SECTIONS.items()}


if __name__ == "__main__":
    write(tables())
