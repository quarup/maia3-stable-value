"""The main arms of one model on every headline measure, from the stored tables and result rows.

    python scripts/main_arms.py 5m       -> results/main-arms-5m.md
    python scripts/main_arms.py 79m      -> results/main-arms-79m.md
    python scripts/main_arms.py both     -> both of the above, and the two side-by-side tables of docs/results.md, with
                                            cell colours: the main arms (between the "models-table" markers) and every
                                            arm of docs/arms-table.md (between the "models-all" markers)

In the table of every arm, the 5M step width, accuracy and policy cells are those of docs/arms-table.md; the changes
over the move played and all 79M cells are computed here.

The first table has the columns of docs/arms-table.md; the second adds the stability over the move played. Sources, with <m> the model:

    one-evaluation arms   tables oct_large_<m>, oct_whole_<m> (and their -all-tree and _hist companions)
    plain trees           maia3-deep-value/evals/results/{games,main}[-5m]: the full tree and every smaller size
    trees with history    evals/results/{games,main}-<m>-history1-tree
    one-move step         evals/results/step-<m>[-<arm>]; for 79M the released rows are deep-value's tail_deep

Typical error is 100 x the root of the MSE against game results; its change and interval are the MSE's,
converted (docs/results.md). An arm whose inputs are not there yet is left out.
"""

from __future__ import annotations

import math
import re
import sys

import numpy as np

from finetune import CHECKPOINTS, DEEP, OCT_SAMPLE, ROOT, TREE
from finetune.data import load_table, read_games, table_path
from finetune.measures import paired, stability_table, value, value_losses

sys.path.insert(0, str(ROOT / "scripts"))
import compare as C  # noqa: E402
import eval_heads as E  # noqa: E402
from arms_table import number, shade  # noqa: E402
from compare import Arms, result_white, rows_of  # noqa: E402
from run_eval import balanced  # noqa: E402

EPS = {n: e for e, n in TREE.items()}                     # tree-<n> -> its eps
val3 = lambda w: w[0] + 0.5 * w[1]
num = lambda x, d=2: f"{x:+.{d}f}".replace("-", "−")
WHAT = {"released": ("nothing", "0", ""), "head-tree": ("the value head", None, "tree labels"),
        "all-tree": ("every weight, policy loss kept", None, "tree labels"),
        "all-tree-w0.1": ("as `all-tree`, the value loss weighted 0.1 instead of 1", None, "tree labels"),
        "history1-tree": ("a small head on the released values of this position and the previous one", "707", "tree labels"),
        "tree-2+history1": ("same as `history1-tree`, used at every node of the tree", "707", "tree labels"),
        "tree-4+history1": ("same, in the tree at eps 0.2", "707", "tree labels"),
        "tree-8+history1": ("same, in the tree at eps 0.1", "707", "tree labels"),
        "tree-8": ("nothing; the tree at eps 0.1", "0", ""),
        "tree-370": ("nothing; the tree at eps 0.002", "0", "")}
ARMS = list(WHAT)
ON_ALL = "+history1-on-all-tree"                           # a tree of the all-weights model, its own history head at every node
ALSO = {f"tree-{n}{ON_ALL}": ("", "707", "tree labels") for n in (2, 4, 8)}        # in the table of every arm only


def table_rows():
    """docs/arms-table.md as {arm: its cells}, in the table's order."""
    lines = [l for l in (ROOT / "docs/arms-table.md").read_text().split("\n") if l.startswith("|")][2:]
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    return {re.search(r"`([^`]*)`", r[0]).group(1): r for r in rows}


def tree_of(arm):
    """(where a tree arm's stored rows are: "plain", "hist", "on-all" or "head-results"; its eps as stored)."""
    if arm == "tree-370-of-head-results":
        return "head-results", "0.002"
    kind = "on-all" if arm.endswith(ON_ALL) else "hist" if "+" in arm else "plain"
    return kind, EPS[int(arm[5:].split("+")[0])]
WEIGHTS = {"5m": ("66,563", "5,230,084"), "79m": ("1,052,675", "78,899,716")}       # the value head, the whole model


def at(r, e, run_eps):
    """White's (win, draw, loss) of a stored tree row at size `e`; None if the run did not go that deep."""
    if float(e) == run_eps:
        return r["deep"]
    return r["eps"].get(e)


def collect(m, arms=ARMS, write=True):
    """One dict of cells per arm that has any result; with `write`, also results/main-arms-<m>.md."""
    known = table_rows()
    model = C.MODEL = f"maia3-{m}"
    ck = lambda arm: CHECKPOINTS / f"{model}-value-{arm}.pt"
    sfx = "-5m" if m == "5m" else ""
    plain = {"games": rows_of(DEEP / f"evals/results/games{sfx}"), "main": rows_of(DEEP / f"evals/results/main{sfx}")}
    hist = {"games": rows_of(ROOT / f"evals/results/games-{m}-history1-tree"), "main": rows_of(ROOT / f"evals/results/main-{m}-history1-tree")}
    of_head = {"games": rows_of(ROOT / f"evals/results/games-{m}-head-results"), "main": rows_of(ROOT / f"evals/results/main-{m}-head-results")}
    # how deep each stored run went
    run_eps = {("plain", "games"): 0.002, ("plain", "main"): 0.002, ("head-results", "games"): 0.002, ("head-results", "main"): 0.002,
               ("hist", "games"): 0.002 if m == "5m" else 0.05, ("hist", "main"): 0.01 if m == "5m" else 0.05}
    on_all = {r: rows_of(ROOT / f"evals/results/{r}-{m}-history1-tree-on-all-tree") for r in ("games", "main")}
    run_eps |= {("on-all", "games"): 0.1, ("on-all", "main"): 0.1}
    stored = {"plain": plain, "hist": hist, "on-all": on_all, "head-results": of_head}

    def tree_values(arm, run, keys):
        """The arm's value (White's, 0 to 1) at each key of a stored run; None if the run does not have them all."""
        kind, e = tree_of(arm)
        src = stored[kind][run]
        w = [at(src[k], e, run_eps[kind, run]) if k in src else None for k in keys]
        return None if not src or any(x is None for x in w) else np.array([val3(x) for x in w])

    large, whole = load_table("oct_large", model), load_table("oct_whole", model)
    released = Arms.released(None, large)
    res = result_white(large)
    se1, _ = value_losses(released, res)
    base_large = 100 * np.sqrt(se1.mean())

    # ---- the one-evaluation arms on a table: White's (win, draw, loss), or None when the arm is not there
    def one_eval(arm, name, table):
        if arm == "released":
            return Arms.released(None, table)
        if not ck(arm).exists():
            return None
        if arm.startswith("history"):                      # its base values: the released model's, or those of the model after "-on-"
            base = model if "-on-" not in arm else f"{model}-{arm.split('-on-')[1]}"
            need = [name] if name == "oct_whole" else [name, name + "_hist"]
            return E.tuned(None, arm, name, table) if all(table_path(n, base).exists() for n in need) else None
        if table_path(name, f"{model}-{arm}").exists():    # more than a head: a table built through the model
            return E.tuned(None, arm, name, table)
        return E.tuned(Arms(arm), arm, name, table) if arm.startswith("head-") else None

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
        if arm == "offset":
            return None
        if arm.startswith("tree-"):
            v = tree_values(arm, "main", mk)
            if v is None:
                return None
            d, lo, hi = typical((v - mres) ** 2, mse0, mg)
            return f"{num(d)}† ({num(lo)} to {num(hi)})"
        w = one_eval(arm, "oct_large", large)
        if w is None:
            return None
        d, lo, hi = typical(value_losses(w, res)[0], se1, large["game"])
        return f"{num(d)} ({num(lo)} to {num(hi)})"

    def policy(arm):
        if arm == "released":
            return f"0 (baseline {large['top1'].mean() * 100:.2f}%)"
        tuned = next((a for a in (arm, arm.split("-on-")[-1]) if a.startswith("all-")), None)
        if tuned is None:
            return "0"
        t = load_table("oct_large", f"{model}-{tuned}")
        p = paired(t["top1"] * 100.0, large["top1"] * 100.0, large["game"])
        return f"{num(p['diff'])} ({num(p['diff_ci'][0])} to {num(p['diff_ci'][1])})"

    # ---- one-move step
    base_step = rows_of(ROOT / "evals/results/step-5m") if m == "5m" else rows_of(DEEP / "evals/results/tail_deep")
    step_rows = {"released": base_step}
    for arm in arms:
        name = None if arm in ("released", "offset", "tree-370", "tree-370-of-head-results") else f"step-{m}-{arm}"
        if name:
            step_rows[arm] = rows_of(ROOT / "evals/results" / name)
    have = [a for a in step_rows if len(step_rows[a]) >= 290]
    sk = sorted(k for k in base_step if len(base_step[k]["p"]) > 1 and all(k in step_rows[a] for a in have))
    avg = lambda r, kid: np.dot(r["p"], r[kid]) / sum(r["p"])

    def width(arm):
        if arm == "tree-370":                              # measured at eps 0.01, in the released model's rows
            x = np.array([avg(base_step[q], "vd") - base_step[q]["deep"] for q in sk]) * 100
            return "{:.1f} (tree at eps 0.01)".format(np.subtract(*np.percentile(x, [90, 10])))
        if arm not in have:
            return None
        r = step_rows[arm]
        tree = arm.startswith("tree-")
        x = np.array([avg(r[q], "vd" if tree else "v1") - r[q]["deep" if tree else "head"] for q in sk]) * 100
        return "{:.1f}".format(np.subtract(*np.percentile(x, [90, 10])))

    # ---- stability over the move played, on the 60 whole games
    wid = whole["ids"][whole["game"]]
    in60 = np.isin(wid, [g["id"] for g in balanced(read_games(OCT_SAMPLE), 60)])
    k60 = list(zip(wid[in60].tolist(), whole["ply"][in60].tolist()))

    def played(arm):
        if arm.startswith("tree-"):
            v = tree_values(arm, "games", k60)
            if v is None:
                return None
        elif arm == "offset":                              # fitted as in scripts/compare.py: main-run games outside the whole games
            if m != "5m":
                return None
            o, t = Arms("head-results"), load_table("oct_main", model)
            o.fit(t, ~np.isin(t["ids"][t["game"]], whole["ids"]))
            v = o.offset_value(whole)[in60]
        else:
            w = one_eval(arm, "oct_whole", whole)
            if w is None:
                return None
            v = value(w)[in60]
        s = stability_table(v, wid[in60], whole["ply"][in60], with_intervals=False)["all"]
        return [f"{s['sd']:.1f}", num(s["corr"]), f"{s['share5']:.0f}%"]

    def cost(arm):
        if not arm.startswith("tree-"):
            return "1 ‡" if arm.startswith("history") else "1"
        kind, e = tree_of(arm)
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

    def spec(arm):
        """(what is trained, weights trained, trained towards), from WHAT or from docs/arms-table.md."""
        if arm in WHAT or arm in ALSO:
            a, b, c = (WHAT | ALSO)[arm]
            return a, b or WEIGHTS[m][arm.startswith("all-")], c
        r = known[arm]
        scaled = dict(zip(WEIGHTS["5m"], WEIGHTS[m]))      # the head's and the model's counts; the small heads are the same size
        return r[1], scaled.get(r[2], r[2] if r[2] in ("0", "3", "707") or m == "5m" else ""), r[3]


    out = [f"# The main arms of the {m.upper()} model", "",
           f"Generated by `python scripts/main_arms.py {m}`. October 2026 games. One-move step on {len(sk)} positions; accuracy on "
           f"{len(res):,} positions, or on {len(mk):,} where marked †; change over the move played on 60 whole games.", "",
           "| Arm | What is trained | Weights trained | Trained towards | Inference cost per position | Value stability: one-move step width "
           "(points; ideal 0) | Value accuracy: change in typical error from `released`, points (95% interval) | Policy accuracy: change "
           "in top-1 from `released`, points (95% interval) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    second = ["| Arm | Inference cost per position | Change per move, sd (points) | Correlation of successive changes | Changes of 5 points or more |",
              "| --- | --- | --- | --- | --- |"]
    data = []
    for arm in arms:
        acc, w, pl = accuracy(arm), width(arm), played(arm)
        if acc is None and w is None and pl is None:
            continue
        what, weights, towards = spec(arm)
        label = "`released` (baseline)" if arm == "released" else f"`{arm}`"
        out.append(f"| {label} | {what} | {weights} | {towards} | {cost(arm)} | {w or 'not yet'} | {acc or 'not yet'} | "
                   f"{policy(arm) if acc else 'not yet'} |")
        data.append({"arm": arm, "label": label, "what": what, "weights": weights, "cost": cost(arm), "width": w, "acc": acc,
                     "policy": policy(arm) if acc else None, "sd": pl and pl[0], "corr": pl and pl[1], "share5": pl and pl[2]})
        if pl:
            second.append(f"| {label} | {cost(arm)} | {pl[0]} | {pl[1]} | {pl[2]} |")
    out += ["", "## Change of the value over the move played", ""] + second
    if write:
        (ROOT / f"results/main-arms-{m}.md").write_text("\n".join(out) + "\n")
        print("\n".join(out))
    return data


GROUPS = [("weights", "Weights trained"), ("cost", "Inference cost per position"), ("width", "One-move step width (points; ideal 0)"),
          ("sd", "Change per move, sd (points)"), ("corr", "Correlation of successive changes"),
          ("acc", "Value: change in typical error, points (95% interval)"), ("policy", "Policy: change in top-1, points (95% interval)")]
BETTER = {"acc": -1, "policy": +1}                         # the sign of a change that is an improvement


def render(marker, arms, cells, groups):
    """A coloured HTML table of `arms` (rows) by `groups` (measures, a 5M and a 79M cell each) between the markers
    `marker` of docs/results.md.

    One colour scale per measure, shared by the two models. Cost: redder is more expensive (log scale). The three
    stability measures: green at the smallest size, white halfway, red at the largest. The two accuracy changes:
    green for better and red for worse, only where the 95% interval is clear of zero.
    """
    models = ["5m", "79m"]
    code = lambda s: re.sub(r"`([^`]*)`", r"<code>\1</code>", s)
    plain = ("what", "weights")                            # text, no colour
    shared = ("what", "cost")                              # shown once, for both models

    def size(k, m, a):
        x = number(cells[m][a][k]) if a in cells[m] and cells[m][a][k] else None
        return None if x is None else abs(x)

    span = {}
    for k, _ in groups:
        v = [] if k in plain else [x for m in models for a in arms if (x := size(k, m, a)) is not None]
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
        if not any(a in cells[m] for m in models):
            continue
        row = f"<td>{code(next(cells[m][a]['label'] for m in models if a in cells[m]))}</td>"
        for k, _ in groups:
            if k in shared:                                # the same for both models, or each with its model's name
                t = {m: cells[m][a][k] for m in models if a in cells[m]}
                text = next(iter(t.values())) if len(set(t.values())) == 1 or k == "what" else ", ".join(f"{v} ({m.upper()})" for m, v in t.items())
                row += td(text, max((colour(k, m, a) for m in t), key=len))
                continue
            for m in models:
                if a not in cells[m] or cells[m][a][k] in (None, "not measured"):
                    row += "<td></td>"                     # not run on this model, or not measured
                else:
                    row += td(cells[m][a][k], colour(k, m, a))
        out.append(f"<tr>{row}</tr>")
    out.append("</table>")
    doc = ROOT / "docs/results.md"
    s = doc.read_text()
    i, j = s.index(f"<!-- {marker}:start"), s.index(f"<!-- {marker}:end -->")
    i = s.index("\n", i) + 1
    doc.write_text(s[:i] + "\n".join(out) + "\n" + s[j:])
    print(f"{marker}: {sum(any(a in cells[m] for m in models) for a in arms)} arms -> {doc}")


def describe(arm, row, what):
    """One line on an arm for the table of every arm: what is trained and towards what; for a
    tree, its eps and the value at its nodes. `row` is the arm's row of docs/arms-table.md, if it has one."""
    if arm == "released":
        return "model as released"
    if arm.startswith("tree-"):
        kind, e = tree_of(arm)
        inside = {"plain": "", "hist": ", with `history1-tree` at every node", "head-results": ", with `head-results` at every node",
                  "on-all": ", with `history1-tree-on-all-tree` at every node"}[kind]
        return f"deep value tree{' of `all-tree`' if kind == 'on-all' else ''} at eps {e}{inside}"
    towards = row[3] if row else (WHAT | ALSO)[arm][2]
    what = re.sub(r"^(the|a|an) ", "", what)               # no leading article
    return what + (f", trained towards {towards}" if towards else "")


def both():
    """The main arms, then every arm of docs/arms-table.md (plus the main arms that are not in it), on the two models."""
    models = ["5m", "79m"]
    render("models-table", ARMS, {m: {r["arm"]: r for r in collect(m)} for m in models}, GROUPS)
    known = table_rows()
    arms = list(known)
    for a in ARMS:                                         # an arm run on 79M only goes after the one before it in ARMS
        if a not in arms:
            arms.insert(arms.index(ARMS[ARMS.index(a) - 1]) + 1, a)
    arms += list(ALSO)
    cells = {m: {r["arm"]: r for r in collect(m, arms, write=False)} for m in models}
    for a, r in cells["5m"].items():                       # the published 5M cells
        if a in known:
            k = known[a]
            r.update(what=k[1], weights=k[2], cost=k[5], width=k[7], acc=k[8], policy=k[9])
    for m in models:
        for a, r in cells[m].items():
            r["what"] = describe(a, known.get(a), r["what"])
    for m in models:                                       # the step measured at eps 0.01 belongs to `tree-75`, not the full tree
        c = cells[m]
        if "tree-75" in c and "tree-370" in c and "eps 0.01" in (c["tree-370"]["width"] or ""):
            c["tree-75"]["width"], c["tree-370"]["width"] = c["tree-370"]["width"].split(" ")[0], None
    render("models-all", arms, cells, [("what", "Description")] + GROUPS)


if __name__ == "__main__":
    both() if sys.argv[1] == "both" else collect(sys.argv[1])
