"""`head-tree`: train the 5M value head towards the deep value of the released model, and save full checkpoints.

Targets come from scripts/label_deep.py (data/cache/deep_labels/). Each variant is written to checkpoints/ as a
full checkpoint and its validation history to logs/train_head_tree.json.

    python scripts/train_head_tree.py
"""

from __future__ import annotations

import json

import numpy as np

import sys

from finetune import CACHE, CHECKPOINTS, ROOT
from finetune.data import load_table, read_games, read_labels
from finetune.measures import softmax
from finetune.model import save_checkpoint
from finetune.train import train_head

sys.path.insert(0, str(ROOT / "scripts"))
MODEL = "maia3-5m"
LONG = dict(max_epochs=400, patience=10)          # 90,000 training rows: an epoch is under 100 steps


def soft_targets(table: dict, name: str, states: int | None = None) -> np.ndarray:
    """(N, 3) deep-value targets ordered (loss, draw, win) for the mover; NaN rows have no label.
    `states` keeps only the labels of the first that many board states in the labeller's order."""
    soft = np.full((len(table["ply"]), 3), np.nan, np.float32)
    labels = read_labels(name)
    if not labels:
        return soft
    row = {(i, t): n for n, (i, t) in enumerate(zip(table["ids"][table["game"]].tolist(), table["ply"].tolist()))}
    gap = 0.0
    released = softmax(table["vlogits"])
    keep = None
    if states is not None:
        from label_deep import picked
        games = read_games(CACHE / "games_2026-09.jsonl")
        keep = {(games[g]["id"], t) for g, plies in picked(games, states) for t in plies}
    for r in labels.values():
        if keep is not None and (r["game"], r["ply"]) not in keep:
            continue
        n = row[(r["game"], r["ply"])]
        w, d, l = r["deep"]
        soft[n] = (l, d, w) if table["white_to_move"][n] else (w, d, l)
        z = r["zero_hop"] if table["white_to_move"][n] else r["zero_hop"][::-1]
        gap = max(gap, float(np.abs(np.array(z[::-1]) - released[n]).max()))
    soft /= soft.sum(1, keepdims=True)
    print(f"{name}: {int((~np.isnan(soft[:, 0])).sum())} labelled board states; the labeller's zero-hop against the "
          f"table's released head, largest gap in a probability {gap:.1e}")
    return soft


def main():
    t = load_table("train", MODEL)
    small, full = soft_targets(t, "eps0.05", 100000), soft_targets(t, "eps0.002")
    has_small, has_full = ~np.isnan(small[:, 0]), ~np.isnan(full[:, 0])
    variants = {
        "head-tree": dict(soft=small, **LONG),                                    # the arm reported in the table
        "head-mix": dict(soft=small, mix=0.5, **LONG),                     # half the loss on the game result
        "head-tree-lr1e-3": dict(soft=small, lr=1e-3, **LONG),
        "head-results-100k": dict(rows=has_small, **LONG),                           # control: game results, the same rows
    }
    if has_full.any():
        variants["head-tree-20k"] = dict(soft=np.where(has_full[:, None], small, np.nan), **LONG)      # small tree, the full tree's rows
        variants["head-tree370-20k"] = dict(soft=full, **LONG)                                       # full tree
    log = {}
    for name, kw in variants.items():
        print(f"{name}", flush=True)
        head, hist = train_head(t, MODEL, **kw)
        p = save_checkpoint(MODEL, head, CHECKPOINTS / f"{MODEL}-value-{name}.pt")
        best = min(hist, key=lambda r: r["ce"])
        print(f"   best epoch {best['epoch']} of {len(hist) - 1} -> {p}", flush=True)
        log[name] = {"best_epoch": best["epoch"], "history": [{k: float(v) for k, v in r.items()} for r in hist]}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "train_head_tree.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
