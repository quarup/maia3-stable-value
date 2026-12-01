"""`head-tree` and its variants: train the value head towards the deep value of the released model, and save
full checkpoints.

Targets come from scripts/label_deep.py (data/cache/deep_labels/). Each variant is written to checkpoints/ as a
full checkpoint and its validation history to logs/train_head_tree.json.

    python scripts/train_head_tree.py                                   every 5M variant
    python scripts/train_head_tree.py --only head-tree-300k
    python scripts/train_head_tree.py --model maia3-79m --labels 79m-eps0.05
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from finetune import CHECKPOINTS, ROOT
from finetune.data import load_table, soft_targets
from finetune.model import save_checkpoint
from finetune.train import train_head

MODEL = "maia3-5m"
LONG = dict(max_epochs=400, patience=10)          # 90,000 training rows: an epoch is under 100 steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--labels", help="for another model than 5M: its label set; only `head-tree` is trained, on every label")
    ap.add_argument("--only", nargs="*", help="train only these variants")
    a = ap.parse_args()
    t = load_table("train", a.model)
    if a.labels:
        variants = {"head-tree": dict(soft=soft_targets(t, a.labels), **LONG)}
    else:
        small, full = soft_targets(t, "eps0.05", 100000), soft_targets(t, "eps0.002")
        has_small, has_full = ~np.isnan(small[:, 0]), ~np.isnan(full[:, 0])
        variants = {
            "head-tree": dict(soft=small, **LONG),                                    # the arm reported in the table
            "head-mix": dict(soft=small, mix=0.5, **LONG),                     # half the loss on the game result
            "head-tree-lr1e-3": dict(soft=small, lr=1e-3, **LONG),
            "head-results-100k": dict(rows=has_small, **LONG),                           # control: game results, the same rows
            "head-tree-300k": dict(soft=soft_targets(t, "eps0.05"), **LONG),            # every label of the small tree
        }
        if has_full.any():
            variants["head-tree-20k"] = dict(soft=np.where(has_full[:, None], small, np.nan), **LONG)      # small tree, the full tree's rows
            variants["head-tree370-20k"] = dict(soft=full, **LONG)                                       # full tree
    logf = ROOT / "logs" / ("train_head_tree.json" if a.model == MODEL else f"train_head_tree-{a.model.replace('maia3-', '')}.json")
    log = json.loads(logf.read_text()) if logf.exists() else {}
    for name, kw in variants.items():
        if a.only and name not in a.only:
            continue
        print(f"{name}", flush=True)
        head, hist = train_head(t, a.model, **kw)
        p = save_checkpoint(a.model, head, CHECKPOINTS / f"{a.model}-value-{name}.pt")
        best = min(hist, key=lambda r: r["ce"])
        print(f"   best epoch {best['epoch']} of {len(hist) - 1} -> {p}", flush=True)
        log[name] = {"best_epoch": best["epoch"], "history": [{k: float(v) for k, v in r.items()} for r in hist]}
    logf.parent.mkdir(exist_ok=True)
    logf.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
