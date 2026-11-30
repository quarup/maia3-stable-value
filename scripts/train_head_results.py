"""`head-results`: train the 5M value head on game results from cached features, and save one full checkpoint.

Runs the main setting and a few variants (each takes seconds to minutes), writes every head to
checkpoints/ as a full checkpoint, and the validation history to logs/train_head_results.json. The main setting is the
plan's: both head layers, AdamW at 1e-4, all board states (late ones included), early stopping on September
validation games.

    python scripts/train_head_results.py
"""

from __future__ import annotations

import json

import numpy as np

from finetune import CHECKPOINTS, ROOT
from finetune.data import load_table
from finetune.model import save_checkpoint
from finetune.train import train_head

MODEL = "maia3-5m"
VARIANTS = {
    "head-results": dict(),                                         # the arm reported in the table
    "head-results-last": dict(layers="last"),                       # fc_value only
    "head-results-nolate": dict(drop_late=True),                    # without board states after a player was under 30 s
    "head-results-lr1e-3": dict(lr=1e-3),
    "head-results-lr1e-5": dict(lr=1e-5),
}


def main():
    t = load_table("train", MODEL)
    print(f"train table: {len(t['label'])} board states from {len(t['ids'])} games; ply 60 on {np.mean(t['ply'] >= 60):.0%}, "
          f"late {np.mean(t['late']):.0%}, oversampled draws {np.mean(t['stratum'] == 1):.0%}")
    log = {}
    for name, kw in VARIANTS.items():
        print(f"{name}: {kw or 'plan defaults'}", flush=True)
        head, hist = train_head(t, MODEL, **kw)
        p = save_checkpoint(MODEL, head, CHECKPOINTS / f"{MODEL}-value-{name}.pt")
        best = min(hist, key=lambda r: r["ce"])
        print(f"   best epoch {best['epoch']} of {len(hist) - 1}: val CE {best['ce']:.5f} (released {hist[0]['ce']:.5f}) -> {p}", flush=True)
        log[name] = {"settings": kw, "best_epoch": best["epoch"], "history": [{k: float(v) for k, v in r.items()} for r in hist]}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "train_head_results.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
