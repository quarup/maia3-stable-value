#!/bin/zsh
# Learning curve of step 6: the pooled head (3b) and the two-block tower (3d-k2) on 300,000 deep-value labels.
# Waits for scripts/label_deep.py to finish them, then caches the tower's inputs, trains, and runs the model on the October sets.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -q "^done:" logs/label-eps0.05-300k.log; do sleep 60; done
while pgrep -f "train_3d.py --before 4" > /dev/null; do sleep 30; done
$PY scripts/cache_squares.py --states 300000 --before 2
$PY scripts/train_3d.py --before 2 --states 300000 --only 3d-k2 --suffix -300k
$PY - <<'PY'
import sys, numpy as np
sys.path.insert(0, "scripts")
from finetune import CHECKPOINTS
from finetune.data import load_table
from finetune.model import save_checkpoint
from finetune.train import train_head
from cache_squares import paths
from train_3c import read_soft
t = load_table("train")
rows = np.load(paths("maia3-5m", 300000, 2)[1])
soft = np.full((len(t["ply"]), 3), np.nan, np.float32)
soft[rows] = read_soft(t, rows)
print("3b-300k", flush=True)
head, hist = train_head(t, soft=soft, max_epochs=400, patience=10)
b = min(hist, key=lambda r: r["ce"])
print(f"   best epoch {b['epoch']} of {len(hist) - 1}: gap to deep val {b['gap_abs']:.2f} (start {hist[0]['gap_abs']:.2f}), train {b['train_gap_abs']:.2f}")
save_checkpoint("maia3-5m", head, CHECKPOINTS / "maia3-5m-value-3b-300k.pt")
PY
for h in 3d-k2-300k 3d-k4; do
  $PY scripts/build_tables.py oct_whole oct_large --checkpoint checkpoints/maia3-5m-value-$h.pt --tag $h
  $PY scripts/one_move_step.py step-5m-$h --checkpoint checkpoints/maia3-5m-value-$h.pt --head-only
done
$PY scripts/one_move_step.py step-5m-3b-300k --checkpoint checkpoints/maia3-5m-value-3b-300k.pt --head-only
$PY scripts/eval_heads.py 3a 3b 3b-300k 3c 3c-on-3b 3d-k2 3d-k2-300k 3d-k4 --out results/step6b-3c-3d.md > /dev/null
echo ALL DONE
