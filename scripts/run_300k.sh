#!/bin/zsh
# Learning curve of step 6: the pooled head (head-tree) and the two-block tower (tower2-tree) on 300,000 deep-value labels.
# Waits for scripts/label_deep.py to finish them, then caches the tower's inputs, trains, and runs the model on the October sets.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -q "^done:" logs/label-eps0.05-300k.log; do sleep 60; done
while pgrep -f "train_tower.py --before 4" > /dev/null; do sleep 30; done
$PY scripts/cache_squares.py --states 300000 --before 2
$PY scripts/train_tower.py --before 2 --states 300000 --only tower2-tree --suffix -300k
$PY - <<'PY'
import sys, numpy as np
sys.path.insert(0, "scripts")
from finetune import CHECKPOINTS
from finetune.data import load_table
from finetune.model import save_checkpoint
from finetune.train import train_head
from cache_squares import paths
from train_squares import read_soft
t = load_table("train")
rows = np.load(paths("maia3-5m", 300000, 2)[1])
soft = np.full((len(t["ply"]), 3), np.nan, np.float32)
soft[rows] = read_soft(t, rows)
print("head-tree-300k", flush=True)
head, hist = train_head(t, soft=soft, max_epochs=400, patience=10)
b = min(hist, key=lambda r: r["ce"])
print(f"   best epoch {b['epoch']} of {len(hist) - 1}: gap to deep val {b['gap_abs']:.2f} (start {hist[0]['gap_abs']:.2f}), train {b['train_gap_abs']:.2f}")
save_checkpoint("maia3-5m", head, CHECKPOINTS / "maia3-5m-value-head-tree-300k.pt")
PY
for h in tower2-tree-300k tower4-tree; do
  $PY scripts/build_tables.py oct_whole oct_large --checkpoint checkpoints/maia3-5m-value-$h.pt --tag $h
  $PY scripts/one_move_step.py step-5m-$h --checkpoint checkpoints/maia3-5m-value-$h.pt --head-only
done
$PY scripts/one_move_step.py step-5m-head-tree-300k --checkpoint checkpoints/maia3-5m-value-head-tree-300k.pt --head-only
$PY scripts/eval_heads.py head-results head-tree head-tree-300k squares-tree squares-tree-on-head-tree tower2-tree tower2-tree-300k tower4-tree --out results/step6b-squares-tower.md > /dev/null
echo ALL DONE
