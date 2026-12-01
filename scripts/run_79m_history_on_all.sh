#!/bin/zsh
# 79M: a history head on top of an all-weights model (`history1-tree-on-<base>`), trained and scored.
# First argument: the base, all-tree (default; trained on Colab, colab/run_79m.ipynb) or all-results (trained here
# if its checkpoint is missing: one pass, as `all-tree`, towards game results). Every step is skipped when its
# output is there. Needs scripts/run_79m.sh done.
cd "$(dirname "$0")/.."
PY=(caffeinate -i .venv/bin/python)
M=maia3-79m
L=79m-eps0.05
B=${1:-all-tree}
CK=checkpoints/$M-value
table() { [ -f data/cache/$1_79m-$B.npz ] || $PY scripts/build_tables.py $1 --model $M --checkpoint $CK-$B.pt --tag $B ${=2}; }

if [ ! -f $CK-$B.pt ]; then
  [ $B = all-results ] || { echo "no checkpoint for $B"; exit 1; }
  $PY scripts/train_all.py train $B --mix 1 --model $M --labels $L --epochs 1 --eval-every 548 --resume || exit 1
fi
for t in oct_whole oct_large train; do table $t; done
for t in train_hist oct_large_hist; do table $t "--labels $L --one-back"; done
[ "$(cat evals/results/step-79m-$B/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || \
  $PY scripts/one_move_step.py step-79m-$B --model $M --checkpoint $CK-$B.pt --head-only
[ -f $CK-history1-tree-on-$B.pt ] || $PY scripts/train_history.py --model $M --labels $L --base $B --only history1-tree
[ "$(cat evals/results/step-79m-history1-tree-on-$B/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || \
  $PY scripts/one_move_step.py step-79m-history1-tree-on-$B --model $M --checkpoint $CK-history1-tree-on-$B.pt
echo HIST-ON-ALL DONE
