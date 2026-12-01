#!/bin/zsh
# The 79M arms on the Mac, in order; every step is skipped when its output is there, so the script can be rerun.
# Needs the label set 79m-eps0.05 (scripts/label_deep.py). The plain trees of the released 79M model are the
# stored runs of maia3-deep-value (games, main, tail_deep). The `all-tree` steps run once its checkpoint, trained
# on Colab (colab/run_79m.ipynb), is in checkpoints/.
cd "$(dirname "$0")/.."
PY=(caffeinate -i .venv/bin/python)
M=maia3-79m
L=79m-eps0.05
CK=checkpoints/$M-value
table() { [ -f data/cache/$1_79m$3.npz ] || $PY scripts/build_tables.py $1 --model $M ${=2}; }
step() { [ "$(cat evals/results/$1/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || $PY scripts/one_move_step.py $1 --model $M ${=2}; }

for t in train oct_large oct_whole; do table $t; done
for t in train_hist oct_large_hist; do table $t "--labels $L --one-back"; done
[ -f $CK-head-tree.pt ] || $PY scripts/train_head_tree.py --model $M --labels $L
[ -f $CK-history1-tree.pt ] || $PY scripts/train_history.py --model $M --labels $L --only history1-tree

step step-79m-head-tree "--checkpoint $CK-head-tree.pt --head-only"
step step-79m-history1-tree "--checkpoint $CK-history1-tree.pt"
for pair in "0.5 2" "0.2 4" "0.1 8" "0.05 15"; do
  e=${pair% *}; n=${pair#* }
  step step-79m-tree-$n "--eps $e"
  step step-79m-tree-$n+history1 "--checkpoint $CK-history1-tree.pt --tree-history --eps $e"
done
# whole games and the accuracy sample with the history head at every node, up to about 15 evaluations
[ "$(cat evals/results/games-79m-history1-tree/*.jsonl 2>/dev/null | wc -l)" -ge 4425 ] || \
  $PY scripts/run_deep.py games games-79m-history1-tree --checkpoint $CK-history1-tree.pt --model $M --games 60 --eps 0.05
[ "$(cat evals/results/main-79m-history1-tree/*.jsonl 2>/dev/null | wc -l)" -ge 10000 ] || \
  $PY scripts/run_deep.py eval main-79m-history1-tree --checkpoint $CK-history1-tree.pt --model $M --games 2000 --eps 0.05

# the five checks (the policy check on each arm that must leave the policy alone)
if [ ! -f logs/checks-79m.log ]; then
  { $PY scripts/checks.py encoding labels features leak --model $M
    $PY scripts/checks.py policy --model $M --checkpoint $CK-head-tree.pt
    $PY scripts/checks.py policy --model $M --checkpoint $CK-history1-tree.pt; } > logs/checks-79m.tmp 2>&1 && mv logs/checks-79m.tmp logs/checks-79m.log
fi

if [ -f $CK-all-tree.pt ]; then
  for t in oct_large oct_whole; do table $t "--checkpoint $CK-all-tree.pt --tag all-tree" -all-tree; done
  step step-79m-all-tree "--checkpoint $CK-all-tree.pt --head-only"
fi
.venv/bin/python scripts/main_arms.py 79m > /dev/null
echo ALL DONE
