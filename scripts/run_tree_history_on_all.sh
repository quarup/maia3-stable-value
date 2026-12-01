#!/bin/zsh
# Trees of about 2, 4 and 8 evaluations of the all-weights model `all-tree`, with its history head
# `history1-tree-on-all-tree` at every node (`tree-<n>+history1-on-all-tree`). First argument: 79m (default) or 5m.
# Needs that model's checkpoint of `history1-tree-on-all-tree` (79M: scripts/run_79m_history_on_all.sh; 5M: scripts/run_all_weights.sh).
cd "$(dirname "$0")/.."
PY=(caffeinate -i .venv/bin/python)
S=${1:-79m}
M=maia3-$S
A=history1-tree-on-all-tree
CK=checkpoints/$M-value-$A.pt
for pair in "0.5 2" "0.2 4" "0.1 8"; do
  e=${pair% *}; n=${pair#* }
  D=step-$S-tree-$n+history1-on-all-tree
  [ "$(cat evals/results/$D/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || $PY scripts/one_move_step.py $D --model $M --checkpoint $CK --tree-history --eps $e
done
# whole games and the accuracy sample, up to about 8 evaluations (the smaller sizes are stored along the way)
[ "$(cat evals/results/games-$S-$A/*.jsonl 2>/dev/null | wc -l)" -ge 4425 ] || \
  $PY scripts/run_deep.py games games-$S-$A --checkpoint $CK --model $M --games 60 --eps 0.1
[ "$(cat evals/results/main-$S-$A/*.jsonl 2>/dev/null | wc -l)" -ge 10000 ] || \
  $PY scripts/run_deep.py eval main-$S-$A --checkpoint $CK --model $M --games 2000 --eps 0.1
echo TREE-HIST-ON-ALL DONE
