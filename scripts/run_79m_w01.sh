#!/bin/zsh
# After scripts/run_79m.sh: the same evaluation for `all-tree-w0.1` (the value loss weighted 0.1, docs/plan.md backlog).
cd "$(dirname "$0")/.."
PY=(caffeinate -i .venv/bin/python)
M=maia3-79m
CK=checkpoints/$M-value-all-tree-w0.1.pt
for t in oct_large oct_whole; do
  [ -f data/cache/${t}_79m-all-tree-w0.1.npz ] || $PY scripts/build_tables.py $t --model $M --checkpoint $CK --tag all-tree-w0.1
done
[ "$(cat evals/results/step-79m-all-tree-w0.1/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || $PY scripts/one_move_step.py step-79m-all-tree-w0.1 --model $M --checkpoint $CK --head-only
.venv/bin/python scripts/main_arms.py 79m > /dev/null
echo W01 DONE
