#!/bin/zsh
# The one-move step of the released model's deep value at each tree size, for scripts/tree_sizes.py.
# Folders are named by inference cost (finetune.TREE): eps 0.5 is tree-2, 0.2 tree-4, 0.1 tree-8, 0.05 tree-15,
# 0.02 tree-38, 0.005 tree-149. eps 0.01 (tree-75) is the base run, evals/results/step-5m.
cd "$(dirname "$0")/.."
for pair in "0.5 2" "0.2 4" "0.1 8" "0.05 15" "0.02 38" "0.005 149"; do
  e=${pair% *}; n=${pair#* }
  .venv/bin/python scripts/one_move_step.py step-5m-tree-$n --eps $e
done
echo ALL DONE
