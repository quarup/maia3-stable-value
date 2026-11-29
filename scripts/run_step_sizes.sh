#!/bin/zsh
# The one-move step of the released model's deep value at each tree size (eps), for scripts/tree_sizes.py.
cd "$(dirname "$0")/.."
for e in 0.5 0.2 0.1 0.05 0.02 0.005; do
  .venv/bin/python scripts/one_move_step.py step-5m-eps$e --eps $e
done
echo ALL DONE
