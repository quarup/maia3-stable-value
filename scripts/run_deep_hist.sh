#!/bin/zsh
# The deep value with a history head's corrected value at every node (option c): whole games, the one-move step
# at each tree size, then the accuracy run at eps 0.01.
cd "$(dirname "$0")/.."
H=${1:-6s-deep-k1}
CK=checkpoints/maia3-5m-value-$H.pt
PY=.venv/bin/python
$PY scripts/run_deep.py games games-5m-$H --checkpoint $CK --games 60
for e in 0.5 0.2 0.1 0.05 0.02 0.01; do
  $PY scripts/one_move_step.py step-5m-$H-eps$e --checkpoint $CK --tree-history --eps $e
done
$PY scripts/run_deep.py eval main-5m-$H --checkpoint $CK --games 2000 --eps 0.01
echo ALL DONE
