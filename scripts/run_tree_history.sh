#!/bin/zsh
# The deep value with a history head's corrected value at every node (`tree-<n>+history1`): whole games, the
# one-move step at each tree size, then the accuracy run at eps 0.01. Folders are named by inference cost.
cd "$(dirname "$0")/.."
H=${1:-history1-tree}
CK=checkpoints/maia3-5m-value-$H.pt
PY=.venv/bin/python
$PY scripts/run_deep.py games games-5m-$H --checkpoint $CK --games 60
for pair in "0.5 2" "0.2 4" "0.1 8" "0.05 15" "0.02 38" "0.01 75"; do
  e=${pair% *}; n=${pair#* }
  $PY scripts/one_move_step.py step-5m-tree-$n+${H%-tree} --checkpoint $CK --tree-history --eps $e
done
$PY scripts/run_deep.py eval main-5m-$H --checkpoint $CK --games 2000 --eps 0.01
echo ALL DONE
