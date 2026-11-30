#!/bin/zsh
# Step 7: train all weights (all-tree, then all-results), run each on the October sets, then put a history head on top of it.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for arm in "all-tree 0" "all-results 1"; do
  h=${arm% *}; mix=${arm#* }
  CK=checkpoints/maia3-5m-value-$h.pt
  [ -f $CK ] || $PY scripts/train_all.py train $h --mix $mix
  $PY scripts/build_tables.py oct_whole oct_large oct_main train oct_large_hist train_hist --checkpoint $CK --tag $h
  $PY scripts/one_move_step.py step-5m-$h --checkpoint $CK --head-only
  $PY scripts/train_history.py --base $h --only history1-tree history8-tree history1-results
  for v in history1-tree history8-tree history1-results; do
    $PY scripts/one_move_step.py step-5m-$v-on-$h --checkpoint checkpoints/maia3-5m-value-$v-on-$h.pt --head-only
  done
done
echo ALL DONE
