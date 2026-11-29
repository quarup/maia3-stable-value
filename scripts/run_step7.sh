#!/bin/zsh
# Step 7: train all weights (5-deep, then 5-res), run each on the October sets, then put a history head on top of it.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for arm in "5-deep 0" "5-res 1"; do
  h=${arm% *}; mix=${arm#* }
  CK=checkpoints/maia3-5m-value-$h.pt
  [ -f $CK ] || $PY scripts/train_whole.py train $h --mix $mix
  $PY scripts/build_tables.py oct_whole oct_large oct_main train oct_large_hist train_hist --checkpoint $CK --tag $h
  $PY scripts/one_move_step.py step-5m-$h --checkpoint $CK --head-only
  $PY scripts/train_hist.py --base $h --only 6s-deep-k1 6s-deep 6s-res-k1
  for v in 6s-deep-k1 6s-deep 6s-res-k1; do
    $PY scripts/one_move_step.py step-5m-$v-on-$h --checkpoint checkpoints/maia3-5m-value-$v-on-$h.pt --head-only
  done
done
echo ALL DONE
