#!/bin/bash
# One worker of colab/run_79m_trees.ipynb: the 79M trees with a history head at every node, up to about 75
# evaluations (eps 0.01), for `history1-tree` (released model) and `history1-tree-on-all-tree` (all-weights model).
#
#   bash scripts/colab_trees_79m.sh <i> <n>      worker i of n; the n workers split every run between them
#
# Per history head: the 60 whole games and the 10,000 positions of the accuracy sample at eps 0.01 (every smaller
# size is stored along the way), then the one-move step at about 15, 38 and 75 evaluations. Every run appends a
# row per position and skips the rows that are there, so a stopped worker can be started again.
cd "$(dirname "$0")/.."
i=$1; n=$2
M=maia3-79m
for A in history1-tree history1-tree-on-all-tree; do
  CK=checkpoints/$M-value-$A.pt
  S=+history1${A#history1-tree}                    # the suffix of the step folders: +history1 or +history1-on-all-tree
  python scripts/run_deep.py games games-79m-$A --checkpoint $CK --model $M --device cuda --games 60 --eps 0.01 --shards $i/$n
  python scripts/run_deep.py eval main-79m-$A --checkpoint $CK --model $M --device cuda --games 2000 --eps 0.01 --shards $i/$n
  for pair in 0.05:15 0.02:38 0.01:75; do
    python scripts/one_move_step.py step-79m-tree-${pair#*:}$S --checkpoint $CK --model $M --device cuda \
      --tree-history --eps ${pair%:*} --shard $i/$n
  done
done
echo "WORKER $i DONE"
