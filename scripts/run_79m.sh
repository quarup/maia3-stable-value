#!/bin/zsh
# The 79M arms on the Mac, in order. Every step is skipped when its output is there, so the script can be
# rerun; DRY=1 scripts/run_79m.sh prints the commands still to run.
#
# Needs the label set 79m-eps0.05 (scripts/label_deep.py) and, for the all-weights arms, their checkpoints,
# both made on Colab (colab/run_79m.ipynb). The plain trees of the released 79M model are the stored runs in
# evals/tree-value/results (games, main, tail_deep).
M=maia3-79m
L=79m-eps0.05
source "$(dirname "$0")/run_lib.sh"

# ---- the tables of the released model, then the value head and the history head trained towards its tree
for t in train oct_large oct_whole; do table $t; done
for t in train_hist oct_large_hist; do table $t "" "--labels $L --one-back"; done
[ -f $CK-head-tree.pt ] || run $PY scripts/train_head_tree.py --model $M --labels $L
[ -f $CK-history1-tree.pt ] || run $PY scripts/train_history.py --model $M --labels $L --only history1-tree
step step-79m-head-tree "--checkpoint $CK-head-tree.pt --head-only"
step step-79m-history1-tree "--checkpoint $CK-history1-tree.pt"

# ---- the one-move step of the tree at each size, plain and with the history head at every node
for pair in 0.5:2 0.2:4 0.1:8 0.05:15; do
  step step-79m-tree-${pair#*:} "--eps ${pair%:*}"
done
# (the sizes 38 and 75 and the two runs at eps 0.01 were made on Colab: colab/run_79m_trees.ipynb)
tree_history history1-tree +history1 "0.5:2 0.2:4 0.1:8 0.05:15 0.02:38 0.01:75"
deep games games-79m-history1-tree history1-tree 0.01
deep eval main-79m-history1-tree history1-tree 0.01

# ---- the five checks (the policy check on each arm that must leave the policy alone)
if [ ! -f logs/checks-79m.log ]; then
  run zsh -c "{ $PY scripts/checks.py encoding labels features leak --model $M
    $PY scripts/checks.py policy --model $M --checkpoint $CK-head-tree.pt
    $PY scripts/checks.py policy --model $M --checkpoint $CK-history1-tree.pt; } > logs/checks-79m.tmp 2>&1 && mv logs/checks-79m.tmp logs/checks-79m.log"
fi

# ---- every weight trained on Colab: `all-tree`, and `all-tree-w0.1` with the value loss weighted 0.1
for h in all-tree all-tree-w0.1; do
  [ -f $CK-$h.pt ] || { echo "no checkpoint for $h: train it with colab/run_79m.ipynb"; continue; }
  for t in oct_large oct_whole; do table $t $h; done
  step step-79m-$h "--checkpoint $CK-$h.pt --head-only"
done

# ---- a history head on top of `all-tree`, alone and at every node of its trees
if [ -f $CK-all-tree.pt ]; then
  A=history1-tree-on-all-tree
  table train all-tree
  for t in train_hist oct_large_hist; do table $t all-tree "--labels $L --one-back"; done
  [ -f $CK-$A.pt ] || run $PY scripts/train_history.py --model $M --labels $L --base all-tree --only history1-tree
  step step-79m-$A "--checkpoint $CK-$A.pt"
  tree_history $A +history1-on-all-tree "0.5:2 0.2:4 0.1:8 0.05:15 0.02:38 0.01:75"      # from 15 on, made on Colab
  deep games games-79m-$A $A 0.01
  deep eval main-79m-$A $A 0.01
fi

run .venv/bin/python scripts/export_report.py    # the report reads data/report/ first
run .venv/bin/python scripts/main_arms.py both
echo "79M DONE"
