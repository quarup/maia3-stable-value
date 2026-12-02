#!/bin/zsh
# The 5M arms that take more than one command, in the order they were run. Every step is skipped when its
# output is there, so the script can be rerun; DRY=1 scripts/run_5m.sh prints the commands still to run.
#
# Run by hand before it, with the commands in each script's docstring: the games (fetch_month.py), the tables
# of the released model (build_tables.py), the labels (label_deep.py), the first heads (train_head_results.py,
# train_head_tree.py), the squares and tower arms on 100,000 labels (cache_squares.py, train_squares.py,
# train_tower.py), the history heads (train_history.py), and the one-move step of each of those arms
# (one_move_step.py).
M=maia3-5m
source "$(dirname "$0")/run_lib.sh"

# ---- the full tree of the released model (in maia3-deep-value) and with `head-results` at its nodes
rows $DEEP/$R/games-5m 4425 || (cd $DEEP && run .venv/bin/python evals/run_games.py games-5m --model $M --device mps --games 60 --eps 0.002)
rows $DEEP/$R/main-5m 10000 || (cd $DEEP && run .venv/bin/python evals/run_eval.py main-5m --model $M --device mps --games 2000 --eps 0.002)
deep games games-5m-head-results head-results 0.002
deep eval main-5m-head-results head-results 0.002

# ---- three times the labels: the head and the two-block tower on 300,000 (`-300k`); the four-block tower's tables
[ -f data/cache/squares/train_5m_300000_before2.f16 ] || run $PY scripts/cache_squares.py --states 300000 --before 2
[ -f $CK-tower2-tree-300k.pt ] || run $PY scripts/train_tower.py --before 2 --states 300000 --only tower2-tree --suffix -300k
[ -f $CK-head-tree-300k.pt ] || run $PY scripts/train_head_tree.py --only head-tree-300k
for h in tower2-tree-300k tower4-tree; do
  for t in oct_whole oct_large; do table $t $h; done
  step step-5m-$h "--checkpoint $CK-$h.pt --head-only"
done
step step-5m-head-tree-300k "--checkpoint $CK-head-tree-300k.pt --head-only"

# ---- the one-move step of the released model's tree at each size (eps 0.01, `tree-75`, is the base run step-5m)
for pair in 0.5:2 0.2:4 0.1:8 0.05:15 0.02:38 0.005:149; do
  step step-5m-tree-${pair#*:} "--eps ${pair%:*}"
done

# ---- the tree with the history head `history1-tree` at every node (`tree-<n>+history1`)
deep games games-5m-history1-tree history1-tree 0.002
tree_history history1-tree +history1 "0.5:2 0.2:4 0.1:8 0.05:15 0.02:38 0.01:75"
deep eval main-5m-history1-tree history1-tree 0.01

# ---- every weight trained (`all-tree`, `all-results`), then history heads on top of each
for arm in all-tree:0 all-results:1; do
  h=${arm%:*}
  [ -f $CK-$h.pt ] || run $PY scripts/train_all.py train $h --mix ${arm#*:}
  for t in oct_whole oct_large oct_main train oct_large_hist train_hist; do table $t $h; done
  step step-5m-$h "--checkpoint $CK-$h.pt --head-only"
  on=(history1-tree history8-tree history1-results)
  for v in $on; do [ -f $CK-$v-on-$h.pt ] || { run $PY scripts/train_history.py --base $h --only $on; break; }; done
  for v in $on; do step step-5m-$v-on-$h "--checkpoint $CK-$v-on-$h.pt --head-only"; done
done

# ---- `all-tree-w0.1`: the value loss weighted 0.1 (the paper's) instead of 1
h=all-tree-w0.1
[ -f $CK-$h.pt ] || run $PY scripts/train_all.py train $h --value-weight 0.1
for t in oct_whole oct_large; do table $t $h; done
step step-5m-$h "--checkpoint $CK-$h.pt --head-only"

# ---- trees of `all-tree` with its own history head at every node (`tree-<n>+history1-on-all-tree`)
A=history1-tree-on-all-tree
tree_history $A +history1-on-all-tree "0.5:2 0.2:4 0.1:8 0.05:15 0.02:38 0.01:75"
deep games games-5m-$A $A 0.01
deep eval main-5m-$A $A 0.01

run .venv/bin/python scripts/export_report.py    # the report reads data/report/ first
run .venv/bin/python scripts/main_arms.py both
run .venv/bin/python scripts/breakdowns.py
echo "5M DONE"
