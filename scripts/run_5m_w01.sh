#!/bin/zsh
# 5M `all-tree-w0.1`: `all-tree` with the value loss weighted 0.1 (the paper's) instead of 1, trained as `all-tree`
# was (scripts/run_all_weights.sh: 4 passes over the 300,001 labelled positions), then scored like it.
cd "$(dirname "$0")/.."
PY=(caffeinate -i .venv/bin/python)
h=all-tree-w0.1
CK=checkpoints/maia3-5m-value-$h.pt
[ -f $CK ] || $PY scripts/train_all.py train $h --value-weight 0.1
for t in oct_whole oct_large; do [ -f data/cache/${t}_5m-$h.npz ] || $PY scripts/build_tables.py $t --checkpoint $CK --tag $h; done
[ "$(cat evals/results/step-5m-$h/*.jsonl 2>/dev/null | wc -l)" -ge 300 ] || $PY scripts/one_move_step.py step-5m-$h --checkpoint $CK --head-only
echo W01-5M DONE
