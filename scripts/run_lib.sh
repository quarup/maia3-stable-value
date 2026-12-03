# Shared by run_5m.sh and run_79m.sh (sourced). Every step is skipped when its output is there.
# DRY=1 prints the commands still to run instead of running them.
cd "$(dirname "$0")/.."
TV=evals/tree-value                 # the tree's eval scripts and the plain-tree runs
export PYTHONPATH=.                 # finetune/ is not installed: the wheel holds stable_value/ only
PY=(caffeinate -i .venv/bin/python)
S=${M#maia3-}                       # 5m or 79m
CK=checkpoints/$M-value             # $CK-<arm>.pt
R=evals/results

run() { if [ -n "$DRY" ]; then echo "would run: $*"; else "$@"; fi }
rows() { local f=($1/*.jsonl(N)); [ $#f -gt 0 ] && [ "$(cat $f | wc -l)" -ge $2 ] }   # a results folder has at least $2 rows

# table <name> [arm] [more options]: a cached table, of the released model or built through an arm's checkpoint
table() {
  local tag=${2:+-$2}
  [ -f data/cache/$1_$S$tag.npz ] || run $PY scripts/build_tables.py $1 --model $M ${2:+--checkpoint $CK-$2.pt --tag $2} ${=3}
}
# step <folder> <options of one_move_step.py>: the one-move step on 300 positions
step() { rows $R/$1 300 || run $PY scripts/one_move_step.py $1 --model $M ${=2}; }
# deep <games|eval> <folder> <arm> <eps>: the deep value with an arm's checkpoint at the nodes, on the 60 whole
# games or on the 10,000 positions of the main run; every smaller tree size is stored along the way
deep() {
  local n=4425 games=60
  [ $1 = eval ] && n=10000 games=2000
  rows $R/$2 $n || run $PY scripts/run_deep.py $1 $2 --checkpoint $CK-$3.pt --model $M --games $games --eps $4
}
# tree_history <history arm> <suffix of the step folders> <sizes>: trees with a history head at every node
tree_history() {
  for pair in ${=3}; do
    step step-$S-tree-${pair#*:}$2 "--checkpoint $CK-$1.pt --tree-history --eps ${pair%:*}"
  done
}
