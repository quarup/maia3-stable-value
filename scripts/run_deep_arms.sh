#!/bin/sh
# The deep-value runs behind `tree-370` and `tree-370-of-head-results`, whole games first (stability is the goal), then the accuracy runs.
# Every run resumes where it stopped, so this script can be rerun after an interruption.
# Usage: scripts/run_deep_arms.sh [games in the accuracy runs, default 2000]
N=${1:-2000}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DEEP="$HERE/../maia3-deep-value"
CK="$HERE/checkpoints/maia3-5m-value-head-results.pt"
mkdir -p "$HERE/logs" "$DEEP/evals/logs"
(cd "$DEEP" && .venv/bin/python evals/run_games.py games-5m --model maia3-5m --device mps --games 60 --eps 0.002 >> evals/logs/games-5m.log 2>&1) &
(cd "$HERE" && .venv/bin/python scripts/run_deep.py games games-5m-head-results --checkpoint "$CK" --games 60 >> logs/games-5m-head-results.log 2>&1) &
wait
(cd "$DEEP" && .venv/bin/python evals/run_eval.py main-5m --model maia3-5m --device mps --games "$N" --eps 0.002 >> evals/logs/main-5m.log 2>&1) &
(cd "$HERE" && .venv/bin/python scripts/run_deep.py eval main-5m-head-results --checkpoint "$CK" --games "$N" >> logs/main-5m-head-results.log 2>&1) &
wait
