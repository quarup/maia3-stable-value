# Analysis scripts

One-off scripts, kept as a record of where single numbers in the two reports come from. They only print.

## Behind docs/results.md

These run from this repo with its environment (`python analysis/<script>`), on the cached tables and stored rows. The sections they backed were cut when the report was shortened to its tables; they are in the version of docs/results.md at commit 478bbf1:

| Script | What it measures | Section of the earlier results |
| --- | --- | --- |
| `history_fit.py` | A linear fit of the tree's value on the head's value now and at earlier plies, on the 60 whole games | A value that sees its own recent values; the fit applied to trees of each size |
| `residual_by_situation.py` | The gap between a head and the small tree by check, capture and material, on 30,000 labelled positions | What the remaining gap is |
| `baseline_vs_findings.py` | The 5M mover drop and policy numbers of the findings, recomputed with this repo's tables | Side results |

## Behind docs/findings.md

These were written before the repo had its own pipeline; expect to adapt them. They read the plain-tree runs in `evals/tree-value/results` by relative path, so run them from the repo root:

```
python analysis/outcome_bias_by_stage.py
MODEL=maia3-5m python analysis/lean_by_year.py data/samples/games_2024-06.jsonl evals/tree-value/data/games.jsonl
```

| Script | Needs the model | What it measures | Section of the findings |
| --- | --- | --- | --- |
| `lean_by_year.py` | yes (`MODEL` sets the checkpoint) | Mover drop per played move along 200 games of each file given | 1 |
| `lean_by_stage.py` | no | Mover drop, sd and correlation of changes by ply, clock and pieces, on the 60 whole games | 2 |
| `outcome_bias_by_stage.py` | no | Bias of zero-hop, one-hop and deep value against game results by stage; game-ending rate per ply | 3, 4 |
| `outcome_bias_and_recalibration.py` | no | The same bias overall, and the cross-validated gain from recalibrating zero-hop | 5 |
| `piece_count_offset.py` | no | A fitted offset by pieces on the board, and what it does to the zig-zag | 6 |
| `policy_by_year.py` | yes (`MODEL`) | Top-1 accuracy and loss of the policy along 200 games of each file given | 9 |
| `bench_speed.py` | yes | Forward and training-step speed of 5M and 79M on `mps` | 7 |

The game samples were fetched with `evals/tree-value/fetch_games.py --month 2024-06 --per-bin 25` (and `2022-06`).

In `lean_by_year.py`, ignore the "mover bias vs outcome" column: with every board state of a game included it is half the mover drop by construction, not a test against results.
