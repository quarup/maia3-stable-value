# Findings before any training

Measured on 26 November 2026 in the `maia3-deep-value` checkout, since merged into this repo: its runs are in `evals/tree-value/results` and its README is [tree-value.md](tree-value.md). The scripts are in [analysis/](../analysis/). Nothing here involves a fine-tuned model.

## Terms

- **Move:** one player's turn (a ply). "Ply 60" is 30 moves by each player.
- **Value:** win + draw / 2 for a player, as a percentage. A point is one percentage point.
- **Zero-hop:** the value head applied to the board state. **One-hop:** the value head one move later, averaged with the policy as weights. **Deep value:** the same average over a tree (see [tree-value.md](tree-value.md)).
- **Mover drop:** the mover's value before a played move, minus the same player's value after it. A value head with no lean averages zero.
- **Late:** a board state after either player first had under 30 seconds. The Maia-3 paper says training discards these.

## The original hypothesis, and what happened to it

The hypothesis was that the value head is off on recent games (October 2026) because it was trained on January 2023 to July 2025, so fine-tuning on recent games would fix it without a tree.

Recency is not the cause. The lean is the same in games from before, during and after the training period.

## 1. The lean is the same in every year and every model size

Mean mover drop per played move, in points. 200 games per sample (25 per 200-point rating band from 800 to 2399), every board state of each game, about 14,000 per sample. Script: `lean_by_year.py`.

| Checkpoint | Sample | Ply under 60, not late | Ply 60 on, not late | Ply 60 on, all |
| --- | --- | --- | --- | --- |
| 79M | June 2022 | +0.5 | +8.5 | +10.3 |
| 79M | June 2024 | +0.3 | +7.9 | +9.7 |
| 79M | October 2026 | +0.3 | +7.5 | +9.5 |
| 23M | June 2024 | +0.5 | +8.3 | +9.8 |
| 23M | October 2026 | +0.5 | +8.3 | +9.7 |
| 5M | June 2024 | +1.2 | +8.4 | +9.6 |
| 5M | October 2026 | +1.0 | +8.8 | +9.8 |

The 95% intervals (resampling games) are about ±0.3 in the first column and ±1.2 in the other two.

About 70% of board states from ply 60 on have a drop or rise of 5 points or more, against 28% to 32% before.

## 2. The lean is a late-game effect

It is near zero for the first 30 moves by each player and large after, whether or not anyone is short of time. On the 60 fully evaluated games of the plain tree (`evals/tree-value/results/games`, 79M, script `lean_by_stage.py`), by pieces on the board:

| Pieces on the board | Board states | Mean mover drop (points) |
| --- | --- | --- |
| 27 to 32 | 1,756 | −0.3 |
| 21 to 26 | 1,115 | +0.5 |
| 15 to 20 | 776 | +4.3 |
| 9 to 14 | 444 | +9.7 |
| 2 to 8 | 274 | +9.9 |

The drop under the policy (zero-hop minus one-hop) matches the drop over the move really played (2.7 against 2.4 points overall), so the policy head is not the source.

## 3. It is a real error against game results

This is the independent check: 10,000 board states drawn at random from 2,000 games (the main run of the plain tree, `evals/tree-value/results/main`, 79M), scored against how the game ended. Positive means the estimate over-rates the player to move. Script: `outcome_bias_by_stage.py`.

| Slice | Board states | Zero-hop | One-hop | Deep value |
| --- | --- | --- | --- | --- |
| Ply under 60, not late | 7,869 | +0.2 (−0.7 to +1.1) | −0.2 (−1.2 to +0.7) | 0.0 (−1.0 to +1.0) |
| Ply 60 on, not late | 964 | +4.1 (+2.0 to +6.3) | −3.8 (−6.0 to −1.8) | −0.1 (−2.1 to +2.0) |
| Ply 60 on, late | 888 | +3.0 (+0.5 to +5.4) | −7.1 (−9.4 to −4.7) | −2.4 (−4.9 to +0.1) |

So from ply 60 on the value head over-rates whoever is to move by about 4 points, and a loss on game results has a gradient to remove it. 18% of the board states are at ply 60 or later.

Caution: `lean_by_year.py` also prints a "mover bias vs outcome" column. It is not independent evidence. With every board state of a game included, the results cancel between consecutive board states and the column is half the mover drop by construction. Only the table above tests the value head against results.

## 4. Why the lean exists is unknown

The lean is present on June 2024 games, inside the training period, on board states the paper's filter keeps (ply 60 on, nobody under 30 seconds). A model trained with cross-entropy on such board states should not have a 4-point error on them.

One real effect in the right direction is too small: training board states all have a move played, and the game-ending rate is about 3% per ply from ply 60 on, which accounts for 1 to 2 points of drop, not 8.

This is the main risk for the experiment. A fine-tune with the same recipe may reproduce the lean.

## 5. A bias fix cannot match the deep value on accuracy

Main run, 79M, MSE of value ×1000 against zero-hop (0.1949). Script: `outcome_bias_and_recalibration.py`.

| Estimate | Change in MSE ×1000 |
| --- | --- |
| Zero-hop recalibrated (intercept and slope on the logit), cross-validated by game | −0.02 |
| Zero-hop recalibrated with ply, late and rating terms | −0.3 |
| Deep value | −3.9 |

The deep value improves the MSE by about as much where there is no lean (ply under 60, not late: 0.206 to 0.202), so its gain comes from lookahead.

## 6. A bias fix removes only part of the zig-zag

A three-number offset on the mover's logit, quadratic in pieces on the board, fitted on 1,940 games against results and applied to the other 60 (79M). Script: `piece_count_offset.py`.

| Estimate | Mean mover drop | Change per move, sd | Correlation of successive changes | Changes of 5 points or more |
| --- | --- | --- | --- | --- |
| Zero-hop | +2.4 | 8.0 | −0.60 | 39% |
| Zero-hop with the offset | +0.1 | 6.9 | −0.45 | 34% |
| Deep value, `eps` 0.2 (4 evaluations) | +0.5 | 5.1 | −0.06 | 16% |
| Deep value | −0.5 | 4.7 | −0.05 | 15% |

The offset removes the mean lean, and most of the zig-zag stays. Even where the mean lean is zero (ply under 60, not late) the value head's changes have sd 6.0 and correlation −0.33, against 4.5 and −0.04 for the deep value. That pattern is what independent error from one board state to the next produces, and averaging over a tree removes it where a bias fix does not.

A fine-tuned head could do better than this offset by learning a correction that depends on the position. How much better is the open question the experiment answers.

## 7. Speed on the Mac mini (M4, GPU through `mps`)

Script: `bench_speed.py` (model only, batch 128) and `lean_by_year.py` (with board encoding).

| Model | Parameters | Value head parameters | Forward only | Forward with board encoding | Full training step |
| --- | --- | --- | --- | --- | --- |
| 5M | 5,230,084 | 66,563 | 2,386 positions/s | about 1,450 | 445 positions/s |
| 23M | | | | about 590 | |
| 79M | 78,899,716 | 1,052,675 | 257 positions/s | about 200 | 62 positions/s |

For scale, the paper trained the 79M model on 8 A100 GPUs for a week.

## 8. Training code

The upstream repo (`CSSLab/maia3`, last pushed 25 May 2026) holds inference code only: `models.py`, `dataset.py`, `uci.py`, `model_registry.py`. The paper says all code is released, and refers to training scripts that are not there.

Hyperparameters from the paper (appendix A.1, table 4): AdamW, batch 128 with 4 gradient-accumulation steps, learning rate 5e-5 down to 1e-5 on a cyclic cosine schedule, weight decay 1e-6, 1,000 warm-up steps, gradient clipping at norm 3.5, value loss weighted 0.1 against the policy loss, 1 million steps. History is masked with probability 5%. Blitz games from January 2023 to July 2025, resampled evenly over 100-point rating bins from 600 to 2600.

One third party has fine-tuned Maia-3 with a loop of their own: [Justee21/chess-bot](https://github.com/Justee21/chess-bot), the 23M model on a Colab T4 at learning rate 1e-5, where the first epoch was the best.

## 9. The policy shows no drift by year

The second hypothesis was that the policy head predicts recent games worse, for the same reason. On these samples it does not. Share of board states where the likeliest move is the move played (top-1) and the policy loss (mean negative log probability of the move played), on the same 200 games per sample as section 1. Script: `policy_by_year.py`.

| Checkpoint | Sample | Top-1, ply 20 on and not late | Policy loss, same slice | Top-1, all from ply 8 |
| --- | --- | --- | --- | --- |
| 5M | June 2022 | 56.1% (54.8 to 57.4) | 1.319 | 55.6% |
| 5M | June 2024 | 54.6% (53.3 to 55.8) | 1.372 | 54.8% |
| 5M | October 2026 | 56.5% (55.2 to 57.7) | 1.326 | 56.6% |
| 79M | June 2022 | 57.2% (55.9 to 58.3) | 1.262 | 56.5% |
| 79M | June 2024 | 56.3% (55.0 to 57.5) | 1.304 | 56.6% |
| 79M | October 2026 | 58.0% (56.8 to 59.3) | 1.256 | 58.2% |

October 2026 is, if anything, slightly better than June 2024, which is inside the training period. The differences between years are within about one interval width, so the samples are too small to show a drift of a point or less; the rerun on 20,000 games per month is in the last table of the appendix of [results.md](results.md).

The policy is also no worse where training had no data: after a player is under 30 seconds, top-1 is 59.7% for 5M and 62.3% for 79M on the 2026 sample, higher than before it.

By rating on the 2026 sample (from ply 8): 5M 52.6% under 1600 and 59.6% from 1600 on; 79M 53.7% and 61.7%.
