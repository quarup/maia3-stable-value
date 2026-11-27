Arm 1b offset fitted on 11000 board states of 2200 October-sample games outside the 200 whole games. Its shift of the mover's value at a level position: 32 pieces -0.1 points, 26 pieces -0.6 points, 20 pieces -2.2 points, 14 pieces -4.9 points, 8 pieces -8.6 points, 4 pieces -11.7 points.

Cross-check: the released head on the 60 whole games, this pipeline against the stored zero-hop of games-5m: largest gap 0.007 points (rows are stored to 4 decimals).
Cross-check: the saved checkpoint run through the model (zero-hop of games-5m-3a) against the fine-tuned head on cached features: largest gap 0.007 points.

Cross-check on 10000 main-run board states: checkpoint through the model against the head on cached features, largest gap in a probability 5.0e-05.
Cross-check on 10000 main-run board states: released head, this pipeline against main-5m zero-hop, largest gap in a probability 5.0e-05.

## Comparison (5M, October 2026 games)

| Arm | Model evaluations | Change per move, sd (points) | Correlation of successive changes | Changes of 5 points or more | Mean mover drop, ply under 60 | Mean mover drop, ply 60 on | Value MSE ×1000; change from arm 1 (95%) | Value cross-entropy; change from arm 1 (95%) | Value MSE ×1000 on 20,000 games; change from arm 1 | Policy top-1 | Policy loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Value head as released | 1 | 8.7 | -0.65 | 44% | +1.2 | +9.5 | 197.7 | 0.7455 | 197.11 | 55.2% | 1.373 |
| 1b. Arm 1 with the piece-count offset | 1 | 7.3 | -0.49 | 37% | -0.1 | +2.3 | 197.4; -0.28 (-0.57 to -0.01) | n/a | 196.81; -0.30 (-0.39 to -0.22) | 55.2% | 1.373 |
| 2. Deep value, released model | about 350 | 4.8 | -0.09 | 14% | -0.7 | -0.7 | 192.7; -4.96 (-6.15 to -3.71) | 0.7302; -0.0154 (-0.0198 to -0.0113) | not scored | 55.2% | 1.373 |
| 3a. Value head fine-tuned on game results | 1 | 7.5 | -0.45 | 39% | +0.9 | +0.9 | 197.3; -0.36 (-0.91 to +0.23) | 0.7420; -0.0036 (-0.0081 to +0.0010) | 196.82; -0.29 (-0.44 to -0.13) | 55.2% | 1.373 |
| 4. Deep value with the 3a head at the leaves | about 350 | 4.8 | -0.10 | 15% | -0.8 | -0.7 | 192.6; -5.11 (-6.38 to -3.80) | 0.7281; -0.0174 (-0.0232 to -0.0123) | not scored | 55.2% | 1.373 |

Stability columns: every board state of 60 whole games (4425 board states). Value MSE and cross-entropy: the main run, 10000 board states of 2000 games, the same for every arm. The 20,000-game column: 160000 board states of games outside the 2,400-game sample. Policy: the same 160000 board states; every arm uses the released policy, so the two policy columns are one measurement. Intervals resample whole games.

Arm 4 against arm 2 on the same board states: MSE ×1000 -0.15 (-0.40 to +0.11), cross-entropy -0.0021 (-0.0055 to +0.0016).

## Stability on the 60 whole games (all five arms)

| Arm | Moves | Count | Change per move, sd | Correlation of successive changes | Changes of 5 points or more (%) | Mean mover drop |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Value head as released | ply under 60 | 3251 | 6.5 (6.1 to 7.0) | -0.46 (-0.52 to -0.40) | 33 (30 to 36) | +1.2 (+0.8 to +1.7) |
| 1. Value head as released | ply 60 on | 1114 | 13.2 (11.3 to 15.1) | -0.79 (-0.85 to -0.72) | 76 (70 to 82) | +9.5 (+7.6 to +11.3) |
| 1. Value head as released | all | 4365 | 8.7 (7.9 to 9.7) | -0.65 (-0.71 to -0.59) | 44 (40 to 47) | +3.3 (+2.6 to +4.1) |
| 1b. Arm 1 with the piece-count offset | ply under 60 | 3251 | 6.3 (5.9 to 6.7) | -0.41 (-0.47 to -0.35) | 31 (29 to 34) | -0.1 (-0.5 to +0.4) |
| 1b. Arm 1 with the piece-count offset | ply 60 on | 1114 | 9.6 (8.3 to 10.8) | -0.59 (-0.69 to -0.49) | 52 (46 to 58) | +2.3 (+0.2 to +4.3) |
| 1b. Arm 1 with the piece-count offset | all | 4365 | 7.3 (6.7 to 7.8) | -0.49 (-0.55 to -0.42) | 37 (34 to 40) | +0.5 (-0.1 to +1.1) |
| 2. Deep value, released model | ply under 60 | 3251 | 4.7 (4.2 to 5.2) | -0.09 (-0.15 to -0.02) | 14 (13 to 16) | -0.7 (-1.0 to -0.5) |
| 2. Deep value, released model | ply 60 on | 1114 | 4.9 (4.1 to 5.8) | -0.08 (-0.17 to +0.01) | 14 (11 to 18) | -0.7 (-1.0 to -0.3) |
| 2. Deep value, released model | all | 4365 | 4.8 (4.4 to 5.2) | -0.09 (-0.14 to -0.02) | 14 (13 to 16) | -0.7 (-0.9 to -0.5) |
| 3a. Value head fine-tuned on game results | ply under 60 | 3251 | 6.9 (6.6 to 7.4) | -0.43 (-0.47 to -0.38) | 36 (33 to 39) | +0.9 (+0.5 to +1.4) |
| 3a. Value head fine-tuned on game results | ply 60 on | 1114 | 9.1 (7.7 to 10.3) | -0.48 (-0.58 to -0.40) | 46 (40 to 53) | +0.9 (-0.5 to +2.3) |
| 3a. Value head fine-tuned on game results | all | 4365 | 7.5 (7.0 to 8.1) | -0.45 (-0.49 to -0.40) | 39 (36 to 42) | +0.9 (+0.5 to +1.4) |
| 4. Deep value with the 3a head at the leaves | ply under 60 | 3251 | 4.8 (4.3 to 5.3) | -0.09 (-0.15 to -0.02) | 15 (14 to 17) | -0.8 (-1.0 to -0.5) |
| 4. Deep value with the 3a head at the leaves | ply 60 on | 1114 | 4.9 (4.1 to 5.8) | -0.11 (-0.19 to -0.02) | 15 (11 to 18) | -0.7 (-1.1 to -0.4) |
| 4. Deep value with the 3a head at the leaves | all | 4365 | 4.8 (4.5 to 5.3) | -0.10 (-0.15 to -0.03) | 15 (14 to 17) | -0.8 (-1.0 to -0.6) |

## Stability on 200 whole games (one-evaluation arms)

| Arm | Moves | Count | Change per move, sd | Correlation of successive changes | Changes of 5 points or more (%) | Mean mover drop |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Value head as released | ply under 60 | 10566 | 6.7 (6.4 to 6.9) | -0.43 (-0.47 to -0.39) | 32 (31 to 34) | +1.1 (+0.8 to +1.3) |
| 1. Value head as released | ply 60 on | 3695 | 13.3 (12.1 to 14.3) | -0.80 (-0.83 to -0.77) | 75 (71 to 79) | +9.7 (+8.7 to +10.7) |
| 1. Value head as released | all | 14261 | 8.9 (8.3 to 9.4) | -0.65 (-0.69 to -0.60) | 43 (41 to 46) | +3.3 (+2.8 to +3.8) |
| 1b. Arm 1 with the piece-count offset | ply under 60 | 10566 | 6.5 (6.2 to 6.7) | -0.40 (-0.43 to -0.36) | 32 (30 to 33) | -0.3 (-0.6 to -0.0) |
| 1b. Arm 1 with the piece-count offset | ply 60 on | 3695 | 9.4 (8.7 to 10.1) | -0.60 (-0.64 to -0.54) | 51 (47 to 55) | +2.6 (+1.5 to +3.7) |
| 1b. Arm 1 with the piece-count offset | all | 14261 | 7.3 (7.0 to 7.7) | -0.48 (-0.52 to -0.45) | 37 (35 to 38) | +0.5 (+0.1 to +0.8) |
| 3a. Value head fine-tuned on game results | ply under 60 | 10566 | 7.0 (6.7 to 7.3) | -0.40 (-0.42 to -0.37) | 35 (34 to 36) | +0.9 (+0.7 to +1.2) |
| 3a. Value head fine-tuned on game results | ply 60 on | 3695 | 8.8 (8.2 to 9.5) | -0.44 (-0.49 to -0.38) | 45 (41 to 50) | +1.5 (+1.0 to +2.0) |
| 3a. Value head fine-tuned on game results | all | 14261 | 7.5 (7.3 to 7.8) | -0.41 (-0.44 to -0.38) | 38 (36 to 39) | +1.1 (+0.9 to +1.3) |

## One-move step: the value after the move, averaged over the legal moves, minus the value before it

Points, for the player to move; 0 at every board state for a consistent value.

All five arms, on 299 board states from as many games (those of `evals/tail_deep.py` in maia3-deep-value; `scripts/one_move_step.py`). Every legal move is valued afresh: by the head for arms 1, 1b and 3a, by a tree of its own for arms 2 and 4 (eps 0.01, for the board state and for each move).

| Arm | Slice | Board states | 10th percentile | Median | 90th percentile | Width, 10th to 90th | Mean | Mean absolute | 5 points or more either way | 10 points or more |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Value head as released | all | 299 | -11.6 | -2.4 | +3.7 | 15.3 | -3.1 | 5.3 | 37% | 14% |
| 1b. Arm 1 with the piece-count offset | all | 299 | -7.2 | -1.1 | +6.2 | 13.4 | -0.7 | 4.5 | 33% | 10% |
| 2. Deep value, released model | all | 299 | -1.0 | -0.1 | +0.9 | 1.9 | -0.1 | 0.6 | 0% | 0% |
| 3a. Value head fine-tuned on game results | all | 299 | -8.3 | -1.4 | +5.1 | 13.4 | -1.4 | 4.6 | 33% | 12% |
| 4. Deep value with the 3a head at the leaves | all | 299 | -0.9 | -0.2 | +0.9 | 1.9 | -0.1 | 0.6 | 0% | 0% |
| 1. Value head as released | ply under 60 | 251 | -8.4 | -2.0 | +4.2 | 12.6 | -1.9 | 4.3 | 31% | 7% |
| 1b. Arm 1 with the piece-count offset | ply under 60 | 251 | -6.5 | -1.0 | +5.9 | 12.4 | -0.5 | 4.0 | 29% | 6% |
| 2. Deep value, released model | ply under 60 | 251 | -1.0 | -0.1 | +0.8 | 1.8 | -0.1 | 0.6 | 0% | 0% |
| 3a. Value head fine-tuned on game results | ply under 60 | 251 | -8.3 | -1.7 | +4.6 | 12.9 | -1.8 | 4.5 | 32% | 10% |
| 4. Deep value with the 3a head at the leaves | ply under 60 | 251 | -1.0 | -0.2 | +0.9 | 1.8 | -0.1 | 0.6 | 0% | 0% |
| 1. Value head as released | ply 60 on | 48 | -20.5 | -9.2 | -0.8 | 19.7 | -9.6 | 10.4 | 69% | 50% |
| 1b. Arm 1 with the piece-count offset | ply 60 on | 48 | -11.8 | -3.4 | +9.8 | 21.6 | -1.8 | 7.5 | 54% | 27% |
| 2. Deep value, released model | ply 60 on | 48 | -0.8 | -0.1 | +1.3 | 2.1 | +0.2 | 0.8 | 2% | 0% |
| 3a. Value head fine-tuned on game results | ply 60 on | 48 | -7.2 | -0.2 | +8.9 | 16.2 | +0.5 | 5.5 | 40% | 19% |
| 4. Deep value with the 3a head at the leaves | ply 60 on | 48 | -0.8 | -0.0 | +1.4 | 2.2 | +0.1 | 0.6 | 0% | 0% |

The one-evaluation arms 1 and 3a on the main run's board states (the stored one-hop minus zero-hop):

| Arm | Slice | Board states | 10th percentile | Median | 90th percentile | Width, 10th to 90th | Mean | 5 points or more either way | 10 points or more |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Value head as released | all | 10000 | -11.4 | -2.3 | +3.9 | 15.4 | -3.1 | 38% | 14% |
| 1. Value head as released | ply under 60 | 8156 | -8.2 | -1.3 | +4.4 | 12.6 | -1.6 | 31% | 8% |
| 1. Value head as released | ply 60 on | 1844 | -18.9 | -8.5 | -1.3 | 17.7 | -9.4 | 73% | 42% |
| 3a. Value head fine-tuned on game results | all | 10000 | -8.2 | -1.2 | +5.4 | 13.6 | -1.3 | 33% | 9% |
| 3a. Value head fine-tuned on game results | ply under 60 | 8156 | -8.1 | -1.2 | +5.2 | 13.3 | -1.4 | 32% | 9% |
| 3a. Value head fine-tuned on game results | ply 60 on | 1844 | -8.6 | -1.0 | +6.6 | 15.2 | -1.2 | 37% | 12% |

## Mover bias against game results, by stage (points; positive over-rates the player to move)

Large October set (160000 board states of 20,000 games):

| Slice | Board states | 1. Value head as released | 1b. Arm 1 with the piece-count offset | 3a. Value head fine-tuned on game results |
| --- | --- | --- | --- | --- |
| Ply under 60, not late | 126191 | +0.9 (+0.6 to +1.1) | +0.2 (-0.0 to +0.5) | +0.8 (+0.6 to +1.0) |
| Ply 60 on, not late | 15124 | +4.1 (+3.6 to +4.7) | +0.9 (+0.4 to +1.4) | +0.4 (-0.1 to +0.9) |
| Ply 60 on, late | 13995 | +4.1 (+3.4 to +4.7) | +0.5 (-0.2 to +1.2) | -0.4 (-1.1 to +0.2) |

Main run (10000 board states of 2000 games):

| Slice | Board states | 1. Value head as released | 1b. Arm 1 with the piece-count offset | 2. Deep value, released model | 3a. Value head fine-tuned on game results | 4. Deep value with the 3a head at the leaves |
| --- | --- | --- | --- | --- | --- | --- |
| Ply under 60, not late | 7839 | +0.7 (-0.2 to +1.7) | +0.1 (-0.8 to +1.0) | -0.1 (-1.0 to +0.9) | +0.6 (-0.3 to +1.6) | -0.1 (-1.0 to +0.8) |
| Ply 60 on, not late | 957 | +4.5 (+2.5 to +6.9) | +1.3 (-0.7 to +3.7) | -0.2 (-2.1 to +2.1) | +0.8 (-1.1 to +3.1) | -0.2 (-2.2 to +2.1) |
| Ply 60 on, late | 887 | +2.5 (-0.1 to +5.0) | -1.1 (-3.8 to +1.4) | -2.7 (-5.2 to -0.2) | -2.0 (-4.6 to +0.5) | -2.8 (-5.3 to -0.3) |

## Value accuracy by stage, large October set (MSE ×1000; change from arm 1 with 95% interval)

| Slice | Board states | Arm 1 MSE | Arm 1b change | Arm 3a change | Arm 1 cross-entropy | Arm 3a change |
| --- | --- | --- | --- | --- | --- | --- |
| All | 160000 | 197.11 | -0.30 (-0.39 to -0.22) | -0.29 (-0.44 to -0.13) | 0.7201 | -0.0046 (-0.0059 to -0.0034) |
| Ply under 60, not late | 126191 | 207.16 | -0.10 (-0.15 to -0.05) | +0.17 (+0.04 to +0.29) | 0.7155 | -0.0004 (-0.0012 to +0.0004) |
| Ply 60 on, not late | 15124 | 129.95 | -1.71 (-2.18 to -1.25) | -1.29 (-1.94 to -0.62) | 0.6638 | +0.0085 (+0.0038 to +0.0134) |
| Late (a player has been under 30 s) | 18685 | 183.61 | -0.52 (-1.01 to -0.04) | -2.57 (-3.31 to -1.82) | 0.7970 | -0.0434 (-0.0503 to -0.0367) |

## Policy of the released 5M model (used by every arm), 20,000 games per month, 8 board states per game from ply 8

| Slice | Top-1, June 2024 | Top-1, October 2026 | Policy loss, June 2024 | Policy loss, October 2026 |
| --- | --- | --- | --- | --- |
| All from ply 8 | 55.17% (54.92 to 55.43) | 55.17% (54.93 to 55.42) | 1.3722 | 1.3728 (1.3663 to 1.3795) |
| Ply 20 on, not late (the paper's filter) | 55.71% (55.40 to 56.04) | 55.84% (55.53 to 56.15) | 1.3580 | 1.3543 (1.3457 to 1.3627) |
| Ply 60 on | 59.37% (58.78 to 59.95) | 58.90% (58.35 to 59.50) | 1.2202 | 1.2272 (1.2110 to 1.2436) |
| Late | 58.62% (57.92 to 59.34) | 57.50% (56.74 to 58.25) | 1.2603 | 1.2928 (1.2730 to 1.3139) |
| Rated under 1600 | 52.72% (52.35 to 53.07) | 53.03% (52.67 to 53.38) | 1.4656 | 1.4649 (1.4558 to 1.4746) |
| Rated 1600 on | 57.63% (57.27 to 57.96) | 57.32% (56.97 to 57.64) | 1.2789 | 1.2807 (1.2710 to 1.2895) |

