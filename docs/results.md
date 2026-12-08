# Results

What the trained arms showed, with the conclusions drawn from them. [findings.md](findings.md) covers what was measured before any training.

Everything is tested on October 2026 games. Every arm was run on the 5M model and the main arms on the 79M model as well. The first two sections put the two models side by side; the sections after them are for the 5M model unless they say otherwise. Only weights used for the value are trained, and the policy is bit-identical to the released one in every arm (checked on each checkpoint), except the `all-*` arms.

The tables between `generated` markers are rebuilt from the stored results by `python scripts/main_arms.py both` (the two tables of arms) and `python scripts/breakdowns.py` (the appendix), and `tests/test_report.py` checks that they still come out the same. Their inputs are in `data/report/`, a slim copy of each arm's values on the test positions (`scripts/export_report.py`), so this works from a fresh clone. The other tables were typed in from earlier runs of the same measurements.

## What the larger model buys

The extra weights of the 79M model show up at one evaluation, in the trained heads and in accuracy. With a tree the two models are equally steady, and about a third of the accuracy gap closes.

**Stability.** The 79M heads trained towards the tree are clearly steadier than the 5M ones; the trees are level.

| Arm | Inference cost per position | One-move step width, 5M / 79M | Change per move sd, 5M / 79M | Correlation of successive changes, 5M / 79M |
| --- | --- | --- | --- | --- |
| `released` | 1 | 15.3 / 16.1 | 8.7 / 8.0 | −0.65 / −0.60 |
| `head-tree` | 1 | 11.2 / 9.8 | 6.5 / 5.8 | −0.40 / −0.29 |
| `all-tree` | 1 | 11.6 / 9.4 | 6.4 / 5.8 | −0.40 / −0.28 |
| `history1-tree` | 1 ‡ | 7.9 / 7.2 | 4.9 / 4.8 | −0.08 / −0.07 |
| `tree-8` | about 8 | 4.3 / 3.8 | 4.7 / 4.9 | −0.04 / −0.03 |
| `tree-15` | about 15 | 3.0 / 3.1 | 4.7 / 4.8 | −0.05 / −0.04 |
| `tree-370` | about 370 | | 4.8 / 4.7 | −0.09 / −0.05 |

- **Trained heads at one evaluation:** 79M is 1.4 to 2.2 points narrower on the one-move step and 0.6 to 0.7 lower on the change per move.
- **Trees:** the two models differ by half a point at most, in either direction. Over the move played both settle at an sd of about 4.7 to 4.8 with a correlation near zero, which looks like a floor set by the real news in each move.
- **The released value is the exception:** 79M is no steadier than 5M on the one-move step (16.1 against 15.3). Its extra weights only become stability once the head is trained towards the tree.

**Accuracy.** The value's typical error against game results, in points, on the 10,000 positions of the main run:

| | Inference cost per position | 5M | 79M | 79M ahead by |
| --- | --- | --- | --- | --- |
| `released` | 1 | 44.46 | 44.15 | 0.31 |
| `tree-8` | about 8 | 44.03 | 43.81 | 0.22 |
| `tree-370` | about 370 | 43.90 | 43.71 | 0.19 |

- **The gap narrows with a tree but stays.** These are each model's baseline plus its change from the tables below; no interval was computed for the difference between the models.
- **The policy does not depend on any of this:** 79M is 1.4 points of top-1 ahead (56.60% against 55.17%), whatever the value does.

A reading that fits both: the tree averages away the value head's noise from one position to the next, which is where the small model is worse, but it cannot add knowledge the model lacks, which is what the remaining accuracy gap and the policy gap are.

## Stability and accuracy versus inference cost

![Value stability and value accuracy versus inference cost, 5M and 79M](cost-vs-step.png)

Each curve is a tree at about 2 to 75 evaluations per position, starting at one evaluation from the value it uses at its nodes: Tree Value, the tree of released predictions, is the tree of the released model (`tree-<n>`); Stable Value, the tree of smoothed predictions, is the tree with the history head at its nodes (`tree-<n>+history1`, starting from `history1-tree`): each value there reads the released value of the position and of the one before it, which removes the lean towards the player to move and averages away much of each position's own noise. "Distilled model" is `all-tree`. ‡ marks the curve whose value depends on the previous position. Lower is better in every row. The middle row is the standard deviation of the change in value over the move played, on 60 whole games; its axis starts at 4 points, near the floor every tree reaches. The accuracy error is the typical error of the value against game results (the root of the mean squared error, in points), on the 10,000 positions of the tree runs. The one-evaluation points are scored on 160,000 positions: their change from the released model is drawn on top of the released model's error on the 10,000. The 95% intervals of the changes, about ±0.1 points for the trees and ±0.02 for the one-evaluation arms, are in the tables below: the two trees' accuracy cannot be told apart at any size. The 79M plain tree has no stability point at about 38 evaluations, so its line runs straight from 15 to 75. Drawn by `python scripts/plot_cost_vs_step.py` from the tables below.

- **The distilled model buys about as much as a tree of 2 evaluations.** `all-tree` (every weight trained towards the tree, drawn as "distilled model") is at 11.6 points on 5M and 9.4 on 79M; the plain tree is at 9.0 to 9.6 with 2 evaluations. `head-tree`, the value head alone trained the same way, is within 0.4 points of it and is left out of the figure.
- **The history head is worth about a doubling of the tree up to 8 evaluations.** At one evaluation it is at 7.2 to 7.9 points, and with 4 evaluations its tree is at 4.3 to 4.5, against 3.8 to 4.3 for the plain tree with 8.
- **From about 15 evaluations on, the two curves meet** and keep narrowing together, to 1.5 to 1.9 at about 75.
- **Over the move played, the history head reaches the floor at one evaluation.** The standard deviation of the change per move settles at about 4.7 to 4.8 points, which looks like the real news in each move; the plain tree gets there at 4 to 8 evaluations, the trees with history are there from the start.
- **The all-weights model adds nothing under a tree:** the same tree with the history head on `all-tree` (`tree-<n>+history1-on-all-tree`, in the tables below) lies on Stable Value in stability and in accuracy, so it is left out of the figure.
- **Accuracy comes from evaluations, not from history.** Both trees gain the same at each size, about half a point on 5M and 0.4 on 79M at about 75 evaluations, while every one-evaluation arm gains about 0.05. The history head makes the tree steadier and leaves its accuracy where it was.

### What an evaluation costs in time

"Inference cost" counts model evaluations, but an evaluation of the 79M model is far dearer than one of the 5M model, and a tree has work of its own besides the model. Measured on a laptop CPU (Apple silicon, 4 threads, PyTorch, 128 positions from the June 2024 sample, the deep value's own code in `maia3-deep-value`):

| Value | Inference cost per position | ms per position, one at a time | ms per position, in batches of 32 | One-move step width (points) | Typical error (points) | Policy top-1 |
|---|---|---|---|---|---|---|
| 79M, one evaluation (`released`) | 1 | 21.6 | 9.1 | 16.1 | 44.15 | 56.60% |
| 79M, one evaluation with history (`history1-tree`) | 1 ‡ | about 21.6 | about 9.1 | 7.2 | 44.11 | 56.60% |
| 5M, one evaluation (`released`) | 1 | 4.0 | 1.5 | 15.3 | 44.46 | 55.17% |
| 5M `tree-2` | 1.8 | 7.1 | 3.2 | 9.0 | 44.22 | 55.17% |
| 5M `tree-4` | 3.9 | 14.1 | 6.5 | 5.8 | 44.10 | 55.17% |
| 5M `tree-8` | 7.5 | 25.1 | 13.9 | 4.3 | 44.03 | 55.17% |

The history head's own 707 weights cost nothing next to the model, so its times are the model's. The typical errors are read as the figure draws them: the released model's error on the 10,000 positions of the tree runs (the same positions for both models), plus each arm's change from it. Policy top-1 is how often the policy's first choice is the move played, on 160,000 positions. A tree does not change the policy: it reads the model's policy at the position, so it has the model's top-1. The history head leaves the policy untouched.

- **The 5M tree of about 4 evaluations matches the 79M model's accuracy and is cheaper.** Its typical error is 44.10 against 44.15 (within the intervals of each other) and its one-move step 5.8 against 16.1, in about two thirds of the time (14.1 against 21.6 ms, 6.5 against 9.1 batched).
- **The saving is much smaller than the arithmetic.** The 79M body has 16 times the weights of the 5M body, so four 5M evaluations are about a quarter of one 79M evaluation in arithmetic, but only about two thirds of it in time. A model this small is dominated by everything around it: generating moves, encoding boards, and one pass through the model per level of the tree, two to three in a row, each smaller than a batch of positions would be.
- **At about 8 evaluations the 5M tree costs as much as the 79M model** (25.1 against 21.6 ms one at a time) and is steadier and more accurate than it.
- **The 79M model with the history head is the one-evaluation rival:** about as steady and as accurate as the 5M `tree-4` (7.2 against 5.8 on the step, 44.11 against 44.10) for about 1.5 times its time, and with the 79M policy, 1.4 points better on top-1. If the policy matters as well as the value, that tips it towards 79M.
- **The weights take 21 MB against 316 MB** (float32), which matters on a small device.
- These are CPU times on one machine. On a GPU the small model is even more bound by the work around it, so the tree's advantage may shrink; measure there before relying on it.

## The main arms on the 5M and the 79M model

<!-- models-table:start (generated by python scripts/main_arms.py both; do not edit) -->
<table>
<tr><th rowspan="2">Arm</th><th colspan="2">Weights trained</th><th rowspan="2">Inference cost per position</th><th colspan="2">One-move step width (points; ideal 0)</th><th colspan="2">Change per move, sd (points)</th><th colspan="2">Correlation of successive changes</th><th colspan="2">Value: change in typical error, points (95% interval)</th><th colspan="2">Policy: change in top-1, points (95% interval)</th></tr>
<tr><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th></tr>
<tr><td><code>released</code> (baseline)</td><td>0</td><td>0</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.53)">15.3</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">16.1</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">8.7</td><td style="background-color: hsla(0, 75%, 45%, 0.40)">8.0</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.65</td><td style="background-color: hsla(0, 75%, 45%, 0.51)">−0.60</td><td>0 (baseline 44.40; 44.46†)</td><td>0 (baseline 44.07; 44.15†)</td><td>0 (baseline 55.17%)</td><td>0 (baseline 56.60%)</td></tr>
<tr><td><code>head-tree</code></td><td>66,563</td><td>1,052,675</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.19)">11.2</td><td style="background-color: hsla(0, 75%, 45%, 0.08)">9.8</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">6.5</td><td style="background-color: hsla(130, 75%, 45%, 0.23)">5.8</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">−0.40</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.29</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.05 to −0.02)</td><td>0</td><td>0</td></tr>
<tr><td><code>all-tree</code></td><td>5,230,084</td><td>78,899,716</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.22)">11.6</td><td style="background-color: hsla(0, 75%, 45%, 0.04)">9.4</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">6.4</td><td style="background-color: hsla(130, 75%, 45%, 0.23)">5.8</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">−0.40</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.28</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>all-tree-w0.1</code></td><td>5,230,084</td><td>78,899,716</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.26)">12.0</td><td style="background-color: hsla(0, 75%, 45%, 0.11)">10.2</td><td>6.6</td><td style="background-color: hsla(130, 75%, 45%, 0.20)">5.9</td><td style="background-color: hsla(0, 75%, 45%, 0.18)">−0.42</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.30</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.11 (−0.21 to −0.01)</td><td>+0.03 (−0.07 to +0.11)</td></tr>
<tr><td><code>history1-tree</code></td><td>707</td><td>707</td><td>1 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">7.9</td><td style="background-color: hsla(130, 75%, 45%, 0.14)">7.2</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.9</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.08</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">−0.07</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.05)</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.03)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-2+history1</code></td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">5.7</td><td style="background-color: hsla(130, 75%, 45%, 0.26)">5.8</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">5.0</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.28)">−0.26† (−0.34 to −0.18)</td><td style="background-color: hsla(130, 75%, 45%, 0.21)">−0.20† (−0.28 to −0.12)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-4+history1</code></td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.38)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.39)">−0.36† (−0.46 to −0.26)</td><td style="background-color: hsla(130, 75%, 45%, 0.33)">−0.31† (−0.40 to −0.22)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-8+history1</code></td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">3.5</td><td style="background-color: hsla(130, 75%, 45%, 0.48)">3.1</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.42† (−0.53 to −0.32)</td><td style="background-color: hsla(130, 75%, 45%, 0.35)">−0.33† (−0.44 to −0.23)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-8</code></td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8</td><td style="background-color: hsla(130, 75%, 45%, 0.38)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.42)">3.8</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.9</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">−0.03</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">−0.43† (−0.54 to −0.32)</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">−0.34† (−0.45 to −0.24)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-370</code></td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 372 (5M), about 390 (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.9 (tree at eps 0.01)</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">1.7 (tree at eps 0.01)</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.09</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.56† (−0.70 to −0.42)</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">−0.44† (−0.56 to −0.32)</td><td>0</td><td>0</td></tr>
</table>
<!-- models-table:end -->

The same arms on the two models, each trained and measured with its own model's tree. Colours share one scale per measure across the two models: stability runs from green (steadiest) to red, accuracy is green for better than `released` and red for worse where the 95% interval is clear of zero, and cost is redder the more evaluations it takes.

- **‡** Amortised over a game followed move by move; the value depends on the previous position.
- **†** Scored on 10,000 positions instead of 160,000.
- **Samples:** one-move step on 299 positions, change per move on 60 whole games, policy on 160,000 positions.
- **Training positions:** 623,144 for every trained 79M arm; for 5M, 100,001 for `head-tree` and 300,001 for the others. All are labelled by the model's own tree of about 15 evaluations (about 17 for 79M), validation games included. The 5M `all-tree` saw its positions 4 times, the 79M one once.
- **`tree-370`'s one-move step** was measured on the tree at eps 0.01 (about 75 evaluations for 5M), not on the full tree.

What the comparison shows:

- **The 79M model repeats the 5M result.** The arms come in the same order on every measure, and the conclusions of the summary below hold for both.
- **79M is the better model, and at least as steady once trained or given a tree.** It is 0.33 points closer on the value and 1.4 points higher on policy top-1 as released. Its released value is no steadier (one-move step 16.1 against 15.3), but its trained heads are (9.8 against 11.2 for `head-tree`).
- **Training every weight of 79M buys nothing over its value head alone**: 9.4 against 9.8 on the one-move step, the same over the move played, and no measurable change in the policy.
- **A head that reads the position alone still stops well short of the tree.** On 79M it removes about half of the zig-zag (correlation −0.60 to −0.29), on 5M about a third.
- **The history head matches the tree over the move played at one evaluation on both models** (sd 4.8 and correlation −0.07 on 79M).
- **About 8 evaluations give the full tree's stability over the move played on both models**, with three quarters of its accuracy gain. The gain itself is smaller on 79M (0.44 points against 0.56), whose one-evaluation value is already closer to the tree's.
- **The weight of the value loss does not matter here.** With weight 0.1 (the paper's) instead of 1, the all-weights model has the same value accuracy on both models and is no steadier: one-move step 12.0 against 11.6 on 5M and 10.2 against 9.4 on 79M, differences this sample cannot separate from noise (no interval was computed for them). The smaller weight does not spare the policy either: on 5M top-1 is −0.11 (−0.21 to −0.01) against −0.09 (−0.19 to +0.01) with weight 1.

### Every arm on the two models

Every arm that was run, with the same columns and colours as above plus what is trained. A blank 79M cell means the arm was run on 5M only.

A name reads: what is trained, then what it is trained towards. `tree-<n>` is the deep value at about n model evaluations per position (`tree-370` is the full tree, eps 0.002). As a target, `-tree` means the labels of `tree-15` (eps 0.05) of the released model and `-results` how the game ended. A suffix such as `-300k` gives the training positions when they differ from the arm's usual number. `a+b` means used together, `a-on-b` means trained on top of.

Training positions on 5M, all from September 2026 except for `offset`: 623,144 for `head-results`; 100,001 for the other `head-*` arms and the `squares-*` and `tower*` arms; 300,001 for the `all-*` and `history*` arms; 11,000 October positions for `offset`. On 79M, 623,144 for every trained arm.

<!-- models-all:start (generated by python scripts/main_arms.py both; do not edit) -->
<table>
<tr><th rowspan="2">Arm</th><th rowspan="2">Description</th><th colspan="2">Weights trained</th><th rowspan="2">Inference cost per position</th><th colspan="2">One-move step width (points; ideal 0)</th><th colspan="2">Change per move, sd (points)</th><th colspan="2">Correlation of successive changes</th><th colspan="2">Value: change in typical error, points (95% interval)</th><th colspan="2">Policy: change in top-1, points (95% interval)</th></tr>
<tr><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th><th>5M</th><th>79M</th></tr>
<tr><td><code>released</code> (baseline)</td><td>model as released</td><td>0</td><td>0</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.53)">15.3</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">16.1</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">8.7</td><td style="background-color: hsla(0, 75%, 45%, 0.40)">8.0</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.65</td><td style="background-color: hsla(0, 75%, 45%, 0.51)">−0.60</td><td>0 (baseline 44.40; 44.46†)</td><td>0 (baseline 44.07; 44.15†)</td><td>0 (baseline 55.17%)</td><td>0 (baseline 56.60%)</td></tr>
<tr><td><code>offset</code></td><td>offset by piece count on the released value, trained towards results</td><td>3</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.38)">13.4</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.21)">7.3</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.30)">−0.49</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.02)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-results</code></td><td>value head, trained towards results</td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.38)">13.4</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.27)">7.5</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.23)">−0.45</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.05 to −0.02)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-results-100k</code></td><td>value head, trained towards results</td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.46)">14.4</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.24)">7.4</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.21)">−0.44</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-tree</code></td><td>value head, trained towards tree labels</td><td>66,563</td><td>1,052,675</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.20)">11.2</td><td style="background-color: hsla(0, 75%, 45%, 0.08)">9.8</td><td style="background-color: hsla(130, 75%, 45%, 0.01)">6.5</td><td style="background-color: hsla(130, 75%, 45%, 0.21)">5.8</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">−0.40</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.29</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.05 to −0.02)</td><td>0</td><td>0</td></tr>
<tr><td><code>head-tree-300k</code></td><td>value head, trained towards tree labels</td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.18)">11.0</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.07)">6.3</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.12)">−0.39</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-tree-20k</code></td><td>value head, trained towards tree labels</td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.25)">11.8</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.01)">6.6</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.18)">−0.42</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.02)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-tree370-20k</code></td><td>value head, trained towards labels of <code>tree-370</code></td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.25)">11.8</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.01)">6.5</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.19)">−0.43</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>head-mix</code></td><td>value head, trained towards half tree labels, half results</td><td>66,563</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.26)">12.0</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.15)">7.1</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.25)">−0.46</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.03)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>squares-tree</code></td><td>added path that reads all 64 squares, trained towards tree labels</td><td>270,883</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.28)">12.2</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.01)">6.5</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.16)">−0.41</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>squares-tree-on-head-tree</code></td><td>same path, on top of <code>head-tree</code>, trained towards tree labels</td><td>270,883</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.17)">10.9</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.01)">6.5</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.14)">−0.40</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.03)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>tower2-tree</code></td><td>copy of the last 2 blocks, for the value only, trained towards tree labels</td><td>1,482,627</td><td></td><td>1 (model 1.25 times the size)</td><td style="background-color: hsla(0, 75%, 45%, 0.23)">11.6</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">6.4</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.12)">−0.39</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.03)">−0.03 (−0.04 to −0.01)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>tower2-tree-300k</code></td><td>same, trained towards tree labels</td><td>1,482,627</td><td></td><td>1 (model 1.25 times the size)</td><td style="background-color: hsla(0, 75%, 45%, 0.18)">11.0</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.07)">6.8</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.18)">−0.42</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>tower4-tree</code></td><td>copy of the last 4 blocks, trained towards tree labels</td><td>2,635,523</td><td></td><td>1 (model 1.5 times the size)</td><td style="background-color: hsla(0, 75%, 45%, 0.24)">11.7</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.13)">7.0</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.30)">−0.49</td><td></td><td>+0.00 (−0.02 to +0.02)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>all-tree</code></td><td>every weight, policy loss kept, trained towards tree labels</td><td>5,230,084</td><td>78,899,716</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.23)">11.6</td><td style="background-color: hsla(0, 75%, 45%, 0.05)">9.4</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">6.4</td><td style="background-color: hsla(130, 75%, 45%, 0.21)">5.8</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">−0.40</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.28</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.03)</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>all-tree-w0.1</code></td><td>as <code>all-tree</code>, the value loss weighted 0.1 instead of 1, trained towards tree labels</td><td>5,230,084</td><td>78,899,716</td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.26)">12.0</td><td style="background-color: hsla(0, 75%, 45%, 0.12)">10.2</td><td style="background-color: hsla(0, 75%, 45%, 0.01)">6.6</td><td style="background-color: hsla(130, 75%, 45%, 0.18)">5.9</td><td style="background-color: hsla(0, 75%, 45%, 0.18)">−0.42</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.30</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.06 to −0.03)</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">−0.11 (−0.21 to −0.01)</td><td>+0.03 (−0.07 to +0.11)</td></tr>
<tr><td><code>all-results</code></td><td>every weight, policy loss kept, trained towards results</td><td>5,230,084</td><td></td><td>1</td><td style="background-color: hsla(0, 75%, 45%, 0.44)">14.1</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.35)">7.8</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.25)">−0.46</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.06 to −0.02)</td><td></td><td>−0.09 (−0.19 to +0.02)</td><td></td></tr>
<tr><td><code>history1-tree</code></td><td>small head on the released values of this position and the previous one, trained towards tree labels</td><td>707</td><td>707</td><td>1 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.07)">7.9</td><td style="background-color: hsla(130, 75%, 45%, 0.13)">7.2</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">4.9</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.08</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">−0.07</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.05)</td><td style="background-color: hsla(130, 75%, 45%, 0.04)">−0.04 (−0.05 to −0.03)</td><td>0</td><td>0</td></tr>
<tr><td><code>history1-results</code></td><td>same, trained towards results</td><td>707</td><td></td><td>1 ‡</td><td style="background-color: hsla(0, 75%, 45%, 0.02)">9.0</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.38)">5.2</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.25)">−0.19</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.09 to −0.06)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history8-tree</code></td><td>same with 8 plies earlier, trained towards tree labels</td><td>2,499</td><td></td><td>1 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.02)">8.6</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.43)">5.0</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.42)">−0.10</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history8-results</code></td><td>same with 8 plies earlier, trained towards results</td><td>2,499</td><td></td><td>1 ‡</td><td style="background-color: hsla(0, 75%, 45%, 0.10)">10.0</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.18)">5.9</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.21)">−0.21</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.09 to −0.06)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history8-features-tree</code></td><td>same with 8 plies, plus the 256 features the value head reads, trained towards tree labels</td><td>18,883</td><td></td><td>1 ‡</td><td style="background-color: hsla(0, 75%, 45%, 0.05)">9.4</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.38)">5.2</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.25)">−0.19</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history8-features-results</code></td><td>same with 8 plies, plus the 256 features the value head reads, trained towards results</td><td>18,883</td><td></td><td>1 ‡</td><td style="background-color: hsla(0, 75%, 45%, 0.28)">12.2</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.18)">7.2</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.19)">−0.43</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.04)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history8-features-mix</code></td><td>same with 8 plies, plus the 256 features the value head reads, trained towards half tree labels, half results</td><td>18,883</td><td></td><td>1 ‡</td><td style="background-color: hsla(0, 75%, 45%, 0.26)">12.0</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.10)">6.2</td><td></td><td>−0.33</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.07)">−0.07 (−0.08 to −0.05)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>history1-tree-on-all-tree</code></td><td>707-weight head, on top of <code>all-tree</code>, trained towards tree labels</td><td>707</td><td>707</td><td>1 ‡</td><td>8.7</td><td style="background-color: hsla(130, 75%, 45%, 0.08)">7.8</td><td style="background-color: hsla(130, 75%, 45%, 0.40)">5.1</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">5.0</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">−0.18</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">−0.13</td><td style="background-color: hsla(130, 75%, 45%, 0.06)">−0.06 (−0.08 to −0.04)</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.05 (−0.07 to −0.04)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>history1-tree-on-all-results</code></td><td>707-weight head, on top of <code>all-results</code>, trained towards tree labels</td><td>707</td><td></td><td>1 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.07)">7.9</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.38)">5.2</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.08</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.08)">−0.08 (−0.10 to −0.06)</td><td></td><td>−0.09 (−0.19 to +0.02)</td><td></td></tr>
<tr><td><code>tree-2</code></td><td>deep value tree at eps 0.5</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2</td><td style="background-color: hsla(0, 75%, 45%, 0.02)">9.0</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">9.6</td><td style="background-color: hsla(130, 75%, 45%, 0.10)">6.2</td><td style="background-color: hsla(130, 75%, 45%, 0.18)">5.9</td><td style="background-color: hsla(130, 75%, 45%, 0.05)">−0.30</td><td style="background-color: hsla(130, 75%, 45%, 0.21)">−0.21</td><td style="background-color: hsla(130, 75%, 45%, 0.25)">−0.24† (−0.32 to −0.15)</td><td style="background-color: hsla(130, 75%, 45%, 0.19)">−0.18† (−0.27 to −0.10)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-4</code></td><td>deep value tree at eps 0.2</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4</td><td style="background-color: hsla(130, 75%, 45%, 0.25)">5.8</td><td style="background-color: hsla(130, 75%, 45%, 0.28)">5.4</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">5.0</td><td style="background-color: hsla(130, 75%, 45%, 0.40)">5.1</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.09</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">−0.06</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">−0.36† (−0.46 to −0.25)</td><td style="background-color: hsla(130, 75%, 45%, 0.32)">−0.31† (−0.41 to −0.22)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-8</code></td><td>deep value tree at eps 0.1</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.41)">3.8</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">4.9</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">−0.03</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">−0.43† (−0.54 to −0.32)</td><td style="background-color: hsla(130, 75%, 45%, 0.35)">−0.34† (−0.45 to −0.24)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-15</code></td><td>deep value tree at eps 0.05</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.27)">about 15 (5M), about 16 (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.48)">3.0</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">3.1</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.50)">−0.48† (−0.60 to −0.35)</td><td style="background-color: hsla(130, 75%, 45%, 0.39)">−0.38† (−0.49 to −0.28)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-38</code></td><td>deep value tree at eps 0.02</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.37)">about 38 (5M), about 39 (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">2.4</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">−0.07</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.51† (−0.64 to −0.38)</td><td style="background-color: hsla(130, 75%, 45%, 0.41)">−0.40† (−0.52 to −0.30)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-75</code></td><td>deep value tree at eps 0.01</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.43)">about 75 (5M), about 79 (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">1.9</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.7</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.08</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">−0.54† (−0.67 to −0.40)</td><td style="background-color: hsla(130, 75%, 45%, 0.42)">−0.41† (−0.53 to −0.30)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-149</code></td><td>deep value tree at eps 0.005</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.50)">about 149</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">1.5</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.09</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">−0.55† (−0.68 to −0.41)</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">−0.43† (−0.55 to −0.32)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-370</code></td><td>deep value tree at eps 0.002</td><td>0</td><td>0</td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 372 (5M), about 390 (79M)</td><td></td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.09</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">−0.56† (−0.70 to −0.42)</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">−0.44† (−0.56 to −0.32)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-370-of-head-results</code></td><td>deep value tree at eps 0.002, with <code>head-results</code> at every node</td><td>66,563</td><td></td><td style="background-color: hsla(0, 75%, 45%, 0.60)">about 372</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">1.9 (at about 75)</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.42)">−0.10</td><td></td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.58† (−0.72 to −0.43)</td><td></td><td>0</td><td></td></tr>
<tr><td><code>tree-2+history1</code></td><td>deep value tree at eps 0.5, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.25)">5.7</td><td style="background-color: hsla(130, 75%, 45%, 0.25)">5.8</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">5.0</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">−0.26† (−0.34 to −0.18)</td><td style="background-color: hsla(130, 75%, 45%, 0.21)">−0.20† (−0.28 to −0.12)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-4+history1</code></td><td>deep value tree at eps 0.2, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">4.3</td><td style="background-color: hsla(130, 75%, 45%, 0.35)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.37)">−0.36† (−0.46 to −0.26)</td><td style="background-color: hsla(130, 75%, 45%, 0.32)">−0.31† (−0.40 to −0.22)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-8+history1</code></td><td>deep value tree at eps 0.1, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">3.5</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">3.1</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.43)">−0.42† (−0.53 to −0.32)</td><td style="background-color: hsla(130, 75%, 45%, 0.34)">−0.33† (−0.44 to −0.23)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-15+history1</code></td><td>deep value tree at eps 0.05, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.27)">about 15 ‡ (5M), about 16 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">2.6</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">2.6</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">4.6</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">−0.02</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">−0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">−0.47† (−0.59 to −0.36)</td><td style="background-color: hsla(130, 75%, 45%, 0.38)">−0.37† (−0.47 to −0.26)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-38+history1</code></td><td>deep value tree at eps 0.02, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.37)">about 38 ‡ (5M), about 39 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.55)">2.1</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.7</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">−0.03</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">−0.50† (−0.62 to −0.37)</td><td style="background-color: hsla(130, 75%, 45%, 0.40)">−0.39† (−0.50 to −0.28)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-75+history1</code></td><td>deep value tree at eps 0.01, with <code>history1-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.43)">about 75 ‡ (5M), about 79 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.7</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">1.5</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.47)">−0.07</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.55)">−0.53† (−0.65 to −0.39)</td><td style="background-color: hsla(130, 75%, 45%, 0.41)">−0.40† (−0.52 to −0.29)</td><td>0</td><td>0</td></tr>
<tr><td><code>tree-2+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.5, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.07)">about 2 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">5.5</td><td style="background-color: hsla(130, 75%, 45%, 0.27)">5.5</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.38)">5.2</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">−0.08</td><td style="background-color: hsla(130, 75%, 45%, 0.24)">−0.23† (−0.32 to −0.15)</td><td style="background-color: hsla(130, 75%, 45%, 0.18)">−0.17† (−0.25 to −0.09)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>tree-4+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.2, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.14)">about 4 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.39)">4.0</td><td style="background-color: hsla(130, 75%, 45%, 0.40)">3.9</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">−0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.35)">−0.34† (−0.44 to −0.24)</td><td style="background-color: hsla(130, 75%, 45%, 0.29)">−0.28† (−0.39 to −0.19)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>tree-8+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.1, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.21)">about 8 ‡</td><td style="background-color: hsla(130, 75%, 45%, 0.46)">3.2</td><td style="background-color: hsla(130, 75%, 45%, 0.45)">3.3</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">4.4</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">+0.01</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">−0.00</td><td style="background-color: hsla(130, 75%, 45%, 0.44)">−0.43† (−0.53 to −0.31)</td><td style="background-color: hsla(130, 75%, 45%, 0.32)">−0.31† (−0.42 to −0.21)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>tree-15+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.05, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.27)">about 15 ‡ (5M), about 16 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.50)">2.7</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">2.4</td><td style="background-color: hsla(130, 75%, 45%, 0.57)">4.5</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">−0.02</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">−0.02</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">−0.47† (−0.58 to −0.35)</td><td style="background-color: hsla(130, 75%, 45%, 0.36)">−0.35† (−0.46 to −0.25)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>tree-38+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.02, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.37)">about 38 ‡ (5M), about 39 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.56)">2.0</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.8</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.51)">−0.05</td><td style="background-color: hsla(130, 75%, 45%, 0.54)">−0.03</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">−0.50† (−0.63 to −0.37)</td><td style="background-color: hsla(130, 75%, 45%, 0.39)">−0.38† (−0.49 to −0.26)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
<tr><td><code>tree-75+history1-on-all-tree</code></td><td>deep value tree of <code>all-tree</code> at eps 0.01, with <code>history1-tree-on-all-tree</code> at every node</td><td>707</td><td>707</td><td style="background-color: hsla(0, 75%, 45%, 0.43)">about 75 ‡ (5M), about 79 ‡ (79M)</td><td style="background-color: hsla(130, 75%, 45%, 0.58)">1.7</td><td style="background-color: hsla(130, 75%, 45%, 0.60)">1.5</td><td style="background-color: hsla(130, 75%, 45%, 0.52)">4.7</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">4.8</td><td style="background-color: hsla(130, 75%, 45%, 0.49)">−0.06</td><td style="background-color: hsla(130, 75%, 45%, 0.53)">−0.04</td><td style="background-color: hsla(130, 75%, 45%, 0.55)">−0.53† (−0.66 to −0.39)</td><td style="background-color: hsla(130, 75%, 45%, 0.39)">−0.38† (−0.50 to −0.27)</td><td>−0.09 (−0.19 to +0.01)</td><td>+0.01 (−0.09 to +0.09)</td></tr>
</table>
<!-- models-all:end -->

Files: `scripts/main_arms.py` (the two tables), `scripts/run_5m.sh` and `scripts/run_79m.sh` (the runs behind them), `colab/run_79m.ipynb` (the 79M labels and all-weights training). The five checks of `scripts/checks.py` passed for the 5M and the 79M pipeline and their head-only checkpoints.

## Summary

Stated for the 5M model, on which every arm was run; the 79M model repeats each point, as the tables above show.

- **The zig-zag is not fixed by any value that reads the position alone at one model evaluation.** Training the value head on game results reduces the lean (mover bias against results +1.4 to +0.6 points overall; gone from ply 60 on, unchanged before) but leaves most of the zig-zag. Training it towards the tree is steadier, but stops about a third of the way to the tree. Reading all 64 squares, retraining the last blocks for the value, three times the labels and training every weight all stop at the same place.
- **A history head fixes it at one evaluation.** `history1-tree` (707 weights reading the released value now and one ply earlier, model untouched) makes the change over the move played as steady as the full tree's. The price is a value that depends on how the position was reached.
- **A very small tree fixes it without that price.** About 8 evaluations (`tree-8`) give the full tree's stability over the move played and three quarters of its accuracy gain. With the history head at its nodes, about 2 evaluations are enough for the stability.
- **Accuracy is bought only with evaluations, and little of it.** The trained heads move the value's typical error by about a twentieth of a point, the full tree by about half a point.
- **The policy is untouched in every arm but the all-weights ones**, where it loses about 0.1 point of top-1 on 5M and shows no measurable change on 79M.

### The main arms by inference cost

The 5M columns of [the first table](#the-main-arms-on-the-5m-and-the-79m-model), read by inference cost. The arms with `history1` in their name give a value that depends on how the position was reached; the others do not.

- **At 1 evaluation** `history1-tree` halves the one-move step (7.9 points against 15.3). `head-tree` and `all-tree` take off about a quarter, and training every weight does no better than training the head.
- **At about 2 evaluations** `tree-2+history1` is at 5.7 points and has about half of the full tree's accuracy gain.
- **At about 8 evaluations** the plain tree is at 4.3 points, with three quarters of the full tree's accuracy gain, and its value does not depend on the path.
- **Accuracy changes are small everywhere**: half a point of typical error at most, against a baseline of 44 points.

‡ Amortised over a game followed move by move, where the previous position's released value is already in hand. For a single position on its own, add one evaluation for the position before it (eight for the `history8` arms). A position with no known previous one is handled by a flag in the head but was not measured.

### The three measures in the tables

The three measures, all on October 2026 games:

- **Value stability** is the one-move step: the value after the move, averaged over the legal moves with the policy as weights, minus the value before. A consistent value gives 0 at every position; the column is the width from the 10th to the 90th percentile over 299 positions. For the `history*` arms and the trees with history, part of the width is the real news in the last move played, so they are not strictly comparable with the rest.
- **Value accuracy** is the typical error of the value against how the game ended (win 100, draw 50, loss 0): the root of the mean squared error, in points, as a change from `released` (negative is better). `released` is typically 44.40 points off, because one game's result is mostly chance: a value that is exactly right about a 60% position is still 40 or 60 points from the result. So every change is small: the full tree improves it by about half a point and the trained heads by a twentieth of a point. One-evaluation arms are scored on 160,000 positions of 20,000 games; rows marked † on the 10,000 positions of the main run, where `released` is at 44.46 and no one-evaluation arm shows a clear change. The sections below give the same thing as MSE ×1000 (197.11 and 197.70 for `released`); the intervals here are those intervals converted.
- **Policy accuracy** is how often the policy's first choice is the move played, on the same 160,000 positions, as a change from `released` in percentage points (positive is better). `released` is at 55.17%. Every arm but the `all-*` ones uses the released policy bit for bit, so its change is exactly 0; a history head on an `all-*` model has that model's policy.

### How the accuracy columns were computed

How the two accuracy columns were computed, and what to keep in mind:

- **Two samples.** One-evaluation arms are scored on 160,000 positions; the † rows on 10,000. A † figure and a plain one are not on the same footing: on the 10,000 positions `head-tree` is at 0.00 and `history1-tree` at −0.01 points, where the larger sample has them at −0.04 and −0.06.
- **Typical error is the root of the mean squared error.** The measure itself is the MSE the rest of this document reports (×1000); the table shows 100·(√(MSE of the arm) − √(MSE of `released`)).
- **The value intervals are converted, not resampled.** Each end of the MSE interval was turned into points with `released` held at its sample MSE. A fresh resampling of the typical error would differ little at two decimals, but these are not that.
- **The value's accuracy is not a hit rate.** How often the value's most likely outcome matches the result would sit closer to the policy's top-1, but it ignores how confident the value is, and `offset` has no win, draw and loss to take a most likely outcome from.
- **The policy's change is exactly 0 where the weights it uses are untouched**, which was checked on each checkpoint, so those cells have no interval. The two `all-*` intervals come from resampling games.
- **The stability column has no interval**: the one-move step width was not resampled. It rests on 299 positions.
- **Cell colours** show in the VS Code preview, not on GitHub. Their scales are described under the first table.

## How stability is measured

- **One-move step (the measure to lead with).** The value after the move, averaged over the legal moves with the policy as weights, minus the value before it. A consistent value gives 0 at every board state, so all of its spread is the model's. It is reported as the 10th percentile, median and 90th percentile, and the width between the outer two.
- **Change over the move played.** Its sd and the share of changes of 5 points or more mix real news (the move was better or worse than expected) with model error. The correlation of successive changes separates them on average: 0 is ideal, negative means a change tends to be undone by the next.
- **Lean and zig-zag are different things.** The lean is a bias with a fixed direction: the head over-rates whoever is to move. It causes zig-zag, but zig-zag also comes from error that differs from one board state to the next and averages to no lean. Removing the lean removed about a third of the zig-zag.

The sections from here on go through the 5M experiments in the order they were run. The breakdowns by game stage that they quote are in the [appendix](#appendix-the-5m-arms-by-game-stage).

## Position-only arms at one evaluation, on every stability measure

The arms of the next three sections next to the two full trees. None comes near the tree, and nothing larger beats `head-tree`.

| Arm | Inference cost per position | One-move step, width 10th to 90th (points) | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 15.3 | 37% | 8.7 | −0.65 | |
| `offset` | 1 | 13.4 | 33% | 7.3 | −0.49 | −0.30 (−0.39 to −0.22) |
| `head-results` | 1 | 13.4 | 33% | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| `head-tree` | 1 | 11.2 | 26% | 6.5 | −0.40 | −0.36 (−0.49 to −0.22) |
| `head-tree-300k` | 1 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `squares-tree` | 1 | 12.2 | 26% | 6.5 | −0.41 | −0.43 (−0.55 to −0.30) |
| `tower2-tree` | 1 | 11.6 | 24% | 6.4 | −0.39 | −0.23 (−0.38 to −0.07) |
| `tower2-tree-300k` | 1 | 11.0 | 24% | 6.8 | −0.42 | −0.44 (−0.60 to −0.25) |
| `tower4-tree` | 1 | 11.7 | 34% | 7.0 | −0.49 | +0.01 (−0.18 to +0.19) |
| `tree-370` | about 370 | 1.9 | 0% | 4.8 | −0.09 | −4.96 (−6.15 to −3.71), main run |
| `tree-370-of-head-results` | about 370 | 1.9 | 0% | 4.8 | −0.10 | −5.11 (−6.38 to −3.80), main run |

The one-move step is on 299 board states, the two change-per-move columns on 60 whole games, and MSE on 160,000 board states of 20,000 games (10,000 board states of the main run for the tree arms). The one-move step of the tree arms is measured at about 75 evaluations.

## Training the head on game results (`head-results`)

- **The lean is gone from ply 60 on, and unchanged before.** Mover bias against game results from ply 60 on falls from +4.1 to +0.4 points (nobody short of time) and to −0.4 (late). Before ply 60 it stays where it was (+0.9 to +0.8), so over all board states it goes from +1.4 to +0.6, and the median one-move step from −2.4 to −1.4. The risk in findings section 4, that a fine-tune reproduces the lean, did not happen.
- **Most of the zig-zag stays.** The correlation of successive changes goes from −0.65 to −0.45. From ply 60 on the one-move step is re-centred (median −8.5 to −1.0) but hardly narrower (17.7 to 15.2 points wide, on 1,844 board states). Before ply 60 nothing changes.
- **It is no better than three numbers.** The piece-count offset (`offset`) lands in the same place on every stability measure.
- **Accuracy is about the same**, slightly better overall. The gain is in late positions (cross-entropy −0.043 after a player was under 30 seconds). Before ply 60 it is very slightly worse (MSE ×1000 +0.17).
- **The deep value does not care which head is at its leaves.** `tree-370-of-head-results` against `tree-370`: MSE ×1000 −0.15 (−0.40 to +0.11).
- **Training without late positions gave nothing**: that variant never beat the released head on validation.
- **Training positions must come from the whole game.** A first head trained from ply 8 on was badly wrong on plies 0 to 7 (mover drop −6.6 there).

## Training the head towards the deep value (`head-tree`)

- **Distillation is steadier than training on results, on the same board states.** Against the control trained on game results with the same 100,001 board states (`head-results-100k`): step width 11.2 against 14.4, steps of 5 points or more 26% against 34%, sd of the change per move 6.5 against 7.4.
- **It is not more accurate.** MSE is about equal (−0.36 against −0.25, intervals overlap) and cross-entropy is worse (−0.0016 against −0.0041). Late positions are the weak spot: after a player was under 30 seconds, `head-tree` under-rates the mover by 1.5 points.
- **Two things differ between the targets, and this experiment does not separate them.** The deep value is a soft target with little noise, where a game result is one draw of a noisy outcome; and it carries what the tree saw by looking ahead.
- **The head cannot fit the tree.** Its mean distance from the small tree's value falls from 4.7 to 3.7 points and stops, on training positions (3.6) as on held-out ones. This is not overfitting and not a shortage of data.
- **Tree size does not matter.** On the same 20,001 board states, targets from the full tree (366 evaluations) and from the small tree (15 evaluations) give the same step width (11.8) and the same accuracy.
- **Label count barely matters.** Five times as many labels moves the width from 11.8 to 11.2.
- **Mixing in game results gives back most of the stability gain.** With half the loss on the result the width is 12.0 and the correlation −0.46, for a cross-entropy as good as `head-results`'s (−0.0047).

Together these suggested the limit is what the head reads, not what it is trained on. The next section tested that and it is wrong.

## Giving the value more to read (`squares-tree`, `tower2-tree`, `tower4-tree`), and more labels

The tower arms were added when `squares-tree` showed nothing.

- **`squares-tree`, a path that reads all 64 squares** (270,883 new weights, added to the released head's logits, starting at zero). Trained towards the small tree it ends level with `head-tree` on every measure.
- **`tower2-tree` and `tower4-tree`, a value tower.** A copy of the last k transformer blocks and the value head, all trained, used for the value only; the policy still runs through the released blocks. This is the most a one-evaluation value can change without touching the policy: 1.5 million weights for k = 2, 2.6 million for k = 4. One forward pass costs about k/8 more.
- **Every architecture stops at the same distance from the tree.** Mean distance from the small tree's value on held-out September board states, starting at 4.72 points:

  | Arm | Weights trained | Held-out positions | Training positions |
  | --- | --- | --- | --- |
  | `head-tree` | 66,563 | 3.68 | 3.60 |
  | `squares-tree` | 270,883 | 3.78 | 3.65 |
  | `squares-tree-drop` (dropout 0.3) | 270,883 | 3.74 | 3.69 |
  | `squares-tree-on-head-tree` | 270,883 | 3.67 | 3.57 |
  | `tower2-tree` | 1,482,627 | 3.80 | 3.46 |
  | `tower4-tree` | 2,635,523 | 3.91 | 2.99 |

- **The larger arms overfit instead of improving.** The towers keep fitting their training positions (down to 2.6 points for k = 4) while the held-out distance stays at 3.8 to 3.9. `tower4-tree` is worse than `head-tree` on the October measures and brings part of the lean back (mover drop +2.4).
- **More labels do not help.** With 300,001 labels (three times as many, on one common held-out set): the head 3.73, the two-block tower 3.67. The October measures are unchanged (step width 11.0 for both).
- **The squares path on game results or a mix does not help either**: it stops after one or two epochs, further from the tree (4.2 and 4.0 points) than the plain head.
- **So the mean over squares is not the limit**, which corrects the reading at the end of the section before. About one point of the 4.7 between head and tree can be learned by anything; the remaining 3.7 was not learned by any of these from 300,000 examples.

## What the remaining gap is

- **It has no direction and grows with tactics.** With `head-tree`'s head on 30,000 labelled board states (`analysis/residual_by_situation.py`), the mean of deep minus head is about 0 in every group, and the mean distance is 2.9 points in quiet positions (58% of board states), 5.0 after a capture with material to win back, and 5.5 in check. A linear fit on those facts (check, capture, material) explains 0.0% of it. It is error specific to the position, which is what one step of looking ahead resolves.
- **A model 15 times larger has the same gap.** On the 10,000 main-run board states, mean distance in points:

  | Pair | Distance |
  | --- | --- |
  | 5M head to 5M deep value | 4.67 |
  | 79M head to 79M deep value | 4.07 |
  | 79M head to 5M deep value | 4.15 |
  | 5M deep value to 79M deep value | 2.06 |
  | 5M head to 79M head | 3.88 |

  The two trees agree with each other twice as closely as either head agrees with its own tree. The heads' differences from their trees correlate at 0.64 between the two models (0.62 before ply 60, where there is little lean, and 0.62 after). Both sizes miss the same things in the same positions.
- **Reading.** A single evaluation, at 5M or 79M weights and trained on game results, does not compute what a short look ahead computes, and a few hundred thousand tree labels on top of a frozen or partly retrained body do not teach it. This does not prove that a whole model trained towards the tree on millions of positions could not, but nothing here points that way.

## How small can the tree be?

Stability on whole games and accuracy come from the stored plain-tree runs (`evals/tree-value/results`), which hold the value at every tree size; only the one-move step was run anew. All for the released 5M model.

| Arm | Inference cost per position | One-move step, width 10th to 90th | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) | Distance to the full tree (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 15.3 | 37% | 8.7 | −0.65 | | 4.67 |
| `head-tree` | 1 | 11.2 | 26% | 6.5 | −0.40 | +0.01 (−0.46 to +0.46) | 4.20 |
| `tree-2` (eps 0.5) | about 2 | 9.0 | 21% | 6.2 | −0.30 | −2.11 (−2.85 to −1.36) | 3.73 |
| `tree-4` (eps 0.2) | about 4 | 5.8 | 11% | 5.0 | −0.09 | −3.16 (−4.05 to −2.25) | 2.69 |
| `tree-8` (eps 0.1) | about 8 | 4.3 | 4% | 4.7 | −0.04 | −3.83 (−4.77 to −2.84) | 2.06 |
| `tree-15` (eps 0.05) | about 15 | 3.0 | 1% | 4.7 | −0.05 | −4.25 (−5.28 to −3.14) | 1.56 |
| `tree-38` (eps 0.02) | about 38 | 2.4 | 0% | 4.8 | −0.07 | −4.48 (−5.61 to −3.33) | 1.04 |
| `tree-75` (eps 0.01) | about 75 | 1.9 | 0% | 4.8 | −0.08 | −4.76 (−5.89 to −3.53) | 0.71 |
| `tree-370` (eps 0.002) | about 370 | | | 4.8 | −0.09 | −4.96 (−6.15 to −3.71) | 0 |

The one-move step is on 299 board states, the change per move on 60 whole games, MSE and distance on the 10,000 board states of the main run. Evaluation counts are means; the tree is larger in sharp positions.

- **Two evaluations already beat every trained head.** The smallest tree (the board state plus, on average, one reply) is steadier than `head-tree` on every measure and clearly more accurate, where no head moved accuracy at all on this set.
- **Four to eight evaluations give the full tree's stability over the move played.** From `tree-4` on, the correlation of successive changes is within the interval of the full tree's and the sd is the same.
- **The one-move step keeps narrowing with size**: 5.8 points at 4 evaluations, 4.3 at 8, 3.0 at 15, 1.9 at 75. Steps of 5 points or more are almost gone at 8 evaluations (4%).
- **Accuracy comes mostly early.** Eight evaluations give three quarters of the full tree's gain in MSE, fifteen give 85%.
- **One step ahead with every legal move is not the way**: it costs about 30 evaluations and is no steadier than the head (correlation −0.68), because it moves the lean to the other side (mover drop −4.0). The tree's gain comes from following the likely line a few plies, not from width.
- **This is what the heads could not learn.** `head-tree` is 4.2 points from the full tree on these board states and a 2-evaluation tree 3.7; the single reply carries more than 300,000 labels taught.

## A value that sees its own recent values (not a trained arm)

The idea: give the value its predictions at the last few board states of the game. `analysis/history_fit.py` tests the cheapest version on the 60 whole games: a linear fit of the full tree's value on the released head's value now and at the k board states before, fitted on five sixths of the games and scored on the rest.

| Estimate | Distance to the full tree | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results |
| --- | --- | --- | --- | --- | --- |
| `released` | 4.71 | 8.7 | −0.65 | 44% | 179.6 |
| Head, with an offset for the side to move | 4.40 | 7.1 | −0.50 | 37% | 179.6 |
| Head now and at the 1 board state before | 4.05 | 4.4 | −0.04 | 18% | 179.2 |
| Head now and at the 8 before | 4.04 | 4.5 | −0.06 | 19% | 179.2 |
| `tree-8` | 2.01 | 4.7 | −0.04 | 14% | 174.8 |
| `tree-370` | 0 | 4.8 | −0.09 | 14% | 173.3 |

- **One previous value is enough, and it removes the zig-zag over the move played.** The fit is about 0.7 of the value now plus 0.3 of the value one ply ago; values further back get no weight. The lean flips sign each ply, so the two cancel.
- **It does not make the value more accurate.** MSE against results is unchanged, and the distance to the tree falls only as far as the trained heads got (4.0). It hides the error from one ply to the next; it does not remove it.
- **The cost is that the value is no longer a function of the position.** The same position gets a different value depending on the move before, and real news (a blunder) shows only 70% at once. Its one-move step, 8.6 points wide on the 299 board states, is not comparable with the other rows: part of it is the news in the last move.
- **Reading.** As a display filter at one evaluation it is the cheapest fix found. As a way to make distillation work it is unlikely to help: the history carries the lean's sign, not what the tree sees by looking ahead. A network given the history was not trained; the linear fit is a floor for it, not a ceiling.

## The linear history fit applied to trees of each size

Every result is reported with its inference cost per position (model evaluations), so whoever uses the model can pick (a) the deep value, (b) one evaluation with the value's history, or (c) both. On the 60 whole games, with the history fit of the section above applied to each estimate:

| Option | Inference cost per position | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results | Depends on the path |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 8.7 | −0.65 | 44% | 179.6 | no |
| (b) Head with its value one ply before | 1 | 4.4 | −0.04 | 18% | 179.2 | yes |
| (a) `tree-2` | about 2 | 6.2 | −0.30 | 25% | 177.0 | no |
| (c) The same with history | about 2 | 4.7 | −0.02 | 18% | 177.2 | yes |
| (a) `tree-4` | about 4 | 5.0 | −0.09 | 17% | 175.5 | no |
| (c) The same with history | about 4 | 4.8 | −0.06 | 16% | 175.6 | yes |
| (a) `tree-8` | about 8 | 4.7 | −0.04 | 14% | 174.8 | no |
| (c) The same with history | about 8 | 4.8 | −0.07 | 15% | 174.9 | yes |
| (a) `tree-370` | about 370 | 4.8 | −0.09 | 14% | 173.3 | no |

- **History is worth having at 1 and 2 evaluations and adds nothing from 4 on**, where the tree is already steady.
- **Accuracy is bought only with evaluations.** History never changes MSE.
- The history rows are a linear fit on the October games themselves (cross-validated by game), not a trained model. The next section trains it properly.

## A trained history head (the `history*` arms), body frozen

Code: `finetune/history.py`, `scripts/train_history.py`.

The model is run once per board state. Its ordinary head gives the base value; a small history head corrects it from the base values at the board states before in the same game. It never reads its own corrected output, so errors cannot feed on themselves, and a caller only keeps the base outputs of the last plies. Trained on the 300,001 labelled September board states, tested on October. The policy is untouched.

| Arm | Reads | Trained towards | Weights trained | One-move step width | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | | | | 15.3 | 37% | 8.7 | −0.65 | |
| `head-tree-300k` | | tree | 66,563 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `history1-tree` | values, 1 ply back | tree | 707 | 7.9 | 14% | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| `history8-tree` | values, 8 plies back | tree | 2,499 | 8.6 | 15% | 5.0 | −0.10 | −0.61 (−0.74 to −0.48) |
| `history8-features-tree` | values, 8 plies, and the 256 features | tree | 18,883 | 9.4 | 18% | 5.2 | −0.19 | −0.60 (−0.74 to −0.45) |
| `history1-results` | values, 1 ply back | results | 707 | 9.0 | 18% | 5.2 | −0.19 | −0.68 (−0.79 to −0.57) |
| `history8-results` | values, 8 plies back | results | 2,499 | 10.0 | 21% | 5.9 | −0.21 | −0.70 (−0.83 to −0.57) |
| `history8-features-results` | values, 8 plies, features | results | 18,883 | 12.2 | 30% | 7.2 | −0.43 | −0.48 (−0.64 to −0.33) |
| `tree-370` (about 370 evaluations) | | | 0 | 1.9 | 0% | 4.8 | −0.09 | −4.96, main run |

All history arms cost one model evaluation per position. Their one-move step is not strictly comparable with the other rows: part of it is the real news in the last move played.

- **It holds out of sample.** The linear test was fitted on the test games; this is trained on September and tested on October. With one ply of history and 707 weights the change over the move played is as steady as the full tree's (sd 4.9 against 4.8, correlation −0.08 against −0.09).
- **The smallest head is the best.** More plies of history and the position's features each make it less steady; the features let it overfit what the history is there to cancel.
- **The tree is the better target here too.** On the same inputs, training towards the tree gives −0.08 where results give −0.19. Results give the better cross-entropy, mostly in late positions (−0.041 against −0.012).
- **Accuracy improves slightly but really**: MSE ×1000 −0.6 against the released head, about twice the gain of any position-only head, and a thirtieth of the 8-evaluation tree's gain on its own set.
- **It does not bring the value closer to the tree than the other heads**: 3.6 to 3.7 points on held-out board states, the same floor. It is steadier because consecutive errors cancel, not because each value is better.

## All weights trained (`all-tree`, `all-results`), and history on top

Code: `scripts/train_all.py`.

Every weight of the 5M model trains on the 300,001 labelled September board states: cross-entropy on the move played plus, with weight 1, the value loss (towards the tree in `all-tree`, towards the result in `all-results`). Learning rate 1e-5 for the body and 1e-4 for the value head, 4 passes. The value still reads the position only.

| Arm | Inference cost per position | What is trained | Trained towards | One-move step width | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from `released` (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | | | 15.3 | 8.7 | −0.65 | |
| `head-tree-300k` | 1 | value head | tree | 11.0 | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| `all-tree` | 1 | all weights | tree | 11.6 | 6.4 | −0.40 | −0.44 (−0.59 to −0.30) |
| `head-results` | 1 | value head | results | 13.4 | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| `all-results` | 1 | all weights | results | 14.1 | 7.8 | −0.46 | −0.38 (−0.55 to −0.20) |
| `history1-tree` | 1 | history head on the released model | tree | 7.9 | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| `history1-tree-on-all-tree` | 1 | history head on `all-tree` | tree | 8.7 | 5.1 | −0.18 | −0.56 (−0.70 to −0.40) |
| `history1-tree-on-all-results` | 1 | history head on `all-results` | tree | 7.9 | 5.2 | −0.08 | −0.70 (−0.88 to −0.51) |
| `tree-370` | about 370 | | | 1.9 | 4.8 | −0.09 | −4.96, main run |

- **Training the body buys nothing over training the head.** `all-tree` equals `head-tree-300k` and `all-results` equals `head-results` on every measure, within the intervals. On held-out September board states `all-tree` ends 3.72 points from the tree, where the head alone ended 3.73. The frozen body was not the limit.
- **The policy gets very slightly worse, from overfitting.** On 160,000 October board states top-1 goes from 55.17% to 55.09% (`all-tree`; change −0.09, 95% interval −0.19 to +0.01) and 55.08% (`all-results`), and the negative log-likelihood from 1.3728 to 1.3767 (+0.0039, +0.0030 to +0.0048) and 1.3764. The loss is before ply 60; late positions are unchanged. On the board states it trained on, top-1 rose from 56.64% to 57.86% while on held-out September ones it fell from 56.82% to 56.66%: 5 million weights memorising 300,001 positions. The move played is a free label, so a rerun could put the policy loss on millions of positions.
- **The value did not overfit, and still did not move further.** For `all-tree` the distance to the tree is 3.62 points on training positions and 3.72 held-out (from 4.66 and 4.71).
- **A history head on a whole-trained model is no better than on the released one.** The best combination (history towards the tree on `all-results`) matches `history1-tree` for stability and is slightly more accurate, mostly late on (cross-entropy −0.024 after a player was under 30 seconds, against −0.012), at the cost of a changed policy.
- **This was 4 passes over 300,001 board states**, not a long run: more data or a higher learning rate were not tried. But the value moved as far as the head alone moves it and no further, which is the same pattern as the tower arms.

## The deep value with the history head inside (`tree-<n>+history1`, option c)

The tree of the released model, with the corrected value of the history head `history1-tree` at every node in place of the released head's. A node's earlier ply is its parent, so the correction costs no model evaluation; the root's earlier ply is the board state before it in the game. Same trees, same evaluation counts.

| Arm | Inference cost per position | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | One-move step width | MSE ×1000 against the released head |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | 1 | 8.7 | −0.65 | 44% | 15.3 | |
| `history1-tree` | 1 | 4.9 | −0.08 | 18% | 7.9 | −0.13 (−0.60 to +0.32) |
| `tree-2` | about 2 | 6.2 | −0.30 | 25% | 9.0 | −2.11 |
| `tree-2+history1` | about 2 | 4.8 | −0.00 | 14% | 5.7 | −2.27 |
| `tree-4` | about 4 | 5.0 | −0.09 | 17% | 5.8 | −3.16 |
| `tree-4+history1` | about 4 | 4.5 | +0.01 | 13% | 4.3 | −3.17 |
| `tree-8` | about 8 | 4.7 | −0.04 | 14% | 4.3 | −3.83 |
| `tree-8+history1` | about 8 | 4.5 | +0.01 | 13% | 3.5 | −3.76 |
| `tree-15` | about 15 | 4.7 | −0.05 | 14% | 3.0 | −4.25 |
| `tree-15+history1` | about 15 | 4.6 | −0.02 | 13% | 2.6 | −4.19 |
| `tree-75` | about 75 | 4.8 | −0.08 | 15% | 1.9 | −4.76 |
| `tree-75+history1` | about 75 | 4.8 | −0.07 | 14% | 1.7 | −4.64 |

Stability is on 60 whole games, the one-move step on 299 board states, accuracy on the 10,000 board states of the main run.

- **The history head makes a tree of about 2 evaluations as steady over the move played as the full tree** (sd 4.8, correlation 0.00, 14% of changes of 5 points or more, against 4.8, −0.09 and 14% at about 370 evaluations). Without it, that takes about 8 evaluations.
- **It adds no accuracy at any size.** The accuracy comes from the tree's size alone: −2.3 at 2 evaluations, −3.2 at 4, −3.8 at 8, with or without the history head. Every difference between the two is far inside the intervals.
- **From about 15 evaluations on the two are the same** on every measure. The tree has already averaged the head's alternating error away, so there is nothing left for the history to cancel.
- **The one-move step is narrower with the history head at every size** (5.7 against 9.0 at 2 evaluations, 3.5 against 4.3 at 8), but those rows are not strictly comparable: with history the step includes part of the real news of the last move.
- **On this smaller sample the history head alone shows no accuracy gain** (−0.13, interval through zero), against −0.57 on the 160,000 board states of the history section above. The two agree within the interval; read it as "no worse than the released head", not as a gain.
- **The value depends on the path only at the root.** Inside the tree every node has its parent. A position given cold has no earlier ply at the root; that case was not measured.

## What was not done

- **A longer all-weights run.** It is the least promising: 4 passes moved the value as far as the head alone moves it.
- **The history head on a position given cold**, with no game before it. A flag in the head handles the case; it was not measured.
- **The arms beyond the main ones on 79M.** A blank 79M cell in the table of every arm is an arm run on 5M only.

## Side results

- **Policy drift at scale: none.** Top-1 from ply 8 is 55.17% on both June 2024 and October 2026 (20,000 games each, intervals about ±0.25). Only the late slice is lower in 2026 (57.5% against 58.6%).
- **Baselines against findings.md: no material disagreement.** On the same 200-game samples the 5M mover drop and policy numbers reproduce, except one figure at +9.7 against +9.8. The 5M tree averages about 350 to 370 evaluations per board state, depending on the sample (about 390 was expected), and the deep value runs at about 1,000 evaluations a second on an idle machine (1,450 was assumed).
- **The fitted piece-count offset** (`offset`), added to the logit of the mover's value, with x = (32 − pieces) / 10: −0.0029 + 0.0057·x − 0.0625·x². At a level position it shifts the value by −2.2 points at 20 pieces and −8.6 at 8.
- **The lean by piece count** (released head, mover bias against results, 160,000 board states): +0.4 points at 29 to 32 pieces, +1.9 at 17 to 22, +5.4 at 6 to 10, then back to +2.3 at 2 to 5. The quadratic offset cannot bend back, so it overcorrects below 6 pieces (−3.6), which is 1% of board states.
- **The deep value's −2.4 in late positions (findings section 3) is mostly the sample.** On those 887 board states every arm reads about 1.6 points lower than on 13,995 late board states of the large set. `tree-370-of-head-results`, whose leaves have no lean, gives the same figure as `tree-370`, so it is not the head's lean leaking through the tree.

## Caveats

- **`offset`'s accuracy on the main run is mostly in-sample**: the offset is fitted on the October sample outside the 200 whole games. Its 20,000-game figure is out of sample.
- **The deep value's one-move step is small partly by construction.** Its value is already an average over its moves' subtrees. 1.9 points is what a tree reaches, not a bar a one-evaluation head should be expected to meet.
- **The one-move step from ply 60 on rests on 48 board states** in the appendix.
- **The deep-value labels come from the released model's tree**, so a head trained on them inherits whatever that tree gets wrong; the tree's own errors against game results were not studied here.
- **The squares and tower arms were tuned little**: one learning rate each for the towers, early stopping on one held-out tenth. The agreement of six arms on one floor is the evidence, not any one of them.
- **Why the lean exists is still unknown.** Training reduces it, which does not explain it.

## Appendix: the 5M arms by game stage

The breakdowns the sections above quote from. Intervals are 95%, from resampling whole games.

<!-- breakdowns:start (generated by python scripts/breakdowns.py; do not edit) -->
**The change of the value over the move played**, on 60 whole games.

| Arm | Moves | Count | Change per move, sd (points) | Correlation of successive changes | Changes of 5 points or more (%) | Mean mover drop (points) |
| --- | --- | --- | --- | --- | --- | --- |
| `released` | ply under 60 | 3,251 | 6.5 (6.1 to 7.0) | −0.46 (−0.52 to −0.40) | 33 (30 to 36) | +1.2 (+0.8 to +1.7) |
| `released` | ply 60 on | 1,114 | 13.2 (11.3 to 15.1) | −0.79 (−0.85 to −0.72) | 76 (70 to 82) | +9.5 (+7.6 to +11.3) |
| `released` | all | 4,365 | 8.7 (7.9 to 9.7) | −0.65 (−0.71 to −0.59) | 44 (40 to 47) | +3.3 (+2.6 to +4.1) |
| `offset` | ply under 60 | 3,251 | 6.3 (5.9 to 6.7) | −0.41 (−0.47 to −0.35) | 31 (29 to 34) | −0.1 (−0.5 to +0.4) |
| `offset` | ply 60 on | 1,114 | 9.6 (8.3 to 10.8) | −0.59 (−0.69 to −0.49) | 52 (46 to 58) | +2.3 (+0.2 to +4.3) |
| `offset` | all | 4,365 | 7.3 (6.7 to 7.8) | −0.49 (−0.55 to −0.42) | 37 (34 to 40) | +0.5 (−0.1 to +1.1) |
| `head-results` | ply under 60 | 3,251 | 6.9 (6.6 to 7.4) | −0.43 (−0.47 to −0.38) | 36 (33 to 39) | +0.9 (+0.5 to +1.4) |
| `head-results` | ply 60 on | 1,114 | 9.1 (7.7 to 10.3) | −0.48 (−0.58 to −0.40) | 46 (40 to 53) | +0.9 (−0.5 to +2.3) |
| `head-results` | all | 4,365 | 7.5 (7.0 to 8.1) | −0.45 (−0.49 to −0.40) | 39 (36 to 42) | +0.9 (+0.5 to +1.4) |
| `head-tree` | ply under 60 | 3,251 | 5.9 (5.5 to 6.3) | −0.38 (−0.43 to −0.32) | 29 (27 to 32) | −0.1 (−0.4 to +0.2) |
| `head-tree` | ply 60 on | 1,114 | 8.0 (6.5 to 9.5) | −0.45 (−0.54 to −0.35) | 35 (28 to 42) | −0.4 (−1.3 to +0.6) |
| `head-tree` | all | 4,365 | 6.5 (5.9 to 7.1) | −0.40 (−0.45 to −0.35) | 31 (28 to 33) | −0.2 (−0.6 to +0.2) |
| `tower4-tree` | ply under 60 | 3,251 | 6.4 (6.0 to 6.9) | −0.46 (−0.51 to −0.42) | 31 (29 to 34) | +2.4 (+2.1 to +2.8) |
| `tower4-tree` | ply 60 on | 1,114 | 8.6 (6.8 to 10.3) | −0.53 (−0.61 to −0.43) | 37 (29 to 45) | +2.2 (+1.3 to +3.1) |
| `tower4-tree` | all | 4,365 | 7.0 (6.4 to 7.7) | −0.49 (−0.53 to −0.44) | 33 (30 to 36) | +2.4 (+2.1 to +2.7) |
| `history1-tree` | ply under 60 | 3,251 | 4.5 (4.2 to 5.0) | −0.07 (−0.13 to −0.00) | 16 (15 to 18) | −0.6 (−0.8 to −0.3) |
| `history1-tree` | ply 60 on | 1,114 | 5.7 (4.6 to 6.6) | −0.11 (−0.24 to +0.01) | 23 (17 to 28) | +0.3 (−0.3 to +1.0) |
| `history1-tree` | all | 4,365 | 4.9 (4.4 to 5.2) | −0.08 (−0.14 to −0.03) | 18 (16 to 20) | −0.4 (−0.6 to −0.1) |
| `tree-370` | ply under 60 | 3,251 | 4.7 (4.2 to 5.2) | −0.09 (−0.15 to −0.02) | 14 (13 to 16) | −0.7 (−1.0 to −0.5) |
| `tree-370` | ply 60 on | 1,114 | 4.9 (4.1 to 5.8) | −0.08 (−0.17 to +0.01) | 14 (11 to 18) | −0.7 (−1.0 to −0.3) |
| `tree-370` | all | 4,365 | 4.8 (4.4 to 5.2) | −0.09 (−0.14 to −0.02) | 14 (13 to 16) | −0.7 (−0.9 to −0.5) |
| `tree-370-of-head-results` | ply under 60 | 3,251 | 4.8 (4.3 to 5.3) | −0.09 (−0.15 to −0.02) | 15 (14 to 17) | −0.8 (−1.0 to −0.5) |
| `tree-370-of-head-results` | ply 60 on | 1,114 | 4.9 (4.1 to 5.8) | −0.11 (−0.19 to −0.02) | 15 (11 to 18) | −0.7 (−1.1 to −0.4) |
| `tree-370-of-head-results` | all | 4,365 | 4.8 (4.5 to 5.3) | −0.10 (−0.15 to −0.03) | 15 (14 to 17) | −0.8 (−1.0 to −0.6) |

**The one-move step** (points, for the player to move; ideal 0), on 299 positions. Every legal move is valued afresh: by the head for the one-evaluation arms, by a tree of about 75 evaluations (eps 0.01) for the two tree arms.

| Arm | Positions | Count | 10th percentile | Median | 90th percentile | Width, 10th to 90th | 5 points or more either way |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | all | 299 | −11.6 | −2.4 | +3.7 | 15.3 | 37% |
| `offset` | all | 299 | −7.2 | −1.1 | +6.2 | 13.4 | 33% |
| `head-results` | all | 299 | −8.3 | −1.4 | +5.1 | 13.4 | 33% |
| `tree-370` | all | 299 | −1.0 | −0.1 | +0.9 | 1.9 | 0% |
| `tree-370-of-head-results` | all | 299 | −0.9 | −0.2 | +0.9 | 1.9 | 0% |
| `released` | ply under 60 | 251 | −8.4 | −2.0 | +4.2 | 12.6 | 31% |
| `offset` | ply under 60 | 251 | −6.5 | −1.0 | +5.9 | 12.4 | 29% |
| `head-results` | ply under 60 | 251 | −8.3 | −1.7 | +4.6 | 12.9 | 32% |
| `tree-370` | ply under 60 | 251 | −1.0 | −0.1 | +0.8 | 1.8 | 0% |
| `tree-370-of-head-results` | ply under 60 | 251 | −1.0 | −0.2 | +0.9 | 1.8 | 0% |
| `released` | ply 60 on | 48 | −20.5 | −9.2 | −0.8 | 19.7 | 69% |
| `offset` | ply 60 on | 48 | −11.8 | −3.4 | +9.8 | 21.6 | 54% |
| `head-results` | ply 60 on | 48 | −7.2 | −0.2 | +8.9 | 16.2 | 40% |
| `tree-370` | ply 60 on | 48 | −0.8 | −0.1 | +1.3 | 2.1 | 2% |
| `tree-370-of-head-results` | ply 60 on | 48 | −0.8 | −0.0 | +1.4 | 2.2 | 0% |

The same for the two heads on the 10,000 positions of the main run:

| Arm | Positions | Count | 10th percentile | Median | 90th percentile | Width, 10th to 90th | 5 points or more either way |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `released` | all | 10,000 | −11.4 | −2.3 | +3.9 | 15.4 | 38% |
| `released` | ply under 60 | 8,156 | −8.2 | −1.3 | +4.4 | 12.6 | 31% |
| `released` | ply 60 on | 1,844 | −18.9 | −8.5 | −1.3 | 17.7 | 73% |
| `head-results` | all | 10,000 | −8.2 | −1.2 | +5.4 | 13.6 | 33% |
| `head-results` | ply under 60 | 8,156 | −8.1 | −1.2 | +5.2 | 13.3 | 32% |
| `head-results` | ply 60 on | 1,844 | −8.6 | −1.0 | +6.6 | 15.2 | 37% |

**Value accuracy and mover bias against game results**, on 160,000 positions of 20,000 games. MSE ×1000 and cross-entropy are those of `released` in its rows and the change from it in the others. Mover bias is in points; positive over-rates the player to move. Late means a player has been under 30 seconds.

| Arm | Positions | Count | MSE ×1000 | Cross-entropy | Mover bias |
| --- | --- | --- | --- | --- | --- |
| `released` | all | 160,000 | 197.11 | 0.7201 | +1.4 (+1.2 to +1.6) |
| `released` | ply under 60, not late | 126,191 | 207.16 | 0.7155 | +0.9 (+0.6 to +1.1) |
| `released` | ply 60 on, not late | 15,124 | 129.95 | 0.6638 | +4.1 (+3.6 to +4.7) |
| `released` | ply 60 on, late | 13,995 | 176.22 | 0.8267 | +4.1 (+3.4 to +4.7) |
| `released` | late, any ply | 18,685 | 183.61 | 0.7970 | +3.0 (+2.4 to +3.6) |
| `offset` | all | 160,000 | −0.30 (−0.39 to −0.22) |  | +0.3 (+0.1 to +0.5) |
| `offset` | ply under 60, not late | 126,191 | −0.10 (−0.15 to −0.05) |  | +0.2 (−0.0 to +0.5) |
| `offset` | ply 60 on, not late | 15,124 | −1.71 (−2.18 to −1.25) |  | +0.9 (+0.4 to +1.4) |
| `offset` | ply 60 on, late | 13,995 | −0.86 (−1.45 to −0.20) |  | +0.5 (−0.2 to +1.2) |
| `offset` | late, any ply | 18,685 | −0.52 (−1.01 to −0.04) |  | −0.1 (−0.7 to +0.5) |
| `head-results` | all | 160,000 | −0.29 (−0.44 to −0.13) | −0.0046 (−0.0059 to −0.0034) | +0.6 (+0.4 to +0.8) |
| `head-results` | ply under 60, not late | 126,191 | +0.17 (+0.04 to +0.29) | −0.0004 (−0.0012 to +0.0004) | +0.8 (+0.6 to +1.0) |
| `head-results` | ply 60 on, not late | 15,124 | −1.29 (−1.94 to −0.62) | +0.0085 (+0.0038 to +0.0134) | +0.4 (−0.1 to +0.9) |
| `head-results` | ply 60 on, late | 13,995 | −3.61 (−4.59 to −2.64) | −0.0542 (−0.0625 to −0.0458) | −0.4 (−1.1 to +0.2) |
| `head-results` | late, any ply | 18,685 | −2.57 (−3.31 to −1.82) | −0.0434 (−0.0503 to −0.0367) | −0.8 (−1.4 to −0.2) |
| `head-results-100k` | all | 160,000 | −0.25 (−0.39 to −0.10) | −0.0041 (−0.0054 to −0.0030) | +0.5 (+0.3 to +0.7) |
| `head-results-100k` | ply under 60, not late | 126,191 | +0.17 (+0.03 to +0.29) | −0.0002 (−0.0010 to +0.0006) | +0.6 (+0.4 to +0.8) |
| `head-results-100k` | ply 60 on, not late | 15,124 | −0.86 (−1.46 to −0.30) | +0.0090 (+0.0046 to +0.0137) | +0.5 (−0.0 to +1.0) |
| `head-results-100k` | ply 60 on, late | 13,995 | −3.51 (−4.34 to −2.70) | −0.0513 (−0.0586 to −0.0439) | −0.0 (−0.7 to +0.6) |
| `head-results-100k` | late, any ply | 18,685 | −2.56 (−3.21 to −1.88) | −0.0414 (−0.0473 to −0.0356) | −0.5 (−1.1 to +0.1) |
| `head-tree` | all | 160,000 | −0.36 (−0.49 to −0.22) | −0.0016 (−0.0022 to −0.0011) | −0.0 (−0.2 to +0.2) |
| `head-tree` | ply under 60, not late | 126,191 | −0.09 (−0.18 to +0.01) | +0.0002 (−0.0001 to +0.0005) | +0.2 (−0.1 to +0.4) |
| `head-tree` | ply 60 on, not late | 15,124 | −2.50 (−3.13 to −1.87) | −0.0070 (−0.0092 to −0.0050) | −0.1 (−0.6 to +0.4) |
| `head-tree` | ply 60 on, late | 13,995 | −1.23 (−2.14 to −0.31) | −0.0151 (−0.0203 to −0.0097) | −1.1 (−1.8 to −0.5) |
| `head-tree` | late, any ply | 18,685 | −0.48 (−1.18 to +0.26) | −0.0098 (−0.0135 to −0.0057) | −1.5 (−2.1 to −0.9) |
| `head-mix` | all | 160,000 | −0.35 (−0.46 to −0.23) | −0.0047 (−0.0055 to −0.0039) | +0.9 (+0.7 to +1.1) |
| `head-mix` | ply under 60, not late | 126,191 | +0.06 (−0.04 to +0.16) | −0.0008 (−0.0012 to −0.0003) | +1.0 (+0.7 to +1.2) |
| `head-mix` | ply 60 on, not late | 15,124 | −1.74 (−2.20 to −1.28) | −0.0013 (−0.0040 to +0.0017) | +1.2 (+0.7 to +1.7) |
| `head-mix` | ply 60 on, late | 13,995 | −2.72 (−3.48 to −2.00) | −0.0425 (−0.0487 to −0.0365) | +0.3 (−0.4 to +0.9) |
| `head-mix` | late, any ply | 18,685 | −1.96 (−2.52 to −1.36) | −0.0339 (−0.0386 to −0.0289) | −0.1 (−0.7 to +0.5) |
| `history1-tree` | all | 160,000 | −0.57 (−0.69 to −0.43) | −0.0026 (−0.0031 to −0.0021) | −0.2 (−0.4 to +0.0) |
| `history1-tree` | ply under 60, not late | 126,191 | −0.28 (−0.38 to −0.18) | −0.0004 (−0.0007 to −0.0002) | −0.1 (−0.3 to +0.1) |
| `history1-tree` | ply 60 on, not late | 15,124 | −2.68 (−3.25 to −2.12) | −0.0087 (−0.0106 to −0.0068) | +0.2 (−0.4 to +0.7) |
| `history1-tree` | ply 60 on, late | 13,995 | −1.29 (−2.10 to −0.39) | −0.0168 (−0.0214 to −0.0117) | −0.7 (−1.4 to −0.1) |
| `history1-tree` | late, any ply | 18,685 | −0.81 (−1.46 to −0.10) | −0.0123 (−0.0155 to −0.0087) | −1.2 (−1.8 to −0.6) |
| `history1-results` | all | 160,000 | −0.68 (−0.79 to −0.57) | −0.0057 (−0.0070 to −0.0045) | +0.3 (+0.1 to +0.5) |
| `history1-results` | ply under 60, not late | 126,191 | −0.29 (−0.39 to −0.20) | −0.0017 (−0.0024 to −0.0008) | +0.3 (+0.1 to +0.5) |
| `history1-results` | ply 60 on, not late | 15,124 | −1.90 (−2.33 to −1.47) | +0.0038 (+0.0000 to +0.0076) | +0.9 (+0.4 to +1.4) |
| `history1-results` | ply 60 on, late | 13,995 | −3.26 (−3.92 to −2.56) | −0.0507 (−0.0582 to −0.0431) | +0.2 (−0.5 to +0.8) |
| `history1-results` | late, any ply | 18,685 | −2.32 (−2.84 to −1.76) | −0.0406 (−0.0465 to −0.0349) | −0.3 (−0.9 to +0.3) |
| `history1-tree-on-all-results` | all | 160,000 | −0.70 (−0.88 to −0.51) | −0.0025 (−0.0034 to −0.0016) | +0.0 (−0.2 to +0.2) |
| `history1-tree-on-all-results` | ply under 60, not late | 126,191 | −0.33 (−0.50 to −0.16) | +0.0009 (+0.0002 to +0.0015) | +0.2 (−0.0 to +0.4) |
| `history1-tree-on-all-results` | ply 60 on, not late | 15,124 | −2.13 (−2.84 to −1.45) | −0.0037 (−0.0067 to −0.0009) | +0.1 (−0.5 to +0.6) |
| `history1-tree-on-all-results` | ply 60 on, late | 13,995 | −3.00 (−4.01 to −2.00) | −0.0322 (−0.0387 to −0.0255) | −1.0 (−1.7 to −0.4) |
| `history1-tree-on-all-results` | late, any ply | 18,685 | −2.10 (−2.91 to −1.26) | −0.0243 (−0.0292 to −0.0195) | −1.3 (−1.9 to −0.7) |

**Mover bias on the main run** (10,000 positions of 2,000 games), where the trees were run:

| Positions | Count | `released` | `offset` | `tree-370` | `head-results` | `tree-370-of-head-results` |
| --- | --- | --- | --- | --- | --- | --- |
| ply under 60, not late | 7,839 | +0.7 (−0.2 to +1.7) | +0.1 (−0.8 to +1.0) | −0.1 (−1.0 to +0.9) | +0.6 (−0.3 to +1.6) | −0.1 (−1.0 to +0.8) |
| ply 60 on, not late | 957 | +4.5 (+2.5 to +6.9) | +1.3 (−0.7 to +3.7) | −0.2 (−2.1 to +2.1) | +0.8 (−1.1 to +3.1) | −0.2 (−2.2 to +2.1) |
| ply 60 on, late | 887 | +2.5 (−0.1 to +5.0) | −1.1 (−3.8 to +1.4) | −2.7 (−5.2 to −0.2) | −2.0 (−4.6 to +0.5) | −2.8 (−5.3 to −0.3) |

**The policy of the released 5M model**, 20,000 games per month, 8 positions per game from ply 8:

| Positions | Top-1, June 2024 | Top-1, October 2026 | Policy loss, June 2024 | Policy loss, October 2026 |
| --- | --- | --- | --- | --- |
| all from ply 8 | 55.17% (54.92 to 55.43) | 55.17% (54.93 to 55.42) | 1.3722 | 1.3728 (1.3663 to 1.3795) |
| ply 20 on, not late (the paper's filter) | 55.71% (55.40 to 56.04) | 55.84% (55.53 to 56.15) | 1.3580 | 1.3543 (1.3457 to 1.3627) |
| ply 60 on | 59.37% (58.78 to 59.95) | 58.90% (58.35 to 59.50) | 1.2202 | 1.2272 (1.2110 to 1.2436) |
| late | 58.62% (57.92 to 59.34) | 57.50% (56.74 to 58.25) | 1.2603 | 1.2928 (1.2730 to 1.3139) |
| rated under 1600 | 52.72% (52.35 to 53.07) | 53.03% (52.67 to 53.38) | 1.4656 | 1.4649 (1.4558 to 1.4746) |
| rated 1600 on | 57.63% (57.27 to 57.96) | 57.32% (56.97 to 57.64) | 1.2789 | 1.2807 (1.2710 to 1.2895) |
<!-- breakdowns:end -->
