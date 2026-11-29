# Results

What the trained arms showed, with the conclusions drawn from them. [findings.md](findings.md) covers what was measured before any training; the full tables are generated into [results/](../results/) by the scripts and are not repeated here.

All numbers are for the 5M model, tested on October 2026 games. Only weights used for the value are trained, and the policy is bit-identical to the released one in every arm (checked on each checkpoint).

## Where things stand (28 November 2026)

**Update, 29 November 2026:** a one-evaluation value that also sees its own value one ply earlier (arm 6, a history head of 707 weights) matches the tree's stability over the move played; training all weights (arm 5) adds nothing over training the head. See steps 7a and 7b below. The rest of this section is about values that read the position only.

No position-only one-evaluation value tried so far comes near the deep value on stability, and the three ways of giving the value more to work with all stop at the same place as the plain distilled head (arm 3b). Reading all 64 squares (3c), retraining the last two or four transformer blocks for the value (3d), and three times the labels each leave the one-move step about 11 points wide, against 1.9 for the tree. A model 15 times larger (79M) is no closer to its own tree either. What is left untried with one evaluation is training the whole body (step 7 of [plan.md](plan.md)); the evidence below makes a large gain from it unlikely. A very small tree does what the heads could not: 8 evaluations give the full tree's stability over the move played (step 6c).

Arm 3b is the best single checkpoint so far: it is the simplest, and nothing larger beats it.

| Arm | Model evaluations | One-move step, width 10th to 90th (points) | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from arm 1 (95%) |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Released head | 1 | 15.3 | 37% | 8.7 | −0.65 | |
| 1b. Piece-count offset | 1 | 13.4 | 33% | 7.3 | −0.49 | −0.30 (−0.39 to −0.22) |
| 3a. Head trained on game results | 1 | 13.4 | 33% | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| 3b. Head trained towards the deep value | 1 | 11.2 | 26% | 6.5 | −0.40 | −0.36 (−0.49 to −0.22) |
| 3b-300k. The same on 300,001 labels | 1 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| 3c. A path that reads all 64 squares | 1 | 12.2 | 26% | 6.5 | −0.41 | −0.43 (−0.55 to −0.30) |
| 3d-k2. Last 2 blocks retrained for the value | 1 | 11.6 | 24% | 6.4 | −0.39 | −0.23 (−0.38 to −0.07) |
| 3d-k2-300k. The same on 300,001 labels | 1 | 11.0 | 24% | 6.8 | −0.42 | −0.44 (−0.60 to −0.25) |
| 3d-k4. Last 4 blocks retrained for the value | 1 | 11.7 | 34% | 7.0 | −0.49 | +0.01 (−0.18 to +0.19) |
| 2. Deep value | about 350 | 1.9 | 0% | 4.8 | −0.09 | −4.96 (−6.15 to −3.71), main run |
| 4. Deep value with the 3a head | about 350 | 1.9 | 0% | 4.8 | −0.10 | −5.11 (−6.38 to −3.80), main run |

The one-move step is on 299 board states, the two change-per-move columns on 60 whole games, and MSE on 160,000 board states of 20,000 games (10,000 board states of the main run for the deep arms).

## How stability is measured

- **One-move step (the measure to lead with).** The value after the move, averaged over the legal moves with the policy as weights, minus the value before it. A consistent value gives 0 at every board state, so all of its spread is the model's. It is reported as the 10th percentile, median and 90th percentile, and the width between the outer two.
- **Change over the move played.** Its sd and the share of changes of 5 points or more mix real news (the move was better or worse than expected) with model error. The correlation of successive changes separates them on average: 0 is ideal, negative means a change tends to be undone by the next.
- **Lean and zig-zag are different things.** The lean is a bias with a fixed direction: the head over-rates whoever is to move. It causes zig-zag, but zig-zag also comes from error that differs from one board state to the next and averages to no lean. Removing the lean removed about a third of the zig-zag.

## Step 5: training the head on game results (arm 3a)

Tables: [results/step5-3a.md](../results/step5-3a.md).

- **The lean is gone.** Mover bias against game results from ply 60 on falls from +4.1 to +0.4 points (nobody short of time) and to −0.4 (late). The risk in findings section 4, that a fine-tune reproduces the lean, did not happen.
- **Most of the zig-zag stays.** The correlation of successive changes goes from −0.65 to −0.45. From ply 60 on the one-move step is re-centred (median −8.5 to −1.0) but hardly narrower (17.6 to 15.2 points wide, on 1,844 board states). Before ply 60 nothing changes.
- **It is no better than three numbers.** The piece-count offset (arm 1b) lands in the same place on every stability measure.
- **Accuracy is about the same**, slightly better overall. The gain is in late positions (cross-entropy −0.043 after a player was under 30 seconds). Before ply 60 it is very slightly worse (MSE ×1000 +0.17).
- **The deep value does not care which head is at its leaves.** Arm 4 against arm 2: MSE ×1000 −0.15 (−0.40 to +0.11).
- **Training without late positions gave nothing**: that variant never beat the released head on validation.
- **Training positions must come from the whole game.** A first head trained from ply 8 on was badly wrong on plies 0 to 7 (mover drop −6.6 there).

## Step 6: training the head towards the deep value (arm 3b)

Tables: [results/step6-3b.md](../results/step6-3b.md), which starts with a cheat sheet of the variants.

- **Distillation is steadier than training on results, on the same board states.** Against the control trained on game results with the same 100,001 board states (3a-100k): step width 11.2 against 14.4, steps of 5 points or more 26% against 34%, sd of the change per move 6.5 against 7.4.
- **It is not more accurate.** MSE is about equal (−0.36 against −0.25, intervals overlap) and cross-entropy is worse (−0.0016 against −0.0041). Late positions are the weak spot: after a player was under 30 seconds, arm 3b under-rates the mover by 1.5 points.
- **Two things differ between the targets, and this experiment does not separate them.** The deep value is a soft target with little noise, where a game result is one draw of a noisy outcome; and it carries what the tree saw by looking ahead.
- **The head cannot fit the tree.** Its mean distance from the small tree's value falls from 4.7 to 3.7 points and stops, on training rows (3.6) as on held-out ones. This is not overfitting and not a shortage of data.
- **Tree size does not matter.** On the same 20,001 board states, targets from the full tree (366 evaluations) and from the small tree (15 evaluations) give the same step width (11.8) and the same accuracy.
- **Label count barely matters.** Five times as many labels moves the width from 11.8 to 11.2.
- **Mixing in game results gives back most of the stability gain.** With half the loss on the result the width is 12.0 and the correlation −0.46, for a cross-entropy as good as arm 3a's (−0.0047).

Together these suggested the limit is what the head reads, not what it is trained on. Step 6b tested that and it is wrong: see below.

## Step 6b: giving the value more to read (arms 3c and 3d), and more labels

Tables: [results/step6b-3c-3d.md](../results/step6b-3c-3d.md), which starts with a cheat sheet of the variants. Arm 3d was not in the plan; it was added when 3c showed nothing.

- **Arm 3c, a path that reads all 64 squares** (270,883 new weights, added to the released head's logits, starting at zero). Trained towards the small tree it ends level with arm 3b on every measure.
- **Arm 3d, a value tower.** A copy of the last k transformer blocks and the value head, all trained, used for the value only; the policy still runs through the released blocks. This is the most a one-evaluation value can change without touching the policy: 1.5 million weights for k = 2, 2.6 million for k = 4. One forward pass costs about k/8 more.
- **Every architecture stops at the same distance from the tree.** Mean distance from the small tree's value on held-out September board states, starting at 4.72 points:

  | Arm | Weights trained | Held-out | Training rows |
  | --- | --- | --- | --- |
  | 3b, the head | 66,563 | 3.68 | 3.60 |
  | 3c, squares path | 270,883 | 3.78 | 3.65 |
  | 3c with dropout 0.3 | 270,883 | 3.74 | 3.69 |
  | 3c added to the 3b head | 270,883 | 3.67 | 3.57 |
  | 3d-k2, two blocks | 1,482,627 | 3.80 | 3.46 |
  | 3d-k4, four blocks | 2,635,523 | 3.91 | 2.99 |

- **The larger arms overfit instead of improving.** The towers keep fitting their training rows (down to 2.6 points for k = 4) while the held-out distance stays at 3.8 to 3.9. Arm 3d-k4 is worse than 3b on the October measures and brings part of the lean back (mover drop +2.4).
- **More labels do not help.** With 300,001 labels (three times as many, on one common held-out set): the head 3.73, the two-block tower 3.67. The October measures are unchanged (step width 11.0 for both).
- **The squares path on game results or a mix does not help either**: it stops after one or two epochs, further from the tree (4.2 and 4.0 points) than the plain head.
- **So the mean over squares is not the limit**, which corrects the reading at the end of step 6. About one point of the 4.7 between head and tree can be learned by anything; the remaining 3.7 was not learned by any of these from 300,000 examples.

## What the remaining gap is

- **It has no direction and grows with tactics.** With arm 3b's head on 30,000 labelled board states, the mean of deep minus head is about 0 in every group, and the mean distance is 2.9 points in quiet positions (58% of board states), 5.0 after a capture with material to win back, and 5.5 in check. A linear fit on those facts (check, capture, material) explains 0.0% of it. It is error specific to the position, which is what one step of looking ahead resolves.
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

## Step 6c: how small can the tree be?

Tables: [results/step6c-tree-sizes.md](../results/step6c-tree-sizes.md), from `scripts/tree_sizes.py`. Stability on whole games and accuracy come from rows already stored by `maia3-deep-value`, which hold the value at every tree size; only the one-move step was run anew. All for the released 5M model.

| Estimate | Evaluations | One-move step, width 10th to 90th | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from arm 1 (95%) | Distance to the full tree (points) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Released head | 1 | 15.3 | 37% | 8.7 | −0.65 | | 4.67 |
| 3b. Distilled head | 1 | 11.2 | 26% | 6.5 | −0.40 | +0.01 (−0.46 to +0.46) | 4.20 |
| Tree, eps 0.5 | about 2 | 9.0 | 21% | 6.2 | −0.30 | −2.11 (−2.85 to −1.36) | 3.73 |
| Tree, eps 0.2 | about 4 | 5.8 | 11% | 5.0 | −0.09 | −3.16 (−4.05 to −2.25) | 2.69 |
| Tree, eps 0.1 | about 8 | 4.3 | 4% | 4.7 | −0.04 | −3.83 (−4.77 to −2.84) | 2.06 |
| Tree, eps 0.05 | about 15 | 3.0 | 1% | 4.7 | −0.05 | −4.25 (−5.28 to −3.14) | 1.56 |
| Tree, eps 0.02 | about 38 | 2.4 | 0% | 4.8 | −0.07 | −4.48 (−5.61 to −3.33) | 1.04 |
| Tree, eps 0.01 | about 75 | 1.9 | 0% | 4.8 | −0.08 | −4.76 (−5.89 to −3.53) | 0.71 |
| Tree, eps 0.002 (arm 2) | about 370 | | | 4.8 | −0.09 | −4.96 (−6.15 to −3.71) | 0 |

The one-move step is on 299 board states, the change per move on 60 whole games, MSE and distance on the 10,000 board states of the main run. Evaluation counts are means; the tree is larger in sharp positions.

- **Two evaluations already beat every trained head.** The smallest tree (the board state plus, on average, one reply) is steadier than arm 3b on every measure and clearly more accurate, where no head moved accuracy at all on this set.
- **Four to eight evaluations give the full tree's stability over the move played.** From eps 0.2 on, the correlation of successive changes is within the interval of the full tree's and the sd is the same.
- **The one-move step keeps narrowing with size**: 5.8 points at 4 evaluations, 4.3 at 8, 3.0 at 15, 1.9 at 75. Steps of 5 points or more are almost gone at 8 evaluations (4%).
- **Accuracy comes mostly early.** Eight evaluations give three quarters of the full tree's gain in MSE, fifteen give 85%.
- **One step ahead with every legal move is not the way**: it costs about 30 evaluations and is no steadier than the head (correlation −0.68), because it moves the lean to the other side (mover drop −4.0). The tree's gain comes from following the likely line a few plies, not from width.
- **This is what the heads could not learn.** Arm 3b is 4.2 points from the full tree on these board states and a 2-evaluation tree 3.7; the single reply carries more than 300,000 labels taught.

## A value that sees its own recent values (not a trained arm)

The user's idea: give the value its predictions at the last few board states of the game. `scripts/history_fit.py` tests the cheapest version on the 60 whole games: a linear fit of the full tree's value on the released head's value now and at the k board states before, fitted on five sixths of the games and scored on the rest.

| Estimate | Distance to the full tree | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results |
| --- | --- | --- | --- | --- | --- |
| Released head | 4.71 | 8.7 | −0.65 | 44% | 179.6 |
| Head, with an offset for the side to move | 4.40 | 7.1 | −0.50 | 37% | 179.6 |
| Head now and at the 1 board state before | 4.05 | 4.4 | −0.04 | 18% | 179.2 |
| Head now and at the 8 before | 4.04 | 4.5 | −0.06 | 19% | 179.2 |
| Tree, about 8 evaluations | 2.01 | 4.7 | −0.04 | 14% | 174.8 |
| Full tree | 0 | 4.8 | −0.09 | 14% | 173.3 |

- **One previous value is enough, and it removes the zig-zag over the move played.** The fit is about 0.7 of the value now plus 0.3 of the value one ply ago; values further back get no weight. The lean flips sign each ply, so the two cancel.
- **It does not make the value more accurate.** MSE against results is unchanged, and the distance to the tree falls only as far as the trained heads got (4.0). It hides the error from one ply to the next; it does not remove it.
- **The cost is that the value is no longer a function of the position.** The same position gets a different value depending on the move before, and real news (a blunder) shows only 70% at once. Its one-move step, 8.6 points wide on the 299 board states, is not comparable with the other rows: part of it is the news in the last move.
- **Reading.** As a display filter at one evaluation it is the cheapest fix found. As a way to make distillation work it is unlikely to help: the history carries the lean's sign, not what the tree sees by looking ahead. A network given the history was not trained; the linear fit is a floor for it, not a ceiling.

## The options by cost (evaluations per board state)

The user's framing on 29 November 2026: report the number of model evaluations per board state next to every result, so whoever uses the model can pick (a) the deep value, (b) one evaluation with the value's history, or (c) both. On the 60 whole games, with the history fit of the section above applied to each estimate:

| Option | Evaluations | Change per move, sd | Correlation of successive changes | Changes of 5 points or more | MSE ×1000 against results | Depends on the path |
| --- | --- | --- | --- | --- | --- | --- |
| Released head | 1 | 8.7 | −0.65 | 44% | 179.6 | no |
| (b) Head with its value one ply before | 1 | 4.4 | −0.04 | 18% | 179.2 | yes |
| (a) Tree, eps 0.5 | about 2 | 6.2 | −0.30 | 25% | 177.0 | no |
| (c) The same with history | about 2 | 4.7 | −0.02 | 18% | 177.2 | yes |
| (a) Tree, eps 0.2 | about 4 | 5.0 | −0.09 | 17% | 175.5 | no |
| (c) The same with history | about 4 | 4.8 | −0.06 | 16% | 175.6 | yes |
| (a) Tree, eps 0.1 | about 8 | 4.7 | −0.04 | 14% | 174.8 | no |
| (c) The same with history | about 8 | 4.8 | −0.07 | 15% | 174.9 | yes |
| (a) Full tree | about 370 | 4.8 | −0.09 | 14% | 173.3 | no |

- **History is worth having at 1 and 2 evaluations and adds nothing from 4 on**, where the tree is already steady.
- **Accuracy is bought only with evaluations.** History never changes MSE.
- The history rows are a linear fit on the October games themselves (cross-validated by game), not a trained model. Step 7 trains it properly.

## Step 7a: a trained history head (arm 6), body frozen

Tables: [results/step7-history.md](../results/step7-history.md). Code: `finetune/history.py`, `scripts/train_hist.py`.

The model is run once per board state. Its ordinary head gives the base value; a small history head corrects it from the base values at the board states before in the same game. It never reads its own corrected output, so errors cannot feed on themselves, and a caller only keeps the base outputs of the last plies. Trained on the 300,001 labelled September board states, tested on October. The policy is untouched.

| Arm | Reads | Target | Weights | One-move step width | Steps of 5 points or more | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from arm 1 (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Released head | | | | 15.3 | 37% | 8.7 | −0.65 | |
| 3b-300k | | tree | 66,563 | 11.0 | 25% | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| 6s-deep-k1 | values, 1 ply back | tree | 707 | 7.9 | 14% | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| 6s-deep | values, 8 plies back | tree | 2,499 | 8.6 | 15% | 5.0 | −0.10 | −0.61 (−0.74 to −0.48) |
| 6-deep | values, 8 plies, and the 256 features | tree | 18,883 | 9.4 | 18% | 5.2 | −0.19 | −0.60 (−0.74 to −0.45) |
| 6s-res-k1 | values, 1 ply back | results | 707 | 9.0 | 18% | 5.2 | −0.19 | −0.68 (−0.79 to −0.57) |
| 6s-res | values, 8 plies back | results | 2,499 | 10.0 | 21% | 5.9 | −0.21 | −0.70 (−0.83 to −0.57) |
| 6-res | values, 8 plies, features | results | 18,883 | 12.2 | 30% | 7.2 | −0.43 | −0.48 (−0.64 to −0.33) |
| 2. Deep value | | | about 350 evaluations | 1.9 | 0% | 4.8 | −0.09 | −4.96, main run |

All history arms cost one evaluation per board state. Their one-move step is not strictly comparable with the other rows: part of it is the real news in the last move played.

- **It holds out of sample.** The linear test was fitted on the test games; this is trained on September and tested on October. With one ply of history and 707 weights the change over the move played is as steady as the full tree's (sd 4.9 against 4.8, correlation −0.08 against −0.09).
- **The smallest head is the best.** More plies of history and the position's features each make it less steady; the features let it overfit what the history is there to cancel.
- **The tree is the better target here too.** On the same inputs, training towards the tree gives −0.08 where results give −0.19. Results give the better cross-entropy, mostly in late positions (−0.041 against −0.012).
- **Accuracy improves slightly but really**: MSE ×1000 −0.6 against the released head, about twice the gain of any position-only head, and a thirtieth of the 8-evaluation tree's gain on its own set.
- **It does not bring the value closer to the tree than the other heads**: 3.6 to 3.7 points on held-out board states, the same floor. It is steadier because consecutive errors cancel, not because each value is better.

## Step 7b: all weights trained (arm 5), and history on top

Tables: [results/step7-whole.md](../results/step7-whole.md). Code: `scripts/train_whole.py`, `scripts/run_step7.sh`.

Every weight of the 5M model trains on the 300,001 labelled September board states: cross-entropy on the move played plus, with weight 1, the value loss (towards the tree in 5-deep, towards the result in 5-res). Learning rate 1e-5 for the body and 1e-4 for the value head, 4 passes. The value still reads the position only.

| Arm | Evaluations | What trains | Target | One-move step width | Change per move, sd | Correlation of successive changes | Change in MSE ×1000 from arm 1 (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Released head | 1 | | | 15.3 | 8.7 | −0.65 | |
| 3b-300k | 1 | value head | tree | 11.0 | 6.3 | −0.39 | −0.35 (−0.48 to −0.21) |
| 5-deep | 1 | all weights | tree | 11.6 | 6.4 | −0.40 | −0.44 (−0.59 to −0.30) |
| 3a | 1 | value head | results | 13.4 | 7.5 | −0.45 | −0.29 (−0.44 to −0.13) |
| 5-res | 1 | all weights | results | 14.1 | 7.8 | −0.46 | −0.38 (−0.55 to −0.20) |
| 6s-deep-k1 | 1 | history head on the released model | tree | 7.9 | 4.9 | −0.08 | −0.57 (−0.69 to −0.43) |
| 6s-deep-k1-on-5-deep | 1 | history head on 5-deep | tree | 8.7 | 5.1 | −0.18 | −0.56 (−0.70 to −0.40) |
| 6s-deep-k1-on-5-res | 1 | history head on 5-res | tree | 7.9 | 5.2 | −0.08 | −0.70 (−0.88 to −0.51) |
| 2. Deep value | about 350 | | | 1.9 | 4.8 | −0.09 | −4.96, main run |

- **Training the body buys nothing over training the head.** 5-deep equals 3b-300k and 5-res equals 3a on every measure, within the intervals. On held-out September board states 5-deep ends 3.72 points from the tree, where the head alone ended 3.73. The frozen body was not the limit.
- **The policy gets very slightly worse, from overfitting.** On 160,000 October board states top-1 goes from 55.17% to 55.09% (5-deep; change −0.09, 95% interval −0.19 to +0.01) and 55.08% (5-res), and the negative log-likelihood from 1.3728 to 1.3767 (+0.0039, +0.0030 to +0.0048) and 1.3764. The loss is before ply 60; late positions are unchanged. On the board states it trained on, top-1 rose from 56.64% to 57.86% while on held-out September ones it fell from 56.82% to 56.66%: 5 million weights memorising 300,001 positions. The move played is a free label, so a rerun could put the policy loss on millions of positions.
- **The value did not overfit, and still did not move further.** For 5-deep the distance to the tree is 3.62 points on training rows and 3.72 held-out (from 4.66 and 4.71).
- **A history head on a whole-trained model is no better than on the released one.** The best combination (history towards the tree on 5-res) matches 6s-deep-k1 for stability and is slightly more accurate, mostly late on (cross-entropy −0.024 after a player was under 30 seconds, against −0.012), at the cost of a changed policy.
- **This was 4 passes over 300,001 board states**, not a long run: more data or a higher learning rate were not tried. But the value moved as far as the head alone moves it and no further, which is the same pattern as the tower (arm 3d).

## Where this leaves the choice (evaluations per board state)

| Option | Evaluations | Stability over the move played | One-move step width | Accuracy against the released head (MSE ×1000) | Policy | Depends on the path |
| --- | --- | --- | --- | --- | --- | --- |
| Released head | 1 | sd 8.7, correlation −0.65 | 15.3 | | released | no |
| 3b: distilled head | 1 | 6.5, −0.40 | 11.2 | −0.36 | released | no |
| (b) 6s-deep-k1: history head | 1 | 4.9, −0.08 | 7.9 | −0.57 | released | yes |
| (a) Tree, about 4 evaluations | 4 | 5.0, −0.09 | 5.8 | −3.16 (main run) | released | no |
| (a) Tree, about 8 | 8 | 4.7, −0.04 | 4.3 | −3.83 (main run) | released | no |
| (a) Tree, about 15 | 15 | 4.7, −0.05 | 3.0 | −4.25 (main run) | released | no |
| (a) Full tree | about 370 | 4.8, −0.09 | 1.9 | −4.96 (main run) | released | no |

Option (c), a small tree with history, only helps at 2 evaluations (step 6c). A history head on the tree's value was fitted linearly, not trained.

## What is next

For the user to decide. Candidates: package option (b) as the one checkpoint (released weights plus 707); train a history head on a small tree's value for option (c); repeat (b) on the 79M model (step 8); a longer whole-model run is the least promising.

## Side results

- **Policy drift at scale: none.** Top-1 from ply 8 is 55.17% on both June 2024 and October 2026 (20,000 games each, intervals about ±0.25). Only the late slice is lower in 2026 (57.5% against 58.6%).
- **Baselines against findings.md: no material disagreement.** On the same 200-game samples the 5M mover drop and policy numbers reproduce, except one figure at +9.7 against +9.8. The 5M tree averages about 350 evaluations per board state (the plan said about 390), and the deep value runs at about 1,000 evaluations a second on an idle machine (the plan assumed 1,450).
- **The fitted piece-count offset** (arm 1b), added to the logit of the mover's value, with x = (32 − pieces) / 10: −0.0029 + 0.0057·x − 0.0625·x². At a level position it shifts the value by −2.2 points at 20 pieces and −8.6 at 8.
- **The lean by piece count** (released head, mover bias against results, 160,000 board states): +0.4 points at 29 to 32 pieces, +1.9 at 17 to 22, +5.4 at 6 to 10, then back to +2.3 at 2 to 5. The quadratic offset cannot bend back, so it overcorrects below 6 pieces (−3.6), which is 1% of board states.
- **The deep value's −2.4 in late positions (findings section 3) is mostly the sample.** On those 887 board states every arm reads about 1.6 points lower than on 13,995 late board states of the large set. Arm 4, whose leaves have no lean, gives the same figure as arm 2, so it is not the head's lean leaking through the tree.

## Caveats

- **Arm 1b's accuracy on the main run is mostly in-sample**: the offset is fitted on the October sample outside the 200 whole games. Its 20,000-game figure is out of sample.
- **The deep value's one-move step is small partly by construction.** Its value is already an average over its moves' subtrees. 1.9 points is what a tree reaches, not a bar a one-evaluation head should be expected to meet.
- **The one-move step from ply 60 on rests on 48 board states** in the five-arm table.
- **The deep-value labels come from the released model's tree**, so a head trained on them inherits whatever that tree gets wrong; the tree's own errors against game results were not studied here.
- **Step 6b's arms were tuned little**: one learning rate each for the towers, early stopping on one held-out tenth. The agreement of six arms on one floor is the evidence, not any one of them.
- **Why the lean exists is still unknown.** Training removes it, which does not explain it.
