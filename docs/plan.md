# Plan

Read [findings.md](findings.md) first. The short version: the value head over-rates the player to move by about 4 points from ply 60 on, in every year and every model size, and that is a real error against game results. The question is how much of the zig-zag a fine-tuned model removes at one model evaluation, compared with the deep value's tree.

## Goal

**Stability of the value from move to move, at about the same accuracy.** Accuracy gains are welcome and not required; accuracy losses are the constraint.

The result must be **one model**: a single checkpoint whose policy head and value head are both used. No separate value network.

## Decisions already made

- **Start with the 5M model.** The lean is as strong there and it runs about 9 times faster than the 79M.
- **Start with the value head only.** The network body and the policy head stay frozen. The result is still one checkpoint (the released weights with two layers replaced), its policy is identical to the released model's, and the deep value's tree is the same for every arm.
- **Measure the policy in every arm,** including the ones that cannot change it, so the table is complete and a full fine-tune later has its baseline.
- **Everything lives in this repo.** The virtual environment is `.venv/`, encoded data and cached features go in `data/cache/`, checkpoints in `checkpoints/`. All three are in `.gitignore`. (iCloud no longer evicts files under the `github` folder.)
- **Recency is not expected to help.** Neither the lean nor the policy's accuracy differs between 2022, 2024 and 2026 games (findings, sections 1 and 9). The fine-tune set is recent games because they are after the training period, and the comparison still measures the policy in case a larger sample shows drift.

## Open question for the user

- **Should the fine-tune set include late board states** (after a player is under 30 seconds)? The paper's training drops them; the `maia3-deep-value` eval keeps them. The default below includes them and marks them, so both can be tried.

## The arms

All on the same checkpoint (5M first), scored on the October 2026 games of `maia3-deep-value`.

| Arm | Estimate | Inference cost per position | Policy |
| --- | --- | --- | --- |
| `released` | Value head as released | 1 | released |
| `offset` | `released` with the fitted piece-count offset | 1 | released |
| `tree-370` | Deep value, released model | about 370 | released |
| `head-results` | Value head fine-tuned on game results | 1 | released |
| `head-tree` | Value head fine-tuned towards the deep value | 1 | released |
| `squares-tree` | Released value head plus a correction that reads all 64 squares (step 6b) | 1 | released |
| `tower2-tree`, `tower4-tree` | A retrained copy of the last 2 or 4 blocks, used for the value only (step 6b) | 1 | released |
| `tree-370-of-head-results` | Deep value with the fine-tuned head of `head-results` at its nodes | about 370 | released |
| `all-tree`, `all-results` | Whole model fine-tuned on both losses (step 7) | 1 | fine-tuned |
| `history1-tree` and the other `history*` arms | A history head: the value also sees its own value at earlier plies (step 7) | 1 | released |
| `tree-<n>`, `tree-<n>+history1` | The deep value at about n evaluations, plain or with `history1-tree` at its nodes (steps 6c, 7c) | about n | released |

A name reads: what is trained, then what it is trained towards (`-tree`: the labels of `tree-15`; `-results`: how the game ended). The full table, with weights and training positions, is in [results.md](results.md).

`head-tree` is the one most likely to meet the goal: it trains the head on the tree's stable output, and its targets are far less noisy than game results, so it should need far fewer board states.

Prediction to test: `head-results` lands near `offset` on stability and within 0.3 (MSE ×1000) of `released` on accuracy, and `tree-370-of-head-results` is indistinguishable from `tree-370`.

## The three measures

- **Stability (the goal):** along whole games, the standard deviation of the change in value per move, the correlation of successive changes, the share of changes of 5 points or more, and the mean mover drop, each split at ply 60. It needs no game results and is precise on 200 games.
- **Value accuracy (the constraint):** MSE of value and cross-entropy against the game result, with intervals from resampling whole games. One-evaluation arms cost one evaluation per board state, so score them on tens of thousands of games; differences of 0.3 (MSE ×1000) are invisible on 2,000.
- **Policy accuracy:** how often the likeliest move is the move played (top-1), and the policy loss (mean negative log probability of the move played), on the same board states, split by rating and by year. `analysis/policy_by_year.py` is the starting point.

A proposed bar for success, to confirm with the user: correlation of successive changes within 0.15 of zero, value MSE no worse than the released head's (interval of the difference includes zero or is below it), and policy top-1 no lower.

## Steps

### 0. Set up

- `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`. To work against the local deep-value code, install it editable from the sibling checkout instead: `.venv/bin/pip install -e "../maia3-deep-value[maia,evals]"`.
- The Hugging Face cache already holds all three checkpoints.

### 1. Baselines on the 5M model

Every deep-value number in `maia3-deep-value` is for the 79M model. Rerun for 5M, from that checkout:

- the main accuracy run (`evals/run_eval.py main-5m --model maia3-5m --device mps --games 2000 --eps 0.002`), about 45 minutes at 1,450 evaluations a second;
- the whole-game run (`evals/run_games.py games-5m --model maia3-5m --device mps --games 60 --eps 0.002`);
- `offset`: refit `analysis/piece_count_offset.py` on the 5M results;
- the policy baseline on a large sample (20,000 games or more per month, from a month in the training period and from October 2026), to settle whether there is any drift worth chasing.

The first argument of the two eval scripts names the results folder under `evals/results/`; use new names so the stored 79M runs are not overwritten.

### 2. Data builder

Stream Lichess months with the code of `maia3-deep-value/evals/fetch_games.py` (rated blitz, human players, ended on the board or on time).

- **Train:** September 2026 or earlier. **Test:** the existing October 2026 sample. Never the same game on both sides; split by game.
- A few board states per game (start with 4), since all board states of a game share one result.
- Oversample ply 60 on, where the error is; 18% of randomly drawn board states are there.
- Store per board state: the encoded input or the cached features, both ratings, the result for the mover, the move played, ply, pieces on the board, and whether it is late.
- Size to start: 200,000 games, 800,000 board states. At 1,450 a second that is about 10 minutes of forward passes for 5M.

### 3. Head-only training, `head-results`

The value head is `fc_value(relu(fc_value_hid(last_ln(x.mean(dim=1)))))` in `maia3/models.py`. For 5M both linear layers are 256 wide, 66,563 parameters in all. The whole layout is in [architecture.md](architecture.md). Keep `last_ln` frozen: the think-time head shares it.

- Cache the output of `last_ln` (256 numbers per board state) with a forward hook, once, into `data/cache/`.
- Train `fc_value_hid` and `fc_value` from their released weights on the cached features: cross-entropy on (loss, draw, win) for the mover. Each pass over the data takes seconds.
- Start at learning rate 1e-4 with AdamW and early stopping on held-out games; also try training only `fc_value`.
- Save the result as one full checkpoint in `checkpoints/`: the released state dict with the two head layers replaced.

### 4. Checks before believing any number

- **Encoding:** the builder's inputs must give the same value and policy as `deep_value.Maia.evaluate` on the same board states, to rounding.
- **Label order:** the value logits are (loss, draw, win) for the mover. Confirm by computing the released 79M model's cross-entropy on the `maia3-deep-value` main-run board states with the new pipeline: it must reproduce 0.7360.
- **Cached features:** the head applied to cached features must equal the model's own value output.
- **Policy untouched:** for head-only arms, the saved checkpoint's policy output must equal the released model's exactly.
- **No leak:** no game id on both sides of the split.

### 5. Evaluate `head-results` and `tree-370-of-head-results`

- `head-results`: all three measures.
- `tree-370-of-head-results`: pass the saved checkpoint to `DeepValue`. The `Maia` wrapper in `deep_value/engine.py` loads checkpoints by name, so this needs a small subclass or a `load_state_dict` on `Maia.model` after construction.

### 6. `head-tree`, distillation

- Label board states with the deep value. At `eps` 0.05 (16 evaluations) the deep value is already within 1.4 points of the full tree on average; 100,000 board states cost 1.6 million evaluations, about 20 minutes for 5M.
- Train the head on these targets (cross-entropy against the tree's win, draw, loss), alone and mixed with game results.
- Evaluate as `head-results`. If it works, the fine-tuned head can label the next round.

### 6b. `squares-tree`, a value head that reads all 64 squares

The released value head sees only the mean of the 64 square vectors ([architecture.md](architecture.md)). With the body frozen, this arm tests whether the squares hold information the mean loses.

- Keep the released value head. Add a second path: linear per square (`d` to 32), flatten to 2,048, linear to 128, ReLU, linear to 3, added to the released head's logits. About 280,000 new weights for 5M.
- Initialise the last new layer to zero, so training starts from exactly the released model.
- No feature cache: run the frozen body forward each step (about 2,400 positions a second for 5M, 6 minutes per pass over 800,000 board states).
- Train it both ways, on game results and towards the deep value, and compare with `head-results` and `head-tree`. Watch held-out loss closely: the head is four times larger and game results are noisy.
- The checkpoint has an extra layer, so it needs a small subclass of the model to load. It is still one model and one forward pass, and the policy is unchanged.

Done on 28 November 2026, with the added tower arms (`tower2-tree`, `tower4-tree`: a retrained copy of the last blocks, used for the value only). Neither beat `head-tree`: see [results.md](results.md).

### 6c. Tree sizes and the value's history

Done on 29 November 2026 ([results.md](results.md)): a tree of about 8 evaluations has the full tree's stability, and averaging the head's value with its value one ply before removes the zig-zag at one evaluation without adding accuracy. From here on every result is reported with its inference cost per position (model evaluations).

### 7. History head (`history*`) and whole-model training (`all-*`)

Done on 29 November 2026 ([results.md](results.md), steps 7a and 7b). The two arms answer different questions and can be combined.

| | `all-*` | `history*` |
| --- | --- | --- |
| What trains | every weight of the model | a new small head; the model is untouched |
| What the value reads | the position | the position's value and the value at earlier plies of the game |
| Policy | changes, so it is measured as pass or fail | bit-identical |
| Value depends on how the position was reached | no | yes |
| Question | is the frozen body the limit? | does the value's own history remove the zig-zag? |

- **`history*`** (`finetune/history.py`, `scripts/train_history.py`): the ordinary head gives the base value; the history head corrects it from the base values at the 1 to 8 board states before. Names: `history1-` sees one ply back, `history8-` eight; `history8-features-` also reads the 256 features; `-tree` is trained towards the tree, `-results` towards results; `-on-<arm>` sits on a fine-tuned model.
- **`all-*`** (`scripts/train_all.py`): the move played plus the value loss with weight 1 (not the paper's 0.1, since changing the body for the value is the point), learning rate 1e-5 for the body and 1e-4 for the value head, 4 passes over the 300,001 labelled board states. `all-tree` towards the tree, `all-results` towards results.
- Every result is reported with its inference cost per position.

Step 7c, done on 30 November 2026: the tree with `history1-tree` at its nodes (`tree-<n>+history1`); see [results.md](results.md).

### 8. Repeat on 79M

Repeat the winning arm on the 79M model. Head-only fits the Mac (about 65 minutes per million board states of forward passes). A whole-model fine-tune runs at 62 positions a second there, so 5 million positions is about 22 hours; use a Colab GPU for that.

## Backlog

- **Weight of the value loss in `all-*` (asked 30 November 2026). Done on 79M the same day**: `all-tree-w0.1` against `all-tree`, in the first section of [results.md](results.md). The weight makes no measurable difference to the value or the policy, on 5M (run 1 December 2026, `scripts/run_5m_w01.sh`) or on 79M.

## Risks

- **The cause of the lean is unknown** ([findings.md](findings.md), section 4). If `head-results` still leans after training on results that include late-game board states, look at the training signal before scaling up.
- **A bias fix alone leaves most of the zig-zag** (findings, section 6). Training on game results may do no better than the offset of `offset`; `head-tree` exists for that reason.
- **A frozen body may not carry what the head needs.** If head-only fails and the offset of `offset` works, the information is in piece count and the body's pooled features lose it; the whole-model fine-tune is then the test.
- **Unknown training details.** The released checkpoints may not have used exactly the filters the paper describes.
