# maia3-stable-value

Experiment: does fine-tuning the Maia-3 value head remove the move-to-move zig-zag of its value, compared with the tree of `maia3-deep-value`?

## State

Steps 0 to 7c of the plan are done on the 5M model, and the main arms are done on the 79M model (30 November 2026): `released`, `head-tree`, `all-tree`, `all-tree-w0.1`, `history1-tree`, `tree-2+history1`, `tree-8`, `tree-370`. Still to do, in order: a code clean-up, then a summary report.

Result of the 79M run in one line: it repeats 5M (trained heads stop well short of the tree, all weights equal the head alone, `history1-tree` and `tree-8` match the full tree over the move played), and the value-loss weight (1 against the paper's 0.1) makes no measurable difference. `python scripts/main_arms.py both` regenerates `results/main-arms-{5m,79m}.md` and the side-by-side table at the top of [docs/results.md](docs/results.md) (between the `models-table` markers); `scripts/run_79m.sh` and `scripts/run_79m_w01.sh` are the 79M pipeline. The same command also writes the table of every arm on both models (`models-all` markers; 5M step width, accuracy and policy cells come from `docs/arms-table.md`). Added on 1 December 2026: `history1-tree-on-all-tree` for 79M (`scripts/run_79m_history_on_all.sh [all-tree|all-results]`) and `tree-{2,4,8}+history1-on-all-tree` for both models (`scripts/run_tree_history_on_all.sh {5m,79m}`): the all-weights model adds nothing to the history arms. 5M `all-tree-w0.1` (`scripts/run_5m_w01.sh`) was run the same day: the value-loss weight makes no difference on 5M either. A 79M `all-results` was queued and cancelled by the user before it started; it is not wanted.

## Arm names

Arms were renamed on 30 November 2026; the numbered names (1, 1b, 2, 3a to 3d, 4, 5, 6) are gone from code, files and docs. A name reads: what is trained, then what it is trained towards.

- `released`: the model as released. `offset`: its value with the three-number piece-count offset.
- `tree-<n>`: the deep value at about n model evaluations per position (`finetune.TREE` maps eps to n; `tree-370` is the full tree, eps 0.002). `tree-370-of-head-results`: the tree with a trained head at its nodes. `tree-<n>+history1`: the tree with `history1-tree` at its nodes.
- `head-`, `squares-`, `tower<k>-`, `all-`, `history<k>-`, `history8-features-`: what is trained (the value head; an added path over the 64 squares; a copy of the last k blocks; every weight; a history head seeing k plies back; the same also reading the 256 features).
- `-tree`, `-results`, `-mix`: trained towards the labels of `tree-15` of the released model, the game results, or half of each. A suffix such as `-300k` is the number of training positions when not the arm's usual one; `a-on-b` is trained on top of b.
- The table with weights, training positions, inference cost per position and the three headline metrics is at the top of [docs/results.md](docs/results.md). Its source is the plain Markdown table in `docs/arms-table.md`; edit that and run `python scripts/arms_table.py`, which writes the coloured HTML between the `arms-table` markers. Accuracy there is in points as a change from `released` (value: root of the MSE; policy: top-1). Checkpoints are `checkpoints/maia3-5m-value-<arm>.pt`, cached tables `data/cache/<table>_5m-<arm>.npz`, result rows `evals/results/{step,games,main}-5m-<arm>`.
- In report tables the user wants the columns "Training positions" and "Inference cost per position" (not "training rows" or "evaluations in use"), and counts instead of long descriptions of a sample.

## Files

- [docs/findings.md](docs/findings.md): what was measured before training, with numbers. Read it first.
- [docs/results.md](docs/results.md): the conclusions from the trained arms. Read it second, and add each new step's conclusions to it. The tables behind it are generated into `results/` (`step5-head-results.md` by `scripts/compare.py`, `step6-head-tree.md` and `step6b-squares-tower.md` by `scripts/eval_heads.py`); do not edit those by hand.
- [docs/plan.md](docs/plan.md): the goal, the arms, the steps in order and the checks.
- [docs/architecture.md](docs/architecture.md): the model's shared body and heads by size, what head-only fine-tuning touches, and how legal moves are handled.
- [analysis/](analysis/): the scripts behind the findings. They run from the `maia3-deep-value` checkout, not from here (see its README).
- `finetune/`: the data builder (`data.py`), checkpoint loading and saving (`model.py`), head training (`train.py`), the three measures (`measures.py`).
- `scripts/`: `fetch_month.py`, `build_tables.py`, `train_head_results.py`, `checks.py` (the five checks), `run_deep.py` and `run_deep_arms.sh` (deep value with a checkpoint), `one_move_step.py` (every legal move valued afresh, for the one-move step), `compare.py`, `baseline_vs_findings.py`.
- `data/samples/`: 200 Lichess blitz games each from June 2022 and June 2024. `data/cache/` (ignored) holds the fetched months and the cached tables; `checkpoints/` (ignored) holds `maia3-5m-value-head-results.pt` and its variants.
- Deep-value results: `tree-370` in `../maia3-deep-value/evals/results/{main,games}-5m`, `tree-370-of-head-results` in `evals/results/{main,games}-5m-head-results` here. One-move step rows: `evals/results/step-5m` (`released`, `offset`, `tree-75`) and `step-5m-head-results` (`head-results` and its tree).
- The one-move step (the policy-weighted average value after the move minus the value before, ideal 0 at every board state) is the stability measure to lead with: unlike the change over the move played, all of its spread is the model's. Width from 10th to 90th percentile: 15.3 points for `released`, 13.4 for `offset` and `head-results`, 1.9 for the tree arms.

Result of step 5 in one line: fine-tuning the head on game results removes the lean (mover drop from ply 60 on +9.5 to +0.9) at slightly better accuracy, but leaves most of the zig-zag (correlation of successive changes -0.65 to -0.45, against -0.09 for the deep value), about the same as the three-number offset of `offset`.

Result of step 6 in one line: training the head towards the deep value (`head-tree`) is steadier than training on results (one-move step 11.2 points wide against 13.4, released 15.3) at the same accuracy, but far from the tree (1.9), and the head cannot fit the tree's value even on its training positions, so its input (the mean over the 64 squares) looks like the limit. Tree size and label count barely matter.

Result of step 6b in one line: a path reading all 64 squares (`squares-tree`), a retrained copy of the last 2 or 4 blocks used for the value only (`tower2-tree`, `tower4-tree`) and three times the labels all stop where `head-tree` does (about 3.7 points from the tree on held-out board states, one-move step about 11 points wide), so the mean over squares is not the limit; the 79M head is no closer to its own tree and errs in the same positions.

Result of step 6c in one line: a tree of about 8 evaluations (`tree-8`, eps 0.1) has the full tree's stability over the move played (correlation −0.04) and three quarters of its accuracy gain, and even 2 evaluations beat every trained head; averaging the head with its value one ply earlier (0.7 and 0.3) also removes the zig-zag but adds no accuracy and makes the value depend on the path. Files: `scripts/tree_sizes.py`, `scripts/run_step_sizes.sh`, `scripts/history_fit.py`, `results/step6c-tree-sizes.md`, `evals/results/step-5m-tree-*`.

Result of step 7 in one line: a history head of 707 weights (`history1-tree`: the base value now and one ply earlier, trained towards the tree, model untouched) matches the tree's stability over the move played at one evaluation (sd 4.9, correlation −0.08) with slightly better accuracy, at the price of a value that depends on the path; training all weights (`all-tree`, `all-results`) equals training the head alone and costs under 0.1 point of policy top-1. Files: `finetune/history.py`, `scripts/train_history.py`, `scripts/train_all.py`, `scripts/run_all_weights.sh`, `results/step7-history.md`, `results/step7-all-weights.md`; `*_hist` tables hold the base value at the 8 board states before each row; `data/cache/enc_train/` the encoded inputs. Report every result with its inference cost per position (model evaluations): the user wants to choose between (a) the deep value, (b) one evaluation with history, (c) both.

Result of step 7c in one line: with the history head `history1-tree` at every node (a node's earlier ply is its parent, no extra evaluations) a tree of about 2 evaluations is as steady over the move played as the full tree (sd 4.8, correlation 0.00) and keeps the 2-evaluation tree's accuracy gain (MSE ×1000 −2.3); it adds no accuracy at any size and changes nothing from about 15 evaluations on. Files: `scripts/run_tree_history.sh`, `scripts/tree_history.py`, `results/step7c-tree-history.md`, `evals/results/{games,main}-5m-history1-tree`, `evals/results/step-5m-tree-*+history1`; `load_maia(..., corrected=True)` returns the evaluator with the corrected value (`finetune.history.HistoryMaia`).

79M on Colab (run 30 November 2026; the two all-weights checkpoints are in `checkpoints/`): `colab/run_79m.ipynb` labels the training positions with the 79M tree and trains `all-tree` for 79M (one pass over 623,144 positions, each seen once). The repo is private, so `sh scripts/colab_bundle.sh` packs the working tree, the September games and the 79M labels into `data/cache/colab/maia3-ft-colab.tar.gz` and uploads it to the release `colab-bundle` of the GitHub repo, from where the first cell downloads it with a GitHub token (Colab secret `GITHUB_TOKEN`, or asked for); the user runs the cells (Colab kernel from VS Code) and saved cell outputs can be read from the notebook file. A label set is `data/cache/deep_labels/<name>.jsonl` plus `<name>.part-*.jsonl`; always read it with `finetune.data.read_labels`. `label_deep.py` takes `--part`, `--shard i/n`, `--reverse`, `--minutes`; `train_all.py` takes `--model`, `--labels`, `--eval-every`, `--resume`, `--amp`, `--limit` (encoded inputs for other label sets go to `data/cache/enc_train-<labels>/`).

Step 6b files: `finetune/squares.py` and `finetune/tower.py` (the extra value paths; `load_maia` installs them from `value_squares.*` and `value_tower.*` keys), `scripts/cache_squares.py`, `scripts/train_squares.py`, `scripts/train_tower.py`, `scripts/run_300k.sh`, `scripts/residual_by_situation.py`. `data/cache/deep_labels/eps0.05.jsonl` holds 300,001 small-tree labels; `head-tree` uses the first 100,001.

Step 6 files: `scripts/label_deep.py` (deep-value targets in `data/cache/deep_labels/`), `scripts/train_head_tree.py`, `scripts/eval_heads.py`, `finetune/report.py` (cell colours of the report tables).

Training board states must be drawn from the whole game, not from ply 8 on: a head trained from ply 8 was badly wrong on the first 8 plies, which the stability measure includes.

## What is settled

- The user's first hypothesis (the value head is off because the games are recent) was tested and is wrong: the lean is identical on 2022, 2024 and 2026 games.
- The lean is a late-game error: about 4 points in favour of the player to move from ply 60 on, real against game results, in the 5M, 23M and 79M models alike.
- The same check on the policy head found no drift either: top-1 accuracy on October 2026 games is no lower than on June 2024 games. The samples are small (200 games), so the plan repeats it at scale.
- The goal is stability of the value from move to move at about the same accuracy. Accuracy gains are not required.
- The result must be one model: a single checkpoint with both heads in use.
- The policy is measured in every arm.
- The user chose to start with the 5M model, and agreed to start with the value head only.

## Related code on this machine

- `../maia3-deep-value`: the deep value, the `Maia` wrapper (`deep_value/engine.py`, the only file that touches the model), the eval scripts and their stored results. Its README defines the terms used here.
- Upstream Maia-3 (`CSSLab/maia3`) is installed as the `maia3` package in the `maia3-deep-value` venv; the model is `maia3/models.py`. Upstream has no training code. `../maia3` is a different project of the user's, not an upstream checkout.
- The Hugging Face cache holds the 5M, 23M and 79M checkpoints.

## Working rules

- Keep everything in this repo: the virtual environment in `.venv/`, encoded data and cached features in `data/cache/`, checkpoints in `checkpoints/`. All three are ignored by git.
- Split train and test by game, and keep October 2026 as the test month.
- Run the five checks in the plan (encoding, label order, cached features, policy untouched, no leak) before reporting any trained result.
- Value logits are ordered (loss, draw, win) for the player to move; the board is flipped to the mover's side.
- Report intervals from resampling whole games, as `maia3-deep-value` does.
- `maia3` is AGPL-3.
