# maia3-stable-value

Experiment: does fine-tuning the Maia-3 value head remove the move-to-move zig-zag of its value, compared with the tree value? And the package that came out of it, `stable_value/`.

On 3 December 2026 `maia3-tree-value` (GitHub `quarup/maia3-tree-value`, first called `maia3-deep-value`; local checkout `../maia3-deep-value`) was merged into this repo, which is now the only one. Nothing here reads that checkout any more. Its tree, Maia-3 wrapper and CLI are in `stable_value/`, its tests in `tests/`, its eval scripts, October games and stored runs in `evals/tree-value/`, its docs in `docs/tree-value/` and its README in `docs/tree-value.md`. The GitHub repo `quarup/maia3-tree-value` was deleted the same day. This repo was made public, and the wheel is attached to the release `v0.1.0`.

## State

The experiments are finished (5M: every arm; 79M: the main arms) and the repo was cleaned up for other readers on 1 December 2026. Nothing is running. [docs/results.md](docs/results.md) is the single report; there is no `results/` directory and no plan document any more.

The result in short, the same on both models:

- No value that reads the position alone at one evaluation removes the zig-zag. Training the head on results only reduces the lean (gone from ply 60 on, unchanged before); training it towards the tree stops well short of the tree; more to read, more labels and training every weight all stop at the same place.
- A history head of 707 weights (`history1-tree`: the base value now and one ply earlier) matches the tree's stability over the move played at one evaluation, at the price of a value that depends on the path.
- A tree of about 8 evaluations (`tree-8`) has the full tree's stability over the move played and three quarters of its accuracy gain; with the history head at its nodes about 2 evaluations are enough.
- The value-loss weight (1 against the paper's 0.1) makes no measurable difference.

A 79M `all-results` was queued and cancelled by the user; it is not wanted.

Added after the clean-up (1 to 2 December 2026): the trees with the history head at about 15, 38 and 75 evaluations, on the released and the all-weights model, on both models (`tree-<n>+history1`, `tree-<n>+history1-on-all-tree`; the 79M ones were run on Colab with `colab/run_79m_trees.ipynb`, worker `scripts/colab_trees_79m.sh`, history heads from `colab/heads/`). The report reads how deep each stored tree run went from its `run.json`. The README's example chart `docs/example.png` (Maia-3 against Stable Value, `tree-75+history1`, on one level stretch of a 79M game) is drawn by `python scripts/plot_example.py`; its diagrams `docs/img/tree.svg` (a copy of `docs/tree-value/img/tree.svg`, drawn by `docs/tree-value/make_diagram.py`) and `docs/img/smoothed.svg` (hand-written, numbers from `games-79m-history1-tree`) are static. In the README, "Tree Value" is the plain tree (`tree-<n>`) and "Stable Value" the tree with the history head (`tree-<n>+history1`). The figure `docs/cost-vs-step.png` (stability and accuracy against inference cost, shown in the README only) is drawn by `python scripts/plot_cost_vs_step.py` from the tables. The section "What an evaluation costs in time" in docs/results.md has CPU timings measured once on the user's Mac (typed in, not generated). The 79M plain `tree-38` one-move step was never measured (the user has Colab cells for it, writing `step-79m-tree-38`).

## Arm names

A name reads: what is trained, then what it is trained towards.

- `released`: the model as released. `offset`: its value with the three-number piece-count offset.
- `tree-<n>`: the deep value at about n model evaluations per position (`finetune.TREE` maps eps to n; `tree-370` is the full tree, eps 0.002). `tree-370-of-head-results`: the tree with a trained head at its nodes. `tree-<n>+history1`: the tree with `history1-tree` at its nodes.
- `head-`, `squares-`, `tower<k>-`, `all-`, `history<k>-`, `history8-features-`: what is trained (the value head; an added path over the 64 squares; a copy of the last k blocks; every weight; a history head seeing k plies back; the same also reading the 256 features).
- `-tree`, `-results`, `-mix`: trained towards the labels of `tree-15` of the released model, the game results, or half of each. A suffix such as `-300k` is the number of training positions when not the arm's usual one; `a-on-b` is trained on top of b.
- Checkpoints are `checkpoints/<model>-value-<arm>.pt`, cached tables `data/cache/<table>_<5m|79m>[-<arm>].npz`, result rows `evals/results/{step,games,main}-<5m|79m>-<arm>`.
- In report tables the user wants the columns "Training positions" and "Inference cost per position" (not "training rows" or "evaluations in use"), and counts instead of long descriptions of a sample.

## The report and how it is rebuilt

- [docs/findings.md](docs/findings.md): what was measured before training. Read it first.
- [docs/results.md](docs/results.md): the tables of every arm with short summaries (simplified on 8 December 2026; the long analysis sections are in git history, last at commit 478bbf1). Five blocks of it are generated, between marker comments; the rest is typed in.
  - `python scripts/main_arms.py both` writes the tables of arms on both models, one per section of the report (`arms-board`, `arms-history`, `arms-tree`, `arms-stable`: every arm by kind of value). The arms and their descriptions are the `ARMS` dict of that script, the tables and their rows its `SECTIONS` dict.
  - `python scripts/breakdowns.py` writes the appendix (`breakdowns`: the 5M arms by game stage).
  - `tests/test_report.py` rebuilds all of them and fails if anything differs from what the report shows. Run `pytest` after any change to the report code. A changed number is a bug, not a result.
- Both scripts read `evals/results/` and `data/report/`, which are in git, so the tables rebuild from a fresh clone. `data/report/` (70 MB) is a slim copy written by `python scripts/export_report.py`: the released models' October tables without the cached features, each trained arm's value logits on those positions (float32), and the plain-tree runs of `evals/tree-value/results` gzipped. The report reads it first (`finetune/arms.py`), so a new or retrained arm does not show until the export is rerun; the export itself needs `data/cache/` and the checkpoints.
- Accuracy in the tables is in points as a change from `released` (value: root of the MSE, the MSE's interval converted; policy: top-1).
- [docs/architecture.md](docs/architecture.md): the model's shared body and heads by size, what head-only fine-tuning touches, and how legal moves are handled.

## The package

- `stable_value/`: what users install. `api.py` (`StableValue(model, eps, smoothed, device, batch)` with `value(board, white_elo, black_elo)` and `game(...)`, returning `Value` with win/draw/loss and `white` for White; one cache per game, cleared by `game()`, `reset()` and by `value()` on a board state of another game), `tree.py` (`TreeValue`, the tree), `engine.py` (`Maia`, the only file that runs the model), `smoothing.py` (the 707-weight head, k = 1 only: `HistoryHead`, `inputs`, `SmoothedMaia`), `cli.py` (`stable-value`), and `heads/maia3-5m.pt`, `heads/maia3-79m.pt` (the `value_history.` tensors of `history1-tree`, without the prefix; the 79M one is `colab/heads/maia3-79m-history1-tree.pt`).
- Names: "Tree Value" is `smoothed=False`, "smoothed predictions" `eps=None, smoothed=True`, "Stable Value" the default (`smoothed=True`, a tree). eps against inferences per board state: 0.5 2, 0.2 4, 0.1 8, 0.05 15, 0.02 38, 0.01 75 (`stable_value.EVALS`, `finetune.TREE`).
- `pyproject.toml` builds a wheel of `stable_value/` and the heads only (about 40 KB; `pip wheel . --no-deps -w dist`). Dependencies: `maia3` (a GitHub archive URL: it is not on PyPI, which is why PyPI refuses the package as it stands), `torch`, `chess`, `numpy`. The venv has it installed editable.
- `finetune/` is not installed. Scripts need the repo root on the path: `PYTHONPATH=.` (`run_lib.sh` exports it, pytest adds it itself). This machine's `.venv` has `maia3-ft-root.pth` adding the root, so `python scripts/...` works here as before.
- Tests: `tests/test_api.py` (the interface, a hand-made evaluator), `tests/test_stored.py` (the 79M model reproduces `games-79m-history1-tree` on klZArXVF plies 63 to 73, fields `deep` and `zero_hop`, and a plain-tree row of `evals/tree-value/results/games`; runs when the 79M weights are downloaded or with `STABLE_VALUE_MODEL_TESTS=1`), and tree-value's own `test_tree`, `test_formula`, `test_edges`, `test_engine`, `test_cli`.

## Code

- `finetune/`: `data.py` (games to cached tables; the label order and the deep-value targets), `model.py` (checkpoint loading and saving), `train.py` (head training and the validation split), `squares.py`, `tower.py`, `history.py` (the added value parts; `load_maia` installs them from `value_squares.*`, `value_tower.*`, `value_history.*` keys, and `load_maia(..., corrected=True)` returns an evaluator with the history head's value), `measures.py` (stability, accuracy, the offset), `arms.py` (the value of any arm on a table, the stored tree rows), `report.py` (writing a marked block of the report).
- `scripts/`, data: `fetch_month.py`, `build_tables.py`, `label_deep.py` (takes `--part`, `--shard i/n`, `--reverse`, `--minutes`), `cache_squares.py`.
- `scripts/`, training: `train_head_results.py`, `train_head_tree.py`, `train_squares.py`, `train_tower.py`, `train_history.py`, `train_all.py` (takes `--model`, `--labels`, `--eval-every`, `--resume`, `--amp`, `--limit`).
- `scripts/`, report: `main_arms.py`, `breakdowns.py`, `export_report.py`.
- `scripts/`, measuring: `one_move_step.py` (every legal move valued afresh), `run_deep.py` (the deep value with a checkpoint at the nodes, through `evals/tree-value/run_eval.py` or `run_games.py`, writing to `evals/results/`), `checks.py` (the five checks).
- `scripts/`, running: `run_5m.sh` and `run_79m.sh` list the multi-command runs in order and skip every step whose output exists (`DRY=1` prints what is left to run; on the finished repo that is only the export and the report). `run_lib.sh` holds their shared functions. `colab_bundle.sh` packs the tree, the September games and the 79M labels and uploads them to the release `colab-bundle` for `colab/run_79m.ipynb`, which labelled the 79M positions and trained the 79M all-weights models (the user runs its cells; Colab secret `GITHUB_TOKEN`).
- `analysis/`: one-off scripts that only print (see its README). Three back sections that were cut from the results on 8 December 2026; the rest back the findings. All run from the repo root.
- `data/samples/`: 200 Lichess blitz games each from June 2022 and June 2024. `data/cache/` (ignored, 32 GB) holds the fetched months, the tables, the labels and the training caches; `checkpoints/` (ignored, 2.3 GB) every trained arm.
- A label set is `data/cache/deep_labels/<name>.jsonl` plus `<name>.part-*.jsonl`; always read it with `finetune.data.read_labels`. `eps0.05` holds 300,001 small-tree labels for 5M (`head-tree` uses the first 100,001), `79m-eps0.05` 623,144 for 79M. `*_hist` tables hold the base value at the board states before each row; `data/cache/enc_train*/` the encoded inputs for all-weights training.

## What is settled

- The user's first hypothesis (the value head is off because the games are recent) was tested and is wrong: the lean is identical on 2022, 2024 and 2026 games.
- The lean is a late-game error: about 4 points in favour of the player to move from ply 60 on, real against game results, in the 5M, 23M and 79M models alike. Why it exists is still unknown.
- The policy shows no drift either: top-1 is 55.17% on both June 2024 and October 2026 (20,000 games each).
- The goal is stability of the value from move to move at about the same accuracy. Accuracy gains are not required.
- The result must be one model: a single checkpoint with both heads in use.
- The policy is measured in every arm.
- The one-move step (the policy-weighted average value after the move minus the value before, ideal 0) is the stability measure to lead with: unlike the change over the move played, all of its spread is the model's.
- Report every result with its inference cost per position (model evaluations): the user wants to choose between (a) the deep value, (b) one evaluation with history, (c) both.
- Training board states must be drawn from the whole game, not from ply 8 on: a head trained from ply 8 was badly wrong on the first 8 plies, which the stability measure includes.

## Related code on this machine

- `evals/tree-value/`: the plain tree's eval scripts (run from the repo root; they write to `evals/tree-value/results/`), the 2,400 October games (`data/games.jsonl`, `finetune.OCT_SAMPLE`) and the stored runs (`games`, `main` for 79M, `games-5m`, `main-5m` for 5M, `tail_deep`, ...). `finetune.TREE_EVALS` points there. [docs/tree-value.md](docs/tree-value.md) defines the terms used here.
- `../maia3-deep-value`: the old local checkout, no longer used; its GitHub repo is deleted.
- Upstream Maia-3 (`CSSLab/maia3`) is installed as the `maia3` package in the venv; the model is `maia3/models.py`. Upstream has no training code. `../maia3` is a different project of the user's, not an upstream checkout.
- The Hugging Face cache holds the 5M, 23M and 79M checkpoints.

## Working rules

- No number in docs/results.md may change through a refactor. Do not retrain or rerun a model to regenerate the report.
- Keep everything in this repo: the virtual environment in `.venv/`, encoded data and cached features in `data/cache/`, checkpoints in `checkpoints/`. All three are ignored by git.
- Split train and test by game, and keep October 2026 as the test month.
- Run the five checks (encoding, label order, cached features, policy untouched, no leak: `scripts/checks.py`) before reporting any trained result.
- Value logits are ordered (loss, draw, win) for the player to move; the board is flipped to the mover's side.
- Report intervals from resampling whole games, as `evals/tree-value/report.py` does.
- `maia3` is AGPL-3.
- The user edits README.md themselves and commits only on request.
