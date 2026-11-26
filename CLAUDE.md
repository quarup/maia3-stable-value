# maia3-fine-tune

Experiment: does fine-tuning the Maia-3 value head remove the move-to-move zig-zag of its value, compared with the tree of `maia3-deep-value`?

## State

Nothing is trained and there is no training code yet. The repo was seeded on 26 November 2026 from an investigation done in the `maia3-deep-value` checkout.

- [docs/findings.md](docs/findings.md): what was measured, with numbers. Read it first.
- [docs/plan.md](docs/plan.md): the goal, the arms, the steps in order, the checks, and one question still open for the user.
- [docs/architecture.md](docs/architecture.md): the model's shared body and heads by size, what head-only fine-tuning touches, and how legal moves are handled.
- [analysis/](analysis/): the scripts behind the findings. They run from the `maia3-deep-value` checkout, not from here (see its README).
- `data/samples/`: 200 Lichess blitz games each from June 2022 and June 2024, in the format of `maia3-deep-value/evals/data/games.jsonl`.
- `finetune/`, `scripts/`, `tests/`: empty, for the code to come.

The next step is step 0 and step 1 of the plan: set up the environment, then the 5M baselines.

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
