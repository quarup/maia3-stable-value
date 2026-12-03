"""The deep value with a fine-tuned checkpoint at the nodes (`tree-370-of-head-results`, `tree-<n>+history1`), using the eval scripts in evals/tree-value.

Runs evals/tree-value/run_eval.py or run_games.py unchanged except that the model they construct is loaded from
the checkpoint. Results go to evals/results/<name>/ (not to evals/tree-value/results, which holds the plain trees),
in the same row format, on the same October games.

    python scripts/run_deep.py eval  main-5m-head-results  --checkpoint checkpoints/maia3-5m-value-head-results.pt --games 2000
    python scripts/run_deep.py games games-5m-head-results --checkpoint checkpoints/maia3-5m-value-head-results.pt --games 60
"""

from __future__ import annotations

import os
import sys

from finetune import TREE_EVALS, OCT_SAMPLE, ROOT
from finetune.model import load_maia

sys.path.insert(0, str(TREE_EVALS))
import run_eval  # noqa: E402
import run_games  # noqa: E402


def main():
    which, argv = sys.argv[1], sys.argv[2:]
    i = argv.index("--checkpoint")
    checkpoint = os.path.abspath(argv[i + 1])
    argv = argv[:i] + argv[i + 2:]
    if "--model" not in argv:
        argv += ["--model", "maia3-5m"]
    if "--device" not in argv:
        argv += ["--device", "mps"]
    if "--data" not in argv:
        argv += ["--data", str(OCT_SAMPLE)]
    if "--eps" not in argv:
        argv += ["--eps", "0.002"]
    module = {"eval": run_eval, "games": run_games}[which]
    module.Maia = lambda model, device="cpu": load_maia(model, device=device, checkpoint=checkpoint, corrected=True)
    module.RESULTS = ROOT / "evals" / "results"                # this repo's runs, not the plain trees of evals/tree-value
    os.chdir(ROOT)
    sys.argv = [module.__file__] + argv
    module.main()


if __name__ == "__main__":
    main()
