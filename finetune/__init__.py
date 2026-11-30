"""Fine-tuning the Maia-3 value head: data builder, feature cache, head training and the measures."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEEP = ROOT.parent / "maia3-deep-value"          # the sibling checkout: eval scripts, games and stored results
CACHE = ROOT / "data" / "cache"
CHECKPOINTS = ROOT / "checkpoints"
# Tree arms are named by their inference cost: tree-<model evaluations per position>. The tree's own setting is
# eps, the share of probability it may leave unexplored; these are the mean evaluation counts of the 5M model.
TREE = {"0.5": 2, "0.2": 4, "0.1": 8, "0.05": 15, "0.02": 38, "0.01": 75, "0.005": 149, "0.002": 370}
OCT_SAMPLE = DEEP / "evals" / "data" / "games.jsonl"     # the 2,400 October 2026 games every arm is scored on
