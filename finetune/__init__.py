"""Fine-tuning the Maia-3 value: the data builder and cached tables, the trained parts (head, squares path, value
tower, history head), the measures, and what the report scripts read."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE_EVALS = ROOT / "evals" / "tree-value"      # the tree's eval scripts, the October games and the plain-tree runs
CACHE = ROOT / "data" / "cache"
CHECKPOINTS = ROOT / "checkpoints"
REPORT = ROOT / "data" / "report"              # the inputs of the report, small enough for git (scripts/export_report.py)
# Tree arms are named by their inference cost: tree-<model evaluations per position>. The tree's own setting is
# eps, the share of probability it may leave unexplored; these are the mean evaluation counts of the 5M model.
TREE = {"0.5": 2, "0.2": 4, "0.1": 8, "0.05": 15, "0.02": 38, "0.01": 75, "0.005": 149, "0.002": 370}
OCT_SAMPLE = TREE_EVALS / "data" / "games.jsonl"     # the 2,400 October 2026 games every arm is scored on
