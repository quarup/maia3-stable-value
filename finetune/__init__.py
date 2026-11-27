"""Fine-tuning the Maia-3 value head: data builder, feature cache, head training and the measures."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEEP = ROOT.parent / "maia3-deep-value"          # the sibling checkout: eval scripts, games and stored results
CACHE = ROOT / "data" / "cache"
CHECKPOINTS = ROOT / "checkpoints"
OCT_SAMPLE = DEEP / "evals" / "data" / "games.jsonl"     # the 2,400 October 2026 games every arm is scored on
