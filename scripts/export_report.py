"""Write data/report/: the inputs of the report, small enough to keep in git, so that the generated tables of
docs/results.md rebuild from a fresh clone (scripts/main_arms.py, scripts/breakdowns.py, tests/test_report.py).

    python scripts/export_report.py

    tables/<table>_<5m|79m>.npz     the October (and June 2024) tables of the released models, without the cached features
    arms/<model>-<arm>.npz          each trained one-evaluation arm's (loss, draw, win) logits for the mover on
                                    `oct_large`, `oct_whole` and (5M) `oct_main` as float32, and the top-1 of its policy if it has its own
    deep-value/<run>/               the tree runs of the released models, copied (gzipped) from evals/tree-value/results
    whole_games.json                the ids of the 60 whole games those runs cover

Made from data/cache/, checkpoints/ and evals/tree-value/results, which it therefore needs. Run it again
after adding an arm; the report scripts read data/report/ first.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys

import numpy as np

from finetune import TREE_EVALS, REPORT, ROOT
from finetune.arms import WHOLE_GAMES, arm_file, available, slim, trained_logits, whole_game_ids
from finetune.data import load_table, table_path

sys.path.insert(0, str(ROOT / "scripts"))
from main_arms import ARMS, MODELS  # noqa: E402

TABLES = {"5m": ["oct_large", "oct_whole", "oct_main", "jun24_large"], "79m": ["oct_large", "oct_whole"]}
RUNS = ["games", "main", "games-5m", "main-5m", "tail_deep"]


def main():
    if REPORT.exists():
        shutil.rmtree(REPORT)                              # so that everything below is made from the sources
    (REPORT / "tables").mkdir(parents=True)
    (REPORT / "arms").mkdir()
    WHOLE_GAMES.write_text(json.dumps(whole_game_ids()))
    for run in RUNS:
        (REPORT / "deep-value" / run).mkdir(parents=True)
        for f in sorted((TREE_EVALS / "results" / run).glob("*.jsonl")):
            with open(f, "rb") as src, gzip.GzipFile(REPORT / "deep-value" / run / (f.name + ".gz"), "wb", mtime=0) as dst:
                shutil.copyfileobj(src, dst)
    for m in MODELS:
        model = f"maia3-{m}"
        tables = {}
        for name in TABLES[m]:
            tables[name] = t = load_table(name, model)
            np.savez_compressed(REPORT / "tables" / f"{name}_{m}.npz", **{k: v for k, v in t.items() if k != "feat"})
        for arm in ARMS:
            if arm in ("released", "offset") or arm.startswith("tree-") or not available(arm, "oct_large", model):
                continue
            names = [n for n in ("oct_large", "oct_whole", "oct_main") if n in tables and available(arm, n, model)]
            out = {name: trained_logits(arm, name, tables[name], model, stored=False).astype(np.float32) for name in names}
            if table_path("oct_large", f"{model}-{arm}").exists() and arm.startswith("all-"):
                out["top1"] = load_table("oct_large", f"{model}-{arm}")["top1"]
            np.savez_compressed(arm_file(arm, model), **out)
            print(f"{model} {arm}: {out['oct_large'].dtype}, {arm_file(arm, model).stat().st_size / 1e6:.1f} MB", flush=True)
    size = sum(p.stat().st_size for p in REPORT.rglob("*") if p.is_file())
    print(f"{REPORT}: {size / 1e6:.0f} MB in {sum(1 for p in REPORT.rglob('*') if p.is_file())} files (model sizes: {', '.join(slim('maia3-' + m) for m in MODELS)})")


if __name__ == "__main__":
    main()
