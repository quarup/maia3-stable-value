"""Build the cached tables in data/cache/ (see finetune/data.py for the columns).

    python scripts/build_tables.py oct_whole oct_main          # the October 2026 sample every arm is scored on
    python scripts/build_tables.py train oct_large jun24_large
    python scripts/build_tables.py oct_main --model maia3-79m  # for the label-order check
    python scripts/build_tables.py oct_whole oct_main oct_large --checkpoint checkpoints/x.pt --tag x

Tables:
    train        September 2026, 200,000 games, 2 board states uniformly from the whole game plus 2 from ply 60 on
    oct_large    October 2026, 20,000 games not in the 2,400-game sample, 8 board states per game
    jun24_large  June 2024 (inside Maia-3's training period), 20,000 games, 8 board states per game
    oct_main     the 2,400-game October sample, the 5 board states per game that evals/tree-value/run_eval.py scores
    oct_whole    the first 25 games per rating band of that sample, every board state (for stability)
    jun24_whole, jun22_whole   the 200-game samples in data/samples/, every board state (to recheck docs/findings.md)
"""

from __future__ import annotations

import argparse
import sys

from finetune import CACHE, TREE_EVALS, OCT_SAMPLE, ROOT
from finetune.data import build_table, plies_train, read_games, read_labels, save_table
from finetune.model import load_maia

sys.path.insert(0, str(TREE_EVALS))


def whole_games(games: list[dict], per_bin: int = 25) -> list[dict]:
    """The first `per_bin` games of each rating band (the file is ordered by band), as analysis/lean_by_year.py."""
    per = len(games) // 8
    return [g for b in range(8) for g in games[b * per:b * per + per_bin]]


def labelled_games(labels: str = "eps0.05") -> list[dict]:
    """The September games whose training board states all have a deep-value label of the set `labels`
    (scripts/label_deep.py), in file order."""
    have = set(read_labels(labels))
    ids = {g for g, _ in have}
    return [g for g in read_games(CACHE / "games_2026-09.jsonl")
            if g["id"] in ids and all((g["id"], t) in have for t, _ in plies_train(g))]


OPTS = {"labels": "eps0.05"}          # the label set whose games `train_hist` covers (--labels)

SPECS = {
    # the up to 8 board states before each row of the table of the same name, value logits only (finetune/history.py)
    "train_hist": (lambda: labelled_games(OPTS["labels"]), "train_hist"),
    "oct_large_hist": (lambda: read_games(CACHE / "games_2026-10.jsonl"), "uniform_hist"),
    "oct_main_hist": (lambda: read_games(OCT_SAMPLE), "eval_hist"),
    "train": (lambda: read_games(CACHE / "games_2026-09.jsonl"), "train"),
    "oct_large": (lambda: read_games(CACHE / "games_2026-10.jsonl"), "uniform"),
    "jun24_large": (lambda: read_games(CACHE / "games_2024-06.jsonl"), "uniform"),
    "oct_main": (lambda: read_games(OCT_SAMPLE), "eval"),
    "oct_whole": (lambda: whole_games(read_games(OCT_SAMPLE)), "all"),
    "jun24_whole": (lambda: whole_games(read_games(ROOT / "data/samples/games_2024-06.jsonl")), "all"),
    "jun22_whole": (lambda: whole_games(read_games(ROOT / "data/samples/games_2022-06.jsonl")), "all"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+", choices=list(SPECS))
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--checkpoint", help="a checkpoint saved by finetune.model.save_checkpoint")
    ap.add_argument("--tag", help="suffix of the table files when --checkpoint is given")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--labels", default=OPTS["labels"], help="the label set whose games `train_hist` covers")
    ap.add_argument("--one-back", action="store_true",
                    help="*_hist tables hold only the board state one ply before each row, not eight (for `history1-*` arms)")
    a = ap.parse_args()
    OPTS["labels"] = a.labels
    maia = load_maia(a.model, device=a.device, checkpoint=a.checkpoint)
    model = a.model if a.checkpoint is None else f"{a.model}-{a.tag}"
    for name in a.tables:
        games, mode = SPECS[name]
        games = games()
        if a.one_back and name.endswith("_hist"):
            mode += "1"
        print(f"{name}: {len(games)} games, mode {mode}, {maia.name}", flush=True)
        p = save_table(build_table(games, mode, maia, workers=a.workers, feat=not name.endswith("_hist")), name, model)
        print(f"   -> {p}", flush=True)


if __name__ == "__main__":
    main()
