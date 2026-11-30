"""Step 6: label September training board states with the deep value of the released model (the targets of every `*-tree` arm).

The board states are rows of the cached `train` table, so their features are already there. Games are taken in
one fixed shuffled order (seed 6) until --states rows are covered, every table row of a game together; a smaller
--states therefore labels a subset of a larger one, and the validation games (finetune.train.is_val) are a
tenth of either. Rows, one per board state, in data/cache/deep_labels/<name>.jsonl:

    {"game", "ply", "deep": [win, draw, loss], "zero_hop": [...], "nodes"}        triples are for White

    python scripts/label_deep.py eps0.05  --eps 0.05  --states 100000
    python scripts/label_deep.py eps0.002 --eps 0.002 --states 20000 --chunk 16
"""

from __future__ import annotations

import argparse
import json
import random
import time

import chess
import numpy as np

from deep_value import DeepValue
from finetune import CACHE
from finetune.data import load_table, read_games
from finetune.model import load_maia

LABELS = CACHE / "deep_labels"


def picked(table: dict, states: int) -> list[tuple[int, list[int]]]:
    """(game index, its plies in the table) in the fixed order, until `states` rows are covered."""
    by_game: dict[int, list[int]] = {}
    for g, t in zip(table["game"].tolist(), table["ply"].tolist()):
        by_game.setdefault(g, []).append(t)
    order = sorted(by_game)
    random.Random(6).shuffle(order)
    out, n = [], 0
    for g in order:
        if n >= states:
            break
        out.append((g, sorted(by_game[g])))
        n += len(by_game[g])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--states", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=96, help="board states valued together")
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--rows-model", default="maia3-5m", help="whose cached `train` table names the rows (the rows are the same for every model)")
    a = ap.parse_args()
    table = load_table("train", a.rows_model)
    picks = picked(table, a.states)
    ids = table["ids"]
    want = {str(ids[g]) for g, _ in picks}
    games = {}
    for line in open(CACHE / "games_2026-09.jsonl"):
        g = json.loads(line)
        if g["id"] in want:
            games[g["id"]] = g
    LABELS.mkdir(parents=True, exist_ok=True)
    out = LABELS / f"{a.name}.jsonl"
    done = {(r["game"], r["ply"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [(str(ids[g]), t) for g, plies in picks for t in plies if (str(ids[g]), t) not in done]
    print(f"{a.name}: eps {a.eps}, {sum(len(p) for _, p in picks)} board states of {len(picks)} games, {len(jobs)} to do", flush=True)
    maia = load_maia(a.model, device=a.device)
    r4 = lambda w: [round(float(x), 5) for x in w]
    t0, n, evals, last = time.time(), 0, 0, time.time()
    for s in range(0, len(jobs), a.chunk):
        part = jobs[s:s + a.chunk]
        pos = []
        for gid, t in part:
            g = games[gid]
            b = chess.Board()
            for u in g["moves"].split()[:t]:
                b.push_uci(u)
            pos.append((b, g["white_elo"], g["black_elo"]))
        deep = DeepValue(maia, eps=a.eps)
        est = deep.value_many(pos)
        evals += deep.evals
        with open(out, "a") as f:
            for (gid, t), e in zip(part, est):
                f.write(json.dumps({"game": gid, "ply": t, "deep": r4(e.wdl), "zero_hop": r4(e.zero_hop), "nodes": e.nodes}) + "\n")
        n += len(part)
        if time.time() - last > 120:
            last = time.time()
            el = last - t0
            print(f"   {n}/{len(jobs)}  {evals / n:.0f} evals/state  {evals / el:.0f} evals/s  "
                  f"about {(len(jobs) - n) * el / n / 60:.0f} min left", flush=True)
    print(f"done: {n} board states, {evals} evals, {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
