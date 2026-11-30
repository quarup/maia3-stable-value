"""Step 6: label September training board states with the deep value of the released model (the targets of every `*-tree` arm).

The board states are the rows of the `train` table (finetune.data.plies_train of every September game). Games
are taken in one fixed shuffled order (seed 6) until --states rows are covered, every row of a game together; a
smaller --states therefore labels a subset of a larger one, and the validation games (finetune.train.is_val) are
a tenth of either. Rows, one per board state, in data/cache/deep_labels/<name>.jsonl:

    {"game", "ply", "deep": [win, draw, loss], "zero_hop": [...], "nodes"}        triples are for White

    python scripts/label_deep.py eps0.05  --eps 0.05  --states 100000
    python scripts/label_deep.py eps0.002 --eps 0.002 --states 20000 --chunk 16

A run skips what any file of the set already holds, so it can be stopped and restarted, and several runs can
share the work: --part writes to <name>.part-<part>.jsonl, --shard i/n takes every n-th board state still to do,
--reverse starts from the far end (a second machine then meets the first in the middle).

    python scripts/label_deep.py 79m-eps0.05 --eps 0.05 --states 623144 --model maia3-79m --device cuda \
        --part colab-0 --shard 0/4 --reverse
"""

from __future__ import annotations

import argparse
import json
import random
import time

import chess
from deep_value import DeepValue
from finetune import CACHE
from finetune.data import label_files, plies_train, read_games, read_labels
from finetune.model import load_maia

LABELS = CACHE / "deep_labels"


def picked(games: list[dict], states: int) -> list[tuple[int, list[int]]]:
    """(game index, its training plies) in the fixed order, until `states` rows are covered."""
    by_game = {i: [t for t, _ in plies_train(g)] for i, g in enumerate(games)}
    order = sorted(i for i, p in by_game.items() if p)
    random.Random(6).shuffle(order)
    out, n = [], 0
    for g in order:
        if n >= states:
            break
        out.append((g, by_game[g]))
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
    ap.add_argument("--part", help="write to <name>.part-<part>.jsonl, next to the main file")
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th board state still to do, starting at the i-th")
    ap.add_argument("--reverse", action="store_true", help="start from the far end of the order")
    ap.add_argument("--minutes", type=float, help="stop after this long (a speed test)")
    a = ap.parse_args()
    all_games = read_games(CACHE / "games_2026-09.jsonl")
    picks = picked(all_games, a.states)
    games = {all_games[g]["id"]: all_games[g] for g, _ in picks}
    LABELS.mkdir(parents=True, exist_ok=True)
    out = LABELS / (f"{a.name}.part-{a.part}.jsonl" if a.part else f"{a.name}.jsonl")
    done = set(read_labels(a.name))
    jobs = [(all_games[g]["id"], t) for g, plies in picks for t in plies]
    i, n_shards = map(int, a.shard.split("/"))
    jobs = [j for j in (jobs[::-1] if a.reverse else jobs)[i::n_shards] if j not in done]     # a shard is the same whatever is done
    print(f"{a.name}: eps {a.eps}, {sum(len(p) for _, p in picks)} board states of {len(picks)} games, "
          f"{len(done)} already in {len(label_files(a.name))} files, {len(jobs)} to do here -> {out.name}", flush=True)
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
        if a.minutes and time.time() - t0 > a.minutes * 60:
            break
        if time.time() - last > 120:
            last = time.time()
            el = last - t0
            print(f"   {n}/{len(jobs)}  {evals / n:.0f} evals/state  {evals / el:.0f} evals/s  "
                  f"about {(len(jobs) - n) * el / n / 60:.0f} min left", flush=True)
    el = time.time() - t0
    print(f"{'done' if n == len(jobs) else 'stopped'}: {n} board states, {evals} evals, {el / 60:.1f} min, "
          f"{evals / max(el, 1e-9):.0f} evals/s -> {out}", flush=True)


if __name__ == "__main__":
    main()
