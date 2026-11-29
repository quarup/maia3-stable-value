"""The one-move step for every arm: each legal move of a board state valued afresh, by the head and by its own tree.

The same board states as evals/tail_deep.py of maia3-deep-value (300 games drawn with seed 23, one ply each from
ply 8 on), so the numbers sit next to that repo's README table (79M). A row keeps every move:

    {"game", "ply", "pieces", "head", "deep", "p": [...], "v1": [...], "vd": [...], "kid_pieces": [...]}

Values are for the player to move. "head" and "deep" are the board state's own value head and deep value; v1 and
vd the same after each legal move; p the policy. The step of an estimate is its policy-weighted average after
the move minus its value before: 0 at every board state for a consistent value. Trees use --eps (0.01, as
tail_deep.py; the arms' own deep value uses 0.002).

    python scripts/one_move_step.py step-5m
    python scripts/one_move_step.py step-5m-3a --checkpoint checkpoints/maia3-5m-value-3a.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time

import chess

from deep_value import DeepValue, scalar
from finetune import OCT_SAMPLE, ROOT
from finetune.data import read_games
from finetune.model import load_maia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="results go to evals/results/<name>/")
    ap.add_argument("--checkpoint")
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--head-only", action="store_true", help="no trees: deep and vd are left out (one-evaluation arms)")
    a = ap.parse_args()
    folder = ROOT / "evals/results" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "shard-0-of-1.jsonl"
    done = {json.loads(l)["game"] for l in open(out)} if out.exists() else set()
    picks = random.Random(23).sample(read_games(OCT_SAMPLE), a.positions)          # as evals/tail_deep.py
    maia = load_maia(a.model, device=a.device, checkpoint=a.checkpoint)
    (folder / "run.json").write_text(json.dumps({"model": maia.name, "eps": a.eps, "positions": a.positions}))
    t0, n = time.time(), 0
    for g in picks:
        if g["id"] in done:
            continue
        moves = g["moves"].split()
        ply = random.Random(g["id"] + "tail").randrange(8, len(moves))
        b = chess.Board()
        for u in moves[:ply]:
            b.push_uci(u)
        we, be = g["white_elo"], g["black_elo"]
        white = b.turn == chess.WHITE
        e = maia.evaluate([b], we if white else be, be if white else we)[0]
        kids = []
        for uci, _ in e.policy:
            nb = b.copy()
            nb.push_uci(uci)
            kids.append((nb, we, be))
        deep = DeepValue(maia, eps=1.0 if a.head_only else a.eps)          # eps 1: the tree is the board state alone
        est = deep.value_many(kids)
        mover = lambda wdl: scalar(wdl) if white else 1.0 - scalar(wdl)
        row = {"game": g["id"], "ply": ply, "pieces": chess.popcount(b.occupied), "head": round(e.expected, 5),
               "p": [round(p, 7) for _, p in e.policy], "v1": [round(mover(x.zero_hop), 5) for x in est],
               "kid_pieces": [chess.popcount(k[0].occupied) for k in kids], "evals": deep.evals}
        if not a.head_only:
            root = DeepValue(maia, eps=a.eps).value(b, we, be)
            row.update(deep=round(mover(root.wdl), 5), vd=[round(mover(x.wdl), 5) for x in est])
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
        if n % 20 == 0:
            print(f"{n} positions  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done: {n} new positions in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
