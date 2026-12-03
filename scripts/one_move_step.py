"""The one-move step for every arm: each legal move of a board state valued afresh, by the head and by its own tree.

The same board states as evals/tree-value/tail_deep.py (300 games drawn with seed 23, one ply each from
ply 8 on), so the numbers sit next to that repo's README table (79M). A row keeps every move:

    {"game", "ply", "pieces", "head", "deep", "p": [...], "v1": [...], "vd": [...], "kid_pieces": [...]}

Values are for the player to move. "head" and "deep" are the board state's own value head and deep value; v1 and
vd the same after each legal move; p the policy. The step of an estimate is its policy-weighted average after
the move minus its value before: 0 at every board state for a consistent value. Trees use --eps (0.01, as
tail_deep.py; the arms' own deep value uses 0.002).

    python scripts/one_move_step.py step-5m
    python scripts/one_move_step.py step-5m-head-results --checkpoint checkpoints/maia3-5m-value-head-results.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time

import chess

from stable_value import TreeValue, scalar
from finetune import OCT_SAMPLE, ROOT
from finetune.data import read_games
from finetune.model import load_maia


def with_history(maia, picks, done, out):
    """The same rows for a checkpoint with a history head (finetune/history.py): "head" is the corrected value of
    the board state given the game so far, v1 the corrected value after each legal move, whose history then
    starts with this board state. One model evaluation per board state, as for any head."""
    import numpy as np
    from finetune.history import Runner, before
    run = Runner(maia, maia.history_state)
    K = run.head.k
    val = lambda p: p[:, 2] + 0.5 * p[:, 1]
    n = 0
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
        me, op = (we, be) if white else (be, we)
        e = maia.evaluate([b], me, op)[0]
        root_feat = run._feat.float().cpu().numpy()
        root = np.log(np.clip(np.array([[e.loss, e.draw, e.win]]), 1e-12, 1))
        prev = before(g, ply, K)
        pl, _ = run.base([x[0] for x in prev], [x[1] for x in prev], [x[2] for x in prev])
        hist = np.zeros((1, K, 3), np.float32)
        ok = np.zeros((1, K), bool)
        hist[0, :len(prev)], ok[0, :len(prev)] = pl, True
        head = float(val(run.correct(root, root_feat, hist, ok))[0])
        kids = []
        for uci, _ in e.policy:
            nb = b.copy()
            nb.push_uci(uci)
            kids.append(nb)
        live = [i for i, k in enumerate(kids) if not k.is_game_over()]
        v1 = [1.0 if k.is_checkmate() else 0.5 for k in kids]          # for the player to move at the root
        if live:
            kl, kf = run.base([kids[i] for i in live], op, me)
            kh = np.repeat(np.concatenate([root[:, None, :].astype(np.float32), hist[:, :K - 1]], axis=1), len(live), axis=0)
            kok = np.repeat(np.concatenate([np.ones((1, 1), bool), ok[:, :K - 1]], axis=1), len(live), axis=0)
            for i, v in zip(live, val(run.correct(kl, kf, kh, kok))):
                v1[i] = 1.0 - float(v)
        row = {"game": g["id"], "ply": ply, "pieces": chess.popcount(b.occupied), "head": round(head, 5),
               "p": [round(p, 7) for _, p in e.policy], "v1": [round(x, 5) for x in v1],
               "kid_pieces": [chess.popcount(k.occupied) for k in kids], "evals": 1 + len(live)}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
    print(f"done: {n} new positions with the history head -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="results go to evals/results/<name>/")
    ap.add_argument("--checkpoint")
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th position from the i-th, so n can run side by side")
    ap.add_argument("--head-only", action="store_true", help="no trees: deep and vd are left out (one-evaluation arms)")
    ap.add_argument("--tree-history", action="store_true",
                    help="with a history-head checkpoint: its corrected value at every node of the trees (a leaf's history is its parent)")
    a = ap.parse_args()
    folder = ROOT / "evals/results" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    out = folder / f"shard-{i}-of-{n}.jsonl"
    done = {json.loads(l)["game"] for f in folder.glob("*.jsonl") for l in open(f)}
    picks = random.Random(23).sample(read_games(OCT_SAMPLE), a.positions)[i::n]    # as evals/tree-value/tail_deep.py
    maia = load_maia(a.model, device=a.device, checkpoint=a.checkpoint, corrected=a.tree_history)
    (folder / "run.json").write_text(json.dumps({"model": maia.name, "eps": a.eps, "positions": a.positions}))
    t0, n = time.time(), 0
    if getattr(maia, "history_state", None) and not a.tree_history:
        return with_history(maia, picks, done, out)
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
        deep = TreeValue(maia, eps=1.0 if a.head_only else a.eps)          # eps 1: the tree is the board state alone
        est = deep.value_many(kids)
        mover = lambda wdl: scalar(wdl) if white else 1.0 - scalar(wdl)
        row = {"game": g["id"], "ply": ply, "pieces": chess.popcount(b.occupied), "head": round(e.expected, 5),
               "p": [round(p, 7) for _, p in e.policy], "v1": [round(mover(x.zero_hop), 5) for x in est],
               "kid_pieces": [chess.popcount(k[0].occupied) for k in kids], "evals": deep.evals}
        if not a.head_only:
            root = TreeValue(maia, eps=a.eps).value(b, we, be)
            row.update(deep=round(mover(root.wdl), 5), vd=[round(mover(x.wdl), 5) for x in est])
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
        if n % 20 == 0:
            print(f"{n} positions  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done: {n} new positions in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
