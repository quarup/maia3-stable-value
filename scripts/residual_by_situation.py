"""Where does a one-evaluation head differ from the deep value? The gap (deep value minus head, for the mover) by
simple facts about the board state, on the labelled September board states held out for validation and training alike.

    python scripts/residual_by_situation.py [--head head-tree]
"""

from __future__ import annotations

import argparse
import json
import sys

import chess
import numpy as np
import torch

from finetune import CACHE, CHECKPOINTS, ROOT
from finetune.data import load_table
from finetune.measures import softmax
from finetune.model import head_module

sys.path.insert(0, str(ROOT / "scripts"))
from label_deep import picked  # noqa: E402
from train_squares import read_soft  # noqa: E402

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(b: chess.Board, colour: bool) -> int:
    return sum(VAL[p.piece_type] for p in b.piece_map().values() if p.color == colour)


def facts(game: dict, ply: int) -> dict:
    moves = game["moves"].split()
    b = chess.Board()
    bal = []                                         # material balance for White before each ply
    last_capture = False
    for t in range(ply):
        bal.append(material(b, True) - material(b, False))
        m = chess.Move.from_uci(moves[t])
        last_capture = b.is_capture(m)
        b.push(m)
    now = material(b, True) - material(b, False)
    sign = 1 if b.turn == chess.WHITE else -1
    win = 0                                          # the most the mover can take with one capture, less what it risks
    for m in b.legal_moves:
        if b.is_capture(m):
            victim = b.piece_at(m.to_square)
            v = VAL[victim.piece_type] if victim else 1
            defended = b.is_attacked_by(not b.turn, m.to_square)
            win = max(win, v - (VAL[b.piece_at(m.from_square).piece_type] if defended else 0))
    return {"check": b.is_check(), "last_capture": last_capture,
            "mover_material": sign * now,                                   # mover's material lead now
            "swing2": sign * (now - bal[-2]) if ply >= 2 else 0,            # change in that lead over the last two plies
            "swing1": sign * (now - bal[-1]) if ply >= 1 else 0,            # change over the opponent's last move
            "can_win": win, "moves": b.legal_moves.count()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="head-tree")
    ap.add_argument("--states", type=int, default=30000)
    a = ap.parse_args()
    table = load_table("train")
    picks = picked(table, a.states)
    ids = table["ids"]
    want = {str(ids[g]) for g, _ in picks}
    games = {}
    for line in open(CACHE / "games_2026-09.jsonl"):
        g = json.loads(line)
        if g["id"] in want:
            games[g["id"]] = g
    row_of = {(g, t): n for n, (g, t) in enumerate(zip(table["game"].tolist(), table["ply"].tolist()))}
    rows = np.array([row_of[(g, t)] for g, plies in picks for t in plies])
    soft = read_soft(table, rows)
    deep = soft[:, 2] + 0.5 * soft[:, 1]
    p0 = softmax(table["vlogits"][rows])
    state = torch.load(CHECKPOINTS / f"maia3-5m-value-{a.head}.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        p1 = softmax(head_module(state)(torch.from_numpy(table["feat"][rows])).numpy())
    gap = {"released head": (deep - (p0[:, 2] + 0.5 * p0[:, 1])) * 100, f"head {a.head}": (deep - (p1[:, 2] + 0.5 * p1[:, 1])) * 100}
    F = [facts(games[str(ids[g])], t) for g, plies in picks for t in plies]
    f = {k: np.array([x[k] for x in F]) for k in F[0]}
    print(f"{len(rows)} board states. Gap = deep value (small tree) minus the head, points, for the player to move.\n")
    groups = [("all", np.ones(len(rows), bool)),
              ("mover is in check", f["check"]), ("not in check", ~f["check"]),
              ("opponent just captured", f["last_capture"]), ("opponent did not just capture", ~f["last_capture"]),
              ("opponent just captured, mover can win material back", f["last_capture"] & (f["can_win"] > 0)),
              ("opponent just captured, mover cannot", f["last_capture"] & (f["can_win"] <= 0)),
              ("quiet: no capture just made, none that wins material", ~f["last_capture"] & (f["can_win"] <= 0) & ~f["check"]),
              ("mover can win 3 or more with one capture", f["can_win"] >= 3),
              ("mover can win 1 or 2", (f["can_win"] >= 1) & (f["can_win"] < 3)),
              ("mover's material lead fell over the opponent's move", f["swing1"] < 0),
              ("lead fell by 3 or more", f["swing1"] <= -3)]
    print("| Board states | Share | " + " | ".join(f"{k}: mean gap | mean absolute gap" for k in gap) + " |")
    print("| --- | --- |" + " --- | --- |" * len(gap))
    for name, m in groups:
        cells = " | ".join(f"{g[m].mean():+.2f} | {np.abs(g[m]).mean():.2f}" for g in gap.values())
        print(f"| {name} | {m.mean() * 100:.0f}% | {cells} |")
    # how much of the gap do these facts explain, linearly?
    X = np.c_[np.ones(len(rows)), f["check"], f["last_capture"], f["can_win"], np.minimum(f["can_win"], 3), f["swing1"], f["swing2"],
              f["mover_material"], f["moves"], f["last_capture"] * f["can_win"]].astype(float)
    print()
    for k, g in gap.items():
        w, *_ = np.linalg.lstsq(X, g, rcond=None)
        r2 = 1 - ((g - X @ w) ** 2).sum() / ((g - g.mean()) ** 2).sum()
        print(f"{k}: sd of the gap {g.std():.2f} points; a linear fit on these facts explains {r2 * 100:.1f}% of its variance")


if __name__ == "__main__":
    main()
