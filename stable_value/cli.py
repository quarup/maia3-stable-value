"""The value of every board state of a game, or of one position: Stable Value by default, Tree Value with --plain.

    stable-value game.pgn                          # every board state, at the players' own ratings
    stable-value game.pgn --plies 24,25 --eps 0.05
    stable-value game.pgn --eps none               # the smoothed prediction alone, one inference per board state
    stable-value game.pgn --plain                  # Tree Value: Maia-3's own value head at the nodes
    stable-value game.pgn --ratings 2000           # the same game as two 2000s would play it
    stable-value --fen "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1" --ratings 1500

With -o the result is written as JSON after every board state, and a stopped run resumes from the file.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import chess
import chess.pgn

from . import tree
from .api import StableValue
from .engine import Maia, default_threads
from .smoothing import HEADS


def _eps(text: str):
    return None if text.lower() == "none" else float(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", nargs="?", help="a PGN file (its first game), or - for stdin")
    ap.add_argument("--fen", help="one position instead of a game (no move history)")
    ap.add_argument("--ratings", help="one rating for both players, or WHITE,BLACK (default: the PGN's)")
    ap.add_argument("--plies", help="comma-separated plies (default: every board state of the game)")
    ap.add_argument("--eps", type=_eps, default=0.01,
                    help="size of the tree: 0.5, 0.2, 0.1, 0.05, 0.02, 0.01 for about 2, 4, 8, 15, 38, 75 inferences "
                         "per board state, or none for no tree (default 0.01)")
    ap.add_argument("--plain", action="store_true", help="Tree Value: no smoothing at the nodes")
    ap.add_argument("--max-depth", type=int, default=tree.MAX_DEPTH)
    ap.add_argument("--model", default="maia3-79m", help="maia3-5m or maia3-79m (with --plain also maia3-23m)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("-o", "--out", help="write JSON here")
    a = ap.parse_args(argv)
    if bool(a.pgn) == bool(a.fen):
        ap.error("give a PGN file or --fen")
    if not a.plain and a.model not in HEADS:
        ap.error(f"there is no smoothing head for {a.model}: use {' or '.join(HEADS)}, or --plain")

    elos = [int(x) for x in a.ratings.split(",")] if a.ratings else None
    if a.fen:
        if not elos:
            ap.error("--fen needs --ratings")
        boards, moves, tag = [chess.Board(a.fen)], [], a.fen
    else:
        text = sys.stdin.read() if a.pgn == "-" else Path(a.pgn).read_text()
        game = chess.pgn.read_game(io.StringIO(text))
        moves = list(game.mainline_moves())
        b = game.board()
        boards = [b.copy()]
        for m in moves:
            b.push(m)
            boards.append(b.copy())
        elos = elos or [int(game.headers["WhiteElo"]), int(game.headers["BlackElo"])]
        tag = game.headers.get("Site", a.pgn)
    we, be = elos[0], elos[-1]

    out = Path(a.out) if a.out else None
    doc = json.loads(out.read_text()) if out and out.exists() else {}
    head = {"game": tag, "model": a.model, "ratings": [we, be], "eps": a.eps, "smoothed": not a.plain,
            "max_depth": a.max_depth}
    if {k: doc.get(k) for k in head} != head:
        doc = {**head, "what": "Before each ply's move: the value for White, as (win, draw, loss) and as one number "
               "(win + draw / 2), by following Maia-3's policy for both sides: a move is followed when its path's "
               "probability from that board state is at least eps, the moves left out count with their board "
               "state's own value, mate and draws are exact. The value at a node is the smoothed prediction "
               "(Maia-3's value corrected by a head reading the value one ply earlier) when smoothed is true, "
               "Maia-3's value head otherwise. zero_hop is the node value of the board state alone, one_hop its "
               "average one move later; moves are the likeliest moves with the value after each.",
               "plies": {}}
    maia = Maia(a.model, device=a.device, threads=default_threads())
    sv = StableValue(a.model, eps=a.eps, smoothed=not a.plain, max_depth=a.max_depth, evaluator=maia)
    want = [int(x) for x in a.plies.split(",")] if a.plies else range(len(boards))
    for i in want:
        if str(i) in doc["plies"]:
            continue
        t0 = time.time()
        b = boards[i]
        r = sv.tree.value(b, we, be).to_json()
        label = "end"
        if i < len(moves):
            san = b.san(moves[i])
            hit = next((m for m in r["moves"] if m["san"] == san), None)
            r["played"] = {"san": san, "value": hit["value"] if hit else round(sv.tree.after(b, san, we, be).value, 4)}
            label = f"{b.fullmove_number}{'.' if b.turn else '...'}{san}"
        doc["plies"][str(i)] = r
        doc["seconds"] = round(doc.get("seconds", 0) + time.time() - t0, 1)
        if out:
            out.write_text(json.dumps(doc, indent=1))
        w, d, l = r["wdl"]
        print(f"ply {i:3d} {label:9s} win {w:.3f} draw {d:.3f} loss {l:.3f} (White) | tree {r['value']:.3f}  "
              f"one-hop {tree.scalar(r['one_hop']):.3f}  zero-hop {tree.scalar(r['zero_hop']):.3f} | "
              f"depth {r['depth']:2d}  nodes {r['nodes']:5d}", flush=True)


if __name__ == "__main__":
    main()
