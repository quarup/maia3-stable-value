"""Fetch a large balanced sample of one Lichess month into data/cache/games_<month>.jsonl.

Same filter and row format as maia3-deep-value/evals/fetch_games.py (rated blitz, human players, ended on the
board or on time, every move with a clock, rating gap at most 400), whose functions it calls. Games are
written as they are found, and ids listed in --exclude files are skipped, so a large October sample shares
no game with the 2,400-game sample every arm is scored on.

    python scripts/fetch_month.py --month 2026-09 --per-bin 25000
    python scripts/fetch_month.py --month 2026-10 --per-bin 2500 --exclude ../maia3-deep-value/evals/data/games.jsonl
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request

import zstandard

from finetune import CACHE, DEEP

sys.path.insert(0, str(DEEP / "evals"))
from fetch_games import BINS, URL, games, keep, moves_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", required=True)
    ap.add_argument("--per-bin", type=int, required=True)
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--max-rating-gap", type=int, default=400)
    ap.add_argument("--exclude", nargs="*", default=[], help="games files whose ids are skipped")
    ap.add_argument("--out")
    a = ap.parse_args()

    skip = {json.loads(line)["id"] for f in a.exclude for line in open(f)}
    out = CACHE / f"games_{a.month}.jsonl" if a.out is None else a.out
    CACHE.mkdir(parents=True, exist_ok=True)
    got = {b: 0 for b in BINS}
    seen, t0 = 0, time.time()
    with urllib.request.urlopen(URL.format(month=a.month), timeout=120) as r, open(out, "w") as f:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(r), encoding="utf-8")
        for h, movetext in games(text):
            seen += 1
            if seen % 500000 == 0:
                print(f"{seen} games read, {(time.time() - t0) / 60:.1f} min; bins {list(got.values())}", flush=True)
            if not keep(h):
                continue
            we, be = int(h["WhiteElo"]), int(h["BlackElo"])
            b = (we + be) // 2 // 200 * 200
            if b not in got or got[b] >= a.per_bin or abs(we - be) > a.max_rating_gap:
                continue
            gid = h["Site"].rsplit("/", 1)[-1]
            if gid in skip:
                continue
            moves, clocks = moves_of(movetext)
            if len(moves) < a.min_plies or -1 in clocks:
                continue
            f.write(json.dumps({"id": gid, "white_elo": we, "black_elo": be, "result": h["Result"],
                                "termination": h["Termination"], "time_control": h.get("TimeControl", ""),
                                "date": h.get("UTCDate", ""), "moves": " ".join(moves), "clocks": clocks}) + "\n")
            got[b] += 1
            if all(v >= a.per_bin for v in got.values()):
                break
    print(f"done: {seen} games read; bins {list(got.values())} -> {out}")


if __name__ == "__main__":
    main()
