"""Cache the 64 square vectors (the body's output, before the mean) for the labelled training board states.

The `squares-*` arms read the squares, which the feature tables do not hold. This writes them, as float16, for the rows of the
`train` table that scripts/label_deep.py takes first (the same fixed game order), to data/cache/squares/:

    train_5m_<n>.f16   (n, 64, d) float16, memory-mapped         train_5m_<n>.rows.npy   their row numbers in the table

    python scripts/cache_squares.py --states 100000
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from finetune import CACHE, ROOT
from finetune.data import encode_game, load_table
from finetune.model import load_maia

sys.path.insert(0, str(ROOT / "scripts"))
from label_deep import picked  # noqa: E402

SQ = CACHE / "squares"


def paths(model: str, states: int, before: int = 0):
    """`before` = k: the input of the last k blocks (for the value tower of the `tower*` arms); 0: the body's output."""
    stem = f"train_{model.replace('maia3-', '')}_{states}" + (f"_before{before}" if before else "")
    return SQ / f"{stem}.f16", SQ / f"{stem}.rows.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=100000)
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--before", type=int, default=0, help="k: cache the input of the last k blocks, not the body's output")
    a = ap.parse_args()
    table = load_table("train", a.model)
    picks = picked(table, a.states)
    ids = table["ids"]
    want = {str(ids[g]) for g, _ in picks}
    games = {}
    for line in open(CACHE / "games_2026-09.jsonl"):
        g = json.loads(line)
        if g["id"] in want:
            games[g["id"]] = g
    row_of = {(g, t): n for n, (g, t) in enumerate(zip(table["game"].tolist(), table["ply"].tolist()))}
    jobs = [(g, plies) for g, plies in picks]
    rows = np.array([row_of[(g, t)] for g, plies in jobs for t in plies])
    n, d = len(rows), table["feat"].shape[1]
    SQ.mkdir(parents=True, exist_ok=True)
    f_sq, f_rows = paths(a.model, a.states, a.before)
    out = np.lib.format.open_memmap(f_sq, mode="w+", dtype=np.float16, shape=(n, 64, d))
    maia = load_maia(a.model, device=a.device)
    got = {}
    source = maia.model.transformer.layers[-a.before - 1] if a.before else maia.model.transformer
    source.register_forward_hook(lambda mod, inp, o: got.__setitem__("sq", o))
    t0, done, worst = time.time(), 0, 0.0
    buf: list[dict] = []

    def flush():
        nonlocal done, worst, buf
        if not buf:
            return
        enc = {k: np.concatenate([b[k] for b in buf]) for k in ("x", "mover_elo", "oppo_elo")}
        for s in range(0, len(enc["x"]), a.batch):
            with torch.no_grad():
                _, value, _ = maia.model(torch.from_numpy(enc["x"][s:s + a.batch]).to(a.device).float(),
                                         torch.from_numpy(enc["mover_elo"][s:s + a.batch].astype(np.int64)).to(a.device),
                                         torch.from_numpy(enc["oppo_elo"][s:s + a.batch].astype(np.int64)).to(a.device))
            k = len(value)
            out[done:done + k] = got["sq"].float().cpu().numpy().astype(np.float16)
            worst = max(worst, float(np.abs(value.float().cpu().numpy() - table["vlogits"][rows[done:done + k]]).max()))
            done += k
        buf = []

    last = t0
    for i, (g, plies) in enumerate(jobs):
        buf.append(encode_game(games[str(ids[g])], [(t, 0) for t in plies]))
        if len(buf) >= 400:
            flush()
            if time.time() - last > 60:
                last = time.time()
                print(f"   {done}/{n}  {done / (last - t0):.0f}/s", flush=True)
    flush()
    out.flush()
    np.save(f_rows, rows)
    print(f"{n} board states -> {f_sq} ({f_sq.stat().st_size / 1e9:.1f} GB) in {(time.time() - t0) / 60:.1f} min; "
          f"value logits against the table, largest gap {worst:.1e}", flush=True)
    assert worst < 1e-3, "the rows of the cache do not line up with the table"


if __name__ == "__main__":
    main()
