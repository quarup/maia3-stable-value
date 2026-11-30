"""The `squares-*` arms: train a value path that reads the 64 square vectors (finetune/squares.py), and save full checkpoints.

The body, the policy and the value head stay as they are; only the new path trains, on the cached square vectors
of scripts/cache_squares.py and the deep-value targets of scripts/label_deep.py. Validation games are the tenth
of September games every arm holds out. Histories go to logs/train_squares.json.

    python scripts/train_squares.py [--states 100000] [--only squares-tree squares-mix]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from finetune import CACHE, CHECKPOINTS, ROOT
from finetune.data import load_table
from finetune.model import HEAD_KEYS, head_module, save_checkpoint
from finetune.squares import SquaresPath
from finetune.train import is_val

sys.path.insert(0, str(ROOT / "scripts"))
from cache_squares import paths  # noqa: E402

MODEL = "maia3-5m"
VARIANTS = {
    "squares-tree": dict(),                                     # towards the deep value (small tree): the arm reported
    "squares-results": dict(mix=1.0),                         # towards game results, the same board states
    "squares-mix": dict(mix=0.5),                           # half the loss on each
    "squares-tree-drop": dict(dropout=0.3),            # squares-tree with dropout in the new path
    "squares-tree-on-head-tree": dict(base="head-tree"),   # on top of the distilled head
}


def read_soft(table: dict, rows: np.ndarray) -> np.ndarray:
    """Deep-value targets for `rows` of the table, (loss, draw, win) for the mover; NaN where there is none yet."""
    at = {(i, t): n for n, (i, t) in enumerate(zip(table["ids"][table["game"][rows]].tolist(), table["ply"][rows].tolist()))}
    soft = np.full((len(rows), 3), np.nan, np.float32)
    for line in open(CACHE / "deep_labels" / "eps0.05.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                     # the last line of a file still being written
            continue
        n = at.get((r["game"], r["ply"]))
        if n is not None:
            w, d, l = r["deep"]
            soft[n] = (l, d, w) if table["white_to_move"][rows[n]] else (w, d, l)
    return soft / soft.sum(1, keepdims=True)


def train(sq, base, soft, label, tr, va, *, mix=0.0, dropout=0.0, lr=1e-3, weight_decay=1e-4, batch=512,
          max_epochs=200, patience=8, seed=0, log=print):
    """Train a SquaresPath on top of fixed `base` logits. Returns (its state at the best validation epoch, history)."""
    torch.manual_seed(seed)
    path = SquaresPath(sq.shape[2], dropout=dropout)
    opt = torch.optim.AdamW(path.parameters(), lr=lr, weight_decay=weight_decay)
    base_t, soft_t, label_t = torch.from_numpy(base), torch.from_numpy(soft), torch.from_numpy(label.astype(np.int64))
    rng = np.random.default_rng(seed)
    probe = np.sort(rng.choice(tr, min(len(tr), len(va)), replace=False))          # training rows, to compare the fit with validation

    def logits(idx):
        return base_t[idx] + path(torch.from_numpy(sq[idx].astype(np.float32)))

    def loss_of(z, idx):
        distil = -(soft_t[idx] * F.log_softmax(z, dim=-1)).sum(1).mean()
        return distil if mix == 0 else (1 - mix) * distil + mix * F.cross_entropy(z, label_t[idx])

    def report(rows):
        path.eval()
        with torch.no_grad():
            z = torch.cat([logits(rows[s:s + 2048]) for s in range(0, len(rows), 2048)])
            logp = F.log_softmax(z, dim=-1)
            p = logp.exp()
            t = soft_t[rows]
            gap = ((p[:, 2] + 0.5 * p[:, 1]) - (t[:, 2] + 0.5 * t[:, 1])) * 100
            soft_ce = -(t * logp).sum(1).mean().item()
            ce = F.cross_entropy(z, label_t[rows]).item()
        return {"soft_ce": soft_ce, "ce_result": ce, "gap_abs": gap.abs().mean().item(), "loss": (1 - mix) * soft_ce + mix * ce}

    hist = [{"epoch": 0, **{f"val_{k}": v for k, v in report(va).items()}, "train_gap_abs": report(probe)["gap_abs"]}]
    log(f"   {len(tr)} training and {len(va)} validation board states; {sum(p.numel() for p in path.parameters())} weights train")
    log(f"   epoch  0  val loss {hist[0]['val_loss']:.5f}  gap to deep: val {hist[0]['val_gap_abs']:.2f}, train {hist[0]['train_gap_abs']:.2f}  result CE {hist[0]['val_ce_result']:.5f}")
    best, best_state, bad = hist[0]["val_loss"], copy.deepcopy(path.state_dict()), 0
    for epoch in range(1, max_epochs + 1):
        path.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch):
            idx = np.sort(perm[s:s + batch])
            loss = loss_of(logits(idx), idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = {"epoch": epoch, **{f"val_{k}": v for k, v in report(va).items()}, "train_gap_abs": report(probe)["gap_abs"]}
        hist.append(r)
        mark = ""
        if r["val_loss"] < best - 1e-6:
            best, best_state, bad, mark = r["val_loss"], copy.deepcopy(path.state_dict()), 0, " *"
        else:
            bad += 1
        log(f"   epoch {epoch:2d}  val loss {r['val_loss']:.5f}  gap to deep: val {r['val_gap_abs']:.2f}, train {r['train_gap_abs']:.2f}  result CE {r['val_ce_result']:.5f}{mark}")
        if bad >= patience:
            break
    return best_state, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=100000)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--suffix", default="", help="added to the checkpoint names, e.g. -300k")
    a = ap.parse_args()
    table = load_table("train", MODEL)
    f_sq, f_rows = paths(MODEL, a.states)
    rows, sq = np.load(f_rows), np.load(f_sq, mmap_mode="r")
    soft = read_soft(table, rows)
    has = ~np.isnan(soft[:, 0])
    val = np.array([is_val(i) for i in table["ids"]])[table["game"][rows]]
    tr, va = np.flatnonzero(has & ~val), np.flatnonzero(has & val)
    label = table["label"][rows]
    print(f"{len(rows)} cached board states, {int(has.sum())} with a deep-value target", flush=True)
    log_path = ROOT / "logs" / "train_squares.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for name, kw in VARIANTS.items():
        if a.only and name not in a.only:
            continue
        kw = dict(kw)
        base_name = kw.pop("base", None)
        head = None
        base = table["vlogits"][rows].astype(np.float32)
        if base_name:                                    # the value head of another arm, on the cached features
            state = torch.load(CHECKPOINTS / f"{MODEL}-value-{base_name}.pt", map_location="cpu", weights_only=True)
            head = {k: state[k] for k in HEAD_KEYS}
            with torch.no_grad():
                base = head_module(state)(torch.from_numpy(table["feat"][rows])).numpy()
        print(f"{name}{a.suffix}: {kw or 'defaults'}", flush=True)
        best, hist = train(sq, base, soft, label, tr, va, **kw)
        p = save_checkpoint(MODEL, head, CHECKPOINTS / f"{MODEL}-value-{name}{a.suffix}.pt", squares=best)
        b = min(hist, key=lambda r: r["val_loss"])
        print(f"   best epoch {b['epoch']} of {len(hist) - 1}: gap to deep val {b['val_gap_abs']:.2f} (start {hist[0]['val_gap_abs']:.2f}), "
              f"train {b['train_gap_abs']:.2f}; result CE {b['val_ce_result']:.5f} (start {hist[0]['val_ce_result']:.5f}) -> {p}", flush=True)
        log[name + a.suffix] = {"settings": kw, "base": base_name, "best_epoch": b["epoch"], "history": hist}
        log_path.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
