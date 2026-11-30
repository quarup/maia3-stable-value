"""The `tower<k>-*` arms: train a value tower (finetune/tower.py), a copy of the last k blocks used for the value only.

Inputs are the cached activations going into the last k blocks (scripts/cache_squares.py --before k); targets
the deep value of scripts/label_deep.py. The released body, policy and value head are not touched; the saved
checkpoint adds the tower. Histories go to logs/train_tower.json.

    python scripts/train_tower.py --before 2 [--states 100000] [--only tower2-tree]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from finetune import CHECKPOINTS, ROOT
from finetune.data import load_table
from finetune.model import load_maia, save_checkpoint
from finetune.tower import ValueTower
from finetune.train import is_val

sys.path.insert(0, str(ROOT / "scripts"))
from cache_squares import paths  # noqa: E402
from train_squares import read_soft  # noqa: E402

MODEL = "maia3-5m"


def variants(k: int) -> dict:
    return {
        f"tower{k}-tree": dict(),                        # towards the deep value (small tree): the arm reported
        f"tower{k}-mix": dict(mix=0.5),                 # half the loss on the game result
        f"tower{k}-results": dict(mix=1.0),               # towards game results only
    }


def train(tower, x, soft, label, tr, va, *, device, mix=0.0, lr=1e-4, weight_decay=1e-2, batch=256, max_epochs=40,
          patience=4, seed=0, log=print):
    """Train every weight of the tower. Returns (its state at the best validation epoch, history)."""
    torch.manual_seed(seed)
    tower = tower.to(device)
    opt = torch.optim.AdamW(tower.parameters(), lr=lr, weight_decay=weight_decay)
    soft_t, label_t = torch.from_numpy(soft).to(device), torch.from_numpy(label.astype(np.int64)).to(device)
    rng = np.random.default_rng(seed)
    probe = np.sort(rng.choice(tr, min(len(tr), len(va)), replace=False))

    def logits(idx):
        return tower(torch.from_numpy(x[idx].astype(np.float32)).to(device))

    def report(rows):
        tower.eval()
        with torch.no_grad():
            z = torch.cat([logits(rows[s:s + 1024]) for s in range(0, len(rows), 1024)])
            logp = F.log_softmax(z, dim=-1)
            p, t = logp.exp(), soft_t[rows]
            gap = ((p[:, 2] + 0.5 * p[:, 1]) - (t[:, 2] + 0.5 * t[:, 1])) * 100
            soft_ce = -(t * logp).sum(1).mean().item()
            ce = F.cross_entropy(z, label_t[rows]).item()
        return {"soft_ce": soft_ce, "ce_result": ce, "gap_abs": gap.abs().mean().item(), "loss": (1 - mix) * soft_ce + mix * ce}

    def line(r):
        return (f"val loss {r['val_loss']:.5f}  gap to deep: val {r['val_gap_abs']:.2f}, train {r['train_gap_abs']:.2f}  "
                f"result CE {r['val_ce_result']:.5f}")

    hist = [{"epoch": 0, **{f"val_{k}": v for k, v in report(va).items()}, "train_gap_abs": report(probe)["gap_abs"]}]
    log(f"   {len(tr)} training and {len(va)} validation board states; {sum(p.numel() for p in tower.parameters())} weights train")
    log(f"   epoch  0  {line(hist[0])}")
    best, best_state, bad = hist[0]["val_loss"], copy.deepcopy(tower.state_dict()), 0
    for epoch in range(1, max_epochs + 1):
        tower.train()
        t0 = time.time()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch):
            idx = np.sort(perm[s:s + batch])
            z = logits(idx)
            distil = -(soft_t[idx] * F.log_softmax(z, dim=-1)).sum(1).mean()
            loss = distil if mix == 0 else (1 - mix) * distil + mix * F.cross_entropy(z, label_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = {"epoch": epoch, **{f"val_{k}": v for k, v in report(va).items()}, "train_gap_abs": report(probe)["gap_abs"]}
        hist.append(r)
        mark = ""
        if r["val_loss"] < best - 1e-6:
            best, best_state, bad, mark = r["val_loss"], copy.deepcopy(tower.state_dict()), 0, " *"
        else:
            bad += 1
        log(f"   epoch {epoch:2d}  {line(r)}  ({(time.time() - t0) / 60:.1f} min){mark}")
        if bad >= patience:
            break
    return {k: v.cpu() for k, v in best_state.items()}, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=int, default=2, help="k, the number of blocks in the tower")
    ap.add_argument("--states", type=int, default=100000)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    table = load_table("train", MODEL)
    f_x, f_rows = paths(MODEL, a.states, a.before)
    rows, x = np.load(f_rows), np.load(f_x, mmap_mode="r")
    soft = read_soft(table, rows)
    has = ~np.isnan(soft[:, 0])
    val = np.array([is_val(i) for i in table["ids"]])[table["game"][rows]]
    tr, va = np.flatnonzero(has & ~val), np.flatnonzero(has & val)
    print(f"{len(rows)} cached board states, {int(has.sum())} with a deep-value target", flush=True)
    released = load_maia(MODEL, device="cpu").model
    log_path = ROOT / "logs" / "train_tower.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for name, kw in variants(a.before).items():
        if a.only and name not in a.only:
            continue
        print(f"{name}{a.suffix}: {kw or 'defaults'}, lr {a.lr}", flush=True)
        best, hist = train(ValueTower(released, a.before), x, soft, table["label"][rows], tr, va, device=a.device, lr=a.lr, **kw)
        p = save_checkpoint(MODEL, None, CHECKPOINTS / f"{MODEL}-value-{name}{a.suffix}.pt", tower=best)
        b = min(hist, key=lambda r: r["val_loss"])
        print(f"   best epoch {b['epoch']} of {len(hist) - 1}: gap to deep val {b['val_gap_abs']:.2f} (start {hist[0]['val_gap_abs']:.2f}), "
              f"train {b['train_gap_abs']:.2f}; result CE {b['val_ce_result']:.5f} (start {hist[0]['val_ce_result']:.5f}) -> {p}", flush=True)
        log[name + a.suffix] = {"settings": kw, "lr": a.lr, "best_epoch": b["epoch"], "history": hist}
        log_path.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
