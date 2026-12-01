"""The `history*` arms: a history head (finetune/history.py) on top of a model's own value head, the body frozen.

Trained on the September board states that have a deep-value label, towards the deep value, towards the game
result, or a mix; a tenth of the games held out to decide when to stop. The base model is the released one, or
--base <tag> for a checkpoint whose tables were built with scripts/build_tables.py --tag <tag>.

    python scripts/build_tables.py train_hist            (once per base model)
    python scripts/train_history.py
    python scripts/train_history.py --base all-tree --only history1-tree
"""

from __future__ import annotations

import argparse
import copy
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from finetune import CHECKPOINTS, ROOT
from finetune.data import HIST, load_table
from finetune.history import HistoryHead, inputs, lookup, to_state
from finetune.model import save_checkpoint
from finetune.train import split

sys.path.insert(0, str(ROOT / "scripts"))
from train_head_tree import soft_targets  # noqa: E402

MODEL = "maia3-5m"
# name: (weight of the game result in the loss, board states of history, does it read the 256 features)
VARIANTS = {
    "history8-features-tree": (0.0, HIST, True), "history8-features-results": (1.0, HIST, True), "history8-features-mix": (0.5, HIST, True),
    "history8-tree": (0.0, HIST, False), "history8-results": (1.0, HIST, False),
    "history1-tree": (0.0, 1, False), "history1-results": (1.0, 1, False),
}


def labelled(table: dict, soft: np.ndarray) -> dict:
    m = ~np.isnan(soft[:, 0])
    out = {k: (v if k == "ids" else v[m]) for k, v in table.items()}
    out["soft"] = soft[m]
    return out


def train(t: dict, hist, ok, mix: float, k: int, use_feat: bool, lr=1e-3, batch=1024, patience=8, max_epochs=300, seed=0, log=print):
    torch.manual_seed(seed)
    m = HistoryHead(k, t["feat"].shape[1] if use_feat else 0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    tr, va = split(t)
    base = torch.from_numpy(t["vlogits"].astype(np.float32))
    h = torch.from_numpy(inputs(t["vlogits"], hist, ok, k))
    feat = torch.from_numpy(t["feat"]) if use_feat else None
    y, ys = torch.from_numpy(t["label"].astype(np.int64)), torch.from_numpy(t["soft"])
    tri, vai = torch.from_numpy(np.flatnonzero(tr)), torch.from_numpy(np.flatnonzero(va))

    def losses(i):
        z = m(base[i], h[i], None if feat is None else feat[i])
        logp = F.log_softmax(z, dim=-1)
        return -(ys[i] * logp).sum(1).mean(), F.cross_entropy(z, y[i]), logp

    def report(i):
        with torch.no_grad():
            d, r, logp = losses(i)
        p = logp.exp().double().numpy()
        gap = (p[:, 2] + 0.5 * p[:, 1] - (t["soft"][i][:, 2] + 0.5 * t["soft"][i][:, 1])) * 100
        return {"loss": float((1 - mix) * d + mix * r), "soft_ce": float(d), "ce_result": float(r), "gap_abs": float(np.abs(gap).mean())}

    hist_log = [{"epoch": 0, **report(vai), "train_gap_abs": report(tri)["gap_abs"]}]
    log(f"   {len(tri)} training and {len(vai)} validation board states; {sum(p.numel() for p in m.parameters())} weights train")
    log(f"   epoch  0  val loss {hist_log[0]['loss']:.5f}  gap to deep {hist_log[0]['gap_abs']:.2f}  result CE {hist_log[0]['ce_result']:.5f}")
    best, best_state, bad = hist_log[0]["loss"], copy.deepcopy(m.state_dict()), 0
    g = torch.Generator().manual_seed(seed)
    for epoch in range(1, max_epochs + 1):
        m.train()
        perm = tri[torch.randperm(len(tri), generator=g)]
        for s in range(0, len(perm), batch):
            d, r, _ = losses(perm[s:s + batch])
            loss = (1 - mix) * d + mix * r
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        r = {"epoch": epoch, **report(vai), "train_gap_abs": report(tri)["gap_abs"]}
        hist_log.append(r)
        mark = ""
        if r["loss"] < best - 1e-6:
            best, best_state, bad, mark = r["loss"], copy.deepcopy(m.state_dict()), 0, " *"
        else:
            bad += 1
        if mark or bad >= patience or epoch % 10 == 0:
            log(f"   epoch {epoch:2d}  val loss {r['loss']:.5f}  gap to deep: val {r['gap_abs']:.2f}, train {r['train_gap_abs']:.2f}  result CE {r['ce_result']:.5f}{mark}")
        if bad >= patience:
            break
    m.load_state_dict(best_state)
    return to_state(m), hist_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="tag of a fine-tuned base checkpoint (checkpoints/<model>-value-<tag>.pt) and of its tables")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--labels", default="eps0.05")
    a = ap.parse_args()
    model = a.model if a.base is None else f"{a.model}-{a.base}"
    todo = {n: v for n, v in VARIANTS.items() if not a.only or n in a.only}
    back = max(k for _, k, _ in todo.values())                     # how far back the *_hist table must reach
    full = load_table("train", model)
    t = labelled(full, soft_targets(full, a.labels))
    hist, ok = lookup(t, load_table("train_hist", model), back)
    print(f"{len(t['ply'])} labelled board states; history found for {ok.mean(0).round(3).tolist()} of them at 1 to {back} plies back", flush=True)
    logf = ROOT / "logs" / ("train_history.json" if a.model == MODEL else f"train_history-{a.model.replace('maia3-', '')}.json")
    log = json.loads(logf.read_text()) if logf.exists() else {}
    for name, (mix, k, use_feat) in todo.items():
        out = name if a.base is None else f"{name}-on-{a.base}"
        print(out, flush=True)
        state, h = train(t, hist, ok, mix, k, use_feat)
        best = min(h, key=lambda r: r["loss"])
        p = save_checkpoint(a.model, None, CHECKPOINTS / f"{a.model}-value-{out}.pt", history=state,
                            base=None if a.base is None else CHECKPOINTS / f"{a.model}-value-{a.base}.pt")
        print(f"   best epoch {best['epoch']} of {len(h) - 1}: gap to deep val {best['gap_abs']:.2f} (start {h[0]['gap_abs']:.2f}); "
              f"result CE {best['ce_result']:.5f} (start {h[0]['ce_result']:.5f}) -> {p}", flush=True)
        log[out] = {"best_epoch": best["epoch"], "history": h}
    logf.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
