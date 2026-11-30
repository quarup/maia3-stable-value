"""Head-only training on cached features: cross-entropy on (loss, draw, win) for the mover, from the released head.

Only `fc_value_hid` and `fc_value` train (or `fc_value` alone). `last_ln` and everything below it stay as
released, which is why the cached features never go stale. Validation games are a tenth of the September
games, chosen by a hash of the game id; the October test games play no part in training or in stopping.
"""

from __future__ import annotations

import copy
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .model import head_module, head_state, released_state


def is_val(game_id: str) -> bool:
    return zlib.crc32(game_id.encode()) % 10 == 0


def split(table: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, validation) over the rows of a table, split by game."""
    val = np.array([is_val(i) for i in table["ids"]])[table["game"]]
    return ~val, val


def val_report(head, feat, table, mask) -> dict:
    """Validation cross-entropy, overall and on the uniformly drawn board states, and the mover bias late on."""
    with torch.no_grad():
        logp = F.log_softmax(head(feat[mask]), dim=-1).double().numpy()
    y = table["label"][mask]
    ce = -logp[np.arange(len(y)), y]
    p = np.exp(logp)
    bias = (p[:, 2] + 0.5 * p[:, 1] - y / 2) * 100
    uni = table["stratum"][mask] == 0
    late = table["ply"][mask] >= 60
    return {"ce": ce.mean(), "ce_uniform": ce[uni].mean(), "mse_uniform": (bias[uni] ** 2).mean() / 10,
            "bias_early": bias[uni & ~late].mean(), "bias_ply60": bias[uni & late].mean()}


def soft_report(head, feat, soft, mask) -> dict:
    """Against the deep-value targets on the rows of `mask`: cross-entropy, and the gap of the value in points."""
    with torch.no_grad():
        logp = F.log_softmax(head(feat[mask]), dim=-1).double().numpy()
    t = soft[mask].astype(float)
    p = np.exp(logp)
    gap = ((p[:, 2] + 0.5 * p[:, 1]) - (t[:, 2] + 0.5 * t[:, 1])) * 100
    return {"soft_ce": -(t * logp).sum(1).mean(), "gap_abs": np.abs(gap).mean(), "gap_mean": gap.mean()}


def train_head(table: dict, model: str = "maia3-5m", *, layers: str = "both", drop_late: bool = False,
               lr: float = 1e-4, weight_decay: float = 1e-6, batch: int = 1024, max_epochs: int = 60,
               patience: int = 5, seed: int = 0, soft: np.ndarray | None = None, mix: float = 0.0,
               rows: np.ndarray | None = None, log=print) -> tuple[dict, list[dict]]:
    """Train the value head and return (its four tensors at the best validation epoch, the per-epoch history).

    layers     "both" trains fc_value_hid and fc_value; "last" trains fc_value only
    drop_late  leave out of training the board states after a player was under 30 seconds
    soft       (N, 3) deep-value targets, (loss, draw, win) for the mover, NaN where a row has none (`head-tree`).
               Training and validation then use only the rows that have one.
    mix        with `soft`: the weight of the game result in the loss, (1 - mix) * CE(soft) + mix * CE(result)
    rows       train (and validate) only on these rows
    Early stopping is on the validation loss: cross-entropy against results over all validation board states
    (late ones included, whatever `drop_late` says, so runs can be compared), or with `soft` the same mixed
    loss as training."""
    torch.manual_seed(seed)
    head = head_module(released_state(model))
    params = list(head[2].parameters()) + (list(head[0].parameters()) if layers == "both" else [])
    for p in head.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    tr, va = split(table)
    if drop_late:
        tr &= ~table["late"]
    if rows is not None:
        tr, va = tr & rows, va & rows
    if soft is not None:
        has = ~np.isnan(soft[:, 0])
        tr, va = tr & has, va & has
    feat = torch.from_numpy(table["feat"])
    x, y = feat[tr], torch.from_numpy(table["label"][tr].astype(np.int64))
    ys = None if soft is None else torch.from_numpy(soft[tr].astype(np.float32))

    def report():
        r = val_report(head, feat, table, va)
        r["ce_result"] = r["ce"]
        if soft is not None:
            r.update(soft_report(head, feat, soft, va))
            r["ce"] = (1 - mix) * r["soft_ce"] + mix * r["ce_result"]          # the stopping criterion
            r["train_gap_abs"] = soft_report(head, feat, soft, tr)["gap_abs"]
        return r

    def loss_of(i):
        z = head(x[i])
        if ys is None:
            return F.cross_entropy(z, y[i])
        distil = -(ys[i] * F.log_softmax(z, dim=-1)).sum(1).mean()
        return distil if mix == 0 else (1 - mix) * distil + mix * F.cross_entropy(z, y[i])

    extra = (lambda r: f"  gap to deep: val {r['gap_abs']:.2f}, train {r['train_gap_abs']:.2f}  result CE {r['ce_result']:.5f}") if soft is not None else (lambda r: "")
    hist = [{"epoch": 0, **report()}]
    log(f"   {tr.sum()} training and {va.sum()} validation board states; {sum(p.numel() for p in params)} weights train")
    log(f"   epoch  0 (released head)  val CE {hist[0]['ce']:.5f}  uniform {hist[0]['ce_uniform']:.5f}  "
        f"mover bias ply<60 {hist[0]['bias_early']:+.2f}, ply 60 on {hist[0]['bias_ply60']:+.2f}{extra(hist[0])}")
    best, best_state, bad = hist[0]["ce"], copy.deepcopy(head.state_dict()), 0
    g = torch.Generator().manual_seed(seed)
    for epoch in range(1, max_epochs + 1):
        head.train()
        perm = torch.randperm(len(x), generator=g)
        total = 0.0
        for s in range(0, len(perm), batch):
            i = perm[s:s + batch]
            loss = loss_of(i)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        head.eval()
        r = {"epoch": epoch, "train_ce": total / len(x), **report()}
        hist.append(r)
        mark = ""
        if r["ce"] < best - 1e-6:
            best, best_state, bad, mark = r["ce"], copy.deepcopy(head.state_dict()), 0, " *"
        else:
            bad += 1
        log(f"   epoch {epoch:2d}  train CE {r['train_ce']:.5f}  val CE {r['ce']:.5f}  uniform {r['ce_uniform']:.5f}  "
            f"mover bias ply<60 {r['bias_early']:+.2f}, ply 60 on {r['bias_ply60']:+.2f}{extra(r)}{mark}")
        if bad >= patience:
            break
    head.load_state_dict(best_state)
    return {k: v.clone() for k, v in head_state(head).items()}, hist
