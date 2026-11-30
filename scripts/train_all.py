"""The `all-*` arms (step 7): train ALL weights of the 5M model, on the policy and the value together.

Board states: the September ones that have a deep-value label (300,001), a tenth of the games held out. The
policy loss is cross-entropy on the move played, over the legal moves. The value loss is cross-entropy against
the deep value (all-tree), against the game result (all-results), or half of each (all-mix). The policy changes, so it
is measured on the held-out games every epoch and on October afterwards.

    python scripts/train_all.py encode                        (once: the model's inputs, data/cache/enc_train/)
    python scripts/train_all.py train all-tree --mix 0
    python scripts/train_all.py train all-results --mix 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from finetune import CACHE, CHECKPOINTS, ROOT
from finetune.data import N_MOVES, encoded_chunks
from finetune.model import load_maia, released_state
from finetune.train import is_val

sys.path.insert(0, str(ROOT / "scripts"))
from build_tables import labelled_games  # noqa: E402

MODEL = "maia3-5m"
ENC = CACHE / "enc_train"
KEYS = ("x", "legal", "played", "mover_elo", "oppo_elo", "label", "white_to_move", "ply", "game")


def encode():
    games = labelled_games()
    deep = {}
    for line in open(CACHE / "deep_labels" / "eps0.05.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        deep[(r["game"], r["ply"])] = r["deep"]
    parts = {k: [] for k in KEYS}
    for enc in encoded_chunks(games, "train"):
        enc["legal"] = np.packbits(enc["legal"], axis=1)
        for k in KEYS:
            parts[k].append(enc[k])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    ids = np.array([g["id"] for g in games])
    soft = np.zeros((len(a["ply"]), 3), np.float32)
    for n, (g, t, w) in enumerate(zip(ids[a["game"]].tolist(), a["ply"].tolist(), a["white_to_move"].tolist())):
        wn, d, l = deep[(g, t)]
        soft[n] = (l, d, wn) if w else (wn, d, l)                 # (loss, draw, win) for the mover
    a["soft"] = soft / soft.sum(1, keepdims=True)
    a["val"] = np.array([is_val(i) for i in ids])[a["game"]]
    ENC.mkdir(parents=True, exist_ok=True)
    for k, v in a.items():
        np.save(ENC / f"{k}.npy", v)
    np.save(ENC / "ids.npy", ids)
    print(f"{len(a['ply'])} board states of {len(games)} games -> {ENC} ({a['x'].nbytes / 1e9:.1f} GB of inputs)")


def batch_of(a, i, dev):
    i = np.sort(i)
    legal = torch.from_numpy(np.unpackbits(a["legal"][i], axis=1, count=N_MOVES).astype(bool)).to(dev)
    return (torch.from_numpy(a["x"][i]).to(dev).float(), torch.from_numpy(a["mover_elo"][i].astype(np.int64)).to(dev),
            torch.from_numpy(a["oppo_elo"][i].astype(np.int64)).to(dev), legal,
            torch.from_numpy(a["played"][i].astype(np.int64)).to(dev), torch.from_numpy(a["label"][i].astype(np.int64)).to(dev),
            torch.from_numpy(a["soft"][i]).to(dev))


def losses(model, b):
    x, se, oe, legal, played, y, soft = b
    logits, value, _ = model(x, se, oe)
    logp = F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=-1)
    pol = -logp.gather(1, played[:, None])[:, 0]
    vlogp = F.log_softmax(value.float(), dim=-1)
    return pol, -(soft * vlogp).sum(1), F.cross_entropy(value.float(), y, reduction="none"), logp.argmax(-1) == played, vlogp


def evaluate(model, a, rows, dev, batch=1024):
    model.eval()
    acc = {k: [] for k in ("pol", "soft", "res", "top1", "gap")}
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            b = batch_of(a, rows[s:s + batch], dev)
            pol, soft, res, top1, vlogp = losses(model, b)
            p = vlogp.exp()
            gap = (p[:, 2] + 0.5 * p[:, 1] - (b[6][:, 2] + 0.5 * b[6][:, 1])).abs() * 100
            for k, v in zip(acc, (pol, soft, res, top1.float(), gap)):
                acc[k].append(v.cpu().numpy())
    return {k: float(np.concatenate(v).mean()) for k, v in acc.items()}


def train(name, mix, value_weight, lr, head_lr, epochs, batch, dev, seed=0):
    a = {k: np.load(ENC / f"{k}.npy", mmap_mode="r" if k == "x" else None) for k in KEYS + ("soft", "val")}
    tr, va = np.flatnonzero(~a["val"]), np.flatnonzero(a["val"])
    maia = load_maia(MODEL, device=dev)
    model = maia.model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    head = [p for n, p in model.named_parameters() if n.startswith("fc_value")]
    body = [p for n, p in model.named_parameters() if not n.startswith("fc_value")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=1e-2)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, head_lr], total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    crit = lambda r: (1 - mix) * r["soft"] + mix * r["res"]
    r0 = evaluate(model, a, va, dev)
    show = lambda e, r, extra="": print(
        f"   epoch {e}  val: value loss {crit(r):.5f}  gap to deep {r['gap']:.2f}  result CE {r['res']:.5f}  "
        f"policy NLL {r['pol']:.4f}  top-1 {r['top1'] * 100:.2f}%{extra}", flush=True)
    print(f"{name}: {len(tr)} training and {len(va)} validation board states; mix {mix}, value weight {value_weight}, "
          f"lr {lr} (head {head_lr}), {epochs} epochs of {len(tr) // batch} steps", flush=True)
    show(0, r0)
    log, best = [{"epoch": 0, **r0}], crit(r0)
    rng = np.random.default_rng(seed)
    names = {k.replace("smolgen", "gab"): k for k in released_state(MODEL)}       # save under the released file's key names
    out = CHECKPOINTS / f"{MODEL}-value-{name}.pt"
    for e in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        t0 = time.time()
        for s in range(0, len(perm) - batch + 1, batch):
            pol, soft, res, _, _ = losses(model, batch_of(a, perm[s:s + batch], dev))
            loss = pol.mean() + value_weight * ((1 - mix) * soft.mean() + mix * res.mean())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        r = evaluate(model, a, va, dev)
        mark = ""
        if crit(r) < best:
            best, mark = crit(r), " *"
            torch.save({names[k]: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out)
        show(e, r, f"  ({(time.time() - t0) / 60:.1f} min){mark}")
        log.append({"epoch": e, **r})
    logf = ROOT / "logs" / "train_all.json"
    allog = json.loads(logf.read_text()) if logf.exists() else {}
    allog[name] = {"mix": mix, "value_weight": value_weight, "lr": lr, "head_lr": head_lr, "history": log}
    logf.write_text(json.dumps(allog, indent=1))
    print(f"   -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["encode", "train"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--mix", type=float, default=0.0, help="weight of the game result in the value loss")
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    if a.what == "encode":
        encode()
    else:
        train(a.name, a.mix, a.value_weight, a.lr, a.head_lr, a.epochs, a.batch, a.device)


if __name__ == "__main__":
    main()
