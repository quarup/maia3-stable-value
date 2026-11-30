"""The `all-*` arms (step 7): train ALL weights of a model, on the policy and the value together.

Board states: the September ones of the games fully labelled with a deep value (--labels), a tenth of the games
held out. The policy loss is cross-entropy on the move played, over the legal moves. The value loss is
cross-entropy against the deep value (all-tree), against the game result (all-results), or half of each
(all-mix). The policy changes, so it is measured on the held-out games at every evaluation and on October afterwards.

    python scripts/train_all.py encode                        (once: the model's inputs, data/cache/enc_train/)
    python scripts/train_all.py train all-tree --mix 0
    python scripts/train_all.py train all-results --mix 1

The 79M model, one pass over its own tree's labels, on a GPU that may be taken away (--resume picks up from
the state saved every --save-minutes):

    python scripts/train_all.py encode --labels 79m-eps0.05
    python scripts/train_all.py train all-tree --model maia3-79m --labels 79m-eps0.05 --epochs 1 \
        --eval-every 200 --device cuda --resume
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
from finetune.data import N_MOVES, encoded_chunks, plies_train, read_labels
from finetune.model import load_maia, released_state
from finetune.train import is_val

sys.path.insert(0, str(ROOT / "scripts"))
from build_tables import labelled_games  # noqa: E402

KEYS = ("x", "legal", "played", "mover_elo", "oppo_elo", "label", "white_to_move", "ply", "game")


def enc_dir(labels: str):
    return CACHE / ("enc_train" if labels == "eps0.05" else f"enc_train-{labels}")


def encode(labels: str, workers: int):
    """The model's inputs for every training board state of the fully labelled games, written straight to disk."""
    games = labelled_games(labels)
    deep = read_labels(labels)
    n_rows = sum(len(plies_train(g)) for g in games)
    out = enc_dir(labels)
    out.mkdir(parents=True, exist_ok=True)
    a, n = {}, 0
    for enc in encoded_chunks(games, "train", workers=workers):
        enc["legal"] = np.packbits(enc["legal"], axis=1)
        for k in KEYS:
            if k not in a:
                a[k] = np.lib.format.open_memmap(out / f"{k}.npy", "w+", enc[k].dtype, (n_rows,) + enc[k].shape[1:])
            a[k][n:n + len(enc[k])] = enc[k]
        n += len(enc["ply"])
    assert n == n_rows
    ids = np.array([g["id"] for g in games])
    soft = np.zeros((n, 3), np.float32)
    for i, (g, t, w) in enumerate(zip(ids[a["game"]].tolist(), a["ply"].tolist(), a["white_to_move"].tolist())):
        wn, d, l = deep[(g, t)]["deep"]
        soft[i] = (l, d, wn) if w else (wn, d, l)                 # (loss, draw, win) for the mover
    np.save(out / "soft.npy", soft / soft.sum(1, keepdims=True))
    np.save(out / "val.npy", np.array([is_val(i) for i in ids])[a["game"]])
    np.save(out / "ids.npy", ids)
    for v in a.values():
        v.flush()
    print(f"{n} board states of {len(games)} games -> {out} ({a['x'].nbytes / 1e9:.1f} GB of inputs)")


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


def train(name, model_name, labels, mix, value_weight, lr, head_lr, epochs, batch, dev, *, eval_every=None,
          resume=False, save_minutes=10.0, amp=False, limit=None, seed=0):
    enc = enc_dir(labels)
    a = {k: np.load(enc / f"{k}.npy", mmap_mode="r" if k == "x" else None) for k in KEYS + ("soft", "val")}
    tr, va = np.flatnonzero(~a["val"]), np.flatnonzero(a["val"])
    if limit:                                                     # a quick trial on few board states
        tr, va = tr[:limit], va[:max(limit // 8, batch)]
    maia = load_maia(model_name, device=dev)
    model = maia.model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    head = [p for n, p in model.named_parameters() if n.startswith("fc_value")]
    body = [p for n, p in model.named_parameters() if not n.startswith("fc_value")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=1e-2)
    per = len(tr) // batch                                        # steps in one pass
    steps = epochs * per
    eval_every = eval_every or per
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, head_lr], total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    crit = lambda r: (1 - mix) * r["soft"] + mix * r["res"]
    show = lambda r, extra="": print(
        f"   pass {r['epoch']:.2f}  val: value loss {crit(r):.5f}  gap to deep {r['gap']:.2f}  result CE {r['res']:.5f}  "
        f"policy NLL {r['pol']:.4f}  top-1 {r['top1'] * 100:.2f}%{extra}", flush=True)
    names = {k.replace("smolgen", "gab"): k for k in released_state(model_name)}   # save under the released file's key names
    out = CHECKPOINTS / f"{model_name}-value-{name}.pt"
    state_file = CHECKPOINTS / f"{model_name}-value-{name}.resume.pt"
    setup = {"labels": labels, "mix": mix, "value_weight": value_weight, "lr": lr, "head_lr": head_lr, "epochs": epochs,
             "batch": batch, "rows": len(tr), "seed": seed}
    print(f"{name} on {model_name}: {len(tr)} training and {len(va)} validation board states; mix {mix}, value weight "
          f"{value_weight}, lr {lr} (head {head_lr}), {epochs} passes of {per} steps", flush=True)
    step = 0
    if resume and state_file.exists():
        st = torch.load(state_file, map_location=dev, weights_only=False)
        assert st["setup"] == setup, f"the saved state is of another run: {st['setup']}"
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, log, best = st["step"], st["log"], st["best"]
        print(f"   resumed at step {step} of {steps}", flush=True)
    else:
        r0 = {"epoch": 0.0, **evaluate(model, a, va, dev)}
        show(r0)
        log, best = [r0], crit(r0)

    def save_state():
        tmp = state_file.with_suffix(".tmp")
        torch.save({"setup": setup, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "log": log, "best": best}, tmp)
        tmp.replace(state_file)

    perm, perm_of = None, -1
    t0 = saved = shown = time.time()
    first = step
    model.train()
    while step < steps:
        e, s = divmod(step, per)
        if perm_of != e:                                          # each pass has its own order, the same after a resume
            perm, perm_of = np.random.default_rng([seed, e]).permutation(tr), e
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pol, soft, res, _, _ = losses(model, batch_of(a, perm[s * batch:(s + 1) * batch], dev))
        loss = pol.mean() + value_weight * ((1 - mix) * soft.mean() + mix * res.mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if time.time() - shown > 120:
            shown = time.time()
            rate = (step - first) * batch / (shown - t0)
            print(f"      step {step}/{steps}  loss {loss.item():.4f}  {rate:.0f} positions/s  "
                  f"about {(steps - step) * batch / rate / 60:.0f} min left", flush=True)
        if step % eval_every == 0 or step == steps:
            r = {"epoch": step / per, **evaluate(model, a, va, dev)}
            model.train()
            mark = ""
            if crit(r) < best:
                best, mark = crit(r), " *"
                torch.save({names[k]: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out)
            show(r, f"  ({(time.time() - t0) / 60:.1f} min){mark}")
            log.append(r)
        if resume and (time.time() - saved > save_minutes * 60 or step == steps):
            save_state()
            saved = time.time()
    logf = ROOT / "logs" / "train_all.json"
    logf.parent.mkdir(exist_ok=True)
    allog = json.loads(logf.read_text()) if logf.exists() else {}
    key = name if model_name == "maia3-5m" else f"{model_name.replace('maia3-', '')}-{name}"
    allog[key] = {"model": model_name, **setup, "history": log}
    logf.write_text(json.dumps(allog, indent=1))
    (out.with_suffix(".log.json")).write_text(json.dumps(allog[key], indent=1))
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
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--labels", default="eps0.05", help="the set of deep-value labels (data/cache/deep_labels/)")
    ap.add_argument("--eval-every", type=int, help="steps between evaluations on the held-out games (default: one pass)")
    ap.add_argument("--resume", action="store_true", help="save the training state as it goes, and start from it if it is there")
    ap.add_argument("--save-minutes", type=float, default=10.0)
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast (cuda only)")
    ap.add_argument("--limit", type=int, help="train on only this many board states (a trial run)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.what == "encode":
        encode(a.labels, a.workers)
    else:
        train(a.name, a.model, a.labels, a.mix, a.value_weight, a.lr, a.head_lr, a.epochs, a.batch, a.device,
              eval_every=a.eval_every, resume=a.resume, save_minutes=a.save_minutes, amp=a.amp, limit=a.limit)


if __name__ == "__main__":
    main()
