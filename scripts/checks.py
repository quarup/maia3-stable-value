"""The five checks to pass before any trained result is reported. Each prints what it measured and PASS or FAIL.

    python scripts/checks.py                                   # all five
    python scripts/checks.py encoding labels                   # some
    python scripts/checks.py policy --checkpoint checkpoints/maia3-5m-value-head-results.pt

encoding   the builder's input gives the same value and policy as stable_value.Maia.evaluate
labels     the released 79M model's cross-entropy on the main-run board states is 0.7360 with this pipeline
features   the value head applied to the cached features equals the model's own value output
policy     the saved checkpoint differs from the released one only in the value head, and its policy is identical
leak       no game is on both sides of a split, and no training game is from October 2026
"""

from __future__ import annotations

import argparse
import json
import sys

import chess
import numpy as np
import torch

from finetune import CACHE, CHECKPOINTS, TREE_EVALS, OCT_SAMPLE
from finetune.data import Forward, encoded_chunks, load_table, read_games, table_path
from finetune.model import HEAD_KEYS, head_module, load_maia, released_state
from finetune.train import is_val

sys.path.insert(0, str(TREE_EVALS))
from run_eval import balanced  # noqa: E402

OK = True


def verdict(name: str, ok: bool, what: str):
    global OK
    OK &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {what}", flush=True)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def check_encoding(a):
    """Every board state of 40 games (5 per rating band): the builder's forward pass against Maia.evaluate."""
    games = read_games(OCT_SAMPLE)
    per = len(games) // 8
    games = [g for b in range(8) for g in games[b * per:b * per + 5]]
    maia = load_maia(a.model, device=a.device)
    fwd = Forward(maia)
    index = {u: i for u, i in maia.index.items()}
    dv, dp, n, promo, black = 0.0, 0.0, 0, 0, 0
    for enc in encoded_chunks(games, "all", workers=1, chunk=8):
        res = fwd(enc)
        boards, se, oe = [], [], []
        for gi in sorted(set(enc["game"])):
            g = games[gi]
            b = chess.Board()
            for u in g["moves"].split():
                boards.append(b.copy())
                se.append(g["white_elo"] if b.turn else g["black_elo"])
                oe.append(g["black_elo"] if b.turn else g["white_elo"])
                b.push_uci(u)
        ev = maia.evaluate(boards, se, oe)
        wdl = softmax(res["vlogits"].astype(np.float64))
        for i, (e, b) in enumerate(zip(ev, boards)):
            dv = max(dv, abs(wdl[i, 2] - e.win), abs(wdl[i, 1] - e.draw), abs(wdl[i, 0] - e.loss))
            mine = np.exp(res["logp"][i].astype(np.float64))
            assert len(e.policy) == enc["legal"][i].sum()
            for uci, p in e.policy:
                frame = uci if b.turn else uci[0] + str(9 - int(uci[1])) + uci[2] + str(9 - int(uci[3])) + uci[4:]
                dp = max(dp, abs(mine[index[frame]] - p))
                promo += len(uci) > 4
            black += not b.turn
            n += 1
    verdict("encoding", dv < 1e-4 and dp < 1e-4,
            f"{n} board states of {len(games)} games ({black} with Black to move, {promo} legal promotions): largest "
            f"difference in a win/draw/loss probability {dv:.1e}, in a move probability {dp:.1e}")


def check_labels(a):
    """Cross-entropy of the released 79M value head on the main-run board states, labels from this pipeline."""
    t = load_table("oct_main", "maia3-79m")
    main_ids = {g["id"] for g in balanced(read_games(OCT_SAMPLE), 2000)}
    m = np.isin(t["ids"][t["game"]], list(main_ids))
    p = softmax(t["vlogits"].astype(np.float64))[m]
    ce = -np.log(p[np.arange(m.sum()), t["label"][m]]).mean()
    acc = (p.argmax(axis=1) == t["label"][m]).mean()
    mover = np.where(t["white_to_move"][m], 1, -1)
    # the stored rows of the 79M main run, (win, draw, loss) for White to 4 decimals
    rows = {(r["game"], r["ply"]): r for f in sorted((TREE_EVALS / "results/main").glob("*.jsonl")) for r in map(json.loads, open(f))}
    ids, ply = t["ids"][t["game"]][m], t["ply"][m]
    white = np.where(mover[:, None] > 0, p[:, ::-1], p)                       # (win, draw, loss) for White
    stored = np.array([rows[(i, int(q))]["zero_hop"] for i, q in zip(ids, ply)])
    d = np.abs(white - stored).max()
    verdict("labels", abs(ce - 0.7360) < 5e-5 and d < 2e-4,
            f"79M value cross-entropy on {m.sum()} main-run board states {ce:.4f} (expected 0.7360), value accuracy "
            f"{acc:.1%} (expected 63.2%); largest gap to the stored zero-hop rows {d:.1e}")


def check_features(a):
    """The released head on the cached features against the value logits the model itself produced."""
    head = head_module(released_state(a.model)).double()
    worst = 0.0
    names = [n for n in ("train", "oct_large", "oct_main", "oct_whole") if table_path(n, a.model).exists()]
    for name in names:
        t = load_table(name, a.model)
        with torch.no_grad():
            z = head(torch.from_numpy(t["feat"]).double()).numpy()
        worst = max(worst, np.abs(z - t["vlogits"]).max())
    verdict("features", worst < 1e-4 and len(names) == 4,
            f"tables {names}: largest difference between head(cached features) and the model's value logits {worst:.1e}")


def check_policy(a):
    """State dicts differ only in the four value-head tensors, or add tensors of a value-only path (the squares path of
    the `squares-*` arms, the value tower of the `tower*` arms) and change none; policy logits are identical on real inputs."""
    ck = a.checkpoint or CHECKPOINTS / f"{a.model}-value-head-results.pt"
    new = torch.load(ck, map_location="cpu", weights_only=True)
    old = released_state(a.model)
    added = sorted(k for k in new if k not in old)
    same_keys = set(old) <= set(new) and all(k.startswith(("value_squares.", "value_tower.", "value_history.")) for k in added)
    changed = [k for k in old if not torch.equal(old[k], new[k])]
    games = read_games(OCT_SAMPLE)[::60]
    outs = []
    for c in (None, ck):
        maia = load_maia(a.model, device=a.device, checkpoint=c)
        logits, values = [], []
        for enc in encoded_chunks(games, "all", workers=1, chunk=8):
            with torch.no_grad():
                lo, va, _ = maia.model(torch.from_numpy(enc["x"]).to(a.device).float(),
                                       torch.from_numpy(enc["mover_elo"].astype(np.int64)).to(a.device),
                                       torch.from_numpy(enc["oppo_elo"].astype(np.int64)).to(a.device))
            logits.append(lo.cpu())
            values.append(va.cpu())
        outs.append((torch.cat(logits), torch.cat(values)))
    same_policy = torch.equal(outs[0][0], outs[1][0])
    dvalue = (outs[0][1] - outs[1][1]).abs().max().item()
    verdict("policy", same_keys and set(changed) <= set(HEAD_KEYS) and (changed or added) and same_policy
            and (dvalue > 0 or any(k.startswith("value_history.") for k in added)),      # a history head acts outside the forward pass
            f"{ck}: tensors that differ from the released file {changed}, {len(added)} added for the value only; policy logits on {len(outs[0][0])} board "
            f"states bit-identical: {same_policy}; value logits differ by up to {dvalue:.2f} (the head did change)")


def check_leak(a):
    """Game ids: train against validation, and September against every October set; dates of training games."""
    sep = read_games(CACHE / "games_2026-09.jsonl")
    ids = [g["id"] for g in sep]
    train = {i for i in ids if not is_val(i)}
    val = {i for i in ids if is_val(i)}
    oct_s = {g["id"] for g in read_games(OCT_SAMPLE)}
    oct_l = {g["id"] for g in read_games(CACHE / "games_2026-10.jsonl")}
    t = load_table("train", a.model)
    tv = np.array([is_val(i) for i in t["ids"]])[t["game"]]
    table_ok = set(t["ids"]) == set(ids) and len(set(t["ids"][t["game"]][tv]) & set(t["ids"][t["game"]][~tv])) == 0
    dates = sorted({g["date"][:7] for g in sep})
    odates = sorted({g["date"][:7] for g in read_games(OCT_SAMPLE)} | {g["date"][:7] for g in read_games(CACHE / "games_2026-10.jsonl")})
    ok = (len(ids) == len(set(ids)) and not train & val and not set(ids) & oct_s and not set(ids) & oct_l
          and not oct_s & oct_l and table_ok and dates == ["2026.09"] and odates == ["2026.10"])
    verdict("leak", ok,
            f"September games {len(ids)} (unique {len(set(ids))}): train {len(train)}, validation {len(val)}, shared "
            f"{len(train & val)}; shared with the October sample {len(set(ids) & oct_s)}, with the large October set "
            f"{len(set(ids) & oct_l)}; October sample and large set share {len(oct_s & oct_l)}; months of training "
            f"games {dates}, of test games {odates}")


CHECKS = {"encoding": check_encoding, "labels": check_labels, "features": check_features, "policy": check_policy,
          "leak": check_leak}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks", nargs="*", default=list(CHECKS))
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--checkpoint")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    for c in a.checks or list(CHECKS):
        CHECKS[c](a)
    print("ALL PASS" if OK else "SOME CHECK FAILED")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
