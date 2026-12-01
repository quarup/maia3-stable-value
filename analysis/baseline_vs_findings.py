"""Recompute, with this repo's pipeline, the 5M numbers of docs/findings.md sections 1 and 9 on the same 200-game samples.

    python analysis/baseline_vs_findings.py
"""
import numpy as np

from finetune.data import load_table
from finetune.measures import softmax

FOUND = {  # docs/findings.md: (drop ply<60 not late, ply 60 on not late, ply 60 on all), (top-1 paper filter, loss, top-1 from ply 8)
    "oct_whole": ("October 2026", (1.0, 8.8, 9.8), (56.5, 1.326, 56.6)),
    "jun24_whole": ("June 2024", (1.2, 8.4, 9.6), (54.6, 1.372, 54.8)),
    "jun22_whole": ("June 2022", None, (56.1, 1.319, 55.6)),
}
for name, (label, drops, pol) in FOUND.items():
    t = load_table(name)
    p = softmax(t["vlogits"])
    mv = p[:, 2] + 0.5 * p[:, 1]                                   # the mover's value
    nxt = np.r_[(t["game"][1:] == t["game"][:-1]) & (t["ply"][1:] == t["ply"][:-1] + 1), False]
    drop = np.full(len(mv), np.nan)
    drop[:-1] = (mv[:-1] + mv[1:] - 1) * 100                       # mover before, minus the same player after
    ply, late = t["ply"], t["late"]
    d = [np.nanmean(drop[nxt & m]) for m in ((ply < 60) & ~late, (ply >= 60) & ~late, ply >= 60)]
    big = [np.mean(np.abs(drop[nxt & m]) >= 5) * 100 for m in (ply < 60, ply >= 60)]
    f = (ply >= 20) & ~late
    print(f"{label}: {len(t['ids'])} games, {len(mv)} board states")
    print(f"   mover drop  ply<60 not late {d[0]:+.1f}, ply 60 on not late {d[1]:+.1f}, ply 60 on all {d[2]:+.1f}"
          + (f"   | findings {drops[0]:+.1f}, {drops[1]:+.1f}, {drops[2]:+.1f}" if drops else "")
          + f"   | drops or rises of 5 or more: {big[0]:.0f}% before ply 60, {big[1]:.0f}% from ply 60")
    print(f"   policy  top-1 (ply 20 on, not late) {t['top1'][f].mean() * 100:.1f}%, loss {t['nll'][f].mean():.3f}, top-1 from ply 8 "
          f"{t['top1'][ply >= 8].mean() * 100:.1f}%   | findings {pol[0]:.1f}%, {pol[1]:.3f}, {pol[2]:.1f}%")
    if name == "oct_whole":
        e = (t["mover_elo"].astype(int) + t["oppo_elo"]) / 2
        print(f"   policy  late {t['top1'][late].mean() * 100:.1f}% (findings 59.7%); under 1600 {t['top1'][(ply >= 8) & (e < 1600)].mean() * 100:.1f}% "
              f"(52.6%), 1600 on {t['top1'][(ply >= 8) & (e >= 1600)].mean() * 100:.1f}% (59.6%)")
