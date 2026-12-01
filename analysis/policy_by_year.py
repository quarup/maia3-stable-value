"""Policy accuracy of a released checkpoint along whole games, per games file: is there drift by year?

    MODEL=maia3-5m PYTHONPATH=. python ../maia3-stable-value/analysis/policy_by_year.py FILE.jsonl ...
"""
import json, os, sys, numpy as np, chess
from deep_value import Maia
m = Maia(os.environ.get('MODEL', 'maia3-5m'), device='mps', batch=256)
rng = np.random.default_rng(0)

def boot(x, g):
    ids = np.unique(g); idx = {i: np.where(g == i)[0] for i in ids}
    o = [np.mean(x[np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])]) for _ in range(500)]
    return np.percentile(o, [2.5, 97.5])

def run(path, n=200):
    gs = [json.loads(l) for l in open(path)]
    per = len(gs) // 8; gs = [g for b in range(8) for g in gs[b * per:b * per + n // 8]]
    boards, se, oe, meta = [], [], [], []
    for g in gs:
        b = chess.Board()
        for t, u in enumerate(g['moves'].split()):
            wt = b.turn
            boards.append(b.copy()); se.append(g['white_elo'] if wt else g['black_elo']); oe.append(g['black_elo'] if wt else g['white_elo'])
            meta.append((g['id'], t, t > 0 and min(g['clocks'][:t]) < 30, u, (g['white_elo'] + g['black_elo']) / 2))
            b.push_uci(u)
    ev = m.evaluate(boards, se, oe)
    gid = np.array([x[0] for x in meta]); ply = np.array([x[1] for x in meta]); late = np.array([x[2] for x in meta]); elo = np.array([x[4] for x in meta])
    top1 = np.array([e.policy[0][0] == x[3] for e, x in zip(ev, meta)], float) * 100
    nll = np.array([-np.log(max(dict(e.policy).get(x[3], 0), 1e-9)) for e, x in zip(ev, meta)])
    print(f'{m.name} {os.path.basename(path)}: {len(gs)} games, {len(top1)} board states')
    for nm, s in [('ply 20 on, nobody under 30 s (paper filter)', (ply >= 20) & ~late), ('all from ply 8', ply >= 8), ('ply 60 on', ply >= 60),
                  ('after under 30 s', late), ('rated under 1600', (ply >= 8) & (elo < 1600)), ('rated 1600 on', (ply >= 8) & (elo >= 1600))]:
        a, b = boot(top1[s], gid[s]); c, d = boot(nll[s], gid[s])
        print(f'   {nm:44s} n={s.sum():5d}  top-1 {top1[s].mean():5.1f}% ({a:.1f} to {b:.1f})   policy loss {nll[s].mean():.3f} ({c:.3f} to {d:.3f})')

for p in sys.argv[1:]: run(p)
