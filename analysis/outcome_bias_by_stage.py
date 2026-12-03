import json, glob, numpy as np
rng=np.random.default_rng(0)
val=lambda w: w[0]+0.5*w[1]
games={json.loads(l)['id']:json.loads(l) for l in open('evals/tree-value/data/games.jsonl')}
R=[json.loads(l) for f in sorted(glob.glob('evals/tree-value/results/main/shard*.jsonl')) for l in open(f)]
gid=np.array([r['game'] for r in R]); wtm=np.array([r['white_to_move'] for r in R]); res=np.array([r['result'] for r in R]); ply=np.array([r['ply'] for r in R])
late=np.array([min(games[r['game']]['clocks'][:r['ply']])<30 for r in R])
tf=np.array([r['termination']!='Normal' for r in R]); left=np.array([r['plies']-r['ply'] for r in R])
def boot(x,g,n=1000):
    ids=np.unique(g); idx={i:np.where(g==i)[0] for i in ids}
    o=[np.mean(x[np.concatenate([idx[i] for i in rng.choice(ids,len(ids))])]) for _ in range(n)]
    return np.percentile(o,[2.5,97.5]).round(1)
V={k:np.array([val(r[k]) for r in R]) for k in ['zero_hop','one_hop','deep']}
om=np.where(wtm,res,1-res)
print('mover bias vs real outcome (points; + = over-rates the player to move). MSE x1000 in brackets')
for nm,m in [('ply<40',ply<40),('ply 40-59',(ply>=40)&(ply<60)),('ply 60-79',(ply>=60)&(ply<80)),('ply>=80',ply>=80),
             ('ply>=60 & nobody<30s',(ply>=60)&~late),('ply>=60 & after<30s',(ply>=60)&late),('ply<60 & nobody<30s',(ply<60)&~late),
             ('ply>=60, ended on board',(ply>=60)&~tf),('ply>=60, ended on time',(ply>=60)&tf),
             ('ply>=60, >20 plies left',(ply>=60)&(left>20)),('ply>=60, <=20 left',(ply>=60)&(left<=20))]:
    s=f'{nm:26s} n={m.sum():5d}'
    for k,v in V.items():
        e=(np.where(wtm,v,1-v)-om)*100
        s+=f' | {k} {e[m].mean():+5.1f} {boot(e[m],gid[m])} [{np.mean((v[m]-res[m])**2)*1000:.0f}]'
    print(s)
# per-ply ending hazard in the 2400 games
import collections
L=np.array([len(g['moves'].split()) for g in games.values()])
for lo,hi in [(20,40),(40,60),(60,80),(80,120)]:
    reach=sum(np.maximum(0,np.minimum(L,hi)-lo)[L>lo]); ends=((L>=lo)&(L<hi)).sum()
    print(f'plies {lo}-{hi}: game-ending hazard per ply {ends/reach:.3f}')
print('share of main-run board states with ply>=60: %.2f; late %.2f'%((ply>=60).mean(),late.mean()))
