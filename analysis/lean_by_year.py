import json, sys, time, numpy as np, chess
from stable_value import Maia
import os; m=Maia(os.environ['MODEL'],device='mps',batch=256)
rng=np.random.default_rng(0)
def run(path,n=200):
    gs=[json.loads(l) for l in open(path)]
    # balanced: 25 per bin, file is ordered by bin
    per=len(gs)//8; gs=[g for b in range(8) for g in gs[b*per:b*per+n//8]]
    rows=[]
    boards=[];se=[];oe=[];meta=[]
    for g in gs:
        b=chess.Board()
        mv=g['moves'].split()
        for t,u in enumerate(mv):
            wt=b.turn
            boards.append(b.copy()); se.append(g['white_elo'] if wt else g['black_elo']); oe.append(g['black_elo'] if wt else g['white_elo'])
            meta.append((g['id'],t,min(g['clocks'][:t])<30 if t else False,{'1-0':1,'0-1':0}.get(g['result'],.5) if wt else {'1-0':0,'0-1':1}.get(g['result'],.5)))
            b.push_uci(u)
    t0=time.time(); ev=m.evaluate(boards,se,oe); dt=time.time()-t0
    v=np.array([e.expected for e in ev]); gid=np.array([x[0] for x in meta]); ply=np.array([x[1] for x in meta]); late=np.array([x[2] for x in meta]); om=np.array([x[3] for x in meta])
    nxt=np.r_[gid[1:]==gid[:-1],False]
    drop=np.full(len(v),np.nan); drop[nxt]=(v[:-1]+v[1:]-1)[nxt[:-1]]*100
    print(f'{path.split("/")[-1]}: {len(gs)} games, {len(v)} board states, {len(v)/dt:.0f} evals/s; mean plies {len(v)/len(gs):.0f}; late share {late.mean():.2f}')
    def boot(x,g):
        ids=np.unique(g); idx={i:np.where(g==i)[0] for i in ids}
        o=[np.mean(x[np.concatenate([idx[i] for i in rng.choice(ids,len(ids))])]) for _ in range(500)]
        return np.percentile(o,[2.5,97.5]).round(1)
    for nm,s in [('all',ply>=0),('ply<60, nobody<30s',(ply<60)&~late),('ply>=60, nobody<30s',(ply>=60)&~late),('after <30s',late),('ply>=60',ply>=60)]:
        s2=s&nxt; e=(v-om)*100
        # successive correlation of white-view changes
        print(f'   {nm:20s} n={s2.sum():5d} mover drop per played move {np.nanmean(drop[s2]):+5.2f} {boot(drop[s2],gid[s2])} | >=5 either way {np.mean(np.abs(drop[s2])>=5):.0%} | mover bias vs outcome {e[s].mean():+5.1f} {boot(e[s],gid[s])}')
for p in sys.argv[1:]: run(p)
