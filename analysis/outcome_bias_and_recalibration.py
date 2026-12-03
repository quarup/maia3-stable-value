import json, glob, numpy as np, collections
rng=np.random.default_rng(0)
def load(run): return [json.loads(l) for f in sorted(glob.glob(f'evals/tree-value/results/{run}/shard*.jsonl')) for l in open(f)]
val=lambda w: w[0]+0.5*w[1]
games={}
for l in open('evals/tree-value/data/games.jsonl'):
    g=json.loads(l); games[g['id']]=g
def boot(x,gid,f=np.mean,n=2000):
    ids=np.unique(gid); idx={i:np.where(gid==i)[0] for i in ids}
    out=[]
    for _ in range(n):
        s=np.concatenate([idx[i] for i in rng.choice(ids,len(ids))]); out.append(f(x[s]))
    return np.percentile(out,[2.5,97.5])
# ---------- B: main run, bias vs real outcomes by mover
R=load('main'); print('main rows',len(R))
gid=np.array([r['game'] for r in R]); wtm=np.array([r['white_to_move'] for r in R])
res=np.array([r['result'] for r in R])
def low30(r):  # has either player dropped under 30s at or before this ply?
    c=games[r['game']]['clocks'][:r['ply']]
    return len(c)>0 and min(c)<30
late=np.array([low30(r) for r in R]); ply=np.array([r['ply'] for r in R])
print('share after someone <30s: %.3f'%late.mean())
for name in ['zero_hop','one_hop','deep']:
    v=np.array([val(r[name]) for r in R])
    vm=np.where(wtm,v,1-v); om=np.where(wtm,res,1-res)
    e=(vm-om)*100
    print(f'{name:9s} mover bias vs outcome (pts): all {e.mean():+.2f} CI {boot(e,gid).round(2)} | paper-filter {e[~late].mean():+.2f} CI {boot(e[~late],gid[~late]).round(2)} | after<30s {e[late].mean():+.2f} CI {boot(e[late],gid[late]).round(2)}')
    ew=(v-res)*100
    print(f'          white bias: {ew.mean():+.2f}   wtm {ew[wtm].mean():+.2f}  btm {ew[~wtm].mean():+.2f}')
# policy-expected step
z=np.array([val(r['zero_hop']) for r in R]); o=np.array([val(r['one_hop']) for r in R]); d=np.array([val(r['deep']) for r in R])
st=np.where(wtm,o-z,z-o)*100
print('one-hop minus zero-hop, mover view: mean %.2f median %.2f | paper-filter mean %.2f | late mean %.2f'%(st.mean(),np.median(st),st[~late].mean(),st[late].mean()))
st=np.where(wtm,d-z,z-d)*100
print('deep minus zero-hop, mover view: mean %.2f median %.2f'%(st.mean(),np.median(st)))
# ---------- C: recalibration ceiling, 2-fold by game x many splits
def fit_platt(X,y,iters=200):
    w=np.zeros(X.shape[1])
    for _ in range(iters):
        p=1/(1+np.exp(-X@w)); g=X.T@(p-y)/len(y); H=(X*(p*(1-p))[:,None]).T@X/len(y)+1e-6*np.eye(X.shape[1]); w-=np.linalg.solve(H,g)
    return w
vm=np.where(wtm,z,1-z); om=np.where(wtm,res,1-res); lg=np.log(vm/(1-vm))
elo=np.array([(r['white_elo']+r['black_elo'])/2 for r in R])
feats={'a+b*logit':np.c_[np.ones(len(R)),lg],
       '+late,ply,elo':np.c_[np.ones(len(R)),lg,late,late*lg,ply/100,ply/100*lg,(elo-1600)/800,(elo-1600)/800*lg]}
ids=np.unique(gid)
for nm,X in feats.items():
    gains=[];ws=[]
    for rep in range(20):
        perm=rng.permutation(ids); A=set(perm[:len(ids)//2]); m=np.array([g in A for g in gid])
        pred=np.zeros(len(R))
        for tr,te in [(m,~m),(~m,m)]:
            w=fit_platt(X[tr],om[tr]); pred[te]=1/(1+np.exp(-X[te]@w)); ws.append(w)
        gains.append((np.mean((pred-om)**2)-np.mean((vm-om)**2))*1000)
    print(f'recalibrated zero-hop [{nm}]: MSE change x1000 = {np.mean(gains):+.2f} (sd over splits {np.std(gains):.2f}); mean w {np.mean(ws,0).round(3)}')
print('deep value MSE change x1000 = %.2f'%((np.mean((d-res)**2)-np.mean((z-res)**2))*1000))
# ---------- A: every ply of 60 games
G=load('games'); print('\ngames rows',len(G))
by=collections.defaultdict(dict)
for r in G: by[r['game']][r['ply']]=r
rows=[]
for g,ps in by.items():
    for t in sorted(ps):
        if t+1 in ps:
            a,b=ps[t],ps[t+1]
            sgn=1 if a['white_to_move'] else -1
            gm=games.get(g)
            cl=gm['clocks'][:t] if gm else []
            rows.append(dict(g=g,t=t,
              drop0=sgn*(val(a['zero_hop'])-val(b['zero_hop']))*100,
              dropd=sgn*(val(a['deep'])-val(b['deep']))*100,
              exp0=sgn*(val(a['zero_hop'])-val(a['one_hop']))*100,
              vm=val(a['zero_hop']) if sgn>0 else 1-val(a['zero_hop']),
              late=bool(cl) and min(cl)<30, elo=(a['white_elo']+a['black_elo'])/2,
              pplayed=next((m['p'] for m in a.get('moves',[]) if m['san']==a.get('played')),0.0)))
import statistics as S
A=lambda k,sel=None: np.array([r[k] for r in rows if sel is None or sel(r)])
gg=np.array([r['g'] for r in rows])
print('pairs',len(rows))
x=A('drop0'); print('value head: mover-view drop over the PLAYED move: mean %.2f CI %s median %.2f p10 %.1f p90 %.1f'%(x.mean(),boot(x,gg).round(2),np.median(x),*np.percentile(x,[10,90])))
x=A('dropd'); print('deep value: same: mean %.2f CI %s median %.2f p10 %.1f p90 %.1f'%(x.mean(),boot(x,gg).round(2),np.median(x),*np.percentile(x,[10,90])))
x=A('exp0'); print('value head: drop EXPECTED under the policy (zero-one hop): mean %.2f median %.2f'%(x.mean(),np.median(x)))
print('late share',A('late').mean())
for nm,sel in [('before anyone <30s',lambda r:not r['late']),('after',lambda r:r['late']),
               ('ply<20',lambda r:r['t']<20),('ply 20-59',lambda r:20<=r['t']<60),('ply>=60',lambda r:r['t']>=60),
               ('mover v<.3',lambda r:r['vm']<.3),('mover v .3-.7',lambda r:.3<=r['vm']<=.7),('mover v>.7',lambda r:r['vm']>.7),
               ('elo<1600',lambda r:r['elo']<1600),('elo>=1600',lambda r:r['elo']>=1600),
               ('played move p>=.5',lambda r:r['pplayed']>=.5),('played p .1-.5',lambda r:.1<=r['pplayed']<.5),('played p<.1',lambda r:r['pplayed']<.1)]:
    x=A('drop0',sel); e=A('exp0',sel); dd=A('dropd',sel)
    print(f'  {nm:20s} n={len(x):5d} played drop mean {x.mean():+6.2f} median {np.median(x):+6.2f} | policy-expected {e.mean():+6.2f} | deep played drop {dd.mean():+6.2f}')
