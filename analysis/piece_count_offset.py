import json, glob, numpy as np, collections, chess
val=lambda w: w[0]+0.5*w[1]
games={json.loads(l)['id']:json.loads(l) for l in open('evals/tree-value/data/games.jsonl')}
def load(run): return [json.loads(l) for f in sorted(glob.glob(f'evals/tree-value/results/{run}/shard*.jsonl')) for l in open(f)]
pc={}
def pieces(g,t):
    if g not in pc:
        b=chess.Board(); c=[]
        for u in games[g]['moves'].split(): c.append(len(b.piece_map())); b.push_uci(u)
        pc[g]=c
    return pc[g][t]
G=load('games'); held={r['game'] for r in G}
R=[r for r in load('main') if r['game'] not in held]
print('fit on',len(R),'main-run board states from',len({r['game'] for r in R}),'games not among the 60')
def feats(P,ply):  # smooth in piece count and ply: intercept, pieces, pieces^2, ply
    x=(32-np.array(P))/10; return np.c_[np.ones(len(x)),x,x*x]
P=np.array([pieces(r['game'],r['ply']) for r in R]); wtm=np.array([r['white_to_move'] for r in R]); res=np.array([r['result'] for r in R])
z=np.clip(np.array([val(r['zero_hop']) for r in R]),1e-4,1-1e-4); vm=np.where(wtm,z,1-z); om=np.where(wtm,res,1-res); lg=np.log(vm/(1-vm))
X=feats(P,None); w=np.zeros(3)
for _ in range(100):   # logistic with offset lg (slope fixed at 1): only the mover offset is fitted
    p=1/(1+np.exp(-(lg+X@w))); g=X.T@(p-om)/len(om); H=(X*(p*(1-p))[:,None]).T@X/len(om); w-=np.linalg.solve(H,g)
print('fitted mover offset on the logit scale, by pieces on board:',{n:round(float((feats([n],0)@w)[0]),3) for n in (32,26,20,14,8,4)})
by=collections.defaultdict(dict)
for r in G: by[r['game']][r['ply']]=r
def corrected(r):
    v=np.clip(val(r['zero_hop']),1e-4,1-1e-4); m=v if r['white_to_move'] else 1-v
    m=1/(1+np.exp(-(np.log(m/(1-m))+float((feats([pieces(r["game"],r["ply"])],0)@w)[0]))))
    return m if r['white_to_move'] else 1-m
def report(name,f):
    ch=[];pairs=[];drop=[];se=[]
    for g,ps in by.items():
        c={t:(f(ps[t+1])-f(ps[t]))*100 for t in ps if t+1 in ps}
        for t in c:
            ch.append(c[t]); drop.append(-c[t] if ps[t]['white_to_move'] else c[t])
            if t+1 in c: pairs.append((c[t],c[t+1]))
        se+= [(f(r)-r['result'])**2 for r in ps.values()]
    p=np.array(pairs); ch=np.array(ch)
    print(f'{name:38s} change per move sd {ch.std():4.1f} | corr successive {np.corrcoef(p[:,0],p[:,1])[0,1]:+.2f} | mean mover drop {np.mean(drop):+5.2f} | >=5 pts {np.mean(np.abs(ch)>=5):.0%} | >=10 pts {np.mean(np.abs(ch)>=10):.0%} | MSE(60 games) {np.mean(se):.4f}')
report('value head alone',lambda r:val(r['zero_hop']))
report('value head + piece-count offset (3 nums)',corrected)
report('midpoint zero/one-hop',lambda r:(val(r['zero_hop'])+val(r['one_hop']))/2)
report('deep value eps 0.2 (4 evals)',lambda r:val(r['eps']['0.2']))
report('deep value',lambda r:val(r['deep']))
# what is left: is the residual lean position-specific?
late_rows=[(r,ps) for g,ps in by.items() for t,r in ps.items() if t+1 in ps and pieces(g,t)<=14]
d0=np.array([(1 if r['white_to_move'] else -1)*(val(r['zero_hop'])-val(ps[r['ply']+1]['zero_hop']))*100 for r,ps in late_rows])
dc=np.array([(1 if r['white_to_move'] else -1)*(corrected(r)-corrected(ps[r['ply']+1]))*100 for r,ps in late_rows])
dd=np.array([(1 if r['white_to_move'] else -1)*(val(r['deep'])-val(ps[r['ply']+1]['deep']))*100 for r,ps in late_rows])
print(f'<=14 pieces (n={len(d0)}): mover drop per move  value head mean {d0.mean():+.1f} sd {d0.std():.1f} | with offset mean {dc.mean():+.1f} sd {dc.std():.1f} | deep mean {dd.mean():+.1f} sd {dd.std():.1f}')
# does the lean scale with how undecided the position is?
vmid=np.array([abs(val(r['zero_hop'])-.5) for r,ps in late_rows])
for lo,hi in [(0,.1),(.1,.25),(.25,.4),(.4,.5)]:
    m=(vmid>=lo)&(vmid<hi); print(f'   |v-0.5| {lo}-{hi}: n={m.sum()} raw drop {d0[m].mean():+.1f}  after offset {dc[m].mean():+.1f}')
