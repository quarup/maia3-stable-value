import json, glob, numpy as np, collections
val=lambda w: w[0]+0.5*w[1]
games={json.loads(l)['id']:json.loads(l) for l in open('evals/tree-value/data/games.jsonl')}
G=[json.loads(l) for f in sorted(glob.glob('evals/tree-value/results/games/shard*.jsonl')) for l in open(f)]
by=collections.defaultdict(dict)
for r in G: by[r['game']][r['ply']]=r
def stats(sel,key='zero_hop'):
    d=[];pairs=[]
    for g,ps in by.items():
        cl=games[g]['clocks']
        ch={}
        for t in sorted(ps):
            if t+1 in ps and sel(t,cl): ch[t]=(val(ps[t+1][key])-val(ps[t][key]))*100
        for t in ch:
            sg=1 if ps[t]['white_to_move'] else -1
            d.append(-sg*ch[t])
            if t+1 in ch: pairs.append((ch[t],ch[t+1]))
    d=np.array(d);p=np.array(pairs)
    return len(d),d.mean(),np.std([x for x in d]),np.corrcoef(p[:,0],p[:,1])[0,1],np.mean(np.abs(d)>=5)
late=lambda t,cl: t>0 and min(cl[:t])<30
S={'all':lambda t,cl:True,'nobody<30s yet':lambda t,cl:not late(t,cl),'after <30s':late,
   'ply<60 & not late':lambda t,cl:t<60 and not late(t,cl),'ply>=60 & not late':lambda t,cl:t>=60 and not late(t,cl),
   'ply<60 & late':lambda t,cl:t<60 and late(t,cl),'ply>=60 & late':lambda t,cl:t>=60 and late(t,cl),
   'ply>=80 & not late':lambda t,cl:t>=80 and not late(t,cl),
   'not late, mover clock>=60':lambda t,cl:not late(t,cl) and t>1 and min(cl[:t])>=60,
   'not late, min clock 30-59':lambda t,cl:not late(t,cl) and t>1 and min(cl[:t])<60}
for key in ['zero_hop','deep']:
    print(key)
    for nm,s in S.items():
        n,m,sd,c,f=stats(s,key); print(f'  {nm:28s} n={n:5d} mean mover drop {m:+6.2f}  sd of change {sd:5.2f}  corr successive {c:+.2f}  |chg|>=5: {f:.0%}')
g=games.get('klZArXVF')
if g: print('README example klZArXVF', g['time_control'], 'clocks plies 58-74', g['clocks'][58:74], 'first<30 at ply', next((i for i,c in enumerate(g['clocks']) if c<30),None))
# piece count as the model-visible proxy
import chess
rows=[]
for g,ps in by.items():
    b=chess.Board(); cl=games[g]['clocks']
    for t,u in enumerate(games[g]['moves'].split()):
        if t in ps and t+1 in ps:
            sg=1 if ps[t]['white_to_move'] else -1
            rows.append((len(b.piece_map()), sg*(val(ps[t]['zero_hop'])-val(ps[t+1]['zero_hop']))*100, late(t,cl)))
        b.push_uci(u)
rows=np.array(rows,float)
print('by piece count (all / not-late only):')
for lo,hi in [(27,32),(21,26),(15,20),(9,14),(2,8)]:
    m=(rows[:,0]>=lo)&(rows[:,0]<=hi); nl=m&(rows[:,2]==0)
    print(f'  pieces {lo}-{hi}: n={m.sum():5d} drop {rows[m,1].mean():+6.2f} | not late n={nl.sum():5d} drop {rows[nl,1].mean():+6.2f}')
