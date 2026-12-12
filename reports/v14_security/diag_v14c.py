import json,numpy as np
B={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v14.jsonl'))}
R=[json.loads(l) for l in open('sweep_v14c.jsonl')]
def auc(pos,neg):
    pos=np.asarray(pos); neg=np.asarray(neg); r=np.concatenate([pos,neg]).argsort().argsort()+1.0
    # tie-aware via average ranks
    def rankdata(x):
        x=np.asarray(x,float); o=x.argsort(kind='mergesort'); xs=x[o]; r=np.empty(len(x))
        u,start,cnt=np.unique(xs,return_index=True,return_counts=True)
        avg=start+(cnt+1)/2.0; r[o]=np.repeat(avg,cnt); return r
    r=rankdata(np.concatenate([pos,neg])); return (r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
keys=[('uni','tracker sample, equal weights (current penalty)'),('p_scored_flat','belief-selected worlds, equal weights'),('p1','belief weights, temp 1 (v14)'),('p3','belief weights, temp 3 (calibrated)')]
print(f'{len(R)} positions; {sum(r["flat"] for r in R)} had no belief weights (single world)')
pos={k:[] for k,_ in keys}; neg={k:[] for k,_ in keys}
for r in R:
    for u,d in r['moves'].items():
        tgt=pos if d['truth']>0 else neg
        for k,_ in keys: tgt[k].append(d[k])
print(f'\n1) Telling truly losing moves from safe ones, over all legal moves ({len(pos["uni"])} losing, {len(neg["uni"])} safe):')
for k,lab in keys:
    print(f'   {lab:48s} AUC {auc(pos[k],neg[k]):.3f}   flags safe moves (>0) {np.mean(np.array(neg[k])>0):5.1%}   flags losing moves {np.mean(np.array(pos[k])>0):5.1%}')
print('\n2) Positions where plain v14 actually walked into a capture: what did each weighting say about that move?')
W=[(r,r['moves'][B[(r['game'],r['ply'])]['base']]) for r in R if (r['game'],r['ply']) in B and r['moves'].get(B[(r['game'],r['ply'])]['base'],{}).get('truth',0)>0]
print(f'   n={len(W)}')
for k,lab in keys[1:]:
    v=np.array([d[k] for _,d in W]); print(f'   {lab:48s} P(attacked): median {np.median(v):.2f}; <5% in {np.mean(v<0.05):.0%} of cases; >30% in {np.mean(v>0.3):.0%}')
v=np.array([d['uni'] for _,d in W]); print(f'   {"current penalty (expected loss, cp)":48s} median {np.median(v):.0f}; zero in {np.mean(v==0):.0%} of cases')
