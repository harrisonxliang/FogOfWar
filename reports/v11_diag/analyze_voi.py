import json,numpy as np
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
SJ={(r['game'],r['ply']):r['SJ'] for r in map(json.loads,open('sfjudge_v11.jsonl'))}
def sreg(k,u):
    J=[x for x in SJ[k] if x is not None]
    if u not in E[k]['legal']: return None
    v=SJ[k][E[k]['legal'].index(u)]; return None if v is None or not J else min(max(J)-v,3000)
R=[r for r in map(json.loads,open('voi_data.jsonl')) if (r['game'],r['ply']) in SJ]
def prep(r):
    M=np.array([[np.nan if v is None else v for v in row] for row in r['M']],float)
    mu=np.nanmean(np.where(np.isnan(M),np.nan,M),axis=1,keepdims=True); M=np.where(np.isnan(M),mu,M)
    w=np.array(r['w']); return M,w
def voi(M,w,lab):
    lab=np.array(lab); base=(M@w).max(); tot=0.0
    for o in set(lab.tolist()):
        s=lab==o; ws=w[s].sum()
        if ws<=0: continue
        tot+=ws*(M[:,s]@(w[s]/ws)).max()
    return tot-base
GAM=(0,0.25,0.5,1.0,2.0)
res={g:[] for g in GAM}
for r in R:
    k=(r['game'],r['ply']); M,w=prep(r); EV=M@w
    V=np.array([voi(M,w,l) for l in r['L']])
    b0=int(np.argmax(EV))
    for g in GAM:
        a=int(np.argmax(EV+g*V)); u=r['moves'][a]
        # what the bot would want next after seeing a's TRUE observation (static proxy, original position)
        lab=np.array(r['L'][a]); s=lab==r['TL'][a]
        if s.any() and w[s].sum()>0: b=int(np.argmax(M[:,s]@(w[s]/w[s].sum())))
        else: b=int(np.argmax(EV))
        ra=sreg(k,u); rb=sreg(k,r['moves'][b]); r0=sreg(k,r['moves'][b0])
        if None in (ra,rb,r0): continue
        res[g].append(dict(k=k,dev=a!=b0,ra=ra,rb=rb,r0=r0,voi=float(V[a]),voi0=float(V[b0]),ply=k[1]))
print(f'n={len(res[0])} positions; 48 worlds, kernel d3 values, Stockfish-judged')
print('\nCOST: the chosen move itself, graded on the true board')
for g in GAM:
    x=res[g]; ra=np.array([d['ra'] for d in x]); dev=np.mean([d['dev'] for d in x])
    print(f'  gamma {g:4}: deviates from plain choice {dev:5.1%} | piece blunders {np.mean(ra>=300):5.1%}  mean regret {ra.mean():4.0f}')
print('\nPAYOFF: positions where the PLAIN choice (gamma 0) loses a piece')
for g in GAM:
    x=[d for d in res[g] if d['r0']>=300]
    ok_now=np.mean([d['ra']<300 for d in x]); fixed_next=np.mean([d['rb']<300 for d in x])
    print(f'  gamma {g:4}: n={len(x)}  chosen move avoids the loss {ok_now:5.1%} | after seeing what it reveals, wants a safe move {fixed_next:5.1%}')
print('\nSIDE EFFECT: positions where the plain choice is fine')
for g in GAM:
    x=[d for d in res[g] if d['r0']<300]
    print(f'  gamma {g:4}: n={len(x)}  chosen move loses a piece {np.mean([d["ra"]>=300 for d in x]):5.1%} | deviates {np.mean([d["dev"] for d in x]):5.1%}')
print('\nHow often information has value at all (VOI of plain choice > 50 cp):', f"{np.mean([d['voi0']>50 for d in res[0]]):.1%}")
