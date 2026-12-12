import json,gzip,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
from multiprocessing import Pool
V={1:1,2:3,3:3,4:5,5:9,6:0}
VC={1:100,2:300,3:300,4:500,5:900,6:0}
ROOT='/home/mrpotato/classes/6.7980/FogOfWar/data/raw_recent'
TEAMS=['Greek Gift','Foggy Fischer','Farsight','duck','Next','Knight Vision','Ex Republics','Crimson Fog','Strongly Invisible','Decent Chess Bot','IAmAVirus','Mist Opportunities','Instructors']
US="baby there's no plane"
def hanging(b,col):
    """value (pawns) of col's most valuable piece that the side to move (opponent) can win now."""
    worst=0
    for sq,p in b.piece_map().items():
        if p.color!=col or p.piece_type==chess.KING: continue
        att=b.attackers(not col,sq)
        if not att: continue
        v=VC[p.piece_type]; amin=min(VC[b.piece_at(a).piece_type] or 10**9 for a in att)
        loss=v if not b.attackers(col,sq) else (v-amin if amin<v else 0)
        worst=max(worst,loss)
    return worst/100
def scan(args):
    path,team=args
    d=json.load(gzip.open(path)); me=d['white']==team; fr=d['frames']; ci=0 if me else 1
    res=d['result']; score=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==me else 0.0)
    b=FowBoard(); out=collections.Counter(); first4=[]
    mats=[0]
    for t in range(1,len(fr)):
        m=chess.Move.from_uci(fr[t]['move']); mover=b.turn; b.push(m)
        mats.append(sum((V[p.piece_type] if p.color==me else -V[p.piece_type]) for p in b.piece_map().values()))
        if mover==me:
            out['moves']+=1
            if len(first4)<4: first4.append(m.uci())
            h=hanging(b,me)
            if t>=16: out['mid_moves']+=1; out['hang']+= h>0; out['hangval']+=h
            out['adv']+=sum(1 for sq,p in b.piece_map().items() if p.color==me and p.piece_type!=chess.PAWN and (chess.square_rank(sq)>=4 if me else chess.square_rank(sq)<=3))
            out['clock_used']+=fr[t-1]['clocks'][ci]-fr[t]['clocks'][ci]+2
    mats=np.array(mats)
    out['lost']=float(np.clip(np.diff(mats),None,0).sum()*-1); out['gained']=float(np.clip(np.diff(mats),0,None).sum())
    out['plies']=len(fr)-1; out['score']=score; out['king_win']=score==1 and 'King' in d.get('reason',''); out['endclock']=fr[-1]['clocks'][ci]
    behind=None
    for t in range(len(mats)-4):
        w=mats[t:t+5]
        if (w<=-3).all(): behind=True; break
        if (w>=3).all(): behind=False; break
    out['behind_first']=behind is True; out['ahead_first']=behind is False
    return team,dict(out),tuple(first4)
def build_jobs():
    jobs=[]
    idx=[json.loads(l) for l in open(f'{ROOT}/index.jsonl')]
    per=collections.Counter()
    for r in idx:
        for team in (r['white'],r['black']):
            if team in TEAMS and per[team]<200:
                jobs.append((f"{ROOT}/games/{r['id']}.json.gz",team)); per[team]+=1
    for f in glob.glob('v14/*.json.gz'): jobs.append((f,US))
    return jobs
if __name__=='__main__':
    jobs=build_jobs()
    with Pool(14) as p: R=[x for x in p.map(scan,jobs,chunksize=8)]
    agg=collections.defaultdict(collections.Counter); opens=collections.defaultdict(list)
    for team,o,f4 in R:
        agg[team].update(o); agg[team]['games']+=1; opens[team].append(f4)
    print(f"{'team':20s} {'n':>4s} {'score':>5s} {'hang%':>6s} {'hang pawns/100':>14s} {'lost/100':>8s} {'gained/100':>10s} {'behind1st':>9s} {'plies':>5s} {'s/move':>6s} {'endclk':>6s} {'adv':>5s} {'open div':>8s}")
    for team in TEAMS+[US]:
        a=agg[team]; g=a['games']
        if not g: continue
        div=len(set(opens[team]))/g
        print(f"{team[:20]:20s} {g:4d} {a['score']/g:5.2f} {a['hang']/a['mid_moves']:6.1%} {100*a['hangval']/a['mid_moves']:14.1f} {100*a['lost']/a['moves']:8.1f} {100*a['gained']/a['moves']:10.1f} {a['behind_first']/g:9.0%} {a['plies']/g:5.0f} {a['clock_used']/a['moves']:6.1f} {a['endclock']/g:6.0f} {a['adv']/a['moves']:5.2f} {div:8.2f}")
    