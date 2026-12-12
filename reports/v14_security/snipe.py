import json,gzip,glob,sys,random,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
V={1:1,2:3,3:3,4:5,5:9,6:0}
T="baby there's no plane"
TOP={'Greek Gift','Foggy Fischer','Farsight','Magnus RLsen','duck','Next','Knight Vision','2jesters1king'}
def scan(path,sides):
    """sides: dict colour->label. Per label: own moves, hidden snipes (net >=2 gained), visible wins, by phase."""
    d=json.load(gzip.open(path)); fr=d['frames']; b=FowBoard(); out=[]
    mats=[]
    boards=[b.copy(stack=False)]
    for x in fr[1:]:
        b.push(chess.Move.from_uci(x['move'])); boards.append(b.copy(stack=False))
    def mat(bb,col): return sum((V[p.piece_type] if p.color==col else -V[p.piece_type]) for p in bb.piece_map().values())
    for t in range(1,len(fr)):
        b0=boards[t-1]; col=b0.turn
        if col not in sides: continue
        lab=sides[col]; ph='1-20' if t<40 else ('20-40' if t<80 else '40+')
        out.append((lab,ph,'move',0))
        m=chess.Move.from_uci(fr[t]['move']); victim=b0.piece_at(m.to_square)
        if victim is None or victim.color==col: continue
        end=min(t+1,len(boards)-1)
        net=mat(boards[end],col)-mat(b0,col)          # after their possible recapture
        if net<2: continue
        vobs=fr[t-2]['black' if col else 'white'] if t>=2 else fr[0]['black' if col else 'white']  # victim's view when it chose its last move
        hidden=vobs[m.from_square]=='?'
        out.append((lab,ph,'hidden' if hidden else 'visible',net))
    return out
rows=[]
for f in glob.glob('v14/*.json.gz'):
    d=json.load(gzip.open(f)); me=d['white']==T
    rows+=scan(f,{me:'v14',(not me):'v14 opponents'})
idx=[json.loads(l) for l in open('/home/mrpotato/classes/6.7980/FogOfWar/data/raw_recent/index.jsonl')]
random.seed(0); random.shuffle(idx); n=0
for r in idx:
    p=f"/home/mrpotato/classes/6.7980/FogOfWar/data/raw_recent/games/{r['id']}.json.gz"
    sides={}
    if r['white'] in TOP: sides[True]='top-8'
    if r['black'] in TOP: sides[False]='top-8'
    if not sides: continue
    try: rows+=scan(p,sides)
    except Exception: continue
    n+=1
    if n>=300: break
for lab in ('v14','v14 opponents','top-8'):
    print(f'\n{lab}: (pawns won per 100 own moves by captures netting >=2)')
    for ph in ('1-20','20-40','40+'):
        mv=sum(1 for x in rows if x[0]==lab and x[1]==ph and x[2]=='move')
        h=sum(x[3] for x in rows if x[0]==lab and x[1]==ph and x[2]=='hidden'); v=sum(x[3] for x in rows if x[0]==lab and x[1]==ph and x[2]=='visible')
        hn=sum(1 for x in rows if x[0]==lab and x[1]==ph and x[2]=='hidden')
        print(f'  moves {ph:5s}: from the fog {100*h/mv:5.1f}  in plain sight {100*v/mv:5.1f}   (fog snipes per 100 moves {100*hn/mv:.1f}; n moves {mv})')
