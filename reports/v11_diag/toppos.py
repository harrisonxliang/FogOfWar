"""Positions (fen, legal, played) for a set of teams, plies 16-100, every 3rd of their moves."""
import json,gzip,glob,sys,random
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
import chess
from referee import FowBoard
teams=set(sys.argv[3].split('|')); out=open(sys.argv[2],'w'); n=0; cap=int(sys.argv[4])
files=sorted(glob.glob(sys.argv[1])); random.seed(0); random.shuffle(files)
for f in files:
    d=json.load(gzip.open(f)); fr=d['frames']
    for side,key in ((True,'white'),(False,'black')):
        if d[key] not in teams: continue
        b=FowBoard(); k=0
        for t in range(len(fr)-1):
            if t>0: b.push(chess.Move.from_uci(fr[t]['move']))
            if b.turn!=side or not 16<=t+1<=100: continue
            k+=1
            if k%3: continue
            legal=[m.uci() for m in b.generate_pseudo_legal_moves()]
            if len(legal)<2: continue
            out.write(json.dumps({'game':d['id'],'ply':t+1,'team':d[key],'fen':b.fen(),'legal':legal,'played':fr[t+1]['move']})+'\n'); n+=1
    if n>=cap: break
print(n)
