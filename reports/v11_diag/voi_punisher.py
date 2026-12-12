import json,sys,numpy as np,chess,chess.engine
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard, observation
exec(open('analyze_voi.py').read().split("GAM=")[0])   # E,SJ,sreg,R,prep,voi
SF='/home/mrpotato/classes/6.7980/fow-v11/third_party/stockfish/linux/stockfish'
eng=chess.engine.SimpleEngine.popen_uci(SF); eng.configure({'Threads':8,'Hash':128})
GAM=(0.5,1.0,2.0); out=[]; empty=0
for r in R:
    k=(r['game'],r['ply']); M,w=prep(r); EV=M@w; b0=int(np.argmax(EV)); u0=r['moves'][b0]
    if sreg(k,u0) is None or sreg(k,u0)<300: continue
    b=FowBoard(E[k]['fen']); me=b.turn
    x=b.copy(stack=False); x.push(chess.Move.from_uci(u0)); x.castling_rights=x.clean_castling_rights()
    if x.king(me) and x.is_attacked_by(not me,x.king(me)): continue      # king blunders: skip (lost positions)
    try: rep=eng.play(x,chess.engine.Limit(nodes=300000)).move
    except Exception: continue
    psq=rep.from_square
    if observation(b,me)[psq]!='?': continue                              # punisher already visible: not a fog blunder
    def reveals(u):
        y=b.copy(stack=False); y.push(chess.Move.from_uci(u)); return observation(y,me)[psq]!='?'
    cheap=[u for u in E[k]['legal'] if sreg(k,u) is not None and sreg(k,u)<100]
    V=np.array([voi(M,w,l) for l in r['L']])
    row={'k':k,'cheap_revealer':any(reveals(u) for u in cheap),'n_cheap':len(cheap),'p_in_worlds':None}
    lab0=np.array(r['L'][b0]); empty+= r['TL'][b0]==-2
    # did the bot's worlds even contain the danger? mass of worlds where b0 loses >=300 vs per-world best
    best=M.max(axis=0); row['danger_mass']=float(((best-M[b0])>=300)@w)
    for g in GAM:
        a=int(np.argmax(EV+g*V)); u=r['moves'][a]
        row[g]=(u!=u0, reveals(u), sreg(k,u)<300)
    out.append(row)
eng.quit()
n=len(out); print(f'fog blunders of the plain choice (punisher hidden, not king losses): n={n}')
print(f'  a cheap move (SF regret <100) exists that reveals the punisher square: {np.mean([o["cheap_revealer"] for o in out]):.0%}')
dm=np.array([o['danger_mass'] for o in out])
print(f'  bot worlds assign danger mass: 0 in {np.mean(dm==0):.0%}, (0,10%) in {np.mean((dm>0)&(dm<.1)):.0%}, >=10% in {np.mean(dm>=.1):.0%}')
for g in GAM:
    d=np.array([o[g] for o in out])
    print(f'  gamma {g}: deviates {d[:,0].mean():.0%} | chosen move reveals the punisher {d[:,1].mean():.0%} | chosen move itself safe {d[:,2].mean():.0%}')
