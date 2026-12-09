#!/usr/bin/env python3
"""Does strategy fusion drive the lean bot's king losses?

Per decision (games4, both lean variants, real-bot games), with the boards the bot
would use (256 roots, 32 drawn by weight for the solver), gt/solver.py evaluates the
played move and the 7 best moves of its 2-ply screen in the same tree:
  fused   our second move chosen per board (we know the board: what the bot assumes)
  infoset our second move shared across boards that give us the same observation
          (we react only to what we see), solved by CFR+; opponent knows the board
  gap     fused - infoset value of a move = how much it relies on reacting to unseen play
Decisions: PRE-LOSS = our last 8 decisions in games lost by king capture; ORDINARY =
every 4th decision of all other positions.
Prediction (stated before running): if fusion drives king losses, the played move's gap
is much larger PRE-LOSS than ORDINARY, and the infoset choice differs from the played
move far more often PRE-LOSS. Secondary (real board): does the move allow a forced king
capture (opponent move after which none of ours is king-safe)?

    OMP_NUM_THREADS=1 .venv/bin/python gt/fusion_check.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

SETS = {'games4_onepass': 'lean_q20_r512_d0', 'games4_staged': 'lean_q20_r512_s1'}
N_SOLVER_BOARDS = 32


def run(args):
    path, cand = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, visible_check
    from gt.solver import decide, screen
    from gt.quiet_check_check import allows_inescapable
    g = json.loads(Path(path).read_text()); side = g['white_name'] == cand
    key = 'white' if side else 'black'; fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
    lost_king = g['result'] == ('0-1' if side else '1-0') and 'King' in g['reason']
    pre = set(own[-8:]) if lost_king else set()
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    out = []; prev_vis = False

    def analyse(p, b, mv, obs, mult):
        legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
        rng = np.random.default_rng(5 + p)
        roots, ws, _ = make_roots(tr, W, rt, side, obs, 256, 0.5, 0.25, rng, check_mult=mult)
        w = np.asarray(ws, float)
        cnt = {}
        for i in rng.choice(len(roots), size=N_SOLVER_BOARDS, p=w / w.sum()):
            cnt[int(i)] = cnt.get(int(i), 0) + 1
        idx = sorted(cnt); sb = [roots[i] for i in idx]; sw = [float(cnt[i]) for i in idx]
        sc = screen(sb, sw, side, legal)
        short = sorted(legal, key=lambda m: -sc[m])[:7]
        if mv not in short and mv in legal:
            short.append(mv)
        res = decide(sb, sw, side, legal, short=short)
        V = res['vals']; u = mv.uci()
        if u not in V:
            return None
        gi = res['move']; fp = res['pimc']
        safe = {x: not allows_inescapable(b, chess.Move.from_uci(x), side) for x in {u, gi, fp} if b.is_pseudo_legal(chess.Move.from_uci(x))}
        return {'game': Path(path).name, 'cand': cand, 'mv': p // 2 + 1, 'pre': p in pre, 'move': u,
                'played_fused': V[u][1], 'played_infoset': V[u][0], 'gap_played': V[u][1] - V[u][0],
                'gap_max': max(v[1] - v[0] for v in V.values()), 'infoset_pick': gi, 'fused_pick': fp,
                'infoset_pick_value': V[gi][0], 'played_infoset_regret': V[gi][0] - V[u][0],
                'king_safe': safe, 'boards': len(sb)}

    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        mult = 8.0 if prev_vis else 3.0
        if p in pre or (p not in pre and (p // 2) % 4 == 0):
            try:
                r = analyse(p, b, mv, obs, mult)
                if r:
                    out.append(r)
            except Exception as error:      # noqa: BLE001
                print(f'[fusion] {Path(path).name} ply {p}: {error}', file=sys.stderr, flush=True)
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    jobs = [(str(f), c) for d, c in SETS.items() for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json'))
            if 'random' not in f.name and 'baseline' not in f.name]
    with Pool(12) as pool:
        R = [r for rs in pool.imap_unordered(run, jobs) for r in rs]
    json.dump(R, open(ROOT / 'reports/games4_fusion_check.json', 'w'), indent=1)
    rng = np.random.default_rng(0)
    for lab, S in (('PRE-LOSS', [r for r in R if r['pre']]), ('ORDINARY', [r for r in R if not r['pre']])):
        gp = np.array([r['gap_played'] for r in S]); gm = np.array([r['gap_max'] for r in S])
        diff = np.mean([r['infoset_pick'] != r['move'] for r in S])
        reg = np.array([r['played_infoset_regret'] for r in S])
        ks_p = [r['king_safe'].get(r['move']) for r in S]; ks_i = [r['king_safe'].get(r['infoset_pick']) for r in S]
        print(f"{lab}: {len(S)} decisions")
        print(f"   gap of the played move (fused - infoset): mean {gp.mean():.4f}, median {np.median(gp):.4f}, > 0.05 in {np.mean(gp > 0.05):.0%}, > 0.2 in {np.mean(gp > 0.2):.0%}")
        print(f"   largest gap among candidates: mean {gm.mean():.4f}")
        print(f"   infoset choice differs from the played move: {diff:.0%}; infoset value lost by the played move: mean {reg.mean():.4f}, > 0.05 in {np.mean(reg > 0.05):.0%}")
        print(f"   allows a forced king capture (real board): played {sum(1 for x in ks_p if x is False)}, infoset pick {sum(1 for x in ks_i if x is False)}")
    P = np.array([r['gap_played'] for r in R if r['pre']]); O = np.array([r['gap_played'] for r in R if not r['pre']])
    bs = [rng.choice(P, len(P)).mean() - rng.choice(O, len(O)).mean() for _ in range(3000)]
    print(f"gap PRE-LOSS - ORDINARY: {P.mean() - O.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")


if __name__ == '__main__':
    main()
