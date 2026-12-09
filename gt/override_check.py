#!/usr/bin/env python3
"""Why does the staged bot play moves that lose material when its own boards had a safe move?

Decisions: the staged bot's avoidable losses (true-board net <= -2 while another move
nets > -2) where a move with danger < 5% on its own boards existed (analysis.json).
Each is replayed: tracker, belief and relaxed boards rebuilt to that point, roots drawn
afresh (the bot's random state is not logged), stages run as in choose_staged. For the
played move m and the safe alternative s (best stage-0 move with danger < 5%):
  stage reached       the last stage each was a candidate in, and why s dropped out
  coverage            share (by weight) of the deep stage's boards on which m loses >= 2
                      at stage 0, vs that share on all roots
  deep verdict        on the boards where m loses >= 2 at stage 0, does the depth-5 search
                      still see a loss (gain >= 2) or does it find the loss refuted
  full deep           depth-5 CVaR/mean/danger of m and s on ALL roots (no subsampling)
  truth               depth-5 search of the real board: win prob of m and s
  replay pick         the move the replayed staged bot picks

    OMP_NUM_THREADS=1 .venv/bin/python gt/override_check.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512_s1'
STAGES = [(0, 0, 0), (3, 12, 128), (5, 4, 64)]


def run(args):
    path, targets = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, visible_check, PRUNE, stage_values, rank_moves
    from gt.rsearch import root_search, set_prune
    from gt.solver import wp, KING
    set_prune(**PRUNE)
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    def analyse(p, b, mv, obs, mult, t):
        legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
        rng = np.random.default_rng(11 + p)
        roots, ws, _ = make_roots(tr, W, rt, side, obs, 256, 0.5, 0.25, rng, check_mult=mult)
        w_all = np.asarray(ws, float)
        # stage 0 on all roots
        V0, G0 = stage_values(roots, side, legal, 0)
        t0 = rank_moves(V0, G0, w_all, legal, 0.2, set())
        jm = next((j for j, m in enumerate(legal) if m == mv), None)
        safe = [u for u in t0 if t0[u][2] < 0.05]
        s_u = max(safe, key=lambda u: (t0[u][0], t0[u][1], u)) if safe else None
        row = {'game': Path(path).name, 'mv': p // 2 + 1, 'move': mv.uci(), 'safe': s_u, 'S': tr.size(),
               'roots': len(roots), 'net': t['own'], 'best_net': t['best'], 'd_log': t['d_own']}
        if jm is None or s_u is None:
            row['skip'] = True; return row
        js = next(j for j, m in enumerate(legal) if m.uci() == s_u)
        threat = np.nan_to_num(G0[:, jm]) >= 2
        row['stage0'] = {'m': t0[mv.uci()], 's': t0[s_u]}
        row['danger_all'] = float(threat @ w_all / w_all.sum())
        # stages as choose_staged, recording where m and s are
        table = t0; cand = list(legal); reach = {'m': 0, 's': 0}; st = []
        for depth, top, n_boards in STAGES[1:]:
            ranked = sorted(table, key=lambda u: (table[u][0], table[u][1], u), reverse=True)
            rank_m = ranked.index(mv.uci()) + 1 if mv.uci() in ranked else None
            rank_s = ranked.index(s_u) + 1 if s_u in ranked else None
            keep = set(ranked[:top]); cand = [m for m in cand if m.uci() in keep]
            cnt = {}
            for i in rng.choice(len(roots), size=n_boards, p=w_all / w_all.sum()):
                cnt[int(i)] = cnt.get(int(i), 0) + 1
            idx = sorted(cnt); bs = [roots[i] for i in idx]; w = np.asarray([cnt[i] for i in idx], float)
            V, G = stage_values(bs, side, cand, depth)
            table = rank_moves(V, G, w, cand, 0.2, set())
            cov = float(threat[idx] @ w / w.sum())
            e = {'depth': depth, 'rank_m_before': rank_m, 'rank_s_before': rank_s, 'boards': len(bs), 'coverage': cov,
                 'm': table.get(mv.uci()), 's': table.get(s_u)}
            if mv in cand:
                j = cand.index(mv); th = threat[idx]
                if th.any():
                    e['deep_sees_loss_on_threat_boards'] = float((np.nan_to_num(G[th, j]) >= 2) @ w[th] / w[th].sum())
                    e['deep_val_threat'] = float(np.nanmean(V[th, j])); 
                if (~th).any():
                    e['deep_val_other'] = float(np.nanmean(V[~th, j]))
            st.append(e)
        row['stages'] = st
        row['replay_pick'] = max(table, key=lambda u: (table[u][0], table[u][1], u)) if table else None
        # full deep on all roots for m and s
        Vf, Gf = stage_values(roots, side, [mv, legal[js]], 5)
        tf = rank_moves(Vf, Gf, w_all, [mv, legal[js]], 0.2, set())
        row['full_d5'] = {'m': tf.get(mv.uci()), 's': tf.get(s_u)}
        thf = threat
        row['full_d5_sees_loss_on_threat'] = float((np.nan_to_num(Gf[thf, 0]) >= 2) @ w_all[thf] / w_all[thf].sum()) if thf.any() else None
        # truth
        tl = [m for m in (mv, legal[js]) if b.is_pseudo_legal(m)]
        v, _, _, _ = root_search(b, not side, tl, 5)
        row['truth_d5'] = {m.uci(): (0.0 if q >= KING else 1.0 if q <= -KING else round(float(wp(-q)), 4)) for m, q in zip(tl, v)}
        return row

    out = []; prev_vis = False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        mult = 8.0 if prev_vis else 3.0
        t = targets.get((b.board_fen(), mv.uci()))
        if t is not None:
            out.append(analyse(p, b, mv, obs, mult, t))
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    G = json.load(open(ROOT / 'reports/games4_staged/analysis.json'))
    jobs = []
    for g in G:
        tg = {}
        for r in g['rows']:
            if r['kind'] == 'avoidable' and r['d_min'] < 0.05:
                tg[(r['fen'].split()[0], r['move'])] = r
        if tg:
            jobs.append((str(ROOT / 'reports/games4_staged' / g['file']), tg))
    print(f"{sum(len(t) for _, t in jobs)} decisions in {len(jobs)} games", flush=True)
    with Pool(min(12, len(jobs))) as pool:
        R = [r for rs in pool.map(run, jobs) for r in rs]
    json.dump(R, open(ROOT / 'reports/games4_staged/override_check.json', 'w'), indent=1)
    for r in R:
        print(f"\n{r['game'][:34]} move {r['mv']} played {r['move']} (true net {r['net']:+.0f}, best {r['best_net']:+.0f}); "
              f"safe alt {r['safe']}; S={r['S']} roots={r['roots']}; logged danger {r['d_log']:.0%}")
        if r.get('skip'):
            print('   (replay: move or safe alternative missing)'); continue
        print(f"   stage 0 (cvar, mean, danger): played {r['stage0']['m']}  safe {r['stage0']['s']};  danger on all roots {r['danger_all']:.0%}")
        for e in r['stages']:
            print(f"   depth {e['depth']}: ranks before m {e['rank_m_before']} s {e['rank_s_before']}; boards {e['boards']}, threat coverage {e['coverage']:.0%}; "
                  f"m {e['m']}  s {e['s']};  deep sees loss on threat boards {e.get('deep_sees_loss_on_threat_boards')}  "
                  f"val threat/other {e.get('deep_val_threat')}/{e.get('deep_val_other')}")
        print(f"   full depth 5 on all roots: m {r['full_d5']['m']}  s {r['full_d5']['s']}; sees loss on threat boards {r['full_d5_sees_loss_on_threat']}")
        print(f"   truth depth 5: {r['truth_d5']};  replay pick {r['replay_pick']}")


if __name__ == '__main__':
    main()
