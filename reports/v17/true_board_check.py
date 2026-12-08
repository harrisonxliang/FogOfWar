"""Why does the search rate the losing move about equal to the safe one?

For the 30 confirmed mistakes (reports/v15/deep_check.json): chosen losing move vs
best safe move, scored (losing - safe, cp, our point of view):
  TRUE board:   plain Stockfish at 4k and 16k nodes (the bot's depth-3 / depth-5
                budgets), the hand-written fog term, and the 300k-node reference
  BELIEF boards (200 belief-weighted draws, deduplicated, weighted by count):
                plain Stockfish at 16k nodes, the fog term (x cfg.sf_fog), and the
                share of boards the wrapper hands to the C++ kernel (invalid in chess)
Signatures: (A) search strength: true-board 16k gap >= -50; (B) belief boards:
true-board gap clearly negative but belief plain-SF gap ~0; (C) fog term: plain SF
gap negative on belief boards, fog-term gap positive enough to cancel it.

    cd reports/v17 && ../../.venv/bin/python true_board_check.py 6
"""
import gzip
import json
import sys
import zlib

R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R)
sys.path.insert(0, R + '/reports/v15')
import chess
import chess.engine
import numpy as np

z = np.load(R + '/data/rank_v14.npz')
nm = z['n_moves']; off = np.concatenate([[0], np.cumsum(nm)])
IDX = {(str(g), int(p)): i for i, (g, p) in enumerate(zip(z['game'], z['ply']))}
MV = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
SFREF = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
FEN = {(r['game'], r['ply']): r['fen'] for r in map(json.loads, open(R + '/reports/v14_security/sweep_v14.jsonl'))}
_eng = None


def plain_sf(board_after, me, nodes):
    """Plain Stockfish cp (our POV) of the position after our move; None if invalid in chess."""
    global _eng
    from sweep_v15 import SF
    b = chess.Board(None)
    b.set_fen(board_after.fen())
    b.castling_rights = b.clean_castling_rights()
    if b.ep_square is not None and not b.has_legal_en_passant():
        b.ep_square = None
    if b.status() != chess.STATUS_VALID or not any(b.legal_moves):
        return None
    if _eng is None:
        _eng = chess.engine.SimpleEngine.popen_uci(SF)
        _eng.configure({'Threads': 1, 'Hash': 16})
    _eng.configure({'Clear Hash': None}) if False else None
    sc = _eng.analyse(b, chess.engine.Limit(nodes=nodes))['score'].pov(me)
    return float(np.clip(sc.score(mate_score=3000), -3000, 3000))


def after(board, u):
    x = board.copy(stack=False)
    x.push(chess.Move.from_uci(u))
    return x


def run_game(args):
    path, items = args
    from sweep_v15 import CAP, T
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from boardeval.evaluator import fog_terms
    from referee import FowBoard
    cfg = for_method('A', eval_mode='stockfish', belief_onnx=CAP)
    by_ply = {it['ply']: it for it in items}
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    out = []
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        if p + 1 in by_ply:
            it = by_ply[p + 1]; k = (d['id'], p + 1); i = IDX[k]
            res = dict(it)
            tb = FowBoard(FEN[k])
            for u, tag in ((it['chosen'], 'L'), (it['safe'], 'S')):
                x = after(tb, u)
                res[f'T4_{tag}'] = plain_sf(x, me, 4000)
                res[f'T16_{tag}'] = plain_sf(x, me, 16000)
                res[f'Tfog_{tag}'] = cfg.sf_fog * fog_terms(x, me)
                res[f'Tref_{tag}'] = float(SFREF[i][MV[i].index(u)])
            seed = zlib.crc32(f"{d['id']}{p}x".encode()); rng = np.random.default_rng(seed)
            allw = tr.worlds(); worlds, lw = allw, None
            if len(allw) > 1:
                worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
            cnt = {}
            for b in mixture_boards(worlds, lw, allw, 200, 0.0, rng):
                cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
            for u, tag in ((it['chosen'], 'L'), (it['safe'], 'S')):
                mv = chess.Move.from_uci(u); sfv, fogv, ws, invalid = [], [], [], 0.0
                for b, c in cnt.values():
                    y = b.copy(stack=False); y.turn = me
                    if not y.is_pseudo_legal(mv):
                        continue
                    y.push(mv)
                    v = plain_sf(y, me, 16000)
                    if v is None:
                        invalid += c
                        continue
                    sfv.append(v); fogv.append(cfg.sf_fog * fog_terms(y, me)); ws.append(c)
                ws = np.asarray(ws, float)
                res[f'B16_{tag}'] = float(np.dot(sfv, ws) / ws.sum()) if len(ws) else None
                res[f'Bfog_{tag}'] = float(np.dot(fogv, ws) / ws.sum()) if len(ws) else None
                res[f'Binvalid_{tag}'] = invalid / 200.0
            out.append(res)
        tr.record_move(chess.Move.from_uci(fr[p + 1]['move'])); W.record_move(fr[p + 1]['move'])
    return out


def gap(r, k):
    a, b = r.get(f'{k}_L'), r.get(f'{k}_S')
    return None if a is None or b is None else a - b


if __name__ == '__main__':
    from multiprocessing import Pool
    from sweep_v15 import GAMES
    if not (len(sys.argv) > 2 and sys.argv[2] == '--summary'):
        items = json.load(open(R + '/reports/v15/deep_check.json'))
        jobs = {}
        for it in items:
            jobs.setdefault(it['game'], []).append({'game': it['game'], 'ply': it['ply'], 'chosen': it['chosen'], 'safe': it['safe']})
        with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
            res = [x for ch in pool.map(run_game, [(f'{GAMES}/{g}.json.gz', it) for g, it in sorted(jobs.items())], chunksize=1) for x in ch]
        json.dump(res, open('true_board_check.json', 'w'))
    res = json.load(open('true_board_check.json'))
    print(f'{len(res)} mistakes; gaps are losing move minus safe move (cp, our view); median [share > -50 = losing move looks about as good or better]')
    for k, lab in (('Tref', 'TRUE board, Stockfish 300k nodes (the judge)'), ('T16', 'TRUE board, plain Stockfish 16k (bot depth 5)'),
                   ('T4', 'TRUE board, plain Stockfish 4k (bot depth 3)'), ('Tfog', 'TRUE board, fog term'),
                   ('B16', 'BELIEF boards, plain Stockfish 16k'), ('Bfog', 'BELIEF boards, fog term')):
        g = np.array([x for x in (gap(r, k) for r in res) if x is not None])
        print(f'   {lab:48s} median {np.median(g):+6.0f}   [{np.mean(g > -50):4.0%}]   n={len(g)}')
    bs = np.array([[gap(r, 'B16'), gap(r, 'Bfog')] for r in res if gap(r, 'B16') is not None and gap(r, 'Bfog') is not None])
    print(f"   BELIEF boards, plain SF + fog term (what the bot sees)  median {np.median(bs.sum(1)):+6.0f}   [{np.mean(bs.sum(1) > -50):4.0%}]")
    print(f"   boards the wrapper hands to the kernel (invalid in chess): losing move {np.mean([r['Binvalid_L'] for r in res]):.0%}, safe move {np.mean([r['Binvalid_S'] for r in res]):.0%}")
    print('\nper case: classify by true-board 16k gap and belief-board decomposition')
    cls = {'A search strength (true 16k >= -50)': 0, 'C fog term flips belief verdict': 0, 'B belief boards (true clearly worse, belief plain SF ~ equal)': 0, 'other': 0}
    for r in res:
        t16, b16, bf = gap(r, 'T16'), gap(r, 'B16'), gap(r, 'Bfog')
        if t16 is None or b16 is None or bf is None:
            cls['other'] += 1
        elif t16 >= -50:
            cls['A search strength (true 16k >= -50)'] += 1
        elif b16 < -50 and b16 + bf >= -50:
            cls['C fog term flips belief verdict'] += 1
        elif b16 >= -50:
            cls['B belief boards (true clearly worse, belief plain SF ~ equal)'] += 1
        else:
            cls['other'] += 1
    for k, v in cls.items():
        print(f'   {k:62s} {v}')
