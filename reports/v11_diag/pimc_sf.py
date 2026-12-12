"""RQ3 aggregation arm (pre-registered in reports/EXPERIMENT_PLAN.md).

For each of the 1,074 judged v11 positions: the same 48 belief-weighted boards as
calib_v11.py / voi_data.py (v11 code from the arena-v11-live worktree, v11 weighting,
EPS 0.3, same seeds), plus the TRUE board. Every legal move is scored on every board
by plain Stockfish 19 at a fixed node budget (deterministic), from our point of view:
  +100000 if the move captures the enemy king, -100000 if it leaves ours capturable,
  NaN if the move is not pseudo-legal on that board or the board is invalid in chess,
  otherwise Stockfish cp clipped to +-3000 (mates map to +-3000).
Output: pimc_sf.jsonl, one row per position: moves, board weights w, matrix M
(moves x boards), truth column T. Decision rules are applied offline (pimc_sf_rules.py).

    cd reports/v11_diag && ../../.venv/bin/python pimc_sf.py 14 [n_games]
"""
import collections
import gzip
import json
import sys
import zlib

V11 = '/home/mrpotato/classes/6.7980/FogOfWar-wt/a4e7981'   # = tag arena-v11-live (9ac041a)
sys.path.insert(0, V11)
import chess
import chess.engine
import numpy as np
from tracker.cpp_tracker import CppTracker
from bot.configs import for_method
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms
from bot.opening_prior import add_opening_prior
from referee import FowBoard

R = '/home/mrpotato/classes/6.7980/FogOfWar'
CAP = R + '/belief/B_capmark_int8.onnx'
SF = R + '/third_party/stockfish/linux/stockfish'
GAMES = R + '/data/raw_v11/games'
T = "baby there's no plane"
NW, EPS, WIN, NODES = 48, 0.3, 100_000, 16_000
E = {(r['game'], r['ply']): r for r in map(json.loads, open('evalpos_v11_sub.jsonl'))}
_eng = None


def engine():
    global _eng
    if _eng is None:
        _eng = chess.engine.SimpleEngine.popen_uci(SF)
        _eng.configure({'Threads': 1, 'Hash': 16})
    return _eng


def king_capturable(b, color):
    k = b.king(color)
    return k is None or b.is_attacked_by(not color, k)


def value(board, move, me):
    """Our-POV value of playing move on board (see module docstring)."""
    if not board.is_pseudo_legal(move):
        return None
    x = board.copy(stack=False)
    x.push(move)
    if x.king(not me) is None:
        return WIN
    if king_capturable(x, me):
        return -WIN
    b = chess.Board(None)
    b.set_fen(x.fen())
    b.castling_rights = b.clean_castling_rights()
    if b.ep_square is not None and not b.has_legal_en_passant():
        b.ep_square = None
    if b.status() != chess.STATUS_VALID:
        return None
    if not any(b.legal_moves):   # opponent has no legal chess move: stalemate-like, score 0
        return 0.0
    global _eng
    for _ in range(2):   # an engine crash on an odd position: restart once, else NaN
        try:
            eng = engine()
            eng.configure({'Clear Hash': None})
            sc = eng.analyse(b, chess.engine.Limit(nodes=NODES))['score'].pov(me)
            return float(np.clip(sc.score(mate_score=3000), -3000, 3000))
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError):
            print('engine crash on', b.fen(), file=sys.stderr, flush=True)
            try:
                _eng.quit()
            except Exception:
                pass
            _eng = None
    return None


def run_game(args):
    gid, plies = args
    rows = []
    cfg = for_method('A')
    set_endgame_terms(cfg.endgame_terms > 0)
    d = json.load(gzip.open(f'{GAMES}/{gid}.json.gz'))
    me = d['white'] == T
    fr = d['frames']
    key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me)
    ours = 0
    fb = FowBoard()
    for p in range(max(plies)):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        W.observe(obs)
        tr.update(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        legal = tr.legal_moves()
        if p + 1 in plies:
            rng = np.random.default_rng(zlib.crc32(f'{gid}{p}'.encode()))
            worlds = tr.worlds()
            lw = None
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, rng, max_scored=1536)
                worlds = list(worlds)
            if lw is not None:
                lw = np.asarray(lw, float) / cfg.belief_temp
            if lw is not None and cfg.plaus_temp > 0:
                lw = add_plausibility(lw, worlds, me, cfg)
            if cfg.opening_prior > 0 and len(worlds) > 1:
                lw = add_opening_prior(lw if lw is not None else np.zeros(len(worlds)), worlds,
                                       2 * ours + (0 if me else 1), cfg.opening_alpha)
            n = len(worlds)
            if lw is not None:
                w = np.exp(lw - np.max(lw))
                w /= w.sum()
                pr = (1 - EPS) * w + EPS / n
            else:
                pr = np.full(n, 1 / n)
            idx = np.arange(n) if n <= NW else rng.choice(n, NW, replace=False, p=pr)
            aw = pr[idx] / pr[idx].sum()
            truth = fb.board_fen()
            boards = []
            for i in idx:
                b = worlds[int(i)].copy(stack=False)
                b.turn = me
                boards.append(b)
            tb = FowBoard(fb.fen())
            tb.turn = me
            M, Tcol = [], []
            for m in legal:
                M.append([value(b, m, me) for b in boards])
                Tcol.append(value(tb, m, me))
            rows.append({'game': gid, 'ply': p + 1, 'S': tr.size(), 'n_worlds': n,
                         'truth_in_sample': any(b.board_fen() == truth for b in boards),
                         'moves': [m.uci() for m in legal], 'w': aw.round(6).tolist(),
                         'M': M, 'T': Tcol})
        tr.record_move(chess.Move.from_uci(played))
        W.record_move(played)
        ours += 1
    return rows


if __name__ == '__main__':
    from multiprocessing import Pool
    by = collections.defaultdict(set)
    for g, p in E:
        by[g].add(p)
    jobs = sorted(by.items())
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    out = sys.argv[3] if len(sys.argv) > 3 else 'pimc_sf.jsonl'
    if len(sys.argv) > 4:   # resume: skip games already complete in an earlier output file
        done = {json.loads(l)['game'] for l in open(sys.argv[4])}
        jobs = [j for j in jobs if j[0] not in done]
        print('resuming,', len(jobs), 'games left', file=sys.stderr, flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool, open(out, 'w') as fh:
        n = 0
        for rows in pool.imap_unordered(run_game, jobs):
            for r in rows:
                fh.write(json.dumps(r) + '\n')
            n += len(rows)
            print(n, file=sys.stderr, flush=True)
