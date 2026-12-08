"""Anatomy of avoidable losing moves: v14 vs top teams (opponents rated 1400-1750).

An avoidable loss: the chosen move's net (captured - opponent's best capture gain,
C++ FoW quiescence on the true board) is <= -2 pawns while some legal move had
net > -2. For each one:
  already_hanging  before the move, the opponent could already win >= 2 (null move)
  lost_piece       the moved piece vs another piece (opponent's best first capture)
  attacker_visible the square the opponent captures from was visible to the mover
  detect           share of the mover's possible boards (200 sampled uniformly from the
                   C++ tracker's consistent set) in which the move also loses >= 2
  sf_regret        Stockfish (true board, 200k nodes) eval of the best-net move minus
                   the chosen move, cp; < 100 means the "loss" is likely sound
  move kind        capture / check / king move / piece type

    .venv/bin/python -m value.loss_anatomy --top-per-team 30
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from value.diag_teams import GROUPS, US, VAL  # noqa: E402

SF = str(ROOT / 'third_party/stockfish/linux/stockfish')
_eng = None
NAMES = {1: 'pawn', 2: 'knight', 3: 'bishop', 4: 'rook', 5: 'queen', 6: 'king'}


def gain_for(board, side):
    """Pawns `side` (to move in `board`) wins now with best capture play."""
    from bot.cpp_search import cpp_search, cpp_eval
    q = cpp_search(board, side, 0)
    if q >= 50_000:
        return 15.0
    return float(np.clip((q - cpp_eval(board, side, False)) / 100.0, 0, 15))


def net_of(board, m, me):
    v = board.piece_at(m.to_square)
    cap = VAL[v.piece_type] if v is not None and v.color != me else 0.0
    x = board.copy(stack=False)
    x.push(m)
    return cap - gain_for(x, not me), x


def best_capture(x, me):
    """Opponent's best first capture after our move (x: opponent to move)."""
    from referee import fow_moves
    best, arg = -99.0, None
    for c in fow_moves(x):
        t = x.piece_at(c.to_square)
        if t is None or t.color != me:
            continue
        y = x.copy(stack=False)
        y.push(c)
        v = VAL[t.piece_type] - (0.0 if t.piece_type == 6 else gain_for(y, me))
        if v > best:
            best, arg = v, c
    return arg


def sf_regret(board, chosen, alt, me):
    import chess
    import chess.engine
    global _eng
    b = board.copy(stack=False)
    b.castling_rights = b.clean_castling_rights()
    if not b.is_valid() or chosen not in b.legal_moves or alt not in b.legal_moves:
        return None
    try:
        if _eng is None:
            _eng = chess.engine.SimpleEngine.popen_uci(SF)
            _eng.configure({'Threads': 1, 'Hash': 32})
        sc = {}
        for info in _eng.analyse(b, chess.engine.Limit(nodes=200_000), multipv=2, root_moves=[chosen, alt]):
            if info.get('pv'):
                sc[info['pv'][0]] = info['score'].pov(me).score(mate_score=3000)
        return float(np.clip(sc[alt] - sc[chosen], -3000, 3000))
    except Exception:
        _eng = None
        return None


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard, fow_moves
    from tracker.cpp_tracker import CppTracker
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    fb = FowBoard()
    out = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = chess.Move.from_uci(fr[p + 1]['move'])
        nets = {}
        for m in fow_moves(fb):
            nets[m] = net_of(fb, m, me)[0]
        if played in nets and nets[played] <= -2 and max(nets.values()) > -2:
            alt = max(nets, key=nets.get)
            _, x = net_of(fb, played, me)
            y = fb.copy(stack=False)
            y.turn = not me
            y.ep_square = None
            pre = gain_for(y, not me)
            c = best_capture(x, me)
            mover = fb.piece_at(played.from_square)
            target = fb.piece_at(played.to_square)
            worlds = tr.worlds()
            rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode()))
            idx = rng.choice(len(worlds), min(200, len(worlds)), replace=False)
            hits = n = 0
            for i in idx:
                w = worlds[int(i)].copy(stack=False)
                w.turn = me
                if played not in set(w.pseudo_legal_moves):
                    continue
                n += 1
                hits += net_of(w, played, me)[0] <= -2
            try:
                check = x.is_check()
            except Exception:
                check = False
            out.append({
                'game': d['id'], 'ply': p + 1, 'move_no': p // 2 + 1, 'fen': fb.fen(), 'move': played.uci(), 'alt': alt.uci(),
                'net': nets[played], 'best': nets[alt], 'already_hanging': pre >= 2,
                'lost_moved_piece': c is not None and c.to_square == played.to_square,
                'attacker_visible': c is not None and obs[c.from_square] != '?',
                'capture': target is not None and target.color != me,
                'check': bool(check), 'piece': NAMES[mover.piece_type],
                'detect': hits / n if n else None, 'n_worlds': len(worlds),
                'sf_regret': sf_regret(fb, played, alt, me)})
        if p + 1 < len(fr):
            tr.record_move(played)
    return team, len([1 for q in range(len(fr) - 1) if (q + 1) % 2 == (1 if me else 0)]), out


def main():
    from value.gap_breakdown import select_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-per-team', type=int, default=30)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(ROOT / 'data/loss_anatomy.json'))
    args = ap.parse_args()
    top = set(next(iter(GROUPS.values())))
    jobs = [(f, t) for f, t, _ in select_jobs(args.top_per_team, 1400, 1750, args.us_dir) if t == US or t in top]
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    for lab, sel in (('us (v14)', lambda t: t == US), ('top teams', lambda t: t in top)):
        ev = [e for t, _, es in res if sel(t) for e in es]
        moves = sum(n for t, n, _ in res if sel(t))
        games = sum(1 for t, _, _ in res if sel(t))
        if not ev:
            continue
        frac = lambda f: f'{np.mean([bool(f(e)) for e in ev]):6.0%}'
        det = np.array([e['detect'] for e in ev if e['detect'] is not None])
        sfr = np.array([e['sf_regret'] for e in ev if e['sf_regret'] is not None])
        print(f'\n== {lab}: {len(ev)} avoidable losses in {games} games ({100 * len(ev) / moves:.1f} per 100 moves), '
              f'avg net {np.mean([e["net"] for e in ev]):.1f} vs best {np.mean([e["best"] for e in ev]):.1f} pawns')
        print(f'   piece was already hanging before the move   {frac(lambda e: e["already_hanging"])}')
        print(f'   the moved piece is the one lost             {frac(lambda e: e["lost_moved_piece"])}')
        print(f'   opponent captures from a VISIBLE square     {frac(lambda e: e["attacker_visible"])}')
        print(f'   the move was a capture                      {frac(lambda e: e["capture"])}')
        print(f'   the move gave check                         {frac(lambda e: e["check"])}')
        print('   piece moved: ' + ', '.join(f'{k} {v / len(ev):.0%}' for k, v in collections.Counter(e['piece'] for e in ev).most_common()))
        print(f'   detectable: loss shows in >=50% of possible boards {np.mean(det >= 0.5):.0%}, 10-50% {np.mean((det >= 0.1) & (det < 0.5)):.0%}, '
              f'<10% {np.mean(det < 0.1):.0%}   (n={len(det)})')
        print(f'   Stockfish (true board) agrees it is a mistake (regret >= 100cp) {np.mean(sfr >= 100):.0%}, '
              f'>= 300cp {np.mean(sfr >= 300):.0%}, likely sound (< 100cp) {np.mean(sfr < 100):.0%}   (n={len(sfr)})')
        both = [e for e in ev if e['detect'] is not None and e['detect'] >= 0.5 and (e['sf_regret'] or 0) >= 100]
        print(f'   => detectable (>=50% of boards) AND a real mistake: {len(both) / len(ev):.0%} '
              f'({100 * len(both) / moves:.1f} per 100 moves)')
    us_ev = [e for t, _, es in res if t == US for e in es if e['detect'] is not None and e['detect'] >= 0.5 and (e['sf_regret'] or 0) >= 100]
    print('\nexamples (v14, detectable and real):')
    for e in us_ev[:10]:
        print(f"   {e['game']} move {e['move_no']:3d} {e['move']} ({e['piece']}{', capture' if e['capture'] else ''}{', check' if e['check'] else ''}) "
              f"net {e['net']:+.0f} vs {e['alt']} {e['best']:+.0f}; boards showing loss {e['detect']:.0%}; SF regret {e['sf_regret']:.0f}; "
              f"attacker {'visible' if e['attacker_visible'] else 'hidden'}; already hanging {e['already_hanging']}")


if __name__ == '__main__':
    main()
