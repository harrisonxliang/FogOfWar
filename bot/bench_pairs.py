#!/usr/bin/env python3
"""Per-pair cost benchmark for the Stockfish scoring path (candidate #13).

Runs the REAL per-pair path the planner uses on the beta=1 (method A) lane:
score_pair -> SFSearcher.__call__ -> engine.analyse at the depth-3 node budget
(4000 nodes, speed factor pinned to 1.0, Threads=1), over a fixed set of
(world, move) pairs from 3-4 middlegame positions, and reports ms per pair
split into engine wait (the analyse round trip) and the Python around it.

Worlds come from arena replays through the exact tracker (deterministic: same
replay, same ply, same seed) and are cached as FENs so repeat runs cost
nothing; when the replays are missing, worlds are made by perturbing the
opponent's hidden pieces from the replay-less fallback positions (seeded).

Modes:
  --engine real   the real Stockfish (default); --record FILE writes the UCI
                  lines the engine was sent (position/go/...) plus every pair's
                  value, for an exact before/after invariance diff
  --engine mock   a fake engine that records the (fen, limit) it is asked for
                  and returns a fixed score: isolates the Python side
  --profile       cProfile over the pair loop (top functions by tottime)
  --compare A B   diff two --record files (commands and values) and exit

Examples (repo root, venv python):
  .venv/Scripts/python bot/bench_pairs.py --record before.json
  .venv/Scripts/python bot/bench_pairs.py --engine mock --profile
  .venv/Scripts/python bot/bench_pairs.py --compare before.json after.json
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess
import chess.engine
import numpy as np

from referee import FowBoard
from boardeval.evaluator import get_eval_config
from bot.belief_sources import get_belief_source
from bot.configs import for_method
from bot.planner import _memoized, score_pair

# (replay id, our side, ply): lane D's experiment-A positions plus the Qa3 one.
POSITIONS = (
    ('0ezaoc30', 'black', 11),
    ('16sqbcol', 'black', 11),
    ('16sqbcol', 'black', 17),
    ('k6lvabhg', 'white', 34),
)
REPLAY_DIR = ROOT / 'local_games' / 'arena'
DEFAULT_CACHE = Path(tempfile.gettempdir()) / 'fow_bench_pairs_worlds.json'

# Replay-less fallback: true boards of middlegame positions; the opponent's
# hidden pieces get perturbed per world.
FALLBACK_FENS = (
    ('r1bqkb1r/pp3ppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQkq - 0 1', True),
    ('r2q1rk1/1b2bppp/p2p1n2/1pp1p3/4P3/1BP2N1P/PP1P1PP1/RNBQR1K1 b - - 0 1', False),
    ('r1bq1rk1/ppp2ppp/2np1n2/2b1p3/4P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 1', True),
    ('2kr3r/ppqb1pp1/2n1pn1p/3p4/3P4/2PBPN2/P1Q2PPP/R4RK1 b - - 0 1', False),
)


# ---------------------------------------------------------------- worlds ---
def _worlds_from_replay(gid, side_name, ply, n_worlds, rng):
    from bot.entry import make_tracker
    replay = json.loads((REPLAY_DIR / f'{gid}.json').read_text())
    frames = replay['frames']
    side = side_name == 'white'
    tracker = make_tracker('exact', side, None, 0, 1.5)
    for i in range(len(frames) - 1):
        p = frames[i]['ply']
        tracker.update(frames[i][side_name])
        mover_is_us = (p % 2 == 0) == side
        if p == ply:
            assert mover_is_us, f'{gid} ply {ply}: not our move'
            legal = [m.uci() for m in tracker.legal_moves()]
            worlds = tracker.worlds()
            total = len(worlds)
            take = min(n_worlds, total)
            idx = sorted(rng.choice(total, take, replace=False).tolist())
            fens = [worlds[i].fen(en_passant='fen') for i in idx]
            return {'gid': gid, 'side': side_name, 'ply': ply, 'total': total,
                    'fens': fens, 'legal': legal}
        if mover_is_us:
            tracker.record_move(chess.Move.from_uci(frames[i + 1]['move']))
    raise RuntimeError(f'{gid}: ply {ply} not reached')


def _perturbed_worlds(fen, side, n_worlds, rng):
    """Replay-less fallback: move each hidden enemy piece (outside our vision)
    to a random empty square; pawns stay on ranks 2-7, kings never adjacent."""
    from tracker.fastvision import board_vision
    truth = FowBoard(fen)
    vision = board_vision(truth, side)
    fens = []
    for _ in range(n_worlds):
        b = truth.copy(stack=False)
        hidden = [sq for sq in chess.SQUARES
                  if b.occupied_co[not side] & chess.BB_SQUARES[sq]
                  and not (vision >> sq) & 1]
        for sq in hidden:
            piece = b.remove_piece_at(sq)
            for _try in range(20):
                t = int(rng.integers(64))
                if b.piece_at(t) is not None or (vision >> t) & 1:
                    continue
                if piece.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7):
                    continue
                if piece.piece_type == chess.KING and b.king(side) is not None \
                        and chess.square_distance(t, b.king(side)) <= 1:
                    continue
                b.set_piece_at(t, piece)
                break
            else:
                b.set_piece_at(sq, piece)
        b.castling_rights = b.clean_castling_rights()
        fens.append(b.fen(en_passant='fen'))
    legal = [m.uci() for m in truth.generate_pseudo_legal_moves()]
    return {'gid': 'fallback', 'side': 'white' if side else 'black', 'ply': 0,
            'total': n_worlds, 'fens': fens, 'legal': legal}


def load_positions(cache: Path, n_worlds: int, seed: int, rebuild: bool):
    if cache.exists() and not rebuild:
        data = json.loads(cache.read_text())
        if data.get('seed') == seed and data.get('n_worlds') == n_worlds:
            return data['positions']
    rng = np.random.default_rng(seed)
    positions = []
    if all((REPLAY_DIR / f'{gid}.json').exists() for gid, _, _ in POSITIONS):
        for gid, side_name, ply in POSITIONS:
            t0 = time.perf_counter()
            pos = _worlds_from_replay(gid, side_name, ply, n_worlds, rng)
            print(f'[bench] {gid} ply {ply}: |S|={pos["total"]} -> {len(pos["fens"])} worlds, '
                  f'{len(pos["legal"])} legal ({time.perf_counter() - t0:.1f}s)', file=sys.stderr)
            positions.append(pos)
    else:
        print('[bench] replays missing: perturbed fallback worlds', file=sys.stderr)
        for fen, side in FALLBACK_FENS:
            positions.append(_perturbed_worlds(fen, side, n_worlds, rng))
    cache.write_text(json.dumps({'seed': seed, 'n_worlds': n_worlds,
                                 'positions': positions}))
    return positions


def build_pairs(positions, k_worlds: int, m_moves: int, seed: int):
    """Planner-shaped loop: for each position, k sampled worlds x m moves,
    world-major like the widening round (worlds repeat across moves)."""
    rng = np.random.default_rng(seed + 1)
    pairs = []
    for pos in positions:
        side = pos['side'] == 'white'
        worlds = [FowBoard(f) for f in pos['fens']]
        widx = rng.choice(len(worlds), min(k_worlds, len(worlds)), replace=False)
        moves = [chess.Move.from_uci(u) for u in pos['legal']]
        midx = rng.permutation(len(moves))[:m_moves]
        cands = [moves[i] for i in sorted(midx.tolist())]
        picked = [worlds[i] for i in sorted(widx.tolist())]
        for w in picked:
            for mv in cands:
                pairs.append((pos['gid'], pos['ply'], w, mv, side))
    return pairs


# -------------------------------------------------------------- engines ----
class MockEngine:
    """Stands in for chess.engine.SimpleEngine: records the (position, go)
    lines python-chess would send and answers a fixed score."""

    def __init__(self, log):
        self.log = log
        self.id = {'name': 'mock'}

    def configure(self, options):
        pass

    def analyse(self, board, limit, **kwargs):
        root = board.root() if all(board.move_stack) else board
        fen = root.fen(shredder=board.chess960, en_passant='fen')
        line = f'position fen {fen}'
        if board.move_stack:
            line += ' moves ' + ' '.join(m.uci() for m in board.move_stack)
        self.log.append(line)
        go = ['go']
        if limit.depth is not None:
            go += ['depth', str(max(1, int(limit.depth)))]
        if limit.nodes is not None:
            go += ['nodes', str(max(1, int(limit.nodes)))]
        self.log.append(' '.join(go))
        return {'score': chess.engine.PovScore(chess.engine.Cp(17), board.turn),
                'nodes': int(limit.nodes or 0), 'depth': 5}

    def quit(self):
        pass


def _sf_module(path):
    """bot.sf_search, or an older copy of it loaded from `path` (A/B under
    the same machine load: --old-sf $(git show HEAD:bot/sf_search.py > f))."""
    import bot.sf_search as current
    if not path:
        return current
    import importlib.util
    spec = importlib.util.spec_from_file_location('bot._sf_search_old', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = current.ROOT   # find_stockfish() looks under the repo, not the copy
    return mod


def make_searcher(kind: str, cfg, log: list, old_sf=None):
    from bot.cpp_search import get_searcher
    mod = _sf_module(old_sf)
    SFSearcher, find_stockfish = mod.SFSearcher, mod.find_stockfish
    fallback = get_searcher()
    if kind == 'mock':
        sf = SFSearcher.__new__(SFSearcher)
        sf.__dict__.update(dict(
            path='mock', target_s=1.0, nps=None, fog=float(cfg.sf_fog),
            fallback=fallback, nodes_table=tuple(cfg.sf_nodes),
            depth_cap=cfg.sf_depth_cap, log=lambda m: print(m, file=sys.stderr),
            dead=False, calls=0, hits=0, fallbacks=0, seconds=0.0, cache={},
            engine=MockEngine(log), raw=None, startup_ms=0.0, name='mock'))
        if hasattr(sf, '_post_init'):
            sf._post_init()
        return sf
    binary = find_stockfish('auto')
    if binary is None:
        sys.exit('stockfish binary not found')
    # target_ms huge -> speed_factor() clamps at 1.0 -> exactly nodes_table[0]
    # (4000) nodes at depth 3 on every box: deterministic values at Threads=1.
    sf = SFSearcher(binary, fallback, threads=1, hash_mb=32,
                    nodes_table=tuple(cfg.sf_nodes), depth_cap=cfg.sf_depth_cap,
                    fog=float(cfg.sf_fog), target_ms=1e6)
    attach_recorder(sf, log)
    return sf


def attach_recorder(sf, log: list):
    """Record every line written to the engine, whatever transport SFSearcher
    uses (python-chess protocol, or a raw pipe exposing send_line)."""
    target = None
    proto = getattr(getattr(sf, 'engine', None), 'protocol', None)
    if getattr(sf, 'raw', None) is not None:
        target = sf.raw
    elif proto is not None and hasattr(proto, 'send_line'):
        target = proto
    elif hasattr(sf, 'send_line'):
        target = sf
    elif hasattr(getattr(sf, 'engine', None), 'send_line'):
        target = sf.engine
    if target is None:
        print('[bench] WARNING: no send_line to record', file=sys.stderr)
        return
    orig = target.send_line

    def recording_send_line(line, _orig=orig, _log=log):
        _log.append(line)
        return _orig(line)
    target.send_line = recording_send_line


# ----------------------------------------------------------------- run ------
def run(pairs, sf, cfg, repeat: int):
    evals = get_eval_config('handcrafted')
    evals = dict(evals, reply=_memoized(evals['reply']), truth=_memoized(evals['truth']))
    source = get_belief_source(cfg, predictor=None)
    rng = np.random.default_rng(0)
    values = []
    walls = []
    engine_s = []
    for rep in range(repeat):
        sf.new_turn()
        for gid, ply, world, move, side in pairs:
            s0 = sf.seconds
            t0 = time.perf_counter()
            v = score_pair(world, move, side, cfg, source, evals['reply'],
                           evals['truth'], rng, searcher=sf, ply=ply)
            dt = time.perf_counter() - t0
            walls.append(dt)
            engine_s.append(sf.seconds - s0)
            if rep == 0:
                values.append(float(v))
    return values, np.asarray(walls), np.asarray(engine_s)


def report(label, walls, engine_s, sf, n_pairs, repeat):
    tot = walls.sum()
    eng = engine_s.sum()
    n = len(walls)
    print(f'{label}: {n} pair evaluations ({n_pairs} pairs x {repeat}); '
          f'sf calls={sf.calls} hits={sf.hits} fb={sf.fallbacks}')
    print(f'  wall per pair      {1000 * tot / n:7.3f} ms   (median {1000 * np.median(walls):.3f})')
    print(f'  engine wait        {1000 * eng / n:7.3f} ms   ({100 * eng / tot:.0f}% of wall)')
    print(f'  python (rest)      {1000 * (tot - eng) / n:7.3f} ms   ({100 * (tot - eng) / tot:.0f}% of wall)')
    # Engine-called pairs only (cache hits/terminals dilute the mean).
    called = engine_s > 0
    if called.any():
        print(f'  engine-called pairs: {called.sum()}; wall {1000 * walls[called].mean():.3f} ms, '
              f'engine {1000 * engine_s[called].mean():.3f} ms, '
              f'python {1000 * (walls[called] - engine_s[called]).mean():.3f} ms')
    return {'wall_ms': 1000 * tot / n, 'engine_ms': 1000 * eng / n,
            'python_ms': 1000 * (tot - eng) / n}


def compare(a_path, b_path):
    a = json.loads(Path(a_path).read_text())
    b = json.loads(Path(b_path).read_text())
    ok = True
    if a['commands'] != b['commands']:
        ok = False
        la, lb = a['commands'], b['commands']
        print(f'UCI commands DIFFER: {len(la)} vs {len(lb)} lines')
        shown = 0
        for i in range(max(len(la), len(lb))):
            x = la[i] if i < len(la) else '<missing>'
            y = lb[i] if i < len(lb) else '<missing>'
            if x != y:
                print(f'  line {i}:\n    A: {x}\n    B: {y}')
                shown += 1
                if shown >= 10:
                    break
    else:
        print(f'UCI commands IDENTICAL ({len(a["commands"])} lines)')
    va, vb = a['values'], b['values']
    if len(va) != len(vb):
        ok = False
        print(f'value count differs: {len(va)} vs {len(vb)}')
    else:
        diffs = [(i, x, y) for i, (x, y) in enumerate(zip(va, vb)) if x != y]
        if diffs:
            ok = False
            print(f'values DIFFER on {len(diffs)}/{len(va)} pairs; first: {diffs[:5]}')
        else:
            print(f'values IDENTICAL ({len(va)} pairs)')
    print('INVARIANT' if ok else 'NOT INVARIANT')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--engine', choices=('real', 'mock'), default='real')
    ap.add_argument('--worlds', type=int, default=128, help='worlds cached per position')
    ap.add_argument('--k', type=int, default=8, help='worlds scored per position')
    ap.add_argument('--m', type=int, default=10, help='moves scored per position')
    ap.add_argument('--repeat', type=int, default=1, help='turns (new_turn between)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default=str(DEFAULT_CACHE))
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--record', default=None, help='write UCI commands + values here')
    ap.add_argument('--compare', nargs=2, metavar=('A', 'B'))
    ap.add_argument('--old-sf', default=None, help='path of an older bot/sf_search.py to run instead')
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))

    cfg = for_method('A', eval_mode='stockfish')
    positions = load_positions(Path(args.cache), args.worlds, args.seed, args.rebuild)
    pairs = build_pairs(positions, args.k, args.m, args.seed)
    print(f'[bench] {len(pairs)} pairs from {len(positions)} positions '
          f'(k={args.k} worlds x m={args.m} moves each); depth {cfg.search_depth}, '
          f'nodes {cfg.sf_nodes[0]}, fog x{cfg.sf_fog:g}', file=sys.stderr)
    log: list = []
    sf = make_searcher(args.engine, cfg, log, old_sf=args.old_sf)
    try:
        # Warm-up: one pass so the engine/net and the Python caches are hot,
        # then clear and measure. (The recorder captures the measured pass
        # only.) Skipped when recording: a record must start from a fresh
        # engine so values are comparable run to run.
        if not args.record:
            run(pairs[:20], sf, cfg, 1)
            del log[:]
        sf.calls = sf.hits = sf.fallbacks = 0
        sf.seconds = 0.0
        if args.profile:
            prof = cProfile.Profile()
            prof.enable()
        values, walls, engine_s = run(pairs, sf, cfg, args.repeat)
        if args.profile:
            prof.disable()
        summary = report(f'{args.engine}{" OLD" if args.old_sf else ""}', walls, engine_s, sf, len(pairs), args.repeat)
        if args.profile:
            print('\n--- cProfile, top 30 by tottime ---')
            st = pstats.Stats(prof)
            st.sort_stats('tottime').print_stats(30)
        if args.record:
            Path(args.record).write_text(json.dumps({
                'engine': args.engine, 'n_pairs': len(pairs),
                'commands': list(log), 'values': values, 'summary': summary}))
            print(f'[bench] recorded {len(log)} UCI lines and {len(values)} values -> {args.record}',
                  file=sys.stderr)
    finally:
        sf.close()


if __name__ == '__main__':
    main()
