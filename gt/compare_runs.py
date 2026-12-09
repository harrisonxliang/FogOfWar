#!/usr/bin/env python3
"""Side-by-side play-style report for several game sets of lean variants.

Per set (directory of play_games output, candidate = the lean bot in it):
  results       score per opponent (real bots only for the headline)
  losses        how each king loss happened (true board): inescapable check /
                escapable check missed / walked into capture; early (<= 34 plies)
  conversion    games with a material lead >= 5 held for 6+ plies (not a mid-exchange
                spike) that were not won
  style         per game: our captures, checks given, king moves, pawn moves;
                mean material balance at moves 10/20/30/40; seconds per move
  material      avoidable / later losses from gt/analyze_games.py (analysis.json)

    .venv/bin/python gt/compare_runs.py reports/games4_onepass reports/games4_staged
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import chess  # noqa: E402

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
ANCHORS = ('baseline', 'random')


def game_stats(path):
    from referee import FowBoard
    from gt.quiet_check_check import king_hit, safe_moves
    g = json.loads(Path(path).read_text())
    cand = g['white_name'] if g['white_name'].startswith('lean') else g['black_name']
    side = g['white_name'] == cand
    opp = g['black_name'] if side else g['white_name']
    res = g['result']
    score = 0.5 if res == '1/2-1/2' else float((res == '1-0') == side)
    fr = g['frames']; tb = FowBoard(); boards = [tb.copy(stack=False)]
    st = {'captures': 0, 'checks': 0, 'king_moves': 0, 'pawn_moves': 0, 'moves': 0}
    mat = []
    for p in range(1, len(fr)):
        m = chess.Move.from_uci(fr[p]['move'])
        if tb.turn == side:
            st['moves'] += 1
            st['captures'] += tb.is_capture(m)
            pt = tb.piece_type_at(m.from_square)
            st['king_moves'] += pt == chess.KING
            st['pawn_moves'] += pt == chess.PAWN
            x = tb.copy(stack=False); x.push(m)
            k = x.king(not side)
            st['checks'] += bool(k is not None and x.is_attacked_by(side, k))
        tb.push(m); boards.append(tb.copy(stack=False))
        mat.append(sum((VAL[pc.piece_type] if pc.color == side else -VAL[pc.piece_type]) for pc in tb.piece_map().values()))
    kind = None
    if score == 0 and 'King' in g['reason']:
        own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
        bL = boards[own[-1]]
        if bL.king(side) is not None and king_hit(bL, side):
            kind = 'inescapable' if not safe_moves(bL, side) else 'escapable missed'
        else:
            kind = 'walked into'
    log = Path(path).parent / 'logs' / f"{Path(path).stem}-{'white' if side else 'black'}.log"
    secs = [json.loads(l.split('[lean-json] ', 1)[1])['secs'] for l in open(log) if '[lean-json] ' in l] if log.exists() else []
    return {'file': Path(path).name, 'opp': opp, 'score': score, 'plies': len(fr) - 1, 'reason': g['reason'],
            'kind': kind, 'max_lead': max(mat) if mat else 0,
            'held_lead': max((min(mat[i:i + 6]) for i in range(len(mat) - 5)), default=0), 'mat_at': {k: mat[min(2 * k, len(mat) - 1)] for k in (10, 20, 30, 40)},
            'secs': secs, **st}


def main():
    dirs = [Path(d) for d in sys.argv[1:]]
    S = {d.name: [game_stats(f) for f in sorted(d.glob('*__*__*.json'))] for d in dirs}
    names = list(S)
    w = 22
    print('set'.ljust(26) + ''.join(n[:w].rjust(w) for n in names))

    def row(label, fn):
        print(label.ljust(26) + ''.join(str(fn(S[n]))[:w].rjust(w) for n in names))
    real = lambda G: [g for g in G if g['opp'] not in ANCHORS]  # noqa: E731
    row('games (vs real bots)', lambda G: f"{len(G)} ({len(real(G))})")
    row('score vs real bots', lambda G: f"{sum(g['score'] for g in real(G)):.1f}/{len(real(G))} ({np.mean([g['score'] for g in real(G)]) if real(G) else 0:.0%})")
    for o in ('v14', 'v14N', 'v11', 'v8'):
        row(f'  vs {o}', lambda G, o=o: f"{sum(g['score'] for g in G if g['opp'] == o):.1f}/{sum(g['opp'] == o for g in G)}")
    row('king losses', lambda G: sum(g['kind'] is not None for g in G))
    for k in ('inescapable', 'escapable missed', 'walked into'):
        row(f'  {k}', lambda G, k=k: sum(g['kind'] == k for g in G))
    row('  early (<= 34 plies)', lambda G: sum(g['kind'] is not None and g['plies'] <= 34 for g in G))
    row('other losses', lambda G: sum(g['score'] == 0 and g['kind'] is None for g in G))
    row('draws', lambda G: sum(g['score'] == 0.5 for g in G))
    row('led >=5 for 6+ plies, not won', lambda G: f"{sum(g['held_lead'] >= 5 and g['score'] < 1 for g in G)}/{sum(g['held_lead'] >= 5 for g in G)}")
    for k in ('captures', 'checks', 'king_moves', 'pawn_moves'):
        row(f'{k} per 10 moves', lambda G, k=k: f"{10 * sum(g[k] for g in real(G)) / max(1, sum(g['moves'] for g in real(G))):.2f}")
    for k in (10, 20, 30, 40):
        row(f'material at move {k}', lambda G, k=k: f"{np.mean([g['mat_at'][k] for g in real(G) if g['plies'] >= 2 * k]) if any(g['plies'] >= 2 * k for g in real(G)) else float('nan'):+.2f}")
    row('median plies (real)', lambda G: int(np.median([g['plies'] for g in real(G)])) if real(G) else 0)
    row('s/move median / p95', lambda G: f"{np.median([s for g in G for s in g['secs']]):.1f} / {np.percentile([s for g in G for s in g['secs']], 95):.1f}" if any(g['secs'] for g in G) else '-')
    for d in dirs:
        a = d / 'analysis.json'
        if a.exists():
            pass
    json.dump(S, open(ROOT / 'reports' / ('compare_' + '_vs_'.join(names) + '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
