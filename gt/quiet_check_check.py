#!/usr/bin/env python3
"""(1) How did each king loss happen (true board, games1-3)?
  inescapable   at our last decision we were in check with no king-safe move
  escapable     in check, a king-safe move existed, we didn't play one
  walked into   not in check; our move allowed the king capture
For 'inescapable': was the opponent's checking move quiet; at our decision before it,
did some move prevent every inescapable check (true board); and would a 2-ply opponent
search (cpp_search depth 2) have flagged our move and passed the preventing one?
(2) Cost of that 2-ply leaf vs the current capture-only leaf, over many boards.

    .venv/bin/python gt/quiet_check_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import chess  # noqa: E402

CAND = 'lean_q20_r512'


def king_hit(b, side):
    k = b.king(side)
    return k is None or b.is_attacked_by(not side, k)


def safe_moves(b, side):
    out = []
    for m in b.pseudo_legal_moves:
        x = b.copy(stack=False); x.push(m)
        if not king_hit(x, side):
            out.append(m)
    return out


def allows_inescapable(b, m, side):
    """After our move m, can the opponent move so that we have no king-safe reply?"""
    x = b.copy(stack=False); x.push(m)
    if king_hit(x, side):
        return True
    for o in x.pseudo_legal_moves:
        y = x.copy(stack=False); y.push(o)
        if king_hit(y, side) and not safe_moves(y, side):
            return True
    return False


def main():
    from referee import FowBoard
    from bot.cpp_search import cpp_search
    KING = 50_000
    rows = []
    for d in ('games1', 'games2', 'games3'):
        for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json')):
            g = json.loads(f.read_text()); side = g['white_name'] == CAND
            if g['result'] != ('0-1' if side else '1-0') or 'King' not in g['reason']:
                continue
            fr = g['frames']; tb = FowBoard(); boards = [tb.copy(stack=False)]
            for p in range(1, len(fr)):
                tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
            own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
            pL = own[-1]; bL = boards[pL]
            in_chk = king_hit(bL, side) and bL.king(side) is not None
            safe = safe_moves(bL, side)
            kind = 'inescapable' if in_chk and not safe else 'escapable' if in_chk else 'walked into'
            row = {'game': f'{d}/{f.name}', 'plies': len(fr) - 1, 'kind': kind}
            if kind == 'inescapable' and len(own) >= 2:
                pP = own[-2]; bP = boards[pP]; mP = chess.Move.from_uci(fr[pP + 1]['move'])
                o = chess.Move.from_uci(fr[pP + 2]['move'])
                row['quiet'] = not boards[pP + 1].is_capture(o)
                prevent = [m for m in bP.pseudo_legal_moves if not allows_inescapable(bP, m, side)]
                row['prevent_exists'] = bool(prevent)
                xP = bP.copy(stack=False); xP.push(mP)
                row['d2_flags_played'] = cpp_search(xP, not side, 2) >= KING
                if prevent:
                    ok = []
                    for m in prevent:
                        x = bP.copy(stack=False); x.push(m)
                        ok.append(cpp_search(x, not side, 2) < KING)
                    row['d2_passes_a_preventer'] = any(ok)
                row['n_prevent'] = len(prevent)
            rows.append(row)
    print(f'(1) {len(rows)} king losses')
    for k in ('inescapable', 'escapable', 'walked into'):
        R = [r for r in rows if r['kind'] == k]
        print(f'  {k:12s} {len(R):3d}')
    I = [r for r in rows if r['kind'] == 'inescapable' and 'quiet' in r]
    print(f"  inescapable: checking move quiet {sum(r['quiet'] for r in I)}/{len(I)}; at our move before, a move preventing every "
          f"inescapable check existed {sum(r['prevent_exists'] for r in I)}/{len(I)}")
    print(f"    2-ply opponent search on the true board flags our played move {sum(r['d2_flags_played'] for r in I)}/{len(I)}; "
          f"passes some preventing move {sum(r.get('d2_passes_a_preventer', False) for r in I)}/{sum(r['prevent_exists'] for r in I)}")
    print(f"    early (<= 34 plies): {sum(r['plies'] <= 34 for r in I)} inescapable of {sum(r['plies'] <= 34 for r in rows)} early losses")
    json.dump(rows, open(ROOT / 'reports/games3/quiet_check_check.json', 'w'), indent=1)

    # (2) cost
    import random
    random.seed(0)
    pos = []
    for f in sorted((ROOT / 'reports/games3').glob('*__*__*.json'))[:40]:
        g = json.loads(f.read_text()); fr = g['frames']; tb = FowBoard()
        for p in range(1, len(fr)):
            tb.push(chess.Move.from_uci(fr[p]['move']))
            if p % 7 == 0 and 16 <= p <= 120:
                pos.append(tb.copy(stack=False))
    pos = random.sample(pos, 60)
    for depth in (0, 1, 2):
        t0 = time.perf_counter(); n = 0
        for b in pos:
            me = b.turn
            for m in list(b.pseudo_legal_moves):
                x = b.copy(stack=False); x.push(m); cpp_search(x, not me, depth); n += 1
        dt = time.perf_counter() - t0
        print(f'(2) leaf depth {depth}: {dt / n * 1e3:.3f} ms per (board, move); 256 boards x 35 moves = {dt / n * 256 * 35:.1f} s per decision')


if __name__ == '__main__':
    main()
