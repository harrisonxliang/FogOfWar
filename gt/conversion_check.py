#!/usr/bin/env python3
"""Why does the lean bot fail to win from big material leads?

Games where our material lead reached >= 5 (pawn units) but the game was not won,
vs games won after such a lead. Per game, from the moment the lead first reached 5:
  outcome, reason, plies from lead to end, final material
  our captures / pawn moves / checks per 10 moves after the lead
  repetition: share of our moves after the lead that repeat an earlier position
  forced wins missed (true board): decisions where some move gave a check the
    opponent could not escape (king capture next move) but the bot played another move
  saturation (bot log): mean over decisions of the gap in expected win probability
    between the bot's best and 5th best move; near 0 = it sees every move as equally
    winning, so nothing pushes it to make progress

    .venv/bin/python gt/conversion_check.py reports/games1 reports/games3 reports/games4_onepass reports/games4_staged
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import chess  # noqa: E402

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def forced_win_moves(b, side):
    out = []
    for m in b.pseudo_legal_moves:
        x = b.copy(stack=False); x.push(m)
        k = x.king(not side)
        if k is None:
            return [m]
        if not x.is_attacked_by(side, k):
            continue
        esc = False
        for o in x.pseudo_legal_moves:
            y = x.copy(stack=False); y.push(o)
            kk = y.king(not side)
            if kk is not None and not y.is_attacked_by(side, kk):
                esc = True; break
        if not esc:
            out.append(m)
    return out


def analyse(path):
    from referee import FowBoard
    g = json.loads(Path(path).read_text())
    cand = g['white_name'] if g['white_name'].startswith('lean') else g['black_name']
    side = g['white_name'] == cand
    res = g['result']; score = 0.5 if res == '1/2-1/2' else float((res == '1-0') == side)
    fr = g['frames']; tb = FowBoard(); mat = []; seen = {}; rows = []
    log = Path(path).parent / 'logs' / f"{Path(path).stem}-{'white' if side else 'black'}.log"
    views = [json.loads(l.split('[lean-json] ', 1)[1]) for l in open(log) if '[lean-json] ' in l] if log.exists() else []
    lead_at = None; k = 0
    for p in range(1, len(fr)):
        m = chess.Move.from_uci(fr[p]['move'])
        if tb.turn == side:
            if lead_at is not None:
                key = tb.board_fen() + str(tb.turn)
                fw = forced_win_moves(tb, side)
                x = tb.copy(stack=False); x.push(m)
                kk = x.king(not side)
                gave_check = bool(kk is not None and x.is_attacked_by(side, kk))
                sat = None
                if k < len(views) and views[k]['move'] == m.uci():
                    means = sorted((v[1] for v in views[k]['table'].values()), reverse=True)
                    if len(means) >= 5:
                        sat = means[0] - means[4]
                rows.append({'cap': tb.is_capture(m), 'pawn': tb.piece_type_at(m.from_square) == chess.PAWN,
                             'check': gave_check, 'rep': seen.get(key, 0) > 0, 'fw': bool(fw), 'fw_played': m in fw, 'sat': sat,
                             'best_mean': means[0] if sat is not None else None})
                seen[key] = seen.get(key, 0) + 1
            k += 1
        tb.push(m)
        mat.append(sum((VAL[pc.piece_type] if pc.color == side else -VAL[pc.piece_type]) for pc in tb.piece_map().values()))
        if lead_at is None and mat[-1] >= 5:
            lead_at = p
    if lead_at is None:
        return None
    n = max(1, len(rows))
    sats = [r['sat'] for r in rows if r['sat'] is not None]
    return {'file': Path(path).name, 'score': score, 'reason': g['reason'], 'plies_after': len(fr) - 1 - lead_at,
            'final': mat[-1], 'max': max(mat), 'cap10': 10 * sum(r['cap'] for r in rows) / n,
            'pawn10': 10 * sum(r['pawn'] for r in rows) / n, 'check10': 10 * sum(r['check'] for r in rows) / n,
            'rep': sum(r['rep'] for r in rows) / n, 'fw_chances': sum(r['fw'] for r in rows),
            'fw_missed': sum(r['fw'] and not r['fw_played'] for r in rows), 'sat': float(np.mean(sats)) if sats else None,
            'best_mean': float(np.mean([r['best_mean'] for r in rows if r['best_mean'] is not None])) if sats else None}


def main():
    A = []
    for d in sys.argv[1:]:
        for f in sorted(Path(d).glob('*__*__*.json')):
            if 'random' in f.name or 'baseline' in f.name:
                continue
            r = analyse(f)
            if r:
                r['set'] = Path(d).name; A.append(r)
    for lab, S in (('NOT WON after a lead >= 5', [r for r in A if r['score'] < 1]), ('WON after a lead >= 5', [r for r in A if r['score'] == 1])):
        print(f'== {lab}: {len(S)} games')
        if not S:
            continue
        reasons = {}
        for r in S:
            reasons[r['reason']] = reasons.get(r['reason'], 0) + 1
        print('   outcomes:', reasons)
        f = lambda k: np.mean([r[k] for r in S if r[k] is not None])  # noqa: E731
        print(f"   plies after lead {f('plies_after'):.0f}   final material {f('final'):+.1f} (max {f('max'):+.1f})")
        print(f"   per 10 moves after lead: captures {f('cap10'):.2f}, pawn moves {f('pawn10'):.2f}, checks {f('check10'):.2f};  repeated positions {f('rep'):.0%} of moves")
        print(f"   forced-win chances (true board) {sum(r['fw_chances'] for r in S)}, missed {sum(r['fw_missed'] for r in S)}")
        print(f"   bot's view: best move's expected win prob {f('best_mean'):.3f}; gap best - 5th best {f('sat'):.4f}")
    print('\n   not-won games:')
    for r in A:
        if r['score'] < 1:
            print(f"   {r['set']:15s} {r['file'][:34]:34s} {r['reason'][:22]:22s} score {r['score']}  max {r['max']:+d} final {r['final']:+d}  "
                  f"plies after {r['plies_after']:3d}  rep {r['rep']:.0%}  pawn10 {r['pawn10']:.1f}  fw missed {r['fw_missed']}/{r['fw_chances']}  "
                  f"best {r['best_mean'] if r['best_mean'] is None else round(r['best_mean'], 3)}  gap {r['sat'] if r['sat'] is None else round(r['sat'], 4)}")


if __name__ == '__main__':
    main()
