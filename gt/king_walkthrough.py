#!/usr/bin/env python3
"""Walk through the candidate's last moves in every game it lost by king capture.

Per own move (last N before the end): the move (SAN), whether our king was already
attacked before it, the true attackers of our king after it (piece, square, and
whether we could see that square), the true-board net, and the bot's own view from
its log: its top choices with (CVaR, mean, danger = share of its boards where the
move loses >= 2 pawns or the king), and how it rated the moves that were really
king-safe. Then the opponent's reply.

    .venv/bin/python gt/king_walkthrough.py reports/games1 --candidate lean_q20_r512 --last 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def walk(path, cand, last):
    import chess
    from referee import FowBoard
    from value.loss_anatomy import net_of
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand
    key = 'white' if side else 'black'
    opp_name = g['black_name'] if side else g['white_name']
    log = Path(path).parent / 'logs' / f"{Path(path).stem}-{key}.log"
    views = [json.loads(l.split('[lean-json] ', 1)[1]) for l in open(log) if '[lean-json] ' in l]
    fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
    print(f"\n=== {Path(path).stem}: lean is {key} vs {opp_name}; {g['reason']} after {len(fr) - 1} plies")
    for k, p in enumerate(own):
        if k < len(own) - last:
            continue
        b = boards[p]
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        san = b.san(mv)
        ksq = b.king(side)
        before = [(chess.square_name(s), b.piece_at(s).symbol()) for s in b.attackers(not side, ksq)] if ksq is not None else []
        x = b.copy(stack=False); x.push(mv)
        k2 = x.king(side)
        seen_after = fr[p + 1][key]
        att = [(chess.square_name(s), x.piece_at(s).symbol(), 'seen' if seen_after[s] != '?' else 'HIDDEN')
               for s in x.attackers(not side, k2)] if k2 is not None else []
        net = net_of(b, mv, side)[0]
        view = views[k] if k < len(views) and views[k]['move'] == mv.uci() else None
        line = f"  move {p // 2 + 1:3d} {san:7s} net {net:+3.0f} | king {chess.square_name(ksq) if ksq is not None else '-'}"
        if before:
            line += f" ATTACKED BEFORE by {before}"
        line += f" | after: attackers {att if att else 'none'}"
        print(line)
        if view:
            tab = view['table']
            top = sorted(tab.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))[:3]
            safe = []
            for m in b.pseudo_legal_moves:
                y = b.copy(stack=False); y.push(m)
                kk = y.king(side)
                if kk is not None and not y.is_attacked_by(not side, kk):
                    safe.append(m.uci())
            played = tab.get(mv.uci())
            print(f"      bot: states {view['S']}, played (cvar {played[0]:.3f}, mean {played[1]:.3f}, danger {played[2]:.0%}); "
                  f"top: " + ', '.join(f"{u} ({v[0]:.3f}/{v[1]:.3f}/{v[2]:.0%})" for u, v in top))
            if att:
                rs = sorted(((u, tab[u]) for u in safe if u in tab), key=lambda kv: (-kv[1][0], -kv[1][1]))[:3]
                print(f"      really king-safe moves: {len(safe)} of {len(tab)}; the bot's best of them: "
                      + ', '.join(f"{u} ({v[0]:.3f}/{v[1]:.3f}/{v[2]:.0%})" for u, v in rs))
        if p + 2 < len(fr):
            rmv = chess.Move.from_uci(fr[p + 2]['move'])
            rs = x.san(rmv)
            vis = 'seen' if fr[p + 2][key][rmv.to_square] != '?' else 'unseen'
            print(f"      reply {rs} ({vis} landing square)")
    end = boards[-1]
    if end.king(side) is not None:
        att = [(chess.square_name(s), end.piece_at(s).symbol()) for s in end.attackers(not side, end.king(side))]
        print(f"  END: our king on {chess.square_name(end.king(side))} capturable by {att}; material "
              f"{sum((1 if pc.color == side else -1) * {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[pc.piece_type] for pc in end.piece_map().values()):+d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir'); ap.add_argument('--candidate', required=True); ap.add_argument('--last', type=int, default=8)
    args = ap.parse_args()
    G = json.load(open(Path(args.dir) / 'analysis.json'))
    for g in G:
        if g['score'] == 0 and 'King' in g['reason']:
            walk(Path(args.dir) / g['file'], args.candidate, args.last)


if __name__ == '__main__':
    main()
