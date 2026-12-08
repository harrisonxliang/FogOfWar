"""Where do the points go? Mistake budget, top teams vs us, priced in game points.

Per decision of the measured team (true board, its own turn):
  net(move)     captured material - opponent's best capture gain afterwards
                (C++ FoW quiescence, pawns); best = max over legal moves
  avoidable loss  chosen net <= -2 while some move had net > -2
  missed gain     some move had net >= +2, chosen net > -2 but >= 2 pawns below best
  cost (pawns)    best net - chosen net
Pricing: a logistic model of the game's score on material balance and rating gap,
fitted per phase on all positions here; an error's price is the drop in modelled
expected score from (balance + best net) to (balance + chosen net).
Conversion: score in games where the team got >= 3 pawns ahead (behind) after
move 10, vs the model's expectation at that moment.

    .venv/bin/python -m value.gap_breakdown            # compute + analyse
    .venv/bin/python -m value.gap_breakdown --analyse  # reuse data/gap_rows.json
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from value.diag_teams import GROUPS, US, VAL  # noqa: E402

OUT = ROOT / 'data/gap_rows.json'
PHASES = ((1, 10), (11, 20), (21, 30), (31, 40), (41, 999))


def material(fb, me):
    s = 0.0
    for pc in fb.piece_map().values():
        if pc.piece_type != 6:
            s += VAL[pc.piece_type] if pc.color == me else -VAL[pc.piece_type]
    return s


def game_job(args):
    path, team, rating = args
    import chess
    from referee import FowBoard, fow_moves
    from bot.cpp_search import cpp_search, cpp_eval
    d = json.load(gzip.open(path))
    me = d['white'] == team
    opp_id = d['blackPlayerId'] if me else d['whitePlayerId']
    own_id = d['whitePlayerId'] if me else d['blackPlayerId']
    res = {'1-0': 1.0, '0-1': 0.0}.get(d['result'], 0.5)
    score = res if me else 1.0 - res
    fr = d['frames']
    fb = FowBoard()
    rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        chosen, best = None, -99.0
        for m in fow_moves(fb):
            v = fb.piece_at(m.to_square)
            cap = VAL[v.piece_type] if v is not None and v.color != me else 0.0
            x = fb.copy(stack=False)
            x.push(m)
            q = cpp_search(x, not me, 0)
            gain = 15.0 if q >= 50_000 else max(0.0, (q - cpp_eval(x, not me, False)) / 100.0)
            net = cap - gain
            best = max(best, net)
            if m.uci() == played:
                chosen = net
        if chosen is None:
            continue
        rows.append((p // 2 + 1, material(fb, me), best, chosen))
    return {'team': team, 'game': d['id'], 'score': score, 'gap': rating.get(own_id, 1700.0) - rating.get(opp_id, 1700.0),
            'opp': rating.get(opp_id, 1700.0), 'rows': rows}


def fit_logistic(X, y, iters=50, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def phase_of(mv):
    return next(i for i, (lo, hi) in enumerate(PHASES) if lo <= mv <= hi)


def analyse(games):
    group_of = {t: g for g, ts in GROUPS.items() for t in ts}
    # pricing model per phase: score ~ sigmoid(a + b*clip(material) + c*gap/400)
    feats = collections.defaultdict(list)
    for G in games:
        for mv, mat, best, chosen in G['rows']:
            feats[phase_of(mv)].append((np.clip(mat, -15, 15), G['gap'] / 400, G['score']))
    W = {}
    for ph, v in feats.items():
        a = np.array(v)
        W[ph] = fit_logistic(np.c_[np.ones(len(a)), a[:, 0], a[:, 1]], a[:, 2])
    print('pricing model, per pawn of material at even balance (score points):',
          ', '.join(f'moves {PHASES[ph][0]}-{PHASES[ph][1] if PHASES[ph][1] < 999 else "+"}: {W[ph][1] / 4:.3f}' for ph in sorted(W)))

    def es(ph, mat, gap):
        w = W[ph]
        return 1 / (1 + np.exp(-(w[0] + w[1] * np.clip(mat, -15, 15) + w[2] * gap / 400)))

    stats = collections.defaultdict(lambda: collections.defaultdict(float))
    per_game = collections.defaultdict(list)
    conv = collections.defaultdict(lambda: {'ahead': [], 'behind': []})
    for G in games:
        g = group_of[G['team']]
        S = stats[g]
        S['games'] += 1
        S['moves'] += len(G['rows'])
        S['score'] += G['score']
        S['opp'] += G['opp']
        lost = collections.defaultdict(float)
        ahead_done = behind_done = False
        for mv, mat, best, chosen in G['rows']:
            ph = phase_of(mv)
            price = max(0.0, es(ph, mat + best, G['gap']) - es(ph, mat + chosen, G['gap']))
            if chosen <= -2 and best > -2:
                kind = 'avoidable loss'
            elif best >= 2 and chosen <= best - 2:
                kind = 'missed gain'
            elif best - chosen >= 1:
                kind = 'small (1-2 pawn) slips'
            else:
                kind = None
            S['opp_gain_avail'] += best >= 2
            S['opp_gain_missed'] += best >= 2 and chosen <= best - 2 and chosen > -2
            S['opp_safe_avail'] += best > -2
            S['opp_safe_missed'] += best > -2 and chosen <= -2
            if kind:
                S[f'n {kind}'] += 1
                S[f'pawns {kind}'] += best - chosen
                S[f'pts {kind}'] += price
                lost[kind] += price
                if mv >= 21:
                    S[f'n21 {kind}'] += 1
            if mv > 10 and not ahead_done and mat >= 3:
                conv[g]['ahead'].append((G['score'], es(ph, mat, G['gap']))); ahead_done = True
            if mv > 10 and not behind_done and mat <= -3:
                conv[g]['behind'].append((G['score'], es(ph, mat, G['gap']))); behind_done = True
        per_game[g].append(lost)

    kinds = ('avoidable loss', 'missed gain', 'small (1-2 pawn) slips')
    order = list(GROUPS)
    print(f"\n{'':34s}" + ''.join(f'{g:>18s}' for g in order))
    line = lambda lab, f: print(f'{lab:34s}' + ''.join(f'{f(stats[g], g):>18s}' for g in order))
    line('games', lambda S, g: f"{int(S['games'])}")
    line('mean score (opp. avg rating)', lambda S, g: f"{S['score'] / S['games']:.2f} ({S['opp'] / S['games']:.0f})")
    line('decisions per game', lambda S, g: f"{S['moves'] / S['games']:.1f}")
    for k in kinds:
        print(f'-- {k}')
        line('   per 100 moves', lambda S, g: f"{100 * S[f'n {k}'] / S['moves']:.1f}")
        line('   per game', lambda S, g: f"{S[f'n {k}'] / S['games']:.2f}")
        line('   avg cost (pawns)', lambda S, g: f"{S[f'pawns {k}'] / max(1, S[f'n {k}']):.1f}")
        line('   avg price (score pts)', lambda S, g: f"{S[f'pts {k}'] / max(1, S[f'n {k}']):.3f}")
        line('   score pts lost per game', lambda S, g: f"{S[f'pts {k}'] / S['games']:.3f}")
    line('a +2 gain was available (% moves)', lambda S, g: f"{100 * S['opp_gain_avail'] / S['moves']:.1f}")
    line('... and was missed (% of those)', lambda S, g: f"{100 * S['opp_gain_missed'] / max(1, S['opp_gain_avail']):.1f}")
    line('avoidable loss (% of moves w/ safe)', lambda S, g: f"{100 * S['opp_safe_missed'] / max(1, S['opp_safe_avail']):.1f}")
    print('-- conversion (first time >= 3 pawns ahead / behind after move 10)')
    for side in ('ahead', 'behind'):
        line(f'   {side}: games, actual vs model', lambda S, g: (
            f"{len(conv[g][side])}: {np.mean([a for a, _ in conv[g][side]]):.2f} vs {np.mean([e for _, e in conv[g][side]]):.2f}"
            if conv[g][side] else '-'))

    # budget: us vs top, per game, with game-bootstrap CIs
    rng = np.random.default_rng(0)
    top, us = per_game[order[0]], per_game[US and 'us (v14)']
    print('\nBUDGET: extra score points lost per game by us vs top teams [95% bootstrap CI]')
    total = np.zeros(4000)
    for k in kinds:
        a = np.array([x[k] for x in us]); b = np.array([x[k] for x in top])
        boot = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(4000)])
        total += boot
        print(f'   {k:26s} {a.mean() - b.mean():+.3f}  [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]'
              f'   (us {a.mean():.3f}, top {b.mean():.3f})')
    print(f"   {'sum':26s} {total.mean():+.3f}  [{np.percentile(total, 2.5):+.3f}, {np.percentile(total, 97.5):+.3f}]")


def select_jobs(per_team, opp_lo, opp_hi, us_dir):
    """(path, team, rating) for each group's games vs opponents rated in [opp_lo, opp_hi]; all v14 games for us."""
    lb = json.load(open(ROOT / 'data/lb_2026-12-06.json'))
    players = lb['players'] if isinstance(lb, dict) else lb
    rating = {p['id']: float(p['rating']) for p in players if p.get('rating') is not None}
    jobs, per, seen = [], collections.Counter(), set()
    names = {t for g in GROUPS.values() for t in g}
    for root in (ROOT / 'data/raw_recent', ROOT / 'data/raw_dec7'):
        if not (root / 'index.jsonl').exists():
            continue
        for r in map(json.loads, open(root / 'index.jsonl')):
            f = root / f"games/{r['id']}.json.gz"
            if r['id'] in seen or not f.exists():
                continue
            for me, opp in (('white', 'black'), ('black', 'white')):
                team, o = r[me], rating.get(r[f'{opp}PlayerId'])
                if team not in names or o is None or not (opp_lo <= o <= opp_hi):
                    continue
                if team == US and r.get(f'{me}Version') != 14:
                    continue
                if per[team] < (10 ** 6 if team == US else per_team):
                    jobs.append((str(f), team, rating)); per[team] += 1; seen.add(r['id'])
    for f in sorted(Path(us_dir).glob('*.json.gz')):
        if f.name.split('.')[0] not in seen:
            jobs.append((str(f), US, rating)); seen.add(f.name.split('.')[0])
    print('games:', dict(per), '+ local v14 games')
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-team', type=int, default=40)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--opp-lo', type=float, default=1400)
    ap.add_argument('--opp-hi', type=float, default=1750)
    args = ap.parse_args()
    if not args.analyse:
        jobs = select_jobs(args.per_team, args.opp_lo, args.opp_hi, args.us_dir)
        with Pool(args.jobs) as pool:
            games = pool.map(game_job, jobs, chunksize=1)
        json.dump(games, open(OUT, 'w'))
    analyse(json.load(open(OUT)))


if __name__ == '__main__':
    main()
