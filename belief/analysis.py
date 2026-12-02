"""Report analyses of a trained belief model on the held-out test split.

  1. Belief decay: for squares where an enemy piece was last seen (or a capture
     mark was left), how often it is still there vs plies since the sighting,
     and the probability the model gives it. Exact ages are recomputed from the
     replays (the model itself only gets the age buckets).
  2. Uncertainty vs error: the model's per-square entropy against its actual
     cross-entropy, by game ply and by entropy decile (equal when calibrated).
  3. Localisation: rank of each hidden piece's true square among the hidden
     squares by the model's probability for that piece type (top-1/3/5), and
     the king's probability mass within one square of the truth.
  4. Board realism: whole-board statistics of sampled boards vs the true boards
     (king placement, king capturable, pawn structure, clustering), per T.
  5. By opponent team: one-step bits and accuracy per held-out test team.

All one-step quantities use the model with every unseen square masked (t = 1).

    .venv/bin/python -m belief.analysis --run runs/arena30k_capmark_s0 --onnx belief/B_capmark.onnx
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from belief.dataset import load_shards
from belief.eval import load_checkpoint
from belief.features import ENEMY0, OWN0, ViewTracker, canonical_cur, view_from_arrays
from belief.model import MASK, VIS

LN2 = math.log(2)
PIECES = ['pawn', 'knight', 'bishop', 'rook', 'queen', 'king']
AGE_BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 10), (11, 15), (16, 20), (21, 30), (31, 40), (41, 60), (61, 400)]
INK, MUTED, BLUE, GRID = '#0b0b0b', '#52514e', '#2a78d6', '#e6e5e0'


# ---------------------------------------------------------------- exact ages
def _game_ages(args):
    """Exact plies since each square was last visible, for every (viewer, t) row of one game,
    in dataset row order (White's frames, then Black's). 999 = never seen."""
    path, capture_marks = args
    frames = json.load(gzip.open(path))['frames']
    out = []
    for white in (True, False):
        tr = ViewTracker(white, capture_marks=capture_marks)
        for t, f in enumerate(frames):
            if t > 0 and (t % 2 == 1) == white:
                tr.own_move(f['move'])
            tr.observe(f['white' if white else 'black'])
            out.append((np.where(tr.last_seen >= 0, tr.t - tr.last_seen, 999).astype(np.int16), tr.cur.copy()))
    return out


def exact_ages(d, meta, raw_dir: Path, capture_marks: bool, workers: int = 8) -> np.ndarray:
    order = list(dict.fromkeys(d['game'].tolist()))           # game indices in row order
    paths = [(str(raw_dir / f"{meta['games'][g]['id']}.json.gz"), capture_marks) for g in order]
    ages, curs = [], []
    with ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(_game_ages, paths, chunksize=8):
            ages += [a for a, _ in rows]
            curs += [c for _, c in rows]
    ages, curs = np.stack(ages), np.stack(curs)
    assert ages.shape == d['cur'].shape and np.array_equal(curs, d['cur']), 'replay rows do not line up with shards'
    return ages


# ---------------------------------------------------------------- one-step pass
@torch.no_grad()
def one_step(model, d, device, batch=4096, rank_rows=None):
    """Per hidden square: log p(true), entropy, p(last-seen type), p(empty); plus piece-localisation ranks."""
    N = len(d['t'])
    hid = d['cur'] == 0
    out = {k: np.zeros(d['cur'].shape, np.float32) for k in ('nll', 'ent', 'p_last', 'p_empty', 'correct')}
    ranks = {k: [] for k in range(1, 7)}
    king_near = []
    rank_mask = np.zeros(N, bool)
    if rank_rows is not None:
        rank_mask[rank_rows] = True
    sq = torch.arange(64, device=device)
    cheb = torch.maximum((sq[:, None] % 8 - sq[None] % 8).abs(), (sq[:, None] // 8 - sq[None] // 8).abs())
    for s in range(0, N, batch):
        b = {k: torch.from_numpy(d[k][s:s + batch].astype(np.int64)).to(device)
             for k in ('cur', 'last', 'age', 'inv', 'ply', 'to_move', 'tgt')}
        xt = torch.where(b['cur'] == 0, MASK, VIS)
        with torch.autocast('cuda', torch.bfloat16, enabled=device == 'cuda'):
            logits = model(b['cur'], b['last'], b['age'], xt, b['inv'], b['ply'], b['to_move'])
        lp = torch.log_softmax(logits.float(), -1)
        p = lp.exp()
        tgt = b['tgt'].clamp(min=0)
        out['nll'][s:s + batch] = (-lp.gather(-1, tgt[..., None])[..., 0] / LN2).cpu().numpy()
        out['ent'][s:s + batch] = (-(p * lp).sum(-1) / LN2).cpu().numpy()
        lt = torch.where((b['last'] >= 2) & (b['last'] <= 7), b['last'] - 1, 0)
        out['p_last'][s:s + batch] = p.gather(-1, lt[..., None])[..., 0].cpu().numpy()
        out['p_empty'][s:s + batch] = p[..., 0].cpu().numpy()
        out['correct'][s:s + batch] = (lp.argmax(-1) == tgt).float().cpu().numpy()
        rm = torch.from_numpy(rank_mask[s:s + batch]).to(device)
        if rm.any():
            h = (b['cur'][rm] == 0)
            pr, tg = p[rm], b['tgt'][rm]
            for k in range(1, 7):
                pk = torch.where(h, pr[..., k], torch.tensor(-1.0, device=device))     # [n, 64]
                rows, cols = torch.nonzero((tg == k) & h, as_tuple=True)
                if len(rows):
                    r = (pk[rows] > pk[rows, cols][:, None]).sum(1) + 1                 # 1 = top guess
                    ranks[k].append(r.cpu().numpy())
                    if k == 6:
                        near = (cheb[cols] <= 1) & h[rows]
                        king_near.append(((pk[rows].clamp(min=0) * near).sum(1) / pk[rows].clamp(min=0).sum(1)).cpu().numpy())
    for k in out:
        out[k][~hid] = np.nan
    return out, {k: np.concatenate(v) for k, v in ranks.items() if v}, np.concatenate(king_near) if king_near else None


# ---------------------------------------------------------------- board realism
def _board_stats(full: np.ndarray, viewer_to_move: bool) -> dict:
    """full: canonical codes [64] (0 empty, 2-7 own, 8-13 enemy) -> whole-board statistics of the ENEMY side."""
    import chess
    ek = np.flatnonzero(full == ENEMY0 + 5)
    ek = int(ek[0]) if len(ek) else None
    ep = np.flatnonzero(full == ENEMY0)
    files = ep % 8
    counts = np.bincount(files, minlength=8)
    isolated = sum(c for f, c in enumerate(counts) if c and (f == 0 or counts[f - 1] == 0) and (f == 7 or counts[f + 1] == 0))
    others = np.flatnonzero((full >= ENEMY0 + 1) & (full <= ENEMY0 + 4))
    st = {'king_rank': None if ek is None else 7 - ek // 8,                  # 0 = enemy back rank
          'king_file': None if ek is None else ek % 8,
          'king_castled_zone': None if ek is None else int(ek // 8 == 7 and ek % 8 in (0, 1, 2, 6, 7)),
          'doubled_pawns': int((counts[counts > 1] - 1).sum()),
          'isolated_pawns': int(isolated),
          'pawn_advance': float(np.mean(7 - ep // 8)) if len(ep) else None,
          'piece_king_dist': None if ek is None or not len(others) else
          float(np.mean(np.maximum(abs(others % 8 - ek % 8), abs(others // 8 - ek // 8))))}
    # king safety in chess terms, canonical: own = White
    board = chess.Board(None)
    for s in range(64):
        c = int(full[s])
        if OWN0 <= c < ENEMY0:
            board.set_piece_at(s, chess.Piece(c - OWN0 + 1, chess.WHITE))
        elif c >= ENEMY0:
            board.set_piece_at(s, chess.Piece(c - ENEMY0 + 1, chess.BLACK))
    if ek is not None:
        st['enemy_king_capturable'] = int(viewer_to_move and board.is_attacked_by(chess.WHITE, ek))
    own_k = board.king(chess.WHITE)
    if own_k is not None:
        st['own_king_attacked'] = int(board.is_attacked_by(chess.BLACK, own_k))
    return st


def realism(onnx: str, d, n: int, J: int, Ts, seed: int) -> dict:
    from belief.sampler import DiffusionBelief
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(np.flatnonzero(d['promo'] == 0), n, replace=False))
    views = [view_from_arrays(d['cur'][i], d['last'][i], d['age'][i], d['inv'][i], d['ply'][i], d['to_move'][i],
                              d['viewer'][i] == 0, d['t'][i]) for i in idx]
    def full_from(i, values):
        full = d['cur'][i].astype(np.int64).copy()
        h = full == 0
        full[h] = np.where(values[h] > 0, values[h] - 1 + ENEMY0, 0)
        full[full == 1] = 0
        return full
    true = [_board_stats(full_from(i, np.maximum(d['tgt'][i], 0)), bool(d['to_move'][i])) for i in idx]
    out = {'n_views': n, 'J': J, 'truth': _summarise(true), 'samples': {}}
    bel = DiffusionBelief(onnx, threads=8)
    for T in Ts:
        stats = []
        r = np.random.default_rng(seed + T)
        for s in range(0, n, 128):
            _, info = bel.sample_with_info(views[s:s + 128], J, T, r)
            vals = info['values'].reshape(-1, J, 64)
            for k, i in enumerate(idx[s:s + 128]):
                stats += [_board_stats(full_from(i, vals[k, j]), bool(d['to_move'][i])) for j in range(J)]
        out['samples'][T] = _summarise(stats, true_rows=true, J=J)
    return out


def _summarise(rows, true_rows=None, J=1):
    keys = sorted({k for r in rows for k in r})
    res = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)
        res[k] = {'mean': float(v.mean()) if len(v) else None}
        if k in ('king_rank', 'king_file') and len(v):
            res[k]['dist'] = (np.bincount(v.astype(int), minlength=8) / len(v)).tolist()
    if true_rows is not None:
        for k in ('king_rank', 'king_file'):
            t = np.array([r[k] for r in true_rows if r.get(k) is not None], int)
            pt = np.bincount(t, minlength=8) / len(t)
            res[k]['tv_to_truth'] = float(0.5 * np.abs(np.array(res[k]['dist']) - pt).sum())
    return res


# ---------------------------------------------------------------- plots
def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#c9c8c2')
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_decay(dec, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [k for k in list(range(1, 7)) + ['x'] if dec.get(k)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharey=True)
    axes = axes.ravel()
    for ax, k in zip(axes, panels):
        rows = dec[k]
        x = [r['age_mid'] for r in rows]
        ax.plot(x, [r['actual'] for r in rows], color=INK, lw=2, marker='o', ms=4, label='actually still there')
        ax.plot(x, [r['model'] for r in rows], color=BLUE, lw=2, marker='s', ms=4, ls='--', label='model probability')
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 20, 50], ['1', '2', '5', '10', '20', '50'])
        ax.set_ylim(0, 1.02)
        title = f'{PIECES[k - 1]} last seen there' if k != 'x' else 'your piece captured there (×)'
        ax.set_title(title, fontsize=10, color=INK)
        _style(ax)
    for ax in axes[len(panels):]:
        ax.axis('off')
    axes[0].set_ylabel('share of squares', color=MUTED)
    axes[4].set_ylabel('share of squares', color=MUTED)
    for ax in axes[4:4 + 3]:
        ax.set_xlabel('plies since last seen (log scale)', color=MUTED, fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.suptitle('How beliefs fade: is the piece still where it was last seen? (held-out test teams; '
                 '× panel: any enemy piece)', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_uncertainty(unc, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = [r['ply_mid'] for r in unc['by_ply']]
    a.plot(x, [r['entropy'] for r in unc['by_ply']], color=BLUE, lw=2, ls='--', label="model's uncertainty (entropy)")
    a.plot(x, [r['nll'] for r in unc['by_ply']], color=INK, lw=2, label='actual error (cross-entropy)')
    a.set_xlabel('game ply', color=MUTED)
    a.set_ylabel('bits per hidden square', color=MUTED)
    a.set_title('Over the game', fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8.5)
    _style(a)
    e = [r['entropy'] for r in unc['by_decile']]
    b.plot([0, max(e) * 1.05], [0, max(e) * 1.05], color='#c9c8c2', lw=1)
    b.plot(e, [r['nll'] for r in unc['by_decile']], color=INK, lw=2, marker='o', ms=4)
    b.set_xlabel("model's uncertainty (entropy, bits), by decile", color=MUTED)
    b.set_ylabel('actual error (cross-entropy, bits)', color=MUTED)
    b.set_title('Square by square: on the diagonal = knows when it is unsure', fontsize=10, color=INK)
    _style(b)
    fig.suptitle('Does the model know when it is unsure? (one-step marginals, held-out test teams)', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- main
def bootstrap_ci(values_by_game: dict, n_boot=1000, seed=0):
    keys = list(values_by_game)
    nll = np.array([values_by_game[k][0] for k in keys])
    cnt = np.array([values_by_game[k][1] for k in keys])
    rng = np.random.default_rng(seed)
    b = rng.integers(0, len(keys), (n_boot, len(keys)))
    est = nll[b].sum(1) / cnt[b].sum(1)
    return float(nll.sum() / cnt.sum()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--data', type=Path, default=None)
    ap.add_argument('--raw', type=Path, default=Path('data/raw/games'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', type=Path, default=Path('belief/results/analysis'))
    ap.add_argument('--realism-n', type=int, default=1000)
    ap.add_argument('--rank-n', type=int, default=200_000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ckpt = load_checkpoint(args.run / 'best.pt', device)
    data_dir = args.data or Path(ckpt['train_config']['data'])
    meta = json.loads((data_dir / 'meta.json').read_text())
    d = load_shards(data_dir, args.split)
    hid = d['cur'] == 0
    print(f'{len(d["t"]):,} {args.split} positions from {len(set(d["game"].tolist()))} games')

    ages = exact_ages(d, meta, args.raw, bool(meta.get('capture_marks')))
    rank_rows = np.random.default_rng(1).choice(len(d['t']), min(args.rank_n, len(d['t'])), replace=False)
    o, ranks, king_near = one_step(model, d, device, rank_rows=rank_rows)
    report = {'run': str(args.run), 'data': str(data_dir), 'split': args.split}

    # 1. decay
    tgt = d['tgt'].astype(np.int64)
    dec = {}
    for k in list(range(1, 7)) + ['x']:
        sel = hid & ((d['last'] == k + 1) if k != 'x' else (d['last'] == 8))
        rows = []
        for lo, hi in AGE_BINS:
            m = sel & (ages >= lo) & (ages <= hi)
            if m.sum() < 200:
                continue
            if k == 'x':
                actual, model_p = np.mean(tgt[m] > 0), np.mean(1 - o['p_empty'][m])
            else:
                actual, model_p = np.mean(tgt[m] == k), np.mean(o['p_last'][m])
            rows.append({'age_lo': lo, 'age_hi': hi, 'age_mid': math.sqrt(lo * min(hi, 100)), 'n': int(m.sum()),
                         'actual': float(actual), 'model': float(model_p)})
        dec[k] = rows
    report['decay'] = {str(k): v for k, v in dec.items()}
    plot_decay(dec, args.out / 'belief_decay.png')

    # 2. uncertainty vs error
    t_rows = np.broadcast_to(d['t'][:, None], hid.shape)
    by_ply = []
    for lo in range(0, 120, 10):
        m = hid & (t_rows >= lo) & (t_rows < lo + 10)
        if m.sum() > 1000:
            by_ply.append({'ply_mid': lo + 5, 'entropy': float(o['ent'][m].mean()), 'nll': float(o['nll'][m].mean()),
                           'n': int(m.sum())})
    ent, nll = o['ent'][hid], o['nll'][hid]
    qs = np.quantile(ent, np.linspace(0, 1, 11))
    by_dec = []
    for a, b in zip(qs[:-1], qs[1:]):
        m = (ent >= a) & (ent <= b)
        by_dec.append({'entropy': float(ent[m].mean()), 'nll': float(nll[m].mean()), 'n': int(m.sum())})
    report['uncertainty'] = {'by_ply': by_ply, 'by_decile': by_dec,
                             'overall_entropy': float(ent.mean()), 'overall_nll': float(nll.mean())}
    plot_uncertainty(report['uncertainty'], args.out / 'uncertainty_vs_error.png')

    # 3. localisation
    report['localisation'] = {PIECES[k - 1]: {'n': int(len(r)), 'top1': float((r <= 1).mean()), 'top3': float((r <= 3).mean()),
                                              'top5': float((r <= 5).mean()), 'median_rank': float(np.median(r))}
                              for k, r in ranks.items()}
    if king_near is not None:
        report['localisation']['king']['mass_within_1_square'] = float(np.mean(king_near))

    # 5. by opponent team (one-step bits per hidden square, CI over games)
    opp = np.where(d['viewer'] == 0, d['team_black'], d['team_white'])
    names = {}
    for g in meta['games']:
        names[g['white_team']], names[g['black_team']] = g.get('white_name', g['white_team']), g.get('black_name', g['black_team'])
    teams = meta['teams']
    test_teams = set(meta['split_info'].get(f'{args.split}_teams', []))
    per_team = []
    nll_pos = np.nansum(o['nll'], 1)
    cor_pos = np.nansum(o['correct'], 1)
    hcount = hid.sum(1)
    for ti in np.unique(opp):
        tid = teams[ti]
        if test_teams and tid not in test_teams:
            continue
        m = opp == ti
        by_game = {}
        for g, a, c in zip(d['game'][m], nll_pos[m], hcount[m]):
            x = by_game.setdefault(int(g), [0.0, 0])
            x[0] += a
            x[1] += c
        bits, lo, hi = bootstrap_ci(by_game)
        per_team.append({'team': names.get(tid, tid), 'positions': int(m.sum()), 'games': len(by_game),
                         'onestep_bits': bits, 'ci95': [lo, hi], 'accuracy': float(cor_pos[m].sum() / hcount[m].sum())})
    report['by_opponent_team'] = sorted(per_team, key=lambda r: r['onestep_bits'])

    # 4. realism
    report['realism'] = realism(args.onnx, d, args.realism_n, 8, (1, 2, 4), seed=0)

    (args.out / 'analysis.json').write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: report[k] for k in ('localisation', 'by_opponent_team')}, indent=1, default=float))
    print(json.dumps(report['realism'], indent=1, default=float)[:4000])
    print(json.dumps(report['uncertainty'], indent=1)[:1500])


if __name__ == '__main__':
    main()
