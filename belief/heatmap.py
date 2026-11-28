"""Per-piece belief heatmaps for test positions, with the true pieces ringed.

Top row: what the viewer sees, the true board, and P(any enemy piece) per
square. Bottom row: one board per enemy piece type, shaded by the model's
marginal P(that piece on the square) from one pass with every unseen square
masked. Rings mark where the pieces really are; captions give the probability
and rank (among unseen squares) of each true square, and expected vs actual
counts. Boards are drawn from the viewer's side.

Positions are drawn at random from the chosen split and ply range (seeded);
nothing is hand-picked.

    .venv/bin/python -m belief.heatmap --shards data/shards/arena30k --ply 21-60 --n 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from belief.dataset import load_shards
from belief.features import UNSEEN, board_from_canonical, view_from_arrays
from belief.sampler import MASK, VIS, DiffusionBelief, _log_softmax

PIECES = ['P', 'N', 'B', 'R', 'Q', 'K']
NAMES = ['pawn', 'knight', 'bishop', 'rook', 'queen', 'king']
GLYPH = dict(zip('KQRBNPkqrbnp', '♔♕♖♗♘♙♚♛♜♝♞♟'))
RAMP = ['#ffffff', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
INK, MUTED, VISIBLE_BG, HIDDEN_BG = '#1f1f1d', '#6b6b66', '#ecebe7', '#c9c8c2'


def _tint(hex_color: str, w: float) -> tuple:
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(w * rgb + (1 - w))


# age codes 1..5 (1, 2, 3-5, 6+ plies, never): recent sightings in stronger violet tints, never seen = hidden grey
AGE_BG = {1: _tint('#6250d6', 0.42), 2: _tint('#6250d6', 0.30), 3: _tint('#6250d6', 0.19), 4: _tint('#6250d6', 0.09),
          5: HIDDEN_BG}
AGE_ALPHA = {1: 1.0, 2: 0.9, 3: 0.75, 4: 0.55, 5: 1.0}
AGE_LABEL = {1: '1', 2: '2', 3: '3-5', 4: '6+', 5: ''}


def sq_name(sq: int) -> str:
    return 'abcdefgh'[sq % 8] + str(sq // 8 + 1)


def grid_pos(sq: int, white_bottom: bool) -> tuple[int, int]:
    """(row, col) in display coordinates, row 0 at the top."""
    f, r = sq % 8, sq // 8
    return (7 - r, f) if white_bottom else (r, 7 - f)


def frame(ax, white_bottom: bool):
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(7.5, -0.5)
    ax.set_aspect('equal')
    files = 'abcdefgh' if white_bottom else 'hgfedcba'
    ranks = '87654321' if white_bottom else '12345678'
    ax.set_xticks(range(8), list(files), fontsize=7, color=MUTED)
    ax.set_yticks(range(8), list(ranks), fontsize=7, color=MUTED)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_color('#d6d5d0')


def square(ax, sq, wb, color, hatch=None):
    import matplotlib.patches as mp
    r, c = grid_pos(sq, wb)
    ax.add_patch(mp.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor='#ffffff' if hatch is None else '#d6d5d0',
                              lw=0.6, hatch=hatch))


def glyph(ax, sq, wb, ch, alpha=1.0, size=13):
    r, c = grid_pos(sq, wb)
    ax.text(c, r + 0.04, GLYPH[ch], ha='center', va='center', fontsize=size, color=INK, alpha=alpha)


def ring(ax, sq, wb):
    import matplotlib.patches as mp
    r, c = grid_pos(sq, wb)
    ax.add_patch(mp.Circle((c, r), 0.36, fill=False, edgecolor='#ffffff', lw=3.2))   # surface halo
    ax.add_patch(mp.Circle((c, r), 0.36, fill=False, edgecolor='#e8590c', lw=1.8))


def plot_position(belief: DiffusionBelief, view, true_board: str, path: Path, title: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    cmap = LinearSegmentedColormap.from_list('seq_blue', RAMP)
    norm = PowerNorm(0.5, 0, 1)
    wb = view.viewer_is_white
    enemy = 'pnbrqk' if wb else 'PNBRQK'
    p = belief.marginals(view)                                   # [64, 7], original squares
    hidden = np.array([ch == '?' for ch in view.obs])
    n_hidden = int(hidden.sum())

    fig = plt.figure(figsize=(17, 9.4))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.2, 1], hspace=0.85, wspace=0.5)
    top = [fig.add_subplot(gs[0, 3 * i:3 * i + 3]) for i in range(4)]
    bottom = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(6)]

    # 1. model input: the current view
    ax = top[0]
    frame(ax, wb)
    for sq, ch in enumerate(view.obs):
        square(ax, sq, wb, HIDDEN_BG if ch == '?' else '#ffffff')
        if ch not in '?-':
            glyph(ax, sq, wb, ch, size=15)
    ax.set_title(f'Input 1: current view ({n_hidden} hidden)', fontsize=10, color=INK)

    # 2. model input: last-seen contents and age bucket of every square
    ax = top[1]
    frame(ax, wb)
    for csq in range(64):
        sq = csq if wb else csq ^ 56
        a, l = int(view.age[csq]), int(view.last[csq])
        if a == 0:
            square(ax, sq, wb, VISIBLE_BG, hatch='////')
            continue
        square(ax, sq, wb, AGE_BG[a])
        r, c = grid_pos(sq, wb)
        if 2 <= l <= 7:                                          # an enemy piece was last seen here
            glyph(ax, sq, wb, enemy[l - 2], size=15, alpha=AGE_ALPHA[a])
        elif l == 8:                                             # capture mark: enemy piece, type unknown
            ax.text(c, r + 0.02, '×', ha='center', va='center', fontsize=15, color=INK, alpha=AGE_ALPHA[a])
        elif l == 1:                                             # seen with no enemy piece
            ax.text(c, r + 0.02, '·', ha='center', va='center', fontsize=12, color=MUTED)
        ax.text(c + 0.44, r - 0.42, AGE_LABEL[a], ha='right', va='top', fontsize=5.5, color=MUTED)
    ax.set_title('Input 2: last seen on hidden squares', fontsize=10, color=INK)
    legend = ['piece = enemy piece seen here', '·  = seen, no enemy piece (empty or yours)']
    if (view.last == 8).any():
        legend.append('×  = your piece was captured here (capturer type unknown)')
    legend += ['blank grey = never seen', 'corner number = plies since seen']
    ax.set_xlabel('\n'.join(legend), fontsize=7, color=MUTED, labelpad=4, linespacing=1.3)

    # 3. the true board (not a model input)
    ax = top[2]
    frame(ax, wb)
    for sq, ch in enumerate(true_board):
        square(ax, sq, wb, HIDDEN_BG if hidden[sq] else '#ffffff')
        if ch != '-':
            glyph(ax, sq, wb, ch, size=15)
        if hidden[sq] and ch in enemy:
            ring(ax, sq, wb)
    ax.set_title('Truth (hidden enemy pieces ringed)', fontsize=10, color=INK)

    # 4. P(any enemy piece)
    ax = top[3]
    frame(ax, wb)
    occ = 1 - p[:, 0]
    for sq in range(64):
        if hidden[sq]:
            square(ax, sq, wb, cmap(norm(occ[sq])))
            if true_board[sq] in enemy:
                ring(ax, sq, wb)
        else:
            square(ax, sq, wb, VISIBLE_BG, hatch='////')
            if view.obs[sq] != '-':
                glyph(ax, sq, wb, view.obs[sq], alpha=0.35, size=15)
    exp_total = float(occ[hidden].sum())
    act_total = sum(true_board[s] in enemy for s in np.flatnonzero(hidden))
    ax.set_title('Model: P(any enemy piece)', fontsize=10, color=INK)
    ax.set_xlabel(f'expected hidden pieces {exp_total:.1f}, actual {act_total}', fontsize=8.5, color=MUTED, labelpad=4)

    # 4. one board per piece type
    for k, ax in enumerate(bottom):
        frame(ax, wb)
        ch = enemy[k]
        pk = p[:, k + 1]
        true_sq = [s for s in np.flatnonzero(hidden) if true_board[s] == ch]
        order = np.argsort(-np.where(hidden, pk, -1))                 # rank among hidden squares
        rank = {int(s): i + 1 for i, s in enumerate(order[:n_hidden])}
        for sq in range(64):
            if hidden[sq]:
                square(ax, sq, wb, cmap(norm(pk[sq])))
            else:
                square(ax, sq, wb, VISIBLE_BG, hatch='////')
                if view.obs[sq] == ch:
                    glyph(ax, sq, wb, ch, alpha=0.6)
        for s in true_sq:
            ring(ax, s, wb)
        lines = [f'expected {pk[hidden].sum():.1f}, actual {len(true_sq)}']
        if 0 < len(true_sq) <= 2:
            lines += [f'{sq_name(s)}: p={pk[s]:.2f}, rank {rank[int(s)]}/{n_hidden}' for s in true_sq]
        elif len(true_sq) > 2:
            lines.append(f'mean p on true squares {np.mean(pk[true_sq]):.2f}')
        ax.set_title(f'{GLYPH[ch]} {NAMES[k]}', fontsize=10, color=INK)
        ax.set_xlabel('\n'.join(lines), fontsize=7.5, color=MUTED, labelpad=4)

    # model inputs 3-5: remaining enemy pieces, move-number bucket, side to move
    inv = [int(x) for x in view.inv]
    light, dark = (inv[2], inv[3]) if wb else (inv[3], inv[2])   # canonical colours are mirrored for Black
    g = lambda c: GLYPH[c]
    inv_txt = (f'{g(enemy[0])}×{inv[0]}   {g(enemy[1])}×{inv[1]}   {g(enemy[2])}×{light} (light sq)   '
               f'{g(enemy[2])}×{dark} (dark sq)   {g(enemy[3])}×{inv[4]}   {g(enemy[4])}×{inv[5]}   {g(enemy[5])}×{inv[6]}')
    b = int(view.ply)
    fig.text(0.5, 0.435,
             f'Input 3: enemy pieces not yet captured   {inv_txt}          '
             f'Input 4: move bucket {b} (plies {8 * b}-{8 * b + 7})          '
             f'Input 5: {"viewer" if view.to_move else "opponent"} to move',
             ha='center', fontsize=9.5, color=INK,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#f7f6f3', edgecolor='#d6d5d0', lw=0.8))

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.93, 0.11, 0.008, 0.28])
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 0.05, 0.2, 0.5, 1])
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    cb.set_label('model probability (sqrt scale)', fontsize=7.5, color=MUTED)
    fig.text(0.5, 0.015, 'Hatched: visible squares (not predicted). Rings: where the hidden enemy pieces really are. '
             'Rank: position of the true square among hidden squares, by the model\'s probability (1 = top guess).',
             ha='center', fontsize=8, color=MUTED)
    fig.suptitle(title, fontsize=12, color=INK, y=0.985)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def _nll(belief, x, tgt):
    """Mean one-step bits per hidden square, per position."""
    lp = _log_softmax(belief._forward(x).astype(np.float64))
    hid = tgt >= 0
    t = np.maximum(tgt, 0).astype(np.int64)
    nll = -np.take_along_axis(lp, t[..., None], -1)[..., 0] / np.log(2)
    return (nll * hid).sum(1) / hid.sum(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--onnx', default='belief/B.onnx')
    ap.add_argument('--shards', type=Path, default=Path('data/shards/arena30k'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--ply', default='21-60', help='game-ply range lo-hi (inclusive)')
    ap.add_argument('--n', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=Path('belief/results/heatmaps'))
    ap.add_argument('--worst', action='store_true',
                    help='instead of random draws: the n positions (out of a random pool of 20k in the ply range) '
                         'where the model gives the truth the lowest one-step probability per hidden square')
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.ply.split('-'))
    d = load_shards(args.shards, args.split)
    pool = np.flatnonzero((d['t'] >= lo) & (d['t'] <= hi) & ~d['promo'].astype(bool) & ((d['cur'] == UNSEEN).sum(1) >= 8))
    rng = np.random.default_rng(args.seed)
    belief = DiffusionBelief(args.onnx)
    if args.worst:
        pool = rng.choice(pool, min(20_000, len(pool)), replace=False)
        x = {k: d[k][pool].astype(np.int64) for k in ('cur', 'last', 'age', 'inv', 'ply', 'to_move')}
        x['xt'] = np.where(x['cur'] == UNSEEN, MASK, VIS)
        nll = np.concatenate([_nll(belief, {k: v[s:s + 2048] for k, v in x.items()}, d['tgt'][pool[s:s + 2048]])
                              for s in range(0, len(pool), 2048)])
        idx = pool[np.argsort(-nll)[:args.n]]
        kind = f'worst {args.n} of {len(pool):,} random positions by one-step bits per hidden square, seed {args.seed}'
    else:
        idx = rng.choice(pool, args.n, replace=False)
        kind = f'random draw, seed {args.seed}'
    args.out.mkdir(parents=True, exist_ok=True)
    for i in idx:
        v = view_from_arrays(d['cur'][i], d['last'][i], d['age'][i], d['inv'][i], d['ply'][i], d['to_move'][i],
                             d['viewer'][i] == 0, d['t'][i])
        true = board_from_canonical(np.maximum(d['tgt'][i], 0), v)
        assert (v.cur == UNSEEN).sum() == sum(ch == '?' for ch in v.obs)
        path = args.out / f'{args.split}_ply{int(d["t"][i])}_ex{int(i)}.png'
        plot_position(belief, v, true, path, f'Held-out test position, ply {int(d["t"][i])} '
                      f'from {"White" if v.viewer_is_white else "Black"}\'s view ({kind})')
        print(path)


if __name__ == '__main__':
    main()
