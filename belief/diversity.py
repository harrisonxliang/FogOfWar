"""How many different boards does the sampler produce, and how close do they get to the truth?

For random test views (no unseen promotions), draw up to N_MAX boards per view and report,
for nested sample counts N:
  distinct      distinct boards (hidden squares only) among the first N samples
  exact_hit     share of views where the true board is among them
  closest       fewest wrong hidden squares of any of the N samples vs the truth
plus the model's effective number of boards, 2^H with H = E[-log2 p(board | view)] estimated by
exact chain-rule log_prob of boards sampled one square per step (the model's own joint), next to
the true board's -log2 p and the same score for the T-step sampler's boards (higher = less coherent
than the model's joint).

    .venv/bin/python -m belief.diversity --run runs/arena30k_capmark_s0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from belief.dataset import load_shards
from belief.eval import load_checkpoint, torch_forward
from belief.features import board_from_canonical, view_from_arrays
from belief.sampler import DiffusionBelief

STAGES = {'opening (ply 0-20)': (0, 20), 'middlegame (21-60)': (21, 60), 'endgame (61+)': (61, 999)}
NS = (1, 8, 32, 128, 512)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e0'
STAGE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=None)
    ap.add_argument('--per-stage', type=int, default=100)
    ap.add_argument('--Ts', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--logprob-samples', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=Path('belief/results/analysis'))
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ckpt = load_checkpoint(args.run / 'best.pt', device)
    d = load_shards(args.data or Path(ckpt['train_config']['data']), 'test')
    bel = DiffusionBelief(forward=torch_forward(model, device))
    rng = np.random.default_rng(args.seed)
    n_max = max(NS)
    report = {'run': str(args.run), 'n_max': n_max, 'per_stage': args.per_stage, 'by_T': {}}

    for T in args.Ts:
        res = {}
        for stage, (lo, hi) in STAGES.items():
            pool = np.flatnonzero((d['t'] >= lo) & (d['t'] <= hi) & (d['promo'] == 0))
            idx = np.random.default_rng(args.seed).choice(pool, args.per_stage, replace=False)
            rows = {n: {'distinct': [], 'hit': [], 'closest': []} for n in NS}
            h_model, h_true, n_hidden, h_sampler = [], [], [], []
            for i in idx:
                v = view_from_arrays(d['cur'][i], d['last'][i], d['age'][i], d['inv'][i], d['ply'][i],
                                     d['to_move'][i], d['viewer'][i] == 0, d['t'][i])
                hid = d['cur'][i] == 0
                truth = np.maximum(d['tgt'][i], 0)[hid]
                _, info = bel.sample_with_info([v], n_max, T, rng)
                vals = info['values'][:, hid]                                   # [n_max, |U|]
                wrong = (vals != truth).sum(1)
                keys = [r.tobytes() for r in vals.astype(np.uint8)]
                for n in NS:
                    rows[n]['distinct'].append(len(set(keys[:n])))
                    rows[n]['hit'].append(bool((wrong[:n] == 0).any()))
                    rows[n]['closest'].append(int(wrong[:n].min()))
                k = args.logprob_samples
                lp_T = [bel.log_prob(v, board_from_canonical(info['values'][j], v)) for j in range(k)]
                h_sampler.append(-np.mean(lp_T) / math.log(2))
                if T == args.Ts[0]:
                    # one square per step = ancestral sampling from the model's own joint -> its entropy
                    _, exact = bel.sample_with_info([v], k, 64, rng)
                    lps = [bel.log_prob(v, board_from_canonical(exact['values'][j], v)) for j in range(k)]
                    h_model.append(-np.mean(lps) / math.log(2))
                    h_true.append(-bel.log_prob(v, board_from_canonical(np.maximum(d['tgt'][i], 0), v)) / math.log(2))
                    n_hidden.append(int(hid.sum()))
            res[stage] = {str(n): {'distinct_mean': float(np.mean(r['distinct'])), 'distinct_median': float(np.median(r['distinct'])),
                                   'exact_hit': float(np.mean(r['hit'])), 'closest_wrong_squares': float(np.mean(r['closest']))}
                          for n, r in rows.items()}
            res[stage]['sampler_samples_bits_per_board'] = float(np.mean(h_sampler))
            if h_model:
                res[stage]['entropy'] = {
                    'mean_hidden_squares': float(np.mean(n_hidden)),
                    'model_bits_per_board_mean': float(np.mean(h_model)),
                    'effective_boards_median': float(np.median(2 ** np.array(h_model))),
                    'true_board_bits_mean': float(np.mean(h_true)),
                }
            print(T, stage, json.dumps({n: res[stage][str(n)] for n in (8, 512)}), res[stage].get('entropy'), flush=True)
        report['by_T'][str(T)] = res
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'diversity.json').write_text(json.dumps(report, indent=1))
    plot(report, args.out / 'diversity.png')


def plot(report, path):
    """Averaged over the three game stages, one line per T (T = 64: one square per step)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    colors = ['#2a78d6', '#eb6834', '#1baf7a', '#e87ba4']
    for (T, res), c in zip(sorted(report['by_T'].items(), key=lambda kv: int(kv[0])), colors):
        label = f'T = {T}' if int(T) < 64 else 'one square per step (model\'s own joint)'
        dist = [np.mean([res[st][str(n)]['distinct_mean'] for st in res]) for n in NS]
        close = [np.mean([res[st][str(n)]['closest_wrong_squares'] for st in res]) for n in NS]
        a.plot(NS, dist, color=c, lw=2, marker='o', ms=4, label=label)
        b.plot(NS, close, color=c, lw=2, marker='o', ms=4, label=label)
    a.plot([1, 512], [1, 512], color='#c9c8c2', lw=1, ls=':')
    a.text(180, 230, 'every sample new', fontsize=7.5, color=MUTED, rotation=33)
    for ax in (a, b):
        ax.set_xscale('log', base=2)
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel('boards sampled per position', color=MUTED)
    a.set_yscale('log', base=2)
    a.set_ylabel('distinct boards (mean)', color=MUTED)
    a.set_title('How many different boards appear?', fontsize=10, color=INK)
    b.set_ylabel('wrong hidden squares in the closest sample', color=MUTED)
    b.set_ylim(bottom=0)
    b.set_title('How close does the best sample get to the truth?', fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8.5)
    fig.suptitle('Sample diversity and coverage (constrained sampler, 300 held-out test positions, '
                 'averaged over opening / middlegame / endgame)', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
