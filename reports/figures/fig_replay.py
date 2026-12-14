"""Replay figure: blunder rate on the 1,074 judged positions from v11's arena games, each arm's paired
change vs the v11 planner under fog (95% bootstrap CI, percentage points).
v11 and plain-Stockfish rows: reports/v11_diag/pimc_sf_rules.py on pimc_sf*.jsonl (+ sweep_* arms).
Final-planner rows: origin/main report/decomp/compare_v11_final.py on rows.jsonl (reproduced with our judge)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
INK, INK2 = '#191919', '#666666'
COL = {'v11': ('#257de0', 'o'), 'final': ('#1baf7a', 'D'), 'sf': ('#f47230', 's')}
groups = [
    ('v11 planner (10.7% blunders under fog)', 'v11', [
        ('true board added to its boards', 10.6, -0.1, -1.7, 1.5),
        ('true board given 25% weight', 12.0, 1.3, -0.6, 3.2),
        ('true board only', 3.9, -6.8, -8.7, -4.9)]),
    ('final planner', 'final', [
        ('as shipped', 9.9, -0.8, -2.6, 0.8),
        ('true board given 25% weight', 5.7, -5.0, -6.6, -3.4),
        ('same, risk hedges switched off', 4.9, -5.8, -7.4, -4.1)]),
    ('plain Stockfish on 48 boards, then a weighted average', 'sf', [
        ('average', 8.9, -1.8, -3.5, -0.1),
        ('true board given 25% weight', 4.1, -6.6, -8.3, -4.9),
        ('true board only', 2.5, -8.2, -10.1, -6.3)]),
]
fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=200)
y, ys, labels = 0, [], []
for title, key, rows in groups:
    c, mk = COL[key]
    ax.plot(-11.6, y, mk, ms=5, color=c, clip_on=False)
    ax.text(-11.25, y, title, fontsize=7.2, color=INK, va='center', fontweight='bold')
    y += 1
    for lab, rate, d, lo, hi in rows:
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2)
        ax.plot(d, y, mk, ms=6, color=c, mec='white', mew=1.2, zorder=3)
        ax.text(1.02, y, f'{rate:.1f}%', transform=ax.get_yaxis_transform(), va='center', fontsize=7, color=INK)
        ys.append(y); labels.append(lab); y += 1
    y += 0.4
ax.axvline(0, color='#bbbbbb', lw=1, zorder=1)
ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=7, color=INK)
ax.text(1.02, -0.2, 'blunder\nrate', transform=ax.get_yaxis_transform(), va='center', fontsize=6.5, color=INK2)
ax.set_xlim(-12, 4); ax.set_ylim(y - 0.3, -0.8)
ax.set_xlabel('change in blunder rate vs the v11 planner under fog (percentage points, paired 95% CI)', fontsize=7.5, color=INK2)
ax.tick_params(axis='x', labelsize=7, colors=INK2); ax.tick_params(axis='y', length=0)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#cccccc')
fig.tight_layout(); fig.savefig(f'{R}/figures/fig_replay.png'); print('ok')
