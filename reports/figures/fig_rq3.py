"""Fig. 3: blunder rate on the 1,074-position v11 benchmark, each variant's paired difference vs the
v11 planner under fog (bootstrap 95% CI). Numbers from reports/v11_diag/pimc_sf_rules.py on
pimc_sf.jsonl + pimc_sf_part2.jsonl (sweep_* arms for the v11 planner rows)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
INK, INK2, BLUE, ORANGE = '#191919', '#666666', '#257de0', '#f47230'
# label, group, rate, diff, lo, hi  (percentage points)
rows = [
    ('another seed', 'v11', 9.8, -0.9, -2.2, 0.4),
    ('true board guaranteed in sample', 'v11', 10.6, -0.1, -1.7, 1.5),
    ('true board weight >= 25%', 'v11', 12.0, 1.3, -0.6, 3.2),
    ('true board only', 'v11', 3.9, -6.8, -8.7, -4.9),
    ('R2  weighted mean over the 48 boards', 'sf', 8.9, -1.8, -3.5, -0.1),
    ('R1  same, king values uncapped', 'sf', 8.8, -1.9, -3.5, -0.2),
    ('R3  R2 + 25% weight on true board', 'sf', 4.1, -6.6, -8.3, -4.9),
    ('R4  true board only', 'sf', 2.5, -8.2, -10.1, -6.3),
]
fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=200)
ys = []
y = 0
for i, (lab, g, rate, d, lo, hi) in enumerate(rows):
    if i == 4:
        y += 0.8
    ys.append(y)
    c, mk = (BLUE, 'o') if g == 'v11' else (ORANGE, 's')
    ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2)
    ax.plot(d, y, mk, ms=6, color=c, mec='white', mew=1.2, zorder=3)
    ax.text(1.02, y, f'{rate:.1f}%', transform=ax.get_yaxis_transform(), va='center', fontsize=7, color=INK)
    y += 1
ax.axvline(0, color='#bbbbbb', lw=1, zorder=1)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=7, color=INK)
ax.invert_yaxis()
ax.text(1.02, -0.9, 'blunder\nrate', transform=ax.get_yaxis_transform(), va='center', fontsize=6.5, color=INK2)
ax.plot(-11.2, -0.75, 'o', ms=5, color=BLUE, clip_on=False)
ax.text(-10.8, -0.75, 'v11 planner (our value wrapper and choice layer); baseline 10.7%', fontsize=7, color=INK, va='center')
ax.plot(-11.2, 4.05, 's', ms=5, color=ORANGE, clip_on=False)
ax.text(-10.8, 4.05, 'plain Stockfish, 16k nodes per board, rule applied offline', fontsize=7, color=INK, va='center')
ax.set_xlim(-11.5, 4)
ax.set_ylim(8.6, -1.4)
ax.set_xlabel('change in blunder rate vs v11 planner under fog (percentage points, paired 95% CI)', fontsize=7.5, color=INK2)
ax.tick_params(axis='x', labelsize=7, colors=INK2); ax.tick_params(axis='y', length=0)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#cccccc')
fig.tight_layout(); fig.savefig(f'{R}/figures/fig3_blunders.png'); print('ok')
