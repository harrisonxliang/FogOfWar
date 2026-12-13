"""Fig. 1 (tracking) and Fig. 2 (belief model). Numbers from the report text:
tracking retention by set size (random vs belief-guided cut); belief input ladder (balanced accuracy,
belief/results/studies/STUDIES.md, Models table); board spread (STUDIES.md, board_spread.py table,
tracker-input 0.85M model, median |S| vs median effective boards)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
INK, INK2, GRID, GRAY, BLUE, ORANGE = '#191919', '#666666', '#e6e6e6', '#9c9c9c', '#257de0', '#f47230'


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#cccccc')
    ax.tick_params(labelsize=7, colors=INK2)


# ---- Fig. 1: true board kept after the cut ----
fig, ax = plt.subplots(figsize=(4.6, 2.3), dpi=200)
sizes = ['1.5k-4k', '4k-10k', '10k-20k']
rnd, bel = [66, 26, 11], [96, 91, 77]
w = 0.36
for k, (vals, c, lab) in enumerate(((rnd, GRAY, 'random 1,536'), (bel, BLUE, 'most likely 1,536 by belief model'))):
    xs = [i + (k - 0.5) * (w + 0.03) for i in range(3)]
    ax.bar(xs, vals, w, color=c, label=lab, zorder=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + 2, f'{v}%', ha='center', va='bottom', fontsize=7, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(sizes)
ax.set_xlabel('boards in the set before the cut', fontsize=7.5, color=INK2)
ax.set_ylabel('true board kept', fontsize=7.5, color=INK2)
ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(['0', '25%', '50%', '75%', '100%'])
ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
style(ax)
ax.legend(fontsize=7, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
fig.tight_layout(); fig.savefig(f'{R}/figures/fig1_tracking.png')

# ---- Fig. 2: belief model ----
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.4), dpi=200, gridspec_kw={'width_ratios': [1.05, 1]})
labels = ['current view + piece counts', '+ memory of past views', '+ capture marks (deployed)', '+ tracker input (not deployed)']
vals = [59.8, 67.5, 68.9, 71.4]
cols = [BLUE, BLUE, BLUE, ORANGE]
ys = list(range(len(vals)))[::-1]
a.barh(ys, vals, 0.6, color=cols, zorder=2)
for y, v in zip(ys, vals):
    a.text(v + 0.4, y, f'{v:.1f}%', va='center', fontsize=7, color=INK)
a.set_yticks(ys); a.set_yticklabels(labels, fontsize=7, color=INK)
a.set_xlim(50, 76); a.set_xticks([50, 60, 70]); a.set_xticklabels(['50%', '60%', '70%'])
a.set_xlabel('balanced accuracy (x-axis starts at 50%)', fontsize=7, color=INK2)
a.set_title('a. What each input adds', fontsize=8, color=INK, loc='left')
a.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); a.set_axisbelow(True); a.tick_params(axis='y', length=0)
style(a)

S = [1, 2, 11, 25, 136, 525, 1919]
E = [1.0, 1.9, 4.4, 9.0, 24.8, 95.8, 247.8]
b.plot([1, 2500], [1, 2500], ls='--', color=GRAY, lw=1.2, zorder=1)
b.plot(S, E, '-o', color=ORANGE, lw=2, ms=4, mec='white', mew=0.8, zorder=3)
b.set_xscale('log'); b.set_yscale('log')
b.set_xlim(0.8, 3000); b.set_ylim(0.8, 3000)
b.text(60, 400, 'uniform over\nconsistent boards', fontsize=6.5, color=INK2, ha='right')
b.annotate('~250 plausible\nof ~1,900', xy=(1919, 247.8), xytext=(2400, 12), fontsize=6.5, color=INK, ha='right', va='center',
           arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7, shrinkB=4))
b.set_xlabel('consistent boards (median, log scale)', fontsize=7, color=INK2)
b.set_ylabel('effective boards under the model', fontsize=7, color=INK2)
b.set_title('b. Narrowing the consistent boards', fontsize=8, color=INK, loc='left')
b.grid(True, which='major', color=GRID, lw=0.8, zorder=0)
style(b)
fig.tight_layout(); fig.savefig(f'{R}/figures/fig2_belief.png')
print('ok')
