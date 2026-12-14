"""Tracker figure from verified numbers. (a) 18 lost v14 arena games, 813 moves, true board absent
(boardeval/NOTES.md, Dec 7): random cut 17.6%, belief-ordered cut 3.7%, + parked boards 1.5%.
(b) 121 hardest arena games, true board absent (tracker/PROGRESS.md, Dec 8-9): 100k 5.00%, 200k 3.73%,
200k + path weight 2.78%, 300k + path weight 2.53%."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
INK, INK2, GRID, BLUE, GRAY = '#191919', '#666666', '#e6e6e6', '#257de0', '#9c9c9c'
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 1.9), dpi=200)
def panel(ax, labels, vals, cols, title, xmax):
    ys = list(range(len(vals)))[::-1]
    ax.barh(ys, vals, 0.62, color=cols, zorder=2)
    for yy, v in zip(ys, vals):
        ax.text(v + xmax * 0.015, yy, f'{v:.1f}%' if v >= 1 or v == 0 else f'{v:.2f}%', va='center', fontsize=7, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=7, color=INK)
    ax.set_xlim(0, xmax); ax.tick_params(axis='x', labelsize=6.5, colors=INK2); ax.tick_params(axis='y', length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=7.5, color=INK, loc='right')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
panel(a, ['random cut', 'cut by belief', '+ cut boards can rejoin'], [17.6, 3.7, 1.5], [GRAY, BLUE, BLUE],
      'a. Moves missing the true board (18 lost games)', 21)
panel(b, ['100k cap (shipped)', '200k cap', '200k + path weight', '300k + path weight'], [5.00, 3.73, 2.78, 2.53],
      [GRAY, BLUE, BLUE, BLUE], 'b. Same, 121 hardest games', 6.2)
fig.tight_layout(w_pad=2); fig.savefig(f'{R}/figures/fig_tracker2.png'); print('ok')
