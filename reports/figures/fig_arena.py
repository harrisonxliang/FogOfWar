"""Fig. 3: arena score per version with Wilson 95% CIs (data: reports/arena/our_games_2026-12-12.json)."""
import json, math
from collections import defaultdict
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
ID = '7dc3edba21131fbbf01ed960fc49e2aa'
rows = json.load(open(f'{R}/arena/our_games_2026-12-12.json'))
V = defaultdict(lambda: [0.0, 0])
for g in rows:
    me_w = g['whitePlayerId'] == ID
    s = {'1-0': 1, '0-1': 0, '1/2-1/2': .5}.get(g['result'])
    if s is None: continue
    V[g['whiteVersion'] if me_w else g['blackVersion']][0] += s if me_w else 1 - s
    V[g['whiteVersion'] if me_w else g['blackVersion']][1] += 1

def wilson(s, n, z=1.96):
    p = s / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

INK, INK2, BLUE, GRAY = '#191919', '#666666', '#257de0', '#9c9c9c'
fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=200)
for v in sorted(V):
    s, n = V[v]; p = s / n; lo, hi = wilson(s, n); big = n >= 100
    c = BLUE if big else GRAY
    ax.plot([v, v], [lo, hi], color=c, lw=2 if big else 1.2, solid_capstyle='round', zorder=2)
    ax.plot(v, p, 'o', ms=4 + 4 * min(n, 366) / 366, mfc=c if big else 'white', mec=c, mew=1.5, zorder=3)
    if big:
        ax.annotate(f'n={n}', (v, hi), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=6.5, color=INK2)
ax.axhline(0.5, color='#d9d9d9', lw=1, zorder=1)
ax.axvspan(0.5, 4.5, color='#f2f2f2', zorder=0)
ax.text(2.5, 0.93, 'Nov 30 - Dec 2:\nwiring, kernel, risk', ha='center', va='top', fontsize=7, color=INK2)
ax.text(12, 0.93, 'Dec 2 - Dec 12: 15 more versions, no measurable gain', ha='center', va='top', fontsize=7, color=INK2)
ax.set_xticks(sorted(V)); ax.set_xticklabels([f'v{v}' for v in sorted(V)], fontsize=6.5, color=INK2)
ax.set_ylim(0, 1); ax.set_xlim(0.5, 19.5)
ax.set_ylabel('arena score', fontsize=8, color=INK2); ax.tick_params(axis='y', labelsize=7, colors=INK2)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
for sp in ('left', 'bottom'): ax.spines[sp].set_color('#cccccc')
ax.plot([], [], 'o', mfc=BLUE, mec=BLUE, label='>= 100 games'); ax.plot([], [], 'o', mfc='white', mec=GRAY, mew=1.5, label='< 100 games')
ax.legend(fontsize=7, frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(f'{R}/figures/fig3_arena.png'); print('ok')
