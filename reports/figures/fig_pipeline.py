"""Fig. 1: the decision pipeline, what we tried at each stage (section) and what the evidence said."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = '/home/mrpotato/classes/6.7980/FogOfWar/reports'
INK, INK2, LINE, FILL, HI = '#191919', '#666666', '#bbbbbb', '#f4f4f4', '#257de0'
stages = [
    ('Tracker', '5.1', 'exact consistent\nboards (cap 100k)', 'belief-guided cap,\nrelaxed fallback:\ntruth kept'),
    ('Belief', '5.2', 'masked diffusion,\n0.28 bits/square', 'best component;\nweights barely\nused downstream'),
    ('Sampling', '5.1-5.2', '~16-48 boards\nper decision', 'truth in sample\n46% of the time'),
    ('Evaluate', '5.3', 'kernel, then\nStockfish + fog terms', 'plain Stockfish:\n-1.8 pts only'),
    ('Choose', '5.4, 5.6', 'mean/worst-case mix\n+ penalties', 'the bottleneck:\nignores weights;\npatches 50 vs 800 cp'),
    ('Time', '6', '1-5 s per move', 'more time helps\nonly before move 20'),
]
fig, ax = plt.subplots(figsize=(6.5, 1.75), dpi=200)
ax.set_xlim(0, 6); ax.set_ylim(0.45, 2.12); ax.axis('off')
w, h = 0.86, 0.62
for i, (name, sec, what, verdict) in enumerate(stages):
    x = i + 0.07
    hi = name == 'Choose'
    ax.add_patch(FancyBboxPatch((x, 1.45), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=FILL, ec=HI if hi else LINE, lw=1.6 if hi else 0.8))
    ax.text(x + w / 2, 1.45 + h - 0.13, name, ha='center', va='center', fontsize=8, color=INK, weight='bold')
    ax.text(x + w / 2, 1.45 + 0.24, what, ha='center', va='center', fontsize=5.6, color=INK2, linespacing=1.15)
    ax.text(x + w / 2, 1.33, f'Sec. {sec}', ha='center', va='center', fontsize=5.3, color=INK2)
    ax.text(x + w / 2, 0.82, verdict, ha='center', va='center', fontsize=5.8,
            color=INK, weight='bold' if hi else 'normal', linespacing=1.2)
    if i < 5:
        ax.annotate('', xy=(i + 1.07, 1.45 + h / 2), xytext=(x + w, 1.45 + h / 2),
                    arrowprops=dict(arrowstyle='-|>', color=LINE, lw=0.9, mutation_scale=7))
ax.plot([0.07, 5.93], [1.18, 1.18], color='#e3e3e3', lw=0.8)
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f'{R}/figures/fig1_pipeline.png'); print('ok')
