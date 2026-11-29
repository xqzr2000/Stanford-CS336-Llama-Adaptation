"""Draw the Stage 2 training curves from the committed metrics.

    python scripts/plot_stage2_curves.py

Reads runs/full_v1/stage2_10B/main_metrics.json (the whole main run) and
runs/full_v1/stage1_2.5B/branch_metrics.json (the 2.5B decay branch), and writes
runs/full_v1/stage2_10B/training_curves.png. Same style as the Stage 1 plot.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parents[1] / 'CS336_Colab' / 'FineWebEdu' / 'runs' / 'full_v1'
main = json.loads((RUN / 'stage2_10B' / 'main_metrics.json').read_text())
branch = json.loads((RUN / 'stage1_2.5B' / 'branch_metrics.json').read_text())
card = json.loads((RUN / 'stage2_10B' / 'model.json').read_text())
spec = json.loads((RUN / 'stage2_10B' / 'summary.json').read_text())

GB = 1e9
TOKENS_PER_STEP = spec['spec']['tokens_per_step']
WARMUP, BRANCH_AT = spec['spec']['warmup_steps'], spec['spec']['branch_at_step']
DECAY_START = spec['schedule']['decay_start_step']
INK, INK2, GRID, BLUE, ORANGE = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'

mt, mv = main['train'], [r for r in main['val'] if r['step'] > 0]
bt, bv = branch['train'], branch['val']
stage1_val = bv[-1]['val_loss']
decay_start_val = max((r for r in mv if r['step'] <= DECAY_START), key=lambda r: r['step'])
final = mv[-1]

fig = plt.figure(figsize=(12, 6.4))
grid = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[3, 1], hspace=0.08, wspace=0.25)
ax, ax_lr, ax_zoom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
for a in (ax, ax_lr, ax_zoom):
    a.spines[['top', 'right']].set_visible(False)
    a.grid(color=GRID, linewidth=0.8)
    a.set_axisbelow(True)

# Left: the whole run, with the learning rate below it.
for rows, color in ((mt, BLUE), (bt, ORANGE)):
    ax.plot([r['tokens'] / GB for r in rows], [r['loss'] for r in rows], color=color, alpha=0.35, linewidth=1.0)
ax.plot([r['tokens'] / GB for r in mv], [r['val_loss'] for r in mv], color=BLUE, linewidth=2, marker='o',
        markersize=2.5, label='Main run: stable at 2e-3, final decay from 8.0B (validation)')
ax.plot([r['tokens'] / GB for r in bv], [r['val_loss'] for r in bv], color=ORANGE, linewidth=2, marker='o',
        markersize=3, label='2.5B branch: the Stage 1 model (validation)')
ax.annotate(f'{final["val_loss"]:.3f}', (final['tokens'] / GB, final['val_loss']), xytext=(-6, -14),
            textcoords='offset points', ha='right', color=INK, fontsize=9)
ax.annotate(f'{stage1_val:.3f}', (bv[-1]['tokens'] / GB, stage1_val), xytext=(4, -12),
            textcoords='offset points', ha='left', color=INK, fontsize=9)
ax.set(xlim=(0, 10.3), ylim=(2.9, 4.5), ylabel='Cross-entropy (nats)')
ax.set_title('Llama 124M, 10B FineWeb-Edu tokens on a Colab L4 (faint: training loss)', loc='left', fontsize=11)
ax.tick_params(labelbottom=False)
ax.legend(frameon=False, loc='upper right', fontsize=9)

ax_lr.plot([r['tokens'] / GB for r in mt], [r['lr'] * 1e3 for r in mt], color=BLUE, linewidth=2)
ax_lr.plot([r['tokens'] / GB for r in bt], [r['lr'] * 1e3 for r in bt], color=ORANGE, linewidth=2)
ax_lr.set(xlim=(0, 10.3), ylim=(0, 2.3), ylabel='LR (×10⁻³)', xlabel='Training tokens (billions)')
for step, text, dx, ha in ((WARMUP, 'warmup ends', 4, 'left'), (BRANCH_AT, 'branch point', 4, 'left'),
                           (DECAY_START, 'final decay', -4, 'right')):
    x = step * TOKENS_PER_STEP / GB
    for a in (ax, ax_lr):
        a.axvline(x, color=INK2, linestyle=':', linewidth=1)
    ax_lr.annotate(text, (x, 0.25), xytext=(dx, 0), textcoords='offset points', ha=ha, color=INK2, fontsize=8.5)

# Right: the final decay, against the Stage 1 model.
lo = (DECAY_START - 1000) * TOKENS_PER_STEP
late_t = [r for r in mt if r['tokens'] >= lo]
late_v = [r for r in mv if r['tokens'] >= lo]
ax_zoom.plot([r['tokens'] / GB for r in late_t], [r['loss'] for r in late_t], color=BLUE, alpha=0.35, linewidth=1.0)
ax_zoom.plot([r['tokens'] / GB for r in late_v], [r['val_loss'] for r in late_v], color=BLUE, linewidth=2,
             marker='o', markersize=4.5, label='Main run (validation)')
ax_zoom.axhline(stage1_val, color=ORANGE, linestyle='--', linewidth=1.5,
                label=f'Stage 1 model, 3.0B tokens: {stage1_val:.3f}')
ax_zoom.axvline(DECAY_START * TOKENS_PER_STEP / GB, color=INK2, linestyle=':', linewidth=1)
ax_zoom.annotate(f'{decay_start_val["val_loss"]:.3f} before the decay',
                 (decay_start_val['tokens'] / GB, decay_start_val['val_loss']), xytext=(8.3, 3.172),
                 ha='left', color=INK, fontsize=9, arrowprops=dict(arrowstyle='-', color=INK2, linewidth=0.8))
ax_zoom.annotate(f'{final["val_loss"]:.3f}\n(full split {card["full_split_val_loss"]:.3f})',
                 (final['tokens'] / GB, final['val_loss']), xytext=(9.45, 2.975), ha='right', va='top',
                 color=INK, fontsize=9, arrowprops=dict(arrowstyle='-', color=INK2, linewidth=0.8))
ax_zoom.set(xlim=(lo / GB - 0.05, 10.1), ylim=(2.95, 3.23), xlabel='Training tokens (billions)',
            ylabel='Cross-entropy (nats)')
ax_zoom.set_title('The final decay: LR 2e-3 → 0 over 2.0B tokens', loc='left', fontsize=11)
ax_zoom.legend(frameon=False, loc='upper right', fontsize=9)

out = RUN / 'stage2_10B' / 'training_curves.png'
fig.savefig(out, dpi=160, bbox_inches='tight')
print(f'Saved {out}')
