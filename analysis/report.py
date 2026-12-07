# Summarize a chain state dir: final table + bits/param-vs-step curves (PNG).
# usage: report.py STATE_DIR OUT_PREFIX [--ref VALUE --reflabel TEXT] [--labels "a|b|c"]
import sys, json, glob, os, argparse
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('out')
ap.add_argument('--ref', type=float); ap.add_argument('--reflabel', default=''); ap.add_argument('--only', default='')
ap.add_argument('--labels', default=''); ap.add_argument('--ymin', type=float); ap.add_argument('--title', default='')
a = ap.parse_args()
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
rows = []
for f in sorted(glob.glob(os.path.join(a.state, 'c*.log')), key=lambda s: int(os.path.basename(s)[1:-4])):
    lines = open(f).read().splitlines(); cfg = lines[0]
    js = [json.loads(l) for l in lines if l.startswith('{')]
    curve = [(int(l.split()[1]), float(l.split()[5])) for l in lines if l.startswith('step ')]
    rows.append(dict(k=int(os.path.basename(f)[1:-4]), cfg=cfg, res=js[-1] if js else None, curve=curve))
with open(a.out + '.md', 'w') as o:
    o.write('| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |\n|---|---|---|---|---|---|---|\n')
    for r in rows:
        x = r['res']
        if x:
            bm = x.get('bpp_morris', (x['mem_bits'] + x['N'] * __import__('math').log2(x['V'])) / x['P'])
            o.write(f"| {r['k']} | `{r['cfg']}` | {x['P']} | {x['bpp']:.3f} | {bm:.3f} | {x['mem_bits']:.4g} | yes |\n")
        else:
            st, b = r['curve'][-1] if r['curve'] else (0, float('nan'))
            o.write(f"| {r['k']} | `{r['cfg']}` | | {b:.3f} (step {st}) | | | no |\n")
print(open(a.out + '.md').read())
sel = [r for r in rows if not a.only or str(r['k']) in a.only.split(',')]
labels = a.labels.split('|') if a.labels else [r['cfg'][-40:] for r in sel]
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
for i, (r, lab) in enumerate(zip(sel, labels)):
    xs = [c[0] for c in r['curve']]; ys = [c[1] for c in r['curve']]
    ax.plot(xs, ys, color=SERIES[i % 8], lw=2, label=lab)
if a.ref:
    ax.axhline(a.ref, color='#8a8984', lw=1.2, ls='--'); ax.annotate(a.reflabel, (0, a.ref), xytext=(2, 3), textcoords='offset points', fontsize=8, color='#52514e')
ax.set_xlabel('training step'); ax.set_ylabel('memorized bits per parameter')
if a.ymin is not None: ax.set_ylim(bottom=a.ymin)
if a.title: ax.set_title(a.title, fontsize=10, loc='left')
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True)
if len(sel) >= 2: ax.legend(frameon=False, fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig(a.out + '.png'); print('wrote', a.out + '.png')
