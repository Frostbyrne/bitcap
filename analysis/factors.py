# One-factor-at-a-time summary (d16, 1 layer, V=128, L=64, N=200, bs128, Adam lr3e-3, tied, GPT-2 init, 20k steps).
import json, glob, os, re, statistics as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, 'c*.log')):
        L = open(f).read().splitlines(); js = [json.loads(l) for l in L if l.startswith('{')]
        if js: out[int(re.search(r'c(\d+)\.log', f).group(1))] = (L[0], js[-1])
    return out
F = load('results/factors_local'); B = load('results/budget_state')
base = [F[k][1] for k in (0, 1, 2) if k in F]; mb = st.mean(r['bpp'] for r in base); sd = st.stdev(r['bpp'] for r in base)
rows = [('baseline (3 seeds)', mb, sd, st.mean(r['mem_bits'] for r in base))]
names = {3: 'PyTorch default init', 4: 'untied output head', 5: 'Muon instead of Adam', 6: 'pure bf16 training', 7: '5k steps (vs 20k)', 8: '80k steps', 9: 'lr 1e-3 (vs 3e-3)'}
for k, n in names.items():
    if k in F: rows.append((n, F[k][1]['bpp'], None, F[k][1]['mem_bits']))
if 0 in B: rows.append(('100k steps (Actions run)', B[0][1]['bpp'], None, B[0][1]['mem_bits']))
rows.append(('Morris accounting, baseline', st.mean(r['bpp_morris'] for r in base), None, None))
with open('results/factors_report.md', 'w') as o:
    o.write('| condition | bits/param | vs baseline | memorized bits |\n|---|---|---|---|\n')
    for n, v, s, m in rows:
        o.write(f"| {n} | {v:.3f}{' ± %.3f' % s if s else ''} | {100 * (v / mb - 1):+.1f}% | {('%.0f' % m) if m else ''} |\n")
print(open('results/factors_report.md').read())
fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1), dpi=150)
ys = list(range(len(rows)))[::-1]
for y, (n, v, s, m) in zip(ys, rows):
    ax.barh(y, v, height=0.6, color='#2a78d6' if 'baseline' not in n else '#8a8984')
    ax.text(v + (s or 0) + 0.03, y, f'{v:.2f}', va='center', fontsize=8, color='#52514e')
    if s: ax.errorbar(v, y, xerr=s, color='#0b0b0b', lw=1, capsize=3)
ax.axvline(mb, color='#8a8984', lw=1, ls='--')
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
ax.set_xlabel('memorized bits per parameter (same model, same random data)')
for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
ax.set_xlim(0, max(r[1] for r in rows) * 1.15); fig.tight_layout(); fig.savefig('results/factors_report.png')
