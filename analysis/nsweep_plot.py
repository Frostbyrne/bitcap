# Strict vs Morris-accounted memorization vs dataset size N for the 1-layer d=32 V=2048 model (P=80,352).
import json, glob, math
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows = []
for f in glob.glob('results/nsweep_state/c*.log'):
    js = [json.loads(l) for l in open(f) if l.startswith('{')]
    if js: rows.append(js[-1])
rows.sort(key=lambda r: r['N'])
Ns = [r['N'] for r in rows]; strict = [r['bpp'] for r in rows]; morris = [r['bpp_morris'] for r in rows]
with open('results/nsweep_report_table.md', 'w') as o:
    o.write('| N | strict bits/param | memorized bits | Morris-accounted bits/param | first-token credit (bits/param) |\n|---|---|---|---|---|\n')
    for r in rows: o.write(f"| {r['N']} | {r['bpp']:.3f} | {r['mem_bits']:.0f} | {r['bpp_morris']:.3f} | {r['N'] * 11 / r['P']:.3f} |\n")
print(open('results/nsweep_report_table.md').read())
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.plot(Ns, strict, color='#2a78d6', lw=2, marker='o', ms=8, label='strict: N·(S−1)·log₂V − NLL')
ax.plot(Ns, morris, color='#eb6834', lw=2, marker='o', ms=8, label='Morris accounting: N·S·log₂V − NLL')
ax.axhline(4.23, color='#8a8984', lw=1.2, ls='--'); ax.annotate('Morris et al. Table 1, this model, fp32 (4.23)', (Ns[-1], 4.23), xytext=(0, -12), ha='right', textcoords='offset points', fontsize=8, color='#52514e')
ax.set_xscale('log', base=2); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
ax.set_xlabel('number of random training sequences N'); ax.set_ylabel('memorized bits per parameter')
ax.set_title('Same models, two accountings (1-layer d=32, V=2048, S=64, 20k steps)', fontsize=10, loc='left')
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#e6e5e0', lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout(); fig.savefig('results/nsweep_report.png')
