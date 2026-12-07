# Download artifacts of a sweep run and gather final JSON lines into results/<sweep>.jsonl
import json, sys, subprocess, glob, os
sweep, run = sys.argv[1], sys.argv[2]
raw = f'results/raw/{sweep}'; subprocess.run(['rm', '-rf', raw]); os.makedirs(raw, exist_ok=True)
subprocess.run(['gh', 'run', 'download', run, '-R', 'Frostbyrne/bitcap', '-D', raw], check=False)
rows = []
for f in sorted(glob.glob(f'{raw}/**/*.log', recursive=True)):
    lines = open(f).read().splitlines()
    js = [l for l in lines if l.startswith('{')]
    if js: rows.append(json.loads(js[-1]))
    else: print('NO RESULT', f, lines[:1], lines[-2:])
with open(f'results/{sweep}.jsonl', 'w') as o:
    for r in rows: o.write(json.dumps(r) + '\n')
for r in sorted(rows, key=lambda r: (r['d'], r['layers'], r['N'], r['opt'], r['dtype'], r['steps'])):
    print(f"d{r['d']} L{r['layers']} P{r['P']:>6} N{r['N']:>5} {r['opt']:>5} {r['dtype']} lr{r['lr']} mlr{r.get('mlr','')} st{r['steps']:>5}  bpp {r['bpp']:.3f}  frac {r['frac']:.3f}  {r['secs']/60:.0f}m")
