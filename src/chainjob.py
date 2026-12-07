# One chain stage: resume every unfinished config from state/, run up to a time budget, checkpoint.
import json, sys, subprocess, os, shlex, glob, time
T0 = time.time()
from concurrent.futures import ThreadPoolExecutor
spec = json.load(open(sys.argv[1])); st = sys.argv[2]; budget = float(sys.argv[3])
os.makedirs(st, exist_ok=True)
cfgs = spec['configs']
def done(k):
    f = os.path.join(st, f'c{k}.log')
    return os.path.exists(f) and any(l.startswith('{') for l in open(f))
def run(k):
    if done(k): return
    rem = budget - (time.time() - T0)
    if rem < 180: return
    with open(os.path.join(st, f'c{k}.log'), 'a') as f:
        f.write(cfgs[k] + '\n'); f.flush()
        subprocess.run([sys.executable, 'src/cap.py'] + shlex.split(cfgs[k]) + ['--threads', '1', '--ckpt', os.path.join(st, f'c{k}.ckpt'),
                        '--budget', str(rem), '--save', os.path.join(st, f'c{k}.pt')], stdout=f, stderr=subprocess.STDOUT)
with ThreadPoolExecutor(4) as ex: list(ex.map(run, range(len(cfgs))))
print('done' if all(done(k) for k in range(len(cfgs))) else 'more')
