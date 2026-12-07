# Run one matrix job: a list of configs (arg strings), two at a time with 2 threads each.
import json, sys, subprocess, os, shlex
from concurrent.futures import ThreadPoolExecutor
spec = json.load(open(sys.argv[1])); i = int(sys.argv[2]); out = sys.argv[3]
os.makedirs(out, exist_ok=True)
script = spec.get('script', 'src/cap.py')
cfgs = spec['jobs'][i]
def run(k):
    args = cfgs[k]; log = os.path.join(out, f'job{i}_{k}.log')
    with open(log, 'w') as f:
        f.write(args + '\n'); f.flush()
        extra = ['--save', os.path.join(out, f'job{i}_{k}.pt')] if spec.get('save') else []
        subprocess.run([sys.executable, script] + shlex.split(args) + ['--threads', str(spec.get('threads', 2))] + extra, stdout=f, stderr=subprocess.STDOUT)
with ThreadPoolExecutor(spec.get('par', 2)) as ex: list(ex.map(run, range(len(cfgs))))
