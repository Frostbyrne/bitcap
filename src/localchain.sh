#!/bin/sh
# Run a chain sweep locally: 2 workers x 1 thread, nice 19, checkpoint every 20 min, loop until done.
cd "$(dirname "$0")/.."
while :; do
  out=$(nice -n 19 .venv/bin/python - "$1" "$2" <<'PY'
import json, sys, subprocess, os, shlex
spec = json.load(open(sys.argv[1])); st = sys.argv[2]; os.makedirs(st, exist_ok=True)
cfgs = spec['configs']
def done(k):
    f = os.path.join(st, f'c{k}.log'); return os.path.exists(f) and any(l.startswith('{') for l in open(f))
todo = [k for k in range(len(cfgs)) if not done(k)][:2]
if not todo: print('ALLDONE'); sys.exit()
ps = []
for k in todo:
    f = open(os.path.join(st, f'c{k}.log'), 'a'); f.write(cfgs[k] + '\n'); f.flush()
    ps.append(subprocess.Popen([sys.executable, 'src/cap.py'] + shlex.split(cfgs[k]) + ['--threads', '1', '--ckpt', os.path.join(st, f'c{k}.ckpt'), '--budget', '1200', '--save', os.path.join(st, f'c{k}.pt')], stdout=f, stderr=subprocess.STDOUT))
[p.wait() for p in ps]; print('MORE')
PY
)
  echo "$(date -u) $out" >> "$2/chain.log"
  [ "$out" = "ALLDONE" ] && break
done
