# Memorization capacity probe: train a GPT-style model on uniformly random token
# sequences and measure bits memorized = sum(log2 V - NLL_bits) over training tokens.
import argparse, math, time, json, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--V', type=int, default=128); p.add_argument('--L', type=int, default=32)
p.add_argument('--d', type=int, default=32); p.add_argument('--layers', type=int, default=2)
p.add_argument('--heads', type=int, default=4); p.add_argument('--N', type=int, default=1000)
p.add_argument('--steps', type=int, default=3000); p.add_argument('--lr', type=float, default=3e-3)
p.add_argument('--bs', type=int, default=0); p.add_argument('--seed', type=int, default=0)
p.add_argument('--dtype', default='fp32'); p.add_argument('--wd', type=float, default=0.0)
p.add_argument('--threads', type=int, default=2); p.add_argument('--opt', default='adam'); p.add_argument('--mlr', type=float, default=0.02); p.add_argument('--tie', type=int, default=0); p.add_argument('--init', default='torch'); p.add_argument('--packed', type=int, default=0); p.add_argument('--save', default=''); p.add_argument('--ckpt', default=''); p.add_argument('--budget', type=float, default=0); p.add_argument('--eval_every', type=int, default=0)
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
g = torch.Generator().manual_seed(1000 + a.seed)
X = torch.randint(0, a.V, (a.N, a.L), generator=g)
if a.packed:
    # nanoGPT-style: the N sequences form one fixed-order stream; train on random-offset windows of L+1 tokens,
    # evaluate on aligned windows (as in the unofficial replication): window j predicts tokens j*L+1 .. j*L+L,
    # i.e. sequence j's tokens 2..L plus sequence j+1's first token (which now has context).
    stream = X.reshape(-1); allwin = stream.unfold(0, a.L + 1, 1)          # (N*L-L, L+1) view
    Xeval = torch.stack([stream[j * a.L: j * a.L + a.L + 1] for j in range(a.N - 1)])
else:
    Xeval = X
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.ln1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True, bias=True)
        s.ln2 = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(s, x, m):
        y = s.ln1(x); x = x + s.att(y, y, y, attn_mask=m, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s, V, L, d, n, h):
        super().__init__(); s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(L, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(n)]); s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, V, bias=False)
        s.register_buffer('m', torch.triu(torch.full((L, L), float('-inf')), 1))
    def forward(s, x):
        T = x.shape[1]; h = s.tok(x) + s.pos(torch.arange(T, device=x.device)); m = s.m[:T, :T]
        for b in s.blocks: h = b(h, m)
        return s.head(s.lnf(h))
model = GPT(a.V, a.L, a.d, a.layers, a.heads)
if a.init == 'gpt2':  # HF GPT-2 init: N(0, 0.02) weights/embeddings, zero biases, residual out-projections scaled by 1/sqrt(2*layers)
    for n_, q in model.named_parameters():
        if n_.endswith('bias'): nn.init.zeros_(q)
        elif 'ln' in n_: nn.init.ones_(q)
        else: nn.init.normal_(q, 0, 0.02 / ((2 * a.layers) ** 0.5 if (n_.endswith('out_proj.weight') or n_.endswith('mlp.2.weight')) else 1))
if a.tie: model.head.weight = model.tok.weight
if a.dtype == 'bf16': model = model.to(torch.bfloat16)
if a.dtype == 'fp64': model = model.to(torch.float64)
def zeropower(G, steps=5):
    # Newton-Schulz orthogonalization (Muon, Jordan et al. 2024)
    a_, b_, c_ = 3.4445, -4.7750, 2.0315
    X = G.float(); X = X / (X.norm() + 1e-7); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; B = b_ * A + c_ * A @ A; X = a_ * X + B @ X
    return (X.T if tr else X).to(G.dtype)
class Muon(torch.optim.Optimizer):
    def __init__(s, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for q in g['params']:
                if q.grad is None: continue
                st = s.state[q]; buf = st.setdefault('buf', torch.zeros_like(q.grad))
                buf.mul_(g['momentum']).add_(q.grad); u = q.grad.add(buf, alpha=g['momentum'])
                u = zeropower(u); q.add_(u, alpha=-g['lr'] * max(1, q.shape[0] / q.shape[1]) ** 0.5)
class Multi:
    def __init__(s, opts): s.opts = opts; s.param_groups = [g for o in opts for g in o.param_groups]
    def zero_grad(s, set_to_none=True): [o.zero_grad(set_to_none=set_to_none) for o in s.opts]
    def step(s): [o.step() for o in s.opts]
P = sum(q.numel() for q in model.parameters())  # parameters() dedups tied weights
hid = [q for n_, q in model.named_parameters() if q.ndim == 2 and 'blocks' in n_]
rest = [q for n_, q in model.named_parameters() if not (q.ndim == 2 and 'blocks' in n_)]
if a.opt == 'adam': opts = [torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))]
elif a.opt == 'muon': opts = [Muon(hid, lr=a.mlr), torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.98))]
elif a.opt == 'sgd': opts = [torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True)]
elif a.opt == 'lbfgs': opts = [torch.optim.LBFGS(model.parameters(), lr=1, history_size=50, max_iter=20, line_search_fn='strong_wolfe')]
scheds = [] if a.opt == 'lbfgs' else [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=[g['lr'] for g in o.param_groups], total_steps=a.steps, pct_start=0.05) for o in opts]
opt = Multi(opts)
bs = a.bs or a.N
def bits():
    with torch.no_grad():
        tot = 0.0
        for i in range(0, Xeval.shape[0], 2048):
            xb = Xeval[i:i+2048]; lo = model(xb[:, :-1]).float()
            nll = F.cross_entropy(lo.reshape(-1, a.V), xb[:, 1:].reshape(-1), reduction='sum').item() / math.log(2)
            tot += xb[:, 1:].numel() * math.log2(a.V) - nll
        return tot
t0 = time.time(); curve = []; start = 0
import os
if a.ckpt and os.path.exists(a.ckpt):
    ck = torch.load(a.ckpt, weights_only=False)
    model.load_state_dict(ck['model']); [o.load_state_dict(st) for o, st in zip(opts, ck['opts'])]
    [sc.load_state_dict(st) for sc, st in zip(scheds, ck['scheds'])]; start = ck['step']; curve = ck['curve']; torch.set_rng_state(ck['rng'])
    t0 -= ck['secs']; print(f'resumed at step {start}', flush=True)
ev = a.eval_every or max(1, a.steps // 20)
for step in range(start, a.steps):
    if a.budget and time.time() - t0 - (ck['secs'] if start else 0) > a.budget:
        torch.save({'model': model.state_dict(), 'opts': [o.state_dict() for o in opts], 'scheds': [sc.state_dict() for sc in scheds],
                    'step': step, 'curve': curve, 'rng': torch.get_rng_state(), 'secs': time.time() - t0}, a.ckpt)
        print(f'checkpointed at step {step}', flush=True); raise SystemExit(3)
    if a.packed: xb = allwin[torch.randint(0, allwin.shape[0], (bs,))]
    else:
        idx = torch.randint(0, a.N, (bs,)) if bs < a.N else torch.arange(a.N)
        xb = X[idx]
    def closure():
        opt.zero_grad(set_to_none=True); lo = model(xb[:, :-1])
        l = F.cross_entropy(lo.float().reshape(-1, a.V), xb[:, 1:].reshape(-1)); l.backward(); return l
    if a.opt == 'lbfgs': loss = opts[0].step(closure)
    else:
        loss = closure(); opt.step(); [sc.step() for sc in scheds]
    if step % ev == 0 or step == a.steps - 1:
        b = bits(); curve.append((step, b / P)); print(f'step {step} loss {loss.item():.4f} bpp {b/P:.3f} t {time.time()-t0:.0f}s', flush=True)
B = bits(); H = Xeval.shape[0] * (Xeval.shape[1] - 1) * math.log2(a.V)
out = dict(vars(a), P=P, mem_bits=B, H_bits=H, bpp=B / P, frac=B / H, secs=time.time() - t0, curve=curve,
           bpp_morris=(None if a.packed else (B + a.N * math.log2(a.V)) / P),  # packed: bpp already uses the stream baseline
           P_untied=P + (a.V * a.d if a.tie else 0))
print(json.dumps(out), flush=True)
if a.save: torch.save({'args': vars(a), 'state': model.state_dict(), 'data_seed': 1000 + a.seed, 'result': out}, a.save)
