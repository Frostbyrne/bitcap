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
p.add_argument('--threads', type=int, default=2); p.add_argument('--opt', default='adam')
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
g = torch.Generator().manual_seed(1000 + a.seed)
X = torch.randint(0, a.V, (a.N, a.L), generator=g)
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
        T = x.shape[1]; h = s.tok(x) + s.pos(torch.arange(T)); m = s.m[:T, :T]
        for b in s.blocks: h = b(h, m)
        return s.head(s.lnf(h))
model = GPT(a.V, a.L, a.d, a.layers, a.heads)
if a.dtype == 'bf16': model = model.to(torch.bfloat16)
P = sum(q.numel() for q in model.parameters())
opt = (torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98)) if a.opt == 'adam' else None)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
bs = a.bs or a.N
def bits():
    with torch.no_grad():
        tot = 0.0
        for i in range(0, a.N, 2048):
            xb = X[i:i+2048]; lo = model(xb[:, :-1]).float()
            nll = F.cross_entropy(lo.reshape(-1, a.V), xb[:, 1:].reshape(-1), reduction='sum').item() / math.log(2)
            tot += xb[:, 1:].numel() * math.log2(a.V) - nll
        return tot
t0 = time.time(); curve = []
for step in range(a.steps):
    idx = torch.randint(0, a.N, (bs,)) if bs < a.N else torch.arange(a.N)
    xb = X[idx]; lo = model(xb[:, :-1])
    loss = F.cross_entropy(lo.float().reshape(-1, a.V), xb[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % max(1, a.steps // 20) == 0 or step == a.steps - 1:
        b = bits(); curve.append((step, b / P)); print(f'step {step} loss {loss.item():.4f} bpp {b/P:.3f} t {time.time()-t0:.0f}s', flush=True)
B = bits(); H = a.N * (a.L - 1) * math.log2(a.V)
out = dict(vars(a), P=P, mem_bits=B, H_bits=H, bpp=B / P, frac=B / H, secs=time.time() - t0, curve=curve)
print(json.dumps(out), flush=True)
