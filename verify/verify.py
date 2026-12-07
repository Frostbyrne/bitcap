#!/usr/bin/env python
"""Independent verifier for bitcap memorization-capacity checkpoints.

Written from the spec only (does not read or import src/cap.py).
Re-implements the GPT-2-style pre-LN forward pass with plain tensor ops in
float64, recomputes parameter counts, NLL, mem_bits and bpp, compares them to
the checkpoint's stored 'result', and runs two sanity controls.

Usage:
    nice -n 19 /home/frost/bitcap/.venv/bin/python /home/frost/bitcap/verify/verify.py CKPT [CKPT ...]
Options:
    --fresh-seed-offset K   seed for control (a) is data_seed + K (default 7919)
    --shuffle-seed S        seed for control (b) permutations (default 12345)
    --chunk B               sequences per forward chunk (default 256)
One JSON line per checkpoint is printed to stdout.
"""
import argparse
import json
import math
import sys

import torch

torch.set_num_threads(1)
DT = torch.float64
LN2 = math.log(2.0)

KNOWN_TOP = {"tok.weight", "pos.weight", "lnf.weight", "lnf.bias", "head.weight"}
BLOCK_SUFFIXES = [
    "ln1.weight", "ln1.bias",
    "att.in_proj_weight", "att.in_proj_bias",
    "att.out_proj.weight", "att.out_proj.bias",
    "ln2.weight", "ln2.bias",
    "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
]


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)  # biased variance, as in nn.LayerNorm
    return (x - mu) / torch.sqrt(var + eps) * w + b


def gelu_erf(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def attention(x, W_in, b_in, W_out, b_out, heads):
    B, T, d = x.shape
    hd = d // heads
    qkv = x @ W_in.t() + b_in  # [B,T,3d]
    q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]

    def split(t):
        return t.reshape(B, T, heads, hd).transpose(1, 2)  # [B,H,T,hd]

    q, k, v = split(q), split(k), split(v)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)  # [B,H,T,T]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    scores = scores - scores.amax(-1, keepdim=True)
    p = torch.exp(scores)
    p = p / p.sum(-1, keepdim=True)
    o = (p @ v).transpose(1, 2).reshape(B, T, d)
    return o @ W_out.t() + b_out


def forward(S, args, x):
    """x: int64 [B,T] -> logits float64 [B,T,V]."""
    T = x.shape[1]
    h = S["tok.weight"][x] + S["pos.weight"][:T].unsqueeze(0)
    for i in range(args["layers"]):
        p = f"blocks.{i}."
        a = layer_norm(h, S[p + "ln1.weight"], S[p + "ln1.bias"])
        h = h + attention(a, S[p + "att.in_proj_weight"], S[p + "att.in_proj_bias"],
                          S[p + "att.out_proj.weight"], S[p + "att.out_proj.bias"], args["heads"])
        m = layer_norm(h, S[p + "ln2.weight"], S[p + "ln2.bias"])
        m = gelu_erf(m @ S[p + "mlp.0.weight"].t() + S[p + "mlp.0.bias"])
        h = h + (m @ S[p + "mlp.2.weight"].t() + S[p + "mlp.2.bias"])
    h = layer_norm(h, S["lnf.weight"], S["lnf.bias"])
    return h @ S["head.weight"].t()


def per_seq_nll_bits(S, args, X, chunk):
    """Return float64 [N] per-sequence NLL in bits over the L-1 targets."""
    out = []
    with torch.no_grad():
        for s in range(0, X.shape[0], chunk):
            xb = X[s:s + chunk]
            logits = forward(S, args, xb[:, :-1])
            logp = logits - torch.logsumexp(logits, -1, keepdim=True)
            tgt = xb[:, 1:]
            nll_nats = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B,L-1]
            out.append(nll_nats.sum(-1) / LN2)
    return torch.cat(out)


def mem_stats(nll_seq, N, L, V):
    log2V = math.log2(V)
    nll = float(nll_seq.sum())
    H = N * (L - 1) * log2V
    per_seq_mem = (L - 1) * log2V - nll_seq
    return {
        "NLL_bits": nll,
        "H_bits": H,
        "mem_bits": H - nll,
        "mem_bits_clamped_per_seq": float(per_seq_mem.clamp_min(0).sum()),
        "mem_S_morris": N * L * log2V - nll,
        "bits_per_token_nll": nll / (N * (L - 1)),
    }


def count_params(state, args):
    L_ = args["layers"]
    expected = set(KNOWN_TOP)
    for i in range(L_):
        expected |= {f"blocks.{i}.{s}" for s in BLOCK_SUFFIXES}
    missing = sorted(expected - set(state))
    extra = sorted(set(state) - expected)
    n = {k: state[k].numel() for k in expected if k in state}
    P_untied = sum(n.values())
    embed = n.get("tok.weight", 0) + n.get("pos.weight", 0)
    head = n.get("head.weight", 0)
    tie = bool(args.get("tie", 1))
    P = P_untied - head if tie else P_untied
    # non-embedding: exclude token+position embeddings and the output head
    # (for tied models the head *is* the token embedding).
    P_nonemb = P_untied - embed - head
    return {"P": P, "P_untied": P_untied, "P_nonembedding": P_nonemb,
            "missing_keys": missing, "extra_keys": extra}


def cmp(mine, theirs):
    if theirs is None:
        return None
    theirs = float(theirs)
    a = abs(mine - theirs)
    r = a / abs(theirs) if theirs != 0 else (0.0 if a == 0 else float("inf"))
    return {"ours": mine, "theirs": theirs, "abs_diff": a, "rel_diff": r}


def verify(path, opt):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args, state, seed, res = ck["args"], ck["state"], ck["data_seed"], ck.get("result", {})
    V, L, d, N = args["V"], args["L"], args["d"], args["N"]
    tie = bool(args.get("tie", 1))
    notes = []

    pc = count_params(state, args)
    if pc["missing_keys"]:
        raise SystemExit(f"{path}: missing state keys {pc['missing_keys']}")

    # tied-weight consistency
    if tie:
        if not torch.equal(state["head.weight"], state["tok.weight"]):
            notes.append("tie=1 but head.weight != tok.weight; using head.weight as stored")
    else:
        if torch.equal(state["head.weight"], state["tok.weight"]):
            notes.append("tie=0 but head.weight == tok.weight")

    # extra keys: check the known causal-mask buffer 'm', flag anything else
    for k in pc["extra_keys"]:
        if k == "m":
            mref = torch.full((L, L), float("-inf")).triu(1)
            ok = state["m"].shape == mref.shape and torch.equal(state["m"].float(), mref)
            notes.append(f"buffer 'm' {tuple(state['m'].shape)} is standard causal mask: {ok} (not counted in P)")
        else:
            notes.append(f"unexpected state key '{k}' {tuple(state[k].shape)} not counted in P")

    S = {k: v.detach().to(DT) for k, v in state.items() if v.is_floating_point()}

    X = torch.randint(0, V, (N, L), generator=torch.Generator().manual_seed(seed))
    main = mem_stats(per_seq_nll_bits(S, args, X, opt.chunk), N, L, V)

    # control (a): fresh random data with a different seed
    fseed = seed + opt.fresh_seed_offset
    Xf = torch.randint(0, V, (N, L), generator=torch.Generator().manual_seed(fseed))
    fresh = mem_stats(per_seq_nll_bits(S, args, Xf, opt.chunk), N, L, V)
    fresh["seed"] = fseed
    fresh["frac_rows_identical_to_train"] = float((Xf == X).all(1).float().mean())

    # control (b): shuffle token order within each training sequence
    g = torch.Generator().manual_seed(opt.shuffle_seed)
    perm = torch.argsort(torch.rand(N, L, generator=g), dim=1)
    Xs = X.gather(1, perm)
    shuf = mem_stats(per_seq_nll_bits(S, args, Xs, opt.chunk), N, L, V)
    shuf["frac_positions_unchanged"] = float((Xs == X).float().mean())

    P = pc["P"]
    out = {
        "ckpt": path,
        "args": {k: args.get(k) for k in ("V", "L", "d", "layers", "heads", "N", "seed", "tie", "dtype", "steps")},
        "data_seed": seed,
        **{k: pc[k] for k in ("P", "P_untied", "P_nonembedding")},
        **main,
        "bpp": main["mem_bits"] / P,
        "bpp_clamped": main["mem_bits_clamped_per_seq"] / P,
        "bpp_morris": main["mem_S_morris"] / P,
        "compare": {
            "P": cmp(P, res.get("P")),
            "mem_bits": cmp(main["mem_bits"], res.get("mem_bits")),
            "H_bits": cmp(main["H_bits"], res.get("H_bits")),
            "bpp": cmp(main["mem_bits"] / P, res.get("bpp")),
        },
        "control_fresh": fresh,
        "control_shuffled": shuf,
        "notes": notes,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--fresh-seed-offset", type=int, default=7919)
    ap.add_argument("--shuffle-seed", type=int, default=12345)
    ap.add_argument("--chunk", type=int, default=256)
    opt = ap.parse_args()
    rc = 0
    for p in opt.ckpts:
        try:
            print(json.dumps(verify(p, opt)), flush=True)
        except Exception as e:  # keep going on other checkpoints
            print(json.dumps({"ckpt": p, "error": repr(e)}), flush=True)
            rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()
