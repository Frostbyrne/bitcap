# Lab notes (running)

- s1–s3 used PyTorch default init (Embedding ~ N(0,1)) and an UNTIED output head counted in P.
  Morris et al. use HF GPT-2: tied embeddings counted once, N(0,0.02) init.
- Local check (d16 L1 V128 N152, 3k steps Adam): torch init 2.04 bpp -> GPT-2 init 2.35 bpp (+15%).
- Tied-counting alone rescales untied numbers by P_untied/P_tied (1.32x for d16 V128).
- Optimizer (untied, torch init, d16 L1, 40k-160k steps): Adam 2.43-2.52, Muon 2.60-2.69, L-BFGS 2.40, fp64 = fp32.
- Pure-bf16 training (no fp32 master weights) loses ~35% capacity (1.6 vs 2.46).
- Morris Table 1 decomposition: no emb/body split (emb ~2.9-4.0, body ~3.6-4.0 bits/param depending on weighting).

## Literature spread to explain (bits/param, all "capacity")
- Morris et al. 2505.24832: 3.51 (bf16) / 3.83 (fp32); GPT-2, tied emb counted once, V=2048, S=64, 1e6 steps x 2048 batch, Adam; H = N*S*log2V (first-token handling unstated).
- Allen-Zhu & Li: ~2 (facts, 1000 exposures); ~1 at 100 exposures.
- Basareh et al. 2610.34553: 2.04-2.19 (facts, all params incl. embeddings, 40k full-batch steps, bf16 mixed).
- Nguyen, Norman, Reddy 2611.01564: 0.5-1 (binary sequences, Zipf sampling, 90%-accuracy threshold, Adam lr1e-3, P undefined).
None of these isolates init / optimizer / parameter counting / first-token accounting / precision. (checked 2026-12-07)
