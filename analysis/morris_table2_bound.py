# Check Morris et al. (arXiv:2505.24832v3) Table 2 "Memorized" values against the information-theoretic maximum
# achievable when the first token of each uniformly random sequence has no context.
#   - tokens 2..S: at most log2 V bits each              -> N*(S-1)*log2V
#   - token 1 (no context, or a shared BOS context): the model can at best learn the empirical first-token
#     distribution of the N training sequences; the saving vs uniform is N*log2V - sum_i -log2(c_i/N)
#     (computed exactly below by simulation; ~0.4-0.6 bits/sequence at N=4096).
import math, random
N = 4096
def first_token_bonus(V, trials=20, seed=0):
    rng = random.Random(seed); tot = 0.0
    for _ in range(trials):
        c = [0] * V
        for _ in range(N): c[rng.randrange(V)] += 1
        emp = -sum(k * math.log2(k / N) for k in c if k)
        tot += N * math.log2(V) - emp
    return tot / trials
S_rows = [(4, 1.73e5, 1.80e5), (8, 3.54e5, 3.60e5), (16, 7.15e5, 7.21e5), (32, 1.44e6, 1.44e6), (64, 2.29e6, 2.36e6), (128, 2.36e6, 2.39e6), (256, 2.44e6, 2.45e6)]
V_rows = [(128, 1.49e6, 1.49e6), (512, 1.71e6, 1.67e6), (1024, 1.95e6, 1.90e6), (2048, 2.39e6, 2.36e6), (4096, 3.13e6, 3.15e6)]
print("S sweep (V=2048, N=4096): S | reported | max possible (no first-token credit) | reported/max")
b = first_token_bonus(2048)
for S, rep, exp in S_rows:
    mx = N * (S - 1) * 11 + b
    print(f"{S:4d} | {rep:.3g} | {mx:.4g} | {rep / mx:.3f} {'EXCEEDS' if rep > mx else ''}")
print(f"(first-token empirical-distribution bonus at V=2048, N=4096: {b:.0f} bits = {b / N:.2f} bits/seq)")
print("V sweep (S=64, N=4096): V | reported | max possible | reported/max")
for V, rep, exp in V_rows:
    mx = N * 63 * math.log2(V) + first_token_bonus(V)
    print(f"{V:5d} | {rep:.3g} | {mx:.4g} | {rep / mx:.3f} {'EXCEEDS' if rep > mx else ''}")
