# Decompose Morris et al. (2505.24832) Table 1 capacities into embedding vs body contributions.
import numpy as np
V, S = 2048, 64
rows = [(1,32,3.39e5,3.16e5),(1,64,7.27e5,6.93e5),(1,128,1.71e6,1.69e6),(1,256,4.15e6,3.83e6),
        (2,32,3.87e5,3.31e5),(2,64,9.60e5,9.27e5),(2,128,2.66e6,2.60e6),(2,256,8.49e6,7.76e6),
        (4,32,4.65e5,3.99e5),(4,64,1.34e6,1.14e6),(4,128,4.02e6,3.75e6),(4,256,1.36e7,1.30e7),
        (8,32,5.12e5,4.85e5),(8,64,2.05e6,1.71e6),(8,128,7.23e6,6.49e6),(8,256,2.71e7,2.51e7)]
L = np.array([r[0] for r in rows]); d = np.array([r[1] for r in rows]); c32 = np.array([r[2] for r in rows]); c16 = np.array([r[3] for r in rows])
Pemb = V*d + S*d; Pbody = L*(12*d**2 + 13*d) + 2*d; P = Pemb + Pbody
for name, c in [('fp32', c32), ('bf16', c16)]:
    A = np.stack([Pemb, Pbody], 1); coef, res, *_ = np.linalg.lstsq(A, c, rcond=None)
    pred = A @ coef; r1 = c / P
    print(f"{name}: bits/emb-param {coef[0]:.2f}  bits/body-param {coef[1]:.2f}  rel-RMSE 2-coef {np.sqrt(np.mean((pred/c-1)**2)):.3f}  vs 1-coef(mean ratio {r1.mean():.2f}) rel-RMSE {np.sqrt(np.mean((r1.mean()*P/c-1)**2)):.3f}")
    # relative-error weighted fit
    W = 1/c; coefw = np.linalg.lstsq(A*W[:,None], c*W, rcond=None)[0]
    print(f"   rel-weighted: emb {coefw[0]:.2f} body {coefw[1]:.2f}; emb fraction of params range {Pemb.min()/P[Pemb.argmin()]:.2f}..{(Pemb/P).max():.2f}")
for i in range(16): print(L[i], d[i], f"emb_frac {Pemb[i]/P[i]:.2f}  bpp32 {c32[i]/P[i]:.2f}")
