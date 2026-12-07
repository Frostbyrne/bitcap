| condition | bits/param | vs baseline | memorized bits |
|---|---|---|---|
| baseline (3 seeds) | 2.925 ± 0.098 | +0.0% | 18672 |
| PyTorch default init | 2.274 | -22.3% | 14516 |
| untied output head | 2.773 | -5.2% | 23382 |
| Muon instead of Adam | 3.045 | +4.1% | 19439 |
| pure bf16 training | 2.429 | -17.0% | 15504 |
| 5k steps (vs 20k) | 2.578 | -11.9% | 16458 |
| 80k steps | 3.186 | +8.9% | 20339 |
| lr 1e-3 (vs 3e-3) | 2.627 | -10.2% | 16771 |
| 100k steps (Actions run) | 3.162 | +8.1% | 20183 |
| Morris accounting, baseline | 3.144 | +7.5% |  |
