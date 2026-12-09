# bitcap: "3.6 bits per parameter" is a protocol, not a constant

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25011732.svg)](https://doi.org/10.5281/zenodo.25011732)

How much can a transformer memorize per parameter? The most cited answer is **≈3.6 bits/param**
(Morris et al., *How much do language models memorize?*, arXiv:2505.24832, ICML 2026 oral). Other recent work reports
≈2 (Allen-Zhu & Li; Basareh et al., arXiv:2610.34553) and 0.5–1 (Nguyen et al., arXiv:2611.01564), and the
number has been used as a fixed constant, for example to estimate parameter counts of closed models.

This repository measures memorization capacity of small GPT-2-style transformers on uniformly random token
sequences entirely on CPU (GitHub Actions + a 2-core budget). It checks every number with an independently
written float64 verifier and changes one protocol choice at a time.

**Findings**

1. **Morris et al. reproduce, as far as a CPU budget allows.** We trained their smallest model exactly
   (1 layer, d=32, V=2048, S=64, tied embeddings; P = 80,352, which matches their parameter formula). After
   20k steps at batch 256, about 0.25% of their 10⁶ × 2048 sequence presentations, it stores up to **2.97·10⁵ bits =
   3.70 bits/param** (strict accounting, N = 4096–8192). Scored with the paper's accounting, the same checkpoint
   gives 4.26, against their reported 4.23 (fp32).
2. **On the same model and the same random data, ordinary protocol choices move the measured bits/param by
   −22% to +9% at V=128, and by up to −46% at the paper's own scale.** These choices are initialization (−22%), precision (pure bf16 −17%), training length (−12% at 5k, +9% at 80k steps),
   learning rate (−10%), tied-vs-untied output head and optimizer (Muon +4%). Seed-to-seed spread is ±3%. Most of these choices go unreported in the capacity
   literature.
3. **Morris et al.'s numbers are only consistent with a fixed-order, packed training stream, where a model also
   memorizes which sequence follows which.** If the N sequences are treated as independent, as in shuffled
   training, their own Table 2 reports up to 26% more memorization than is information-theoretically
   possible. In a packed stream like nanoGPT's, which the unofficial replication uses, every token, including each
   sequence's first, has context, and N·S·log₂V is the right baseline. The paper does not say which protocol it
   used. The difference matters: on their smallest model, order-free (per-sequence) memorization plateaus at 3.70
   bits/param, and the order information a packed stream adds is worth up to N·log₂V bits more, a quantity that
   grows with N (see the section on Morris et al.'s reported memorization). Tested at equal budget, packed
   training learns only about 3.5k bits of order (1.8% of what it memorizes) and reaches 2.47 bits/param. The
   paper's 4.23 is matched only by independent training scored with first-token credit (4.26). That favours the
   credit reading, with the caveat that their training budget is about 400× ours.
4. **"Bits per parameter" depends on what you count.**
   - Untying the output head stores 25% *more* bits in total but 5% *fewer* per parameter.
   - Using N·S·log₂V as the baseline for independent sequences, which credits each unpredictable first token,
     adds N·log₂V/P. That is +7.5% here, and it grows linearly with dataset size N. A "maximum over N"
     capacity under that accounting is therefore biased toward large N.
5. **Capacity keeps creeping up with training budget, roughly logarithmically.** The values are 2.58 (5k steps),
   2.93 (20k), 3.19 (80k) and 3.16 (100k), so growth is slowing and has nearly flattened by 80–100k steps for a
   6.4k-parameter model. Within each run, the end-of-run plateau is set by the learning-rate schedule annealing to zero.

Morris et al.'s reported numbers line up with ours when their N·S·log₂V baseline is used. Order-free
memorization of the same models is measurably lower: 3.70 rather than 4.26 bits/param at N=4096 on the smallest
model, and the gap grows with N. Whether that gap is real memorization of dataset order (packed stream) or an
accounting credit (independent sequences) depends on a protocol detail the paper does not state. More broadly, a single bits/param
figure is only meaningful together with its protocol. Cross-paper comparisons (3.6 vs 2 vs 0.5–1) mix protocols.

![one factor at a time](results/factors_report.png)

## Morris et al.'s reported memorization requires a packed, fixed-order stream (or credits the first token)

Table 2 (left) of arXiv:2505.24832v3 (`analysis/table02_memorization_pred.tex`, copied from the paper's source)
reports *measured* memorization for a 2-layer, d=128 model trained on N=4096 uniformly random sequences of
length S, with V=2048. When the first token of a sequence has no context, a model can store at most:

- log₂V bits for each of the S−1 tokens that have a context;
- for the first token, only what the empirical first-token distribution of the training set saves over uniform.
  Computed exactly, that is 0.41 bits per sequence here.

So mem ≤ N·(S−1)·log₂V + 0.41·N. `analysis/morris_table2_bound.py` compares this ceiling with the reported values:

| S | reported "Memorized" | maximum possible | reported / max |
|---|---|---|---|
| 4 | 1.73·10⁵ | 1.368·10⁵ | **1.26** |
| 8 | 3.54·10⁵ | 3.171·10⁵ | **1.12** |
| 16 | 7.15·10⁵ | 6.775·10⁵ | **1.055** |
| 32 | 1.44·10⁶ | 1.398·10⁶ | **1.03** |
| 64 | 2.29·10⁶ | 2.84·10⁶ | 0.81 |

The excess shrinks like 1/S and matches N·log₂V within a few percent. There are two readings:

- **(a) Independent sequences.** The sequences are independent, as with per-sequence batching and shuffling,
  and the code length was measured over S−1 tokens and subtracted from N·S·log₂V. That credits an unpredictable
  first token as memorized.
- **(b) Packed stream.** Training and evaluation used one packed stream in a fixed order, as nanoGPT-style code
  does. Then each sequence's first token is predicted from the previous sequence, which a model can memorize.
  N·S·log₂V is then the correct baseline, and the "memorization" includes the order of the dataset.

**Correction (2026-12-07).** An earlier version of this section presented only reading (a). The unofficial
replication [SimonCao1207/LLM-Capacity](https://github.com/SimonCao1207/LLM-Capacity) evaluates on aligned windows
of a packed stream (`src/evaluate.py`: `y = data[start+1 : start+1+block_size]`, `H_x = N_seq*block_size*log2(V)`),
which is reading (b). The paper does not say which it used. Under either reading, the quantity differs from order-free
memorization of N independent samples by up to N·log₂V bits, that is N·log₂V/P bits per parameter: about 2% for the Table 2 model at N=4096. It is potentially much larger for the
smallest Table 1 models if their capacity maximum occurred at large N, because the credit grows linearly in N.
The paper does not state its N grid. `results/nsweep*` measures the size of this effect directly on the smallest
model.

An adversarial review (a separate agent asked to refute this; it checked the full LaTeX source) found no
alternative explanation:
- **N is constant:** N=4096 is fixed for all rows (main.tex L334).
- **Columns are as labelled:** "Memorized" is the measurement and "Expected" the prediction (L329–334). Swapping
  them would make the excess larger.
- **Units:** nats would make it larger too.
- **Seeds:** averaging over seeds cannot raise values above the bound.
- **BOS token:** a BOS token cannot predict an independent first token.

It did flag one loophole: a single fixed-order packed stream, where each sequence's first token has the previous
sequence as context. The paper never says so, and its per-sequence framing (L161, L273) points the other way, but
nanoGPT-style code does exactly this. This is reading (b) above.

Side note from the same review: at S = 64, 128 and 256 the "Expected" column equals ≈3.54 × Params, not the stated
α = 3.642 × Params.

### Order-free memorization vs. the N·S·log₂V baseline, measured on the smallest model

We trained Morris et al.'s smallest model (P = 80,352) on N = 2048 to 16384 random sequences with the same
20k-step budget. Each model is scored both ways. The verifier agrees to within 3·10⁻⁷ on all four.

| N | strict bits/param | memorized bits | Morris-accounted bits/param | first-token credit (bits/param) |
|---|---|---|---|---|
| 2048 | 3.501 | 281280 | 3.781 | 0.280 |
| 4096 | 3.697 | 297045 | 4.258 | 0.561 |
| 8192 | 3.700 | 297333 | 4.822 | 1.121 |
| 16384 | 3.519 | 282760 | 5.762 | 2.243 |

![two accountings](results/nsweep_report.png)

Our models are trained on independent, shuffled sequences, so the "Morris-accounted" column is reading (a)
applied to them. It is **not** what a packed-stream model would achieve, because such a model would also have to
spend capacity learning the cross-boundary tokens. Order-free memorization plateaus near **3.70 bits/param**, about 2.97·10⁵ bits, for N = 4–8k. The first-token
credit is N·log₂V/P bits per parameter: +0.28 at N=2048, rising to +2.24 at N=16384. So, under reading (a), the value grows without bound with N: 3.78 → 4.26 → 4.82 → 5.76, and a max-over-N
"capacity" would be set by N rather than by the weights. Under reading (b) the extra bits are real but they
measure memorization of the dataset order. Either way, the paper's capacity is not the order-free per-sample
capacity of the model.
At N=4096 the Morris-accounted value of this run (4.26) happens to equal the paper's reported 4.23 for this model.
Whether the paper's Table 1 numbers carry this credit, and at which N, cannot be determined from the paper alone.

### Testing reading (b) directly: packed fixed-order training at equal budget

We trained the same model nanoGPT-style: one fixed-order stream, random-offset training windows and aligned
evaluation windows (`--packed 1`). Here every target has context, and N·S·log₂V is the correct baseline. The
independent verifier was extended for packed checkpoints (agreement ≤ 10⁻⁶). It also splits memorized bits into
within-sequence targets and cross-boundary targets, the first token of the next sequence, which is the only place
dataset-order information can live.

| N | packed stream: bits/param (total bits) | of which dataset-order bits (max possible) | independent, strict | independent + first-token credit |
|---|---|---|---|---|
| 2048 | 2.39 (192,192) | 3,538 (22,517) | 3.50 | 3.78 |
| 4096 | 2.47 (198,435) | 3,504 (45,045) | 3.70 | 4.26 |
| 8192 | 2.45 (197,209) | 3,531 (90,101) | 3.70 | 4.82 |
| 16384 | 2.14 (171,914) | 3,076 (180,213) | 3.52 | 5.76 |

At the same 20k-step budget:
- **Order information is tiny.** Packed models store about 3.5k bits of order, 1.8% of what they memorize, and
  this does not grow with N. Shuffling the sequence order removes 6–7k bits.
- **Within-sequence memorization is also lower.** It is about 1.9·10⁵ bits, against 2.97·10⁵ for independent
  training, because the model has to recognise each sequence at every offset.
- **Only one protocol lands on the paper's number.** Morris et al.'s 4.23 bits/param for this model is reproduced
  only by independent-sequence training scored with first-token credit (4.26 at N=4096). For a packed stream to
  explain the gap, order memorization would have to supply about N·log₂V = 45k bits at N=4096, more than 10× what
  it supplies here.

This favours reading (a) but does not prove it. Their budget is about 400× ours, and order memorization could grow
with much longer training. Their code would settle it.

## One factor at a time

Setup: 1 layer, d=16, V=128, L=64, N=200 random sequences, batch 128, Adam lr 3e-3 with one-cycle schedule,
tied embeddings counted once, GPT-2 init N(0, 0.02), 20k steps, fp32. Each row changes exactly one thing.

<!-- FACTORS_TABLE -->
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
<!-- /FACTORS_TABLE -->

Earlier exploratory sweeps (untied head, PyTorch init; `results/s1–s3.jsonl`) give consistent effects:
- **Muon vs Adam:** +7–10%.
- **L-BFGS vs Adam:** ≈0.
- **fp64 vs fp32:** ≈0.
- **Pure-bf16 training (no fp32 master weights):** about −35% (−17% in the controlled sweep).
- **Vocabulary size at fixed width:** weak effect (2.1–2.4 bits/param for V = 32–512 at 10k steps, untied, PyTorch init).

## Reproduction of Morris et al., smallest model

![reproduction](results/repro_report.png)

| N | lr | bits/param | memorized bits | Morris accounting |
|---|---|---|---|---|
| 512 | 1e-3 | 3.113 | 250,158 | 3.183 |
| 512 | 3e-3 | 3.311 | 266,014 | 3.381 |
| 1024 | 1e-3 | 3.191 | 256,436 | 3.332 |
| 1024 | 3e-3 | 3.319 | 266,727 | 3.460 |

Paper (Table 1, same architecture): 3.39·10⁵ bits fp32 (4.23 bits/param) and 3.16·10⁵ bf16 (3.93), after 10⁶
steps at batch 2048. All four of our checkpoints were re-scored by the independent verifier, with agreement
≤ 2·10⁻⁷ relative. See `results/verification/repro.jsonl`.

## The same factors at the reproduction scale

Model: Morris et al.'s smallest configuration (1 layer, d=32, V=2048, S=64), N=1024, 20k steps, batch 256,
Adam lr 3e-3. Each row changes one thing from the tied, GPT-2-init baseline. All rows were re-scored by the
independent verifier (agreement ≤ 2·10⁻⁷).

| condition | P | bits/param | vs baseline | memorized bits |
|---|---|---|---|---|
| baseline, seeds 0 and 1 | 80,352 | 3.319 / 3.418 (mean 3.37) | — | 266,727 / 274,643 |
| PyTorch default init (N(0,1) tied embeddings) | 80,352 | 1.814 | −46% | 145,742 |
| untied output head | 145,888 | 2.977 | −12% per param | 434,309 (+60% total bits) |
| Muon instead of Adam | 80,352 | 3.216 | −5% | 258,441 |

At the paper's scale the initialization effect roughly doubles to −46%. Untying the head changes
"bits per parameter" and "bits stored" in opposite directions: −12% and +60%. Muon's small gain at V=128 does not
carry over at this scale (single seed).

![reproduction-scale factors](results/repro_factors_report.png)

## Training budget

![budget](results/budget_report.png)

At 100k steps (d=16, tied, GPT-2 init): Adam 3.16, Muon 3.26, Adam lr 1e-3 2.97, and Adam with N=400 3.37
(3.80 under Morris accounting).

## Method

Model: GPT-2-style pre-LN transformer (`src/cap.py`), trained on N sequences of L tokens drawn uniformly from V.

Memorized bits = N·(L−1)·log₂V − NLL_bits(training set). With uniform data nothing can generalize, so every bit
below the uniform code length is information about this particular training set that is stored in the weights.
P counts unique parameters, so tied embeddings are counted once, matching Morris et al.

**Verification.** `verify/verify.py` was written from a specification by a separate agent that never saw the
training code. It re-implements the forward pass in float64 without `nn` modules, re-derives P and memorized
bits from the saved checkpoints, and runs two controls:
- **Fresh data:** the model on a newly drawn random dataset.
- **Shuffled:** each training sequence's tokens shuffled.

Both controls give strongly negative "memorization". Records are in `results/verification/`. The one exception to ≤4·10⁻⁷ agreement is the pure-bf16 checkpoint (9·10⁻⁴), because the training code scores it with bf16 arithmetic while the verifier upcasts the same weights to float64.

**Compute.** All runs are CPU only: GitHub Actions chains of ≤30-minute stages with bit-exact checkpoint/resume
(`.github/workflows/chain.yml`, `src/chainjob.py`), plus a 2-core local budget (`src/localchain.sh`).

## Reproduce one number in ~1 hour on a laptop

```
pip install numpy torch --index-url https://download.pytorch.org/whl/cpu
python src/cap.py --V 128 --L 64 --d 16 --layers 1 --tie 1 --init gpt2 --N 200 --bs 128 --steps 20000 --lr 3e-3 --save m.pt
python verify/verify.py m.pt
```

## Limitations

- **Small models only.** Models are small (6k–80k parameters). Effects could shrink or grow at the 10⁵–10⁷
  scale of Morris et al.'s larger models.
- **Shorter budget than the paper.** Our budget is ≤0.5% of Morris et al.'s per model. "Capacity" here is
  memorization achieved under a stated budget, which is what any finite experiment measures.
- **Unstated details in Morris et al.** Their learning rate, schedule, N grid and first-token handling are not
  stated. Our reproduction fixes these explicitly, so the comparison is with their reported numbers, not their
  exact runs.
- **Few seeds.** Factor effects are single runs except the 3-seed baseline. Effects smaller than about ±3% (one
  seed s.d.) are not resolved.

## Citation

See `CITATION.cff`. Lab notes, including dead ends, are in `NOTES.md`.
