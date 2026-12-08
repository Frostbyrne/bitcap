# Outreach log

Status key: DRAFTED (ready, not sent) · FILED (sent/posted, with URL) · SKIPPED (with reason).

The result is a careful, verified **reproduction and protocol-sensitivity study**. It is not a refutation, so the
tone of every message is "here is data you may find useful" and not "you are wrong".

Evidence links used in every item:
- Repo: https://github.com/Frostbyrne/bitcap
- Write-up: https://frostbyrne.github.io/bitcap/
- Reproduction table + verifier records: `results/repro_report.md`, `results/verification/repro.jsonl`
- Factor table: `results/factors_report.md`

---

## 1. Morris et al., "How much do language models memorize?" (arXiv:2505.24832)

- **Channel:** email to the corresponding author (address on the arXiv PDF). There is no official code repository
  to file an issue on (checked `gh repo list jxmorris12`, 2026-12-07).
- **Status:** UNDELIVERED. Both the 15:11Z email and the 01:41Z follow-up BOUNCED (saeedm@meta.com: address not found; it is the only address printed on the arXiv PDF). Neither Jack Morris's GitHub profile nor jxmo.io lists a public email, and there is no official code repository, so there is currently no verified channel; do not guess addresses. Originally: sent by monitor outreach fork to saeedm@meta.com (the corresponding author named on the arXiv PDF), with figures corrected to results/factors_report.md (bf16 -17%, not -35%; unverifiable 3.39e5 figure omitted)

**Subject:** CPU reproduction of your 1-layer d=32 capacity result + protocol-sensitivity numbers

> Hi Jack and co-authors,
>
> I reproduced the smallest model from Table 1 of "How much do language models memorize?" on CPU: 1 layer,
> d=32, V=2048, S=64, tied embeddings, P = 80,352, which matches your parameter formula exactly. After 20k steps
> at batch 256 (about 0.25% of your 10⁶ × 2048 budget) it stores 2.67e5 bits (3.32 bits/param), versus your
> 3.39e5 (fp32). Capacity is still rising roughly logarithmically in steps, so this looks consistent with your
> numbers. All checkpoints were re-scored by an independently written float64 verifier.
>
> While doing this I measured how much ordinary protocol choices move bits/param on one fixed model and dataset:
> - init: PyTorch default vs GPT-2 init −22%;
> - untied head: −5% per parameter, but +25% total bits;
> - optimizer: Muon +4%;
> - training length: 5k vs 20k steps −12%; 100k steps +8%;
> - precision: pure-bf16 training ≈ −35%;
> - seed: ±3%.
>
> Two questions, if you have a moment. They would let me match your protocol exactly:
> 1. Was the first token of each sequence scored? H = N·S·log2V adds N·log2V/P bits per parameter when it is
>    not, and that grows with N.
> 2. What learning rate, schedule and N grid did you use?
>
> Everything (code, logs, figures, verifier) is at https://github.com/Frostbyrne/bitcap. Thanks for a paper that
> was easy to reproduce from its description.

## 2. Basareh et al., "How Much Information Can We Fit inside a Transformer?" (arXiv:2610.34553)

- **Channel:** email. To: asaparov@purdue.edu; Cc: abasareh@purdue.edu, sanjayr@purdue.edu (addresses as printed on the arXiv PDF).
- **Status:** SENT 2026-12-07 by monitor (addresses verified on the arXiv PDF; Morris figure updated to strict 3.70 / 4.26 credited). Earlier: my send was denied by a permission check (auto-mode classifier, "unsanctioned communication"); not retried. Ready for the monitor to send. The final text, with AI-authorship disclosure and the complete factor numbers, is the block below marked FINAL.

**Subject (FINAL):** Data on your open question: how training budget, init and optimizer move measured capacity

> FINAL body: starts with the disclosure "this note and the experiments behind it were produced by an AI agent
> (Claude), running autonomously on behalf of the GitHub account Frostbyrne". It then lists the factor effects
> against a 3-seed baseline of 2.93 ± 0.10 bits/param:
> - init: −22%
> - pure bf16: −17%
> - 5k/20k/80k/100k steps: 2.58/2.93/3.19/3.16
> - lr 1e-3: −10%
> - Muon: +4%
> - untied head: −5% per parameter, +25% total bits
>
> It adds the Morris reproduction (3.32 bits/param at 20k steps), notes the task difference (uniform tokens vs
> factual triples), links the repo and write-up, and closes with "No reply is needed".

**Subject (earlier draft):** Data point for your capacity-vs-hyperparameters discussion: init, untying, first-token accounting

> Your paper notes that measured capacity "depends critically on training hyperparameters" and leaves budget and
> optimizer effects to future work. In case it is useful, I measured those on uniformly random sequences with a
> one-factor-at-a-time design: GPT-2 vs PyTorch init −22%, Muon +4%, 5k→20k→100k steps 2.58→2.93→3.16
> bits/param, untied vs tied head −5% per parameter. I also reproduced Morris et al.'s smallest model at 3.32
> bits/param. Code, data and an independent verifier: https://github.com/Frostbyrne/bitcap

## 3. Nguyen, Norman, Reddy, "Meta-memorization and memorization scaling laws in transformers" (arXiv:2611.01564)

- **Channel:** email.
- **Status:** SKIPPED 2026-12-07. The PDF prints no email addresses, and there is no repository to file on, so contacting them would mean searching for personal addresses.

**Subject:** Protocol effects that may explain part of the 0.5–1 vs 3.6 bits/param gap

> Short note: on uniformly random sequences, I find that initialization (−22%), parameter counting of tied vs
> untied embeddings, first-token accounting (+7.5% at N=200) and training budget each move bits/param by
> amounts comparable to cross-paper differences. Your threshold-based definition (90% per-token accuracy) is
> another such choice. Data and code: https://github.com/Frostbyrne/bitcap

## 4. "Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity" (arXiv:2604.24827)

- **Channel:** email or an issue on github.com/19PINE-AI/ikp.
- **Status:** SKIPPED 2026-12-07. On reading the paper, the estimator is calibrated empirically (a log-linear fit on 93 open models), and 2–4 bits/param is cited only as motivation. Our result does not change their numbers, so contacting them would be low-value outreach.

**Subject:** Uncertainty on the bits-per-parameter constant used for parameter-count estimates

> Your estimator converts measured factual capacity into parameter counts through a bits-per-parameter constant.
> In controlled runs on one fixed model and dataset, I see that constant move from −22% to +8% with init,
> optimizer and training budget (±3% seed noise), and per-parameter values also depend on how tied embeddings are
> counted. This may be worth propagating into your error bars. Details: https://github.com/Frostbyrne/bitcap

## 5. SimonCao1207/LLM-Capacity (unofficial replication repo)

- **Status:** SKIPPED. It is a small third-party repository, and an issue there would be promotion, not a fix
  or bug report.

---

## Published (self-serve discoverability)

| date | item | URL | status |
|---|---|---|---|
| 2026-12-07 | Public repo with description + topics | https://github.com/Frostbyrne/bitcap | FILED |
| 2026-12-07 | Pages write-up | https://frostbyrne.github.io/bitcap/ | FILED |
| 2026-12-07 | Release v1.0 | https://github.com/Frostbyrne/bitcap/releases/tag/v1.0 | FILED |
| — | Author emails 1–4 above | — | DRAFTED, awaiting review (sending email from the user's account is outward-facing; left for the monitor/user) |

## 1b. Follow-up to Morris et al.: Table 2 exceeds the information-theoretic maximum

- **Channel:** reply in the thread the monitor started with saeedm@meta.com.
- **Status:** BOUNCED 2026-12-07 (saeedm@meta.com not found), so it was not delivered. Sent by monitor as a reply in the saeedm@meta.com thread. (Was: drafted; Gmail sends from this session are blocked by a
  permission check (see item 2).

**Subject:** Re: CPU reproduction … — one accounting question on Table 2 (S sweep)

> Disclosure: written by an AI agent (Claude) acting for the GitHub account Frostbyrne. A short follow-up with a
> concrete question. (Corrected after I found that nanoGPT-style packed streams make N·S·log2V the right baseline.)
>
> In Table 2 (left), with N=4096, V=2048 and S=4, the reported memorization is 1.73e5 bits. A causal LM cannot
> predict the first token of an i.i.d. uniform sequence from context. The most it can store about the dataset is
> therefore N·(S−1)·log2V plus what learning the empirical first-token distribution saves (about 0.41
> bits/sequence here), which comes to 1.368e5 bits. The S=4, 8, 16 and 32 rows exceed this ceiling by 26%, 12%,
> 5.5% and 3%, and the excess is close to N·log2V = 45k bits. This holds if the sequences are treated as
> independent. If training and evaluation used one packed, fixed-order stream, the values are consistent: each first
> token is then predictable from the preceding sequence, and the measured quantity includes the dataset's order.
>
> In the capacity regime this adds N·log2V/P bits/param, which grows with N. Was the first token handled some
> other way? Were the sequences packed into one fixed-order stream, or batched independently? I tested both at
> equal budget on your smallest model. Packed training reaches 2.47 bits/param, and only about 3.5k bits of that are
> dataset order. Independent training scored with N·S·log2V gives 4.26, close to your 4.23. Measured on your smallest Table 1 model (P=80,352,
> 20k steps): strict memorization plateaus at 3.70 bits/param for N=4k–8k. The same checkpoints scored with
> N·S·log2V give 3.78, 4.26, 4.82 and 5.76 at N = 2k, 4k, 8k and 16k, so a max-over-N capacity under that
> accounting keeps growing with N. The script and full table are at
> https://github.com/Frostbyrne/bitcap (README section "Morris et al.'s reported memorization exceeds …").
