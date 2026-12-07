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
- **Status:** SENT 2026-12-07 by monitor outreach fork to saeedm@meta.com (the corresponding author named on the arXiv PDF), with figures corrected to results/factors_report.md (bf16 -17%, not -35%; unverifiable 3.39e5 figure omitted)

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

- **Channel:** email to the corresponding author.
- **Status:** DRAFTED

**Subject:** Data point for your capacity-vs-hyperparameters discussion: init, untying, first-token accounting

> Your paper notes that measured capacity "depends critically on training hyperparameters" and leaves budget and
> optimizer effects to future work. In case it is useful, I measured those on uniformly random sequences with a
> one-factor-at-a-time design: GPT-2 vs PyTorch init −22%, Muon +4%, 5k→20k→100k steps 2.58→2.93→3.16
> bits/param, untied vs tied head −5% per parameter. I also reproduced Morris et al.'s smallest model at 3.32
> bits/param. Code, data and an independent verifier: https://github.com/Frostbyrne/bitcap

## 3. Nguyen, Norman, Reddy, "Meta-memorization and memorization scaling laws in transformers" (arXiv:2611.01564)

- **Channel:** email.
- **Status:** DRAFTED

**Subject:** Protocol effects that may explain part of the 0.5–1 vs 3.6 bits/param gap

> Short note: on uniformly random sequences, I find that initialization (−22%), parameter counting of tied vs
> untied embeddings, first-token accounting (+7.5% at N=200) and training budget each move bits/param by
> amounts comparable to cross-paper differences. Your threshold-based definition (90% per-token accuracy) is
> another such choice. Data and code: https://github.com/Frostbyrne/bitcap

## 4. "Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity" (arXiv:2604.24827)

- **Channel:** email to the corresponding author.
- **Status:** DRAFTED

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
