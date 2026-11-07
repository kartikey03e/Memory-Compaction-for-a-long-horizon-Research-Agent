# P7a pre-registration — M-IV′ on fresh RMB seeds

Written and committed **before** any P7a experiment ran. The code, prompts and parameters are frozen
at the commit that contains this file. Each experiment records its git commit, prompt ids, model
digest, and the embedder and tokenizer revisions.

**Driver:** `scripts/run_p7a.py`. **Analysis:** `scripts/analyze_p7a.py`. Both are committed with
this file. The analysis was checked only on dev data (`--dry-run` on held-out dev run
`exp_a2f053fab95c`).

## Runs

| Run | Seeds | Methods | B | R |
|---|---|---|---|---|
| E1 | 120–139 | truncation, naive_summary, M-I, M-II, M-III, M-IV2, M-IV2@with_relations, M-IV, uncompacted, full_history | 150, 400, 1000 | 400 |
| S2 | 120–129 | M-IV2@m4_render (paired with E1's M-IV2 rows) | 400 | 400 |

## Background

P6 (`docs/P6_results.md`) did not support H1 for M-IV. A diagnosis on dev seeds
(`docs/M4_diagnosis.md`) found that M-IV failed for two design reasons, not because of a bug:
- rendering overhead (about 35 tokens per stored unit);
- an inaccurate Qwen relation layer.

M-IV′ (`M-IV2`, `src/memcomp/methods/m4v2.py`) was developed **on dev seeds 0–19 only**
(`docs/M4v2_dev.md`).

**The P6 test seeds 100–119 are not reused for confirmation.** They have already informed the
diagnosis indirectly, through the P6 results.

## What M-IV′ is (frozen configuration)

- **Same pipeline as M-IV:** claim extraction → exact consolidation → validity from the extractor's
  marks → scores → greedy density knapsack with exact repair and fill.
- **Compact rendering:** `#alias Type: [validity] content (Mon D) [replaces #x]`.
  - An alias appears only on units that another unit references.
  - "Fact" and "current" are implicit.
  - Only one date is shown.
  - Everything is charged against B.
- **`relations=False`:** no LLM relation classification. This was chosen on dev seeds 0–9. It is the
  main change of substance from M-IV.
- **All other parameters are at the `PARAMS` defaults in `m4v2.py`.** No further tuning is allowed
  after this file is committed.

## Research question

At an identical storage budget B, do typed, dated, validity-marked claims selected by a budgeted
optimizer (M-IV′) support better long-horizon question answering than simpler memory methods?

## Primary hypothesis (H1′)

**Setting:** RMB **fresh test seeds 120–139**, R = 400, for each B ∈ {150, 400, 1000}.

**Hypothesis:** `acc_det(M-IV′) − acc_det(X) > 0` for X ∈ {truncation, naive_summary, M-I, M-II, M-III}.

**Test:**
- The family, test and correction are identical to P6 H1: 15 comparisons, Holm–Bonferroni,
  α = 0.05 two-sided.
- Paired cluster bootstrap over instances: 10,000 resamples, seed 0, p capped at 1.
- H1′ is "supported" only if all 15 corrected comparisons are significant and favour M-IV′.
- Otherwise each comparison is reported individually.

**Expectations stated in advance from dev data (not part of the test):**

| B | Expectation on dev seeds 0–9 |
|---|---|
| 150 | M-IV′ is likely to **lose** to naive_summary (0.64 vs 0.47) and to M-II (0.52). H1′ as a whole is therefore expected to fail. |
| 400 | M-IV′ led (0.94 vs M-II 0.88). |
| 1000 | Held-out dev seeds 10–19: M-IV′ 0.95 vs M-III 0.96 and M-II 0.90 (`docs/M4v2_dev.md`). |

**Held-out dev seeds 10–19 summary:** 8 of 15 comparisons favour M-IV′ and 1 goes against it. The advantage over M-II rests entirely on temporal questions.

We keep the full 15-comparison family anyway, so that P7a is directly comparable with P6. We do not
narrow the hypothesis to the budgets where dev looked favourable.

## Secondary (reported, not confirmatory; Holm within each family)

- **S1 — relation graph contribution.** M-IV′ vs `M-IV2@with_relations` at B ∈ {150, 400, 1000},
  seeds 120–139.
  - Dev expectation: with_relations is worse.
  - A result in that direction means the relation graph does not earn its token cost with Qwen-7B
    labels.
- **S2 — rendering contribution.** M-IV′ vs `M-IV2@m4_render` at B = 400, seeds 120–129.
- **Other metrics:** retention, stale-answer rate, and evidence recall vs B, with the same bootstrap.
- **Reference rows:** M-IV (P6 configuration), `uncompacted` and `full_history` are reported without
  tests.

## Exploratory

- **Per-question-type breakdowns.** Temporal questions are examined in particular, because the dev
  advantage there comes from M-IV′ keeping a date.
- **A temporal-free H1′ variant:** the same comparisons with temporal questions excluded, reported
  descriptively. It shows how much of any advantage depends on dates alone.

## Fixed design choices (unchanged from P6)

- **LLM:** qwen2.5:7b (Q4_K_M) via Ollama, temperature 0, seed 42, num_ctx 8192, sequential requests.
- **Extraction:** prompt v2, chunked at 250 tokens, user turns only.
- **Retrieval:** hybrid (BM25 + MiniLM, RRF k = 60), shared by M-I…M-IV′.
- **Baselines:** at their P6 defaults. Nothing about them is tuned.
- **Scoring:** deterministic scorer only. The Qwen judge is not used for P7a.
- **Run discipline:** the same as P6 amendments A1 and A2. Runs are detached and resumable, with the
  embedding-worker fix. Void runs are excluded and listed.

## Known threats to validity (stated in advance)

- **RMB is synthetic and template-based.** M-IV′'s configuration was chosen on RMB dev seeds, so
  P7a tests generalisation to new RMB instances, **not** to natural research conversations. Fitting
  RMB's templates (for example, the date advantage on temporal questions) is the largest threat.
- **Asymmetric development effort.** M-IV′ was developed after seeing P6, while the baselines were
  not tuned. A win shows that this design beats these baselines at their defaults. It does not show
  that the design is better than equally-tuned alternatives.
- **Shared model.** One 7B model extracts, summarises and answers for every method, so its errors
  are correlated across methods.
- **Modest power.** 20 instances × 13 questions is a small sample.
- **Possible multiple-testing concern.** P7a follows a failed P6. Both results will be reported
  together, and P7a does not replace P6.

## Amendments

None yet. Any change after this commit is added here with its date and reason, as in P6.
