# P6 results — memory compaction experiments

The analysis follows `docs/P6_preregistration.md` (including amendments A1 and A2). It was produced by
`scripts/analyze_p6.py`. Tables and figures are in `docs/p6_results/`.

**Runs analysed**

| Experiment | Run | Rows |
|---|---|---|
| E1 | `exp_6212599c60e7` | 5,200 |
| E2 | `exp_80c829908d5d` | 2,080 |
| E3 | `exp_be4c1789c4b0` | 780 |
| E4 | `exp_7d09ce259856` | 144 |
| E5 | 300 E1 rows | — |

- **Void runs, not analysed:** `exp_2ef2bda977ae` and `exp_5fb335dc2346` (see A1 and A2).
- **Builds:** 0 failed out of 742.
- **Worker:** 0 embedding-worker restarts.
- **Determinism check:** E3 re-ran full M-IV at B=400 on 10 seeds. It matched E1 exactly on all
  130 questions, with the same stored tokens and the same correctness.

## Headline

**H1 is not supported.** At equal storage budget, M-IV is significantly worse than every non-trivial
baseline at B = 150 and B = 400. It is better than four of the five at B = 1000, but significantly
worse than M-III there. Overall, provenance-aware typed graph compaction did not beat simpler methods
when memory is scarce, which is the regime it was designed for.

## H1 — confirmatory (E1, RMB test seeds 100–119, R = 400, deterministic accuracy)

M-IV minus baseline. The test is a paired cluster bootstrap (10,000 resamples, n = 20 instances,
260 questions), with Holm correction over all 15 comparisons.

| B | vs | M-IV | baseline | diff | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| 150 | truncation | 0.196 | 0.165 | +0.031 | [−0.004, +0.065] | 0.086 |
| 150 | naive_summary | 0.196 | 0.646 | **−0.450** | [−0.492, −0.408] | 0.002 |
| 150 | M-I | 0.196 | 0.627 | **−0.431** | [−0.496, −0.358] | 0.002 |
| 150 | M-II | 0.196 | 0.512 | **−0.315** | [−0.369, −0.258] | 0.002 |
| 150 | M-III | 0.196 | 0.515 | **−0.319** | [−0.365, −0.277] | 0.002 |
| 400 | truncation | 0.412 | 0.331 | **+0.081** | [+0.023, +0.139] | 0.012 |
| 400 | naive_summary | 0.412 | 0.788 | **−0.377** | [−0.442, −0.315] | 0.002 |
| 400 | M-I | 0.412 | 0.754 | **−0.342** | [−0.392, −0.289] | 0.002 |
| 400 | M-II | 0.412 | 0.865 | **−0.454** | [−0.508, −0.400] | 0.002 |
| 400 | M-III | 0.412 | 0.735 | **−0.323** | [−0.381, −0.265] | 0.002 |
| 1000 | truncation | 0.927 | 0.331 | **+0.596** | [+0.562, +0.627] | 0.002 |
| 1000 | naive_summary | 0.927 | 0.842 | **+0.085** | [+0.042, +0.131] | 0.002 |
| 1000 | M-I | 0.927 | 0.754 | **+0.173** | [+0.123, +0.227] | 0.002 |
| 1000 | M-II | 0.927 | 0.881 | **+0.046** | [+0.019, +0.077] | 0.011 |
| 1000 | M-III | 0.927 | 0.977 | **−0.050** | [−0.089, −0.012] | 0.022 |

Summary of the 15 comparisons:

- 5 significant in M-IV's favour.
- 9 significant against M-IV.
- 1 not significant.

The best method at each budget:

| B | Best method | Accuracy |
|---|---|---|
| 150 | naive_summary | 0.65 |
| 400 | M-II | 0.87 |
| 1000 | M-III | 0.98 |

The reference methods ignore B and are limited by R = 400: uncompacted scores 0.47 and full_history 0.33.

![E1 accuracy vs B](p6_results/fig_e1_acc_vs_B.png)

## Secondary analyses (not confirmatory)

**Retention of research-critical facts** is memory-level and involves no LLM.

| Method | B = 150 | B = 400 | B = 1000 |
|---|---|---|---|
| M-IV | 0.14 | 0.43 | 1.00 |
| M-II | 0.62 | 0.99 | 1.00 |
| M-I | 0.81 | 0.94 | 0.94 |

M-IV retains significantly fewer facts than every baseline except truncation at B = 150 and B = 400
(Holm p ≤ 0.002). It retains significantly more than naive_summary and M-I at B = 1000. Accuracy
follows retention closely, so **the accuracy gap is mainly a storage gap.**

**Stale answers** were rare for every method, between 0 and 7.5% of the questions where they apply.
No difference survives correction, so the update and supersession machinery had nothing to prove on
this metric.

**Evidence recall in the retrieved context:**

- M-IV is below the claim and summary baselines at B = 150 and B = 400 (for example, 0.83 vs 1.00 at
  B = 400).
- It is above truncation at every B.
- It is at parity at B = 1000.

**E2, accuracy vs retrieval budget R** (B = 400, seeds 100–109, R = 400 rows taken from E1):

| R | M-IV accuracy |
|---|---|
| 150 | 0.42 |
| 400 | 0.42 |
| 800 | 0.44 |

- **M-IV:** accuracy is flat across R. M-IV is significantly below naive_summary, M-I, M-II and M-III
  at every R, with Holm p ≤ 0.014.
- **Other methods:** a larger R mainly helps the methods that ignore B. full_history rises from 0.16 to
  0.62, and uncompacted from 0.23 to 0.72.
- **Interpretation:** at B = 400, M-IV is limited by what it **stored**, not by what it can retrieve.

**E4, LongMemEval S** (18 questions, judge-scored, not the official setting):

- **All 18 questions:** every method is near the floor, from 0.00 to 0.28. M-IV scores 0.22 and M-III
  scores 0.28.
- **Excluding single-session-assistant:** M-IV and M-III both score 0.27.
- **Significance:** no M-IV comparison survives Holm.
- **Question types:** multi-session and temporal-reasoning questions were 0/3 for every method.
- **Single-session-assistant:** as expected, claim methods score 0/3, since assistant turns are not
  extracted.

**This experiment is too small and too close to the floor to say anything about the methods.**

**E5, judge agreement** (300 seeded E1 rows):

| Measure | Value |
|---|---|
| Agreement | 86.7% |
| Cohen's κ | 0.73 |
| Accuracy, deterministic scorer | 0.60 |
| Accuracy, judge | 0.55 |
| Judge "no" where the scorer said "yes" | 28 cases |
| Judge "yes" where the scorer said "no" | 12 cases |

The judge is stricter than the deterministic scorer. Agreement is substantial, but E4's judge scores
carry some extra noise.

## Exploratory

**E3, M-IV ablations** (B = 400, R = 400, seeds 100–109; ablation minus full M-IV, uncorrected):

| Removed component | Δ accuracy | 95% CI | Δ retention |
|---|---|---|---|
| relation classification | **+0.185** | [+0.115, +0.254] | **+0.191** |
| consolidation | −0.054 | [−0.115, 0.000] | −0.059 (p = 0.039) |
| dependency bundles | −0.023 | [−0.054, +0.008] | −0.018 |
| graph expansion | 0.000 | identical output | 0.000 |
| update guards | 0.000 | identical output | 0.000 |

- **Relation classification is the component that hurts.** Without it, M-IV reaches 0.61 at
  B = 400. That is still below every claim and summary baseline.
- **Graph expansion and update guards** produced byte-identical results at this budget, so they had no
  effect on these instances.
- **Consolidation** helps slightly.

**Per question type, M-IV accuracy:**

| Question type | B = 400 | B = 1000 |
|---|---|---|
| contradiction | 0.00 | 0.85 |
| current_value | 0.20 | 1.00 |
| previous_value | 0.13 | 1.00 |
| resolved_question | 0.05 | 1.00 |

These are the question types M-IV was built for. They collapse at B = 400 and recover at B = 1000.
In the failing answers, the conflicting values are simply absent from MEMORY. This points to selection
under the budget, not to answer generation.

**Storage cost per unit** (E1, B = 400):

| Method | Tokens per retained unit | Units retained |
|---|---|---|
| M-IV | ≈ 35 | 11.0 |
| M-II | ≈ 16 | 22.4 |
| M-I | ≈ 11 | 19.9 |

M-IV's rendered units carry aliases, dates and typed edges, and all of that is charged against B.
That overhead roughly halves how many facts fit in the budget.

## Interpretation (post hoc; hypotheses, not findings)

1. **Structure is expensive under a fair budget.** M-IV only matches or beats the simpler methods once
   B is large enough to hold nearly everything (B = 1000, retention 1.00). Below that, its per-unit
   overhead and selection choices cost more than its structure gains. Charging all structure against B
   was a pre-specified principle, and this is its consequence.
2. **Relation labels hurt selection.** The most likely mechanism, which is not yet verified, is this:
   Qwen-7B relation labels make the knapsack drop or down-weight one side of a conflict or update. That
   would explain the collapse on exactly the contradiction, current_value, previous_value and
   resolved_question questions.
3. **The data cannot tell a weak method apart from an implementation defect** in the M-IV
   selection/importance path. That needs a diagnosis on **dev seeds 0–19**. Any change would then need
   a new pre-registered run, because the test seeds have now been seen.

## Limitations

- RMB is synthetic and template-based.
- One 7B model plays every role: extraction, relation labelling, summarising, answering and judging.
- There are 20 instances in E1 and 10 in E2 and E3.
- E4 is tiny and close to the floor.
- The E3 ablations and per-type analyses are exploratory and uncorrected.

**Analysis-code fix made after the data were in:**

- **What:** the bootstrap p-value is now capped at 1 (`stats.py`), with a test added.
- **Why:** comparisons between identical arms had reported p = 2.
- **Effect:** no H1 or secondary conclusion changed.
