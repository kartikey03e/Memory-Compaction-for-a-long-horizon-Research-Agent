# P7b pre-registration — does a simple store with M-IV′'s format and dates match M-IV′?

Written and committed **before** any P7b experiment ran. The code, prompts and parameters are frozen
at the commit that contains this file.

**Driver:** `scripts/run_p7b.py`. **Analysis:** `scripts/analyze_p7b.py`. The analysis was checked
only on dev data, using `--dry-run` with dev runs `exp_7e97ad7dd024` and `exp_4532ed4a9dc1`.

## Background

P7a (`docs/P7a_results.md`) found:
- M-IV′ never beat M-II;
- its advantage over M-II came only from temporal questions, because M-IV′ keeps a date;
- compact rendering was its largest component (S2).

P7b asks whether M-IV′'s remaining machinery adds anything once a simple store gets the same format
and dates. That machinery is:
- claim consolidation;
- the score function;
- the density-knapsack optimizer with exact repair and fill.

## Methods

| Label | What it is |
|---|---|
| M-IV2 (M-IV′) | Frozen as in P7a: `relations=False`, compact rendering. |
| **M-II@compact_dated** | P6 M-II selection (exact dedup, type/recency/confidence score, greedy fill under B). Units use M-IV2's format without aliases or edges: `Type: [validity] claim (Mon D)`, where "Fact" and "current" are implicit. The date is the earliest evidence date. |
| M-II@dated | P6 M-II format `[Type\|validity] claim` plus the same date. |
| M-II | Unchanged from P6. |
| M-III, naive_summary | Unchanged from P6. |

**All units, including dates, are charged against B.** The M-II variants were not tuned: their
weights are P6's, and their format is copied from M-IV2.

## Runs

| Run | Seeds | Methods | B | R |
|---|---|---|---|---|
| E1 | **140–159** (never used) | all six above | 150, 400, 1000 | 400 |

## Primary analyses

All analyses use the deterministic scorer and the paired cluster bootstrap over instances
(10,000 resamples, seed 0), as in P6 and P7a.

- **P1 — difference.** `acc(M-IV′) − acc(M-II@compact_dated)` at each B. Two-sided, Holm over 3,
  α = 0.05.
- **P2 — equivalence.** Bootstrap TOST with margin **±0.05** at each B:
  `p_tost = max(P*(diff ≥ 0.05), P*(diff ≤ −0.05))`. Holm over 3, α = 0.05.
  - The margin was fixed before the dev round that included M-II@compact_dated, and is not changed.
  - 0.05 accuracy is about one question in twenty. We treat smaller differences as practically
    unimportant.

**Interpretation at each budget (fixed in advance):**

| Outcome | Reading |
|---|---|
| P2 significant | **Equivalent:** M-IV′'s machinery adds nothing practically important there. |
| Otherwise, P1 significant | **M-IV′ better** or **M-II@compact_dated better**, by the sign of the difference. |
| Neither | **Inconclusive:** the data cannot separate the two methods or confirm equivalence at this margin. |

## Secondary (not confirmatory)

- **S1 — decomposition.**
  - M-II@dated vs M-II (the effect of dates);
  - M-II@compact_dated vs M-II@dated (the effect of compact format);
  - each at all three budgets, Holm over 6.
  - Also M-II@dated vs M-II on temporal questions only, Holm over 3.
- **S2 — comparison with other baselines.** M-II@compact_dated vs M-III and vs naive_summary at each
  B, Holm over 6.

## Exploratory

- Accuracy by question type at each budget.
- Retention and stored tokens.

## Dev expectations (seeds 0–19; not part of the test)

Accuracy on dev seeds:

| B | M-IV′ | M-II@compact_dated | M-II@dated | M-II | M-III |
|---|---|---|---|---|---|
| 150 | 0.477 | 0.454 | 0.419 | 0.496 | 0.542 |
| 400 | 0.931 | 0.908 | 0.812 | 0.881 | 0.712 |
| 1000 | 0.946 | 0.946 | 0.965 | 0.896 | 0.973 |

P1 and P2 results on dev:

| B | P1 diff | P1 CI | Holm p | Dev verdict |
|---|---|---|---|---|
| 150 | +0.023 | [−0.03, 0.08] | 0.97 | inconclusive |
| 400 | +0.023 | [−0.02, 0.07] | 0.97 | inconclusive |
| 1000 | 0.000 | — | — | equivalent (p_tost Holm 0.0003) |

At B = 150 and B = 400 the dev 90% CIs reach about 0.06–0.07. With 20 instances, "inconclusive" is
therefore a likely outcome there. We report that outcome as it is and do not widen the margin.

## Known threats to validity

- **RMB is synthetic and template-based.**
- **The variants were designed with M-IV′ in view.** M-II@compact_dated copies M-IV′'s format on
  purpose, to isolate M-IV′'s selection machinery. It was designed after P7a and the first P7b dev
  round showed that plain M-II@dated loses budget to the date.
- **One 7B model is used for everything.**
- **This is the third confirmation study on RMB.** P6, P7a and P7b are reported together. None
  replaces another.

## Amendments

None yet.
