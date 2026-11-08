# P7b results — M-IV′ vs a simple store with the same format and dates

The analysis follows `docs/P7b_preregistration.md` (frozen at commit e0c3f84, before the run).

**Run.** E1 `exp_9e2473544fef`, fresh seeds 140–159, 5.1 h:
- 18 method/budget combinations × 260 questions;
- 0 extraction failures, 0 missing answers;
- no void runs.

Tables and figures are in `docs/p7b_results/`.

## Primary: M-IV′'s machinery adds nothing detectable

| B | M-IV′ | M-II@compact_dated | Difference | 95% CI | P1 Holm p | P2 (TOST ±0.05) Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| 150 | 0.404 | 0.458 | −0.054 | [−0.108, 0.004] | 0.21 | 0.57 | inconclusive |
| 400 | 0.885 | 0.862 | +0.023 | [−0.019, 0.062] | 0.46 | 0.20 | inconclusive |
| 1000 | 0.938 | 0.938 | 0.000 | [−0.035, 0.031] | 1.00 | **0.009** | **equivalent** |

**What this shows:**
- **No budget** shows a significant difference between M-IV′ and a P6 M-II store that uses M-IV′'s
  compact format and dates.
- **B = 1000:** the two are equivalent within ±0.05.
- **B = 400:** the 90% CI [−0.012, 0.058] only just misses the margin. This is the expected
  "inconclusive", not evidence of a difference.
- **B = 150:** the point estimate favours the *simple* store (−0.054), though not significantly.

Taken with P7a, M-IV′'s consolidation, score function and knapsack optimizer give no detectable
advantage over P6 M-II's greedy selection once format and dates are matched.

## Secondary

### S1 — decomposition (Holm over 6; temporal-only family Holm over 3)

| B | Dates added to M-II | Compact format added to dated M-II |
|---|---|---|
| 150 | −0.081 (significant) | +0.054 (significant) |
| 400 | −0.108 (significant) | +0.092 (significant) |
| 1000 | +0.069 (significant) | −0.019 (ns) |

**What the decomposition shows:**
- **Dates take budget.** In M-II's verbose format they *lower* accuracy at B = 150 and B = 400,
  because facts get dropped.
- **Compact format earns the budget back.** At B = 1000, where everything fits, dates help.
- **On temporal questions alone,** dates move accuracy from 0.00 to 1.00 at B = 400 and B = 1000.

### S2 — M-II@compact_dated vs other baselines (Holm over 6)

| B | vs naive_summary | vs M-III |
|---|---|---|
| 150 | −0.19 (worse) | ns |
| 400 | ns | +0.18 (better) |
| 1000 | +0.10 (better) | ns |

At B = 150, naive_summary is still the best method: 0.650, the same pattern as P6 and P7a.

## Conclusions across P6, P7a and P7b

1. **M-IV did not support its hypothesis.** The provenance-aware typed graph method, as
   pre-registered, failed (P6). The redesigned M-IV′ also failed against all baselines (P7a).
2. **Two cheap things recover most of the loss.**
   - Compact rendering: P7a S2 gave +0.31 at B = 400.
   - Dates: they decide the temporal questions.
   - Neither depends on the graph.
3. **The relation layer hurts.** The LLM relation graph built from Qwen-7B labels lowered accuracy
   wherever it was tested: P6 E3, P7a S1, and dev.
4. **The rest of M-IV′ adds nothing detectable** over a greedy typed store (P7b).
5. **No method wins everywhere.**

   | B | Best method |
   |---|---|
   | 150 | naive_summary |
   | 400 | M-II-family stores with compact format |
   | 1000 | M-III and the dated stores |

**Threats.** All three confirmations use RMB, which is synthetic and template-based, and one 7B
model throughout. The P7b variants were designed with M-IV′ in view, by intent.
