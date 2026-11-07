# P7a results — M-IV′ on fresh RMB seeds 120–139

The analysis follows `docs/P7a_preregistration.md` (frozen at commit 98b9605, before any run).

**Runs.**
- E1 `exp_9783cca78e32`: 6.6 h; 26 method/budget combinations × 260 questions; 0 extraction
  failures, 0 missing answers.
- S2 `exp_11e121811768`: 130 questions.

No run was voided. Tables and figures are in `docs/p7a_results/` and were produced by
`scripts/analyze_p7a.py`.

## H1′ (confirmatory): not supported

**Result.** 8 of 15 comparisons favour M-IV′, 4 go against it, and 3 are not significant
(Holm, α = 0.05). This matches the expectation stated in advance from dev data: H1′ as a whole
would fail.

Accuracy (det), R = 400, 20 instances × 13 questions:

| B | M-IV′ | truncation | naive_summary | M-I | M-II | M-III |
|---|---|---|---|---|---|---|
| 150 | 0.458 | 0.162 **↑** | 0.692 **↓** | 0.588 **↓** | 0.488 (ns) | 0.550 **↓** |
| 400 | **0.908** | 0.315 **↑** | 0.812 **↑** | 0.669 **↑** | 0.896 (ns) | 0.681 **↑** |
| 1000 | 0.923 | 0.315 **↑** | 0.862 **↑** | 0.669 **↑** | 0.888 (ns) | **0.969** **↓** |

**Key.** ↑ = significant in favour of M-IV′; ↓ = significant against it.

**Notes on the comparisons:**
- **M-II, B = 400:** difference +0.012, 95% CI [−0.027, 0.050].
- **M-II, B = 1000:** difference +0.035. The uncorrected p is 0.04; the Holm-corrected p is 0.11.
- **M-III, B = 1000:** difference −0.046, CI [−0.081, −0.015].

**What it means:**
- M-IV′ is never significantly better than M-II, the strongest simple baseline.
- At B = 150 it is worse than naive_summary, M-I and M-III.
- At B = 1000 it is worse than M-III. M-IV′ stores only about 425 of the 1000 tokens because there is
  nothing more to add, and M-III spends about 767.

## Secondary (not confirmatory)

**S1 — the relation graph does not earn its cost.** M-IV′ without relations vs with relations:

| B | Difference | 95% CI | Holm p |
|---|---|---|---|
| 150 | +0.135 | [0.065, 0.200] | 0.0003 |
| 400 | +0.092 | [0.058, 0.127] | 0.0003 |
| 1000 | 0.000 | — | 0.97 |

At B = 400, relations drop contradiction questions from 0.75 to 0.05. This is the same failure seen
in the P6 diagnosis: Qwen labels real contradictions as updates.

**S2 — compact rendering matters most.**
- M-IV′ vs M-IV′ with M-IV's renderer, B = 400, seeds 120–129: 0.892 vs 0.585, a difference of
  +0.308 with CI [0.24, 0.38].
- M-IV as frozen in P6 replicates its P6 pattern on the fresh seeds: 0.173 / 0.362 / 0.931 at
  B = 150 / 400 / 1000.

**Retention of critical facts.**

| Method | B = 150 | B = 400 | B = 1000 |
|---|---|---|---|
| M-IV′ | 0.50 | 0.975 | 1.00 |
| M-II | 0.56 | 1.00 | 1.00 |
| M-I | 0.82 | 0.92 | 0.92 |
| naive_summary | 0.80 | 0.89 | 0.97 |

## Exploratory

**Excluding temporal questions,** M-IV′ is **significantly below** M-II at B = 150 and at B = 400:
- B = 400: 0.908 vs 0.971, difference −0.063, Holm p = 0.004.
- B = 1000: not significant (Holm p = 0.06).

**Temporal questions:** M-IV′ scores 0.90 at B = 400, while every baseline scores 0.00–0.10.

**Conclusion:** the whole advantage of M-IV′ over M-II comes from keeping a date on each fact. On
every other question type, M-II's simpler store is as good or better. The dev record predicted this
(`docs/M4v2_dev.md`).

## Conclusions

1. **Negative result.** Neither M-IV (P6) nor M-IV′ (P7a) beats every simpler method at every budget.
   Both results stand and are reported together.
2. **The relation graph is not useful with these labels.** The provenance and relation graph built
   from Qwen-7B relation labels lowered accuracy in P6 (E3), on dev data, and in P7a (S1). With this
   labeller it does not earn its token cost.
3. **The useful parts are cheap.**
   - Compact rendering accounts for most of the recovery from M-IV to M-IV′ (S2).
   - Dates are the one thing M-IV′ gives that the baselines lack.
   - A fair follow-up would add dates to M-II and test whether "M-II + dates" matches or beats M-IV′.
     That would be a new pre-registration on fresh seeds.
4. **Threats, as stated in advance:**
   - RMB is synthetic and template-based.
   - M-IV′ received development effort after P6 that the baselines did not.
   - A single 7B model is used throughout.
