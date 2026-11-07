# M-IV′ (M-IV2) development record — dev seeds only

This file records how the M-IV′ configuration was chosen. Every result here comes from RMB **dev
seeds 0–19**. None of these results is confirmatory, and none is pooled with P6 (test seeds 100–119)
or with any later test-seed result.

## Round 1: configuration selection (seeds 0–9)

**Run.** exp `exp_59992c0db018` (in `data/dev_runs/`), B ∈ {150, 400}, R = 400, user turns only,
130 questions per method and budget.

**Names.** The method names below are the ones in use during round 1. In that round, "M-IV2" meant
relations on.

| B | Method | Accuracy (det) | Retention | Abstained | Stored tokens | Units |
|---|---|---|---|---|---|---|
| 150 | naive_summary | **0.638** | 0.764 | 0.231 | 141 | 1 |
| 150 | M-II | 0.515 | 0.586 | 0.431 | 145 | 9.0 |
| 150 | M-IV2 without relations | 0.469 | 0.495 | 0.531 | 144 | 9.4 |
| 150 | M-IV2 (relations on) | 0.331 | 0.336 | 0.692 | 146 | 9.1 |
| 150 | M-IV (P6) | 0.223 | 0.136 | 0.777 | 131 | 4.0 |
| 400 | M-IV2 without relations | **0.938** | 0.977 | 0.169 | 387 | 21.4 |
| 400 | M-II | 0.877 | 0.986 | 0.138 | 357 | 22.3 |
| 400 | M-IV2 (relations on) | 0.808 | 0.914 | 0.215 | 383 | 18.6 |
| 400 | naive_summary | 0.792 | 0.859 | 0.200 | 243 | 1 |
| 400 | M-IV (P6) | 0.392 | 0.391 | 0.608 | 382 | 11.0 |

Two ablations matched the relations-on M-IV2 exactly at both budgets:
- `@no_attr_pairs` gave identical results.
- `@hard_contradictions` gave 0.331 at B = 150 and 0.792 at B = 400.

### Observations

1. **Compact rendering fixes most of M-IV's loss.** At B = 400 it lifts accuracy from 0.39 to 0.81 with
   relations on, and to 0.94 without relations.

2. **The Qwen relation layer still hurts.**
   - At B = 400, contradiction questions score 0/10 with relations and 10/10 without.
   - With relations, Qwen labels 29 of 47 same-attribute pairs as `update` and only 14 as
     `contradiction` (seeds 0–7). Real contradictions therefore turn into supersessions.
   - This repeats the P6 diagnosis (`docs/M4_diagnosis.md`). Better rendering does not fix it.

3. **Attribute pairing did nothing on RMB.** All 47 attribute pairs were already among the similarity
   candidates. The LLM returned a label for every one of them, so the fallback never fired.

4. **Temporal questions are where M-IV2 gains.** Without relations it scores 1.0 at B = 400, against
   0.0 for M-II and 0.1 for naive_summary. The reason is that M-IV2 keeps a compact date and the others
   do not. This is a real design advantage, but it is also the part of the benchmark most exposed to
   RMB's templates (see Threats).

5. **B = 150 is weak.** Without relations, M-IV2 trails M-II (0.47 vs 0.52) and naive_summary (0.64).
   It loses mainly on decisions (0.2 vs 1.0) and on open and resolved questions. The score function
   puts facts first when the budget is tight. That was **not** tuned further, to limit overfitting
   to the dev seeds.

### Decision

The M-IV2 default becomes `relations=False`.
- Compact rendering, the extractor's validity marks, scores and the budgeted optimizer are unchanged.
- Attribute pairing and soft contradictions only matter when relations are on. They remain available
  as `M-IV2@with_relations*` variants.
- `M-IV2@with_relations` is kept as the main ablation.

**Consequence for the research claim.** The primary M-IV′ no longer builds an LLM relation graph. A
P7 result in favour of M-IV′ would therefore support *typed, dated, validity-marked claims under a
budgeted optimizer*. It would not support the relation graph. The relation graph's contribution is
measured by the ablation.

## Round 2: held-out dev check (seeds 10–19)

**Setup.**
- Configuration frozen as above.
- All P6 baselines plus `M-IV2@with_relations`.
- B ∈ {150, 400, 1000}, R = 400.
- Purpose: to check that round 1's choice holds on dev seeds it was not chosen on, before
  pre-registering. No configuration change follows from round 2 unless it shows a defect.

**Run.** exp `exp_a2f053fab95c`, 130 questions per method and budget.

**Accuracy (det), with retention in brackets:**

| Method | B = 150 | B = 400 | B = 1000 |
|---|---|---|---|
| M-IV′ (M-IV2) | 0.485 (0.48) | **0.923** (0.98) | 0.946 (1.00) |
| M-IV2@with_relations | 0.346 (0.36) | 0.854 (0.94) | 0.938 (1.00) |
| M-II | 0.477 (0.58) | 0.885 (0.99) | 0.900 (1.00) |
| M-III | 0.546 (0.67) | 0.731 (0.86) | **0.962** (1.00) |
| M-I | 0.608 (0.82) | 0.731 (0.96) | 0.731 (0.96) |
| naive_summary | **0.685** (0.80) | 0.808 (0.90) | 0.785 (0.95) |
| truncation | 0.169 (0.16) | 0.338 (0.45) | 0.338 (1.00) |

**The H1′ family run on these dev seeds** (same bootstrap and Holm as planned, 10 instances):
- 8 of 15 comparisons are significant and favour M-IV′: every comparison against truncation, plus
  naive_summary, M-I and M-III at 400, and naive_summary and M-I at 1000.
- 1 is significant **against** M-IV′: naive_summary at 150 (−0.20).
- 6 are not significant:
  - M-II at 150, 400 and 1000. The differences are +0.01, +0.04 and +0.05; at 400 the CI is
    [−0.00, 0.09], and at 1000 the uncorrected p is 0.03.
  - M-I at 150 (−0.12, uncorrected p 0.02).
  - M-III at 150 and 1000.

**Excluding temporal questions,** M-IV′ is *below* M-II, though not significantly:
- 0.917 vs 0.958 at B = 400;
- 0.942 vs 0.975 at B = 1000.

**Interpretation.**
- Round 2 reproduces round 1's choice: relations off beats relations on at every budget.
- However, the whole advantage of M-IV′ over M-II comes from temporal questions, where M-IV′ keeps a
  date and M-II does not (1.0 vs 0.0).
- At B = 150 M-IV′ loses to naive_summary and M-I.
- At B = 1000 it does not fill the budget (424 of 1000 tokens), and M-III catches up.
- So H1′ as drafted is expected to **fail** on fresh seeds. The likely confirmable claim is narrower:
  "a dated claim store beats undated stores on temporal questions". That is mostly a property of the
  date field, not of the M-IV design.
