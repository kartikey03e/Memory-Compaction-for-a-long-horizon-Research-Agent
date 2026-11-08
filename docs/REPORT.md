# Memory compaction for a long-horizon research agent — final report (P6–P7b)

**Bottom line.** The method under test, provenance-aware typed graph compaction (M-IV), did not beat
simpler memory methods at an equal storage budget. Neither did its post-hoc redesign (M-IV′). Three
pre-registered studies on fresh test seeds, plus a dev-only diagnosis, trace the result to a few
specific causes:

- **The relation graph made results worse.** It was built from Qwen-7B labels.
- **The structure was expensive to store.** Writing it into memory cost about twice the tokens per
  fact of the simpler methods.
- **What helped was cheap and graph-free.** Two things recovered most of the loss: a compact unit
  format and a date on each fact. Neither needs the graph.
- **The rest of the machinery added nothing.** Once format and dates are matched, M-IV′'s remaining
  machinery gives no detectable advantage over a simple greedy typed store.

All of this holds on one synthetic, template-based benchmark (RMB), with one local 7B model.

---

## 1. Question and setup

> At an identical storage budget **B**, does provenance-aware, typed graph-based memory compaction
> (M-IV) preserve more research-critical information and support better long-horizon question
> answering than simpler memory approaches?

**Pipeline.** Each benchmark instance is a multi-session research project. Its conversation is
ingested once:
- Episodes are stored immutably in MySQL.
- Typed claims are extracted by Qwen 2.5 7B (prompt v2, user turns only).
- Every method builds a memory version from the same claims.

**Budgets.** Storage cost is the Qwen-token count of exactly the text a method keeps, including any
structure such as types, dates, aliases and edges. It must be ≤ B. Questions are answered from at
most R = 400 tokens of retrieved memory.

**Scoring.**
- The primary metric is deterministic, key-based accuracy (`correct_det`).
- Retention, the share of research-critical facts present in stored memory, is measured without an
  LLM.

**Methods**

| Method | What it stores | How it selects under B |
|---|---|---|
| truncation | most recent raw episodes | newest suffix that fits |
| naive_summary | one rolling LLM summary | summary written to B |
| M-I | claim text only | semantic dedup, then recency |
| M-II | `[Type\|validity] claim` | exact dedup, then a type/recency/confidence score, greedy fill |
| M-III | project overview + session summaries + typed claims | fixed shares of B per level |
| **M-IV** | claims with alias, type, validity, source dates and typed edges (supersedes / contradicts / depends-on / supports) | LLM relation labels → rules → consolidation → validity → score → bundle-constrained knapsack |
| **M-IV′** (P7a) | M-IV with a compact unit format, extractor validity, and **no relation labels** | same score and knapsack |
| M-II@compact_dated (P7b) | M-II's selection, M-IV′'s unit format and a date | as M-II |

**Benchmark: RMB (Research Memory Benchmark).** RMB is seeded, template-generated research projects.
Each instance has 13 questions spread across 10 types: exact_recall, current_value, previous_value,
contradiction, decision, open_question, resolved_question, dependency, temporal and abstention.

| Seeds | Used for |
|---|---|
| 0–19 | dev: diagnosis and design work only |
| 100–119 | P6 test |
| 120–139 | P7a test |
| 140–159 | P7b test |

Each test range was used once and never reused.

**Statistics.** Every confirmatory analysis uses:
- a paired cluster bootstrap over instances (10,000 resamples, seed 0);
- Holm–Bonferroni correction within each pre-specified family;
- α = 0.05.

Each pre-registration and its frozen code were committed before the corresponding run.

| Study | Pre-registration | Results | Frozen at |
|---|---|---|---|
| P6 | `P6_preregistration.md` | `P6_results.md` | 46fbc1a (+ infrastructure amendments A1, A2) |
| P7a | `P7a_preregistration.md` | `P7a_results.md` | 98b9605 |
| P7b | `P7b_preregistration.md` | `P7b_results.md` | e0c3f84 |

---

## 2. P6 — M-IV as pre-registered: not supported

**Hypothesis H1:** M-IV beats each of 5 baselines at each B ∈ {150, 400, 1000}, giving 15 comparisons.

**Data:** seeds 100–119, 260 questions per method and budget.

**Result:** 5 comparisons favour M-IV, 9 go against it, and 1 is not significant.

| B | M-IV | Best other method |
|---|---|---|
| 150 | 0.196 | naive_summary 0.646 |
| 400 | 0.412 | M-II 0.865 |
| 1000 | 0.927 | M-III 0.977 |

**Accuracy follows storage.** M-IV's retention of critical facts was:

| B | M-IV retention | M-II retention |
|---|---|---|
| 150 | 0.14 | 0.62 |
| 400 | 0.43 | 0.99 |
| 1000 | 1.00 | 1.00 |

**Where it lost:** M-IV collapsed on exactly the question types it was designed for. At B = 400 it
scored 0.00–0.20 on contradiction, current_value, previous_value and resolved_question.

**Supporting experiments:**
- **E2:** larger R did not help M-IV (0.42 → 0.44). It was limited by what it stored.
- **E3 ablations:** removing relation classification **raised** accuracy by 0.185.
- **E4 (LongMemEval, 18 questions):** every method was near the floor.
- **E5:** Cohen's κ between the judge and the deterministic scorer was 0.73.

## 3. Diagnosis (dev seeds 0–7 only)

The diagnosis traced the cause to **design, not a bug** (`docs/M4_diagnosis.md`).

**1. Rendering overhead.**
- A unit cost about 35 tokens, against about 16 for M-II.
- An ISO date alone is 10 tokens, because the Qwen tokenizer splits digits into separate tokens.
- Without relations, M-IV still retained only 0.55 of critical facts.

**2. Relation labels.**
- Qwen labelled most real contradictions as updates, and marked 5 of 16 current values as
  unresolved or outdated.
- Wrong edges created costly bundles. Those bundles caused 36 of the 69 dropped facts.
- Validity was more accurate with no relations at all:

| Question type | Correct validity, with relations | Correct validity, without relations |
|---|---|---|
| contradiction | 2/16 | 7/16 |
| current_value | 11/16 | 16/16 |

**3. The optimizer was correct.**
- Constraints held in every selected set.
- The rendered cost used about 397 of 400 tokens.
- Every dropped fact had an extracted carrier, so extraction was not the bottleneck.

## 4. M-IV′ development (dev seeds 0–19)

**Changes.** M-IV′ (`methods/m4v2.py`) changes M-IV in three ways:
- a compact unit format: `#a1 Decision: [superseded] claim (Jan 18) [replaces #b2]`;
- attribute-based pairing;
- soft contradictions.

**Configuration choice.** Relations were switched off. That was chosen on seeds 0–9 and confirmed on
held-out dev seeds 10–19 (`docs/M4v2_dev.md`).

**Dev results.**
- At B = 400, accuracy was 0.94 without relations and 0.81 with them.
- Contradictions scored 10/10 without relations and 0/10 with them.
- Attribute pairing changed nothing, because every attribute pair was already a similarity candidate.

## 5. P7a — M-IV′ on fresh seeds 120–139: not supported

**Test:** the same 15-comparison family as P6.

**Result:** 8 comparisons favour M-IV′, 4 go against it, and 3 are not significant. Dev data had
predicted the overall failure in advance.

| B | M-IV′ | M-II | M-III | naive_summary |
|---|---|---|---|---|
| 150 | 0.458 | 0.488 (ns) | 0.550 ↓ | 0.692 ↓ |
| 400 | **0.908** | 0.896 (ns) | 0.681 ↑ | 0.812 ↑ |
| 1000 | 0.923 | 0.888 (ns) | **0.969** ↓ | 0.862 ↑ |

**Key.** ↑ = M-IV′ significantly better; ↓ = significantly worse; ns = not significant.

**Findings:**
- **Never better than M-II.** M-IV′ was never significantly better than M-II.
- **Temporal-only advantage.** Without temporal questions it was significantly *below* M-II at
  B = 400 (−0.063).
- **Relations hurt again (S1).** Turning them on cost 0.135 at B = 150 and 0.092 at B = 400.
- **Compact rendering matters (S2).** With M-IV's renderer, accuracy at B = 400 fell from 0.892 to
  0.585.

## 6. P7b — what remains of M-IV′ once format and dates are matched: nothing detectable

**Test:** M-IV′ against M-II@compact_dated, on fresh seeds 140–159. Two tests at each budget:
- a difference test;
- an equivalence test (TOST, margin ±0.05).

| B | M-IV′ | M-II@compact_dated | Difference [95% CI] | Verdict |
|---|---|---|---|---|
| 150 | 0.404 | 0.458 | −0.054 [−0.108, 0.004] | inconclusive |
| 400 | 0.885 | 0.862 | +0.023 [−0.019, 0.062] | inconclusive |
| 1000 | 0.938 | 0.938 | 0.000 [−0.035, 0.031] | **equivalent** (TOST Holm p = 0.009) |

**Decomposition (S1, Holm-corrected).**

| B | Dates added to M-II | Compact format added to dated M-II |
|---|---|---|
| 150 | −0.081 | +0.054 |
| 400 | −0.108 | +0.092 |
| 1000 | +0.069 | ns |

- **Dates cost budget.** In M-II's verbose format, adding dates lowered accuracy at B = 150 and
  B = 400.
- **Compact format pays for them.** It recovered that loss at both budgets.
- **Temporal questions.** Dates take accuracy from 0.00 to 1.00 at B ≥ 400.

## 7. Conclusions

1. **The hypothesis was not supported**, in its pre-registered form (P6) or after a dev-only redesign
   (P7a). Both results stand. P7a and P7b add to P6; they do not replace it.
2. **Under an honest storage budget, structure has to pay for its tokens.** M-IV's structure did not.
   Its losses were largest exactly where memory was scarce, which is the regime it was meant for.
3. **The LLM relation graph was harmful in every test**, with Qwen-7B as the labeller:
   - P6 E3: +0.185 accuracy when it was removed;
   - dev: lower validity accuracy with it;
   - P7a S1: −0.09 to −0.14 with it.

   Its errors became wrong validity marks and expensive bundles.
4. **The useful ideas are small and independent of the graph:**
   - a compact unit format with implicit defaults;
   - one short date per fact.

   With both, a greedy typed store is as good as M-IV′ (P7b).
5. **No method dominates.**

   | B | Best methods |
   |---|---|
   | 150 | naive_summary (about 0.65–0.69 in every study) |
   | 400 | the compact typed stores |
   | 1000 | M-III and the dated stores |

## 8. Limitations

- **Synthetic data.** RMB is template-based. Every confirmatory result is about new RMB instances, not
  natural research conversations. E4 on LongMemEval was too small and too close to the floor to say
  anything.
- **One model.** Qwen 2.5 7B extracts, labels relations, summarises and answers for every method, so
  its errors are correlated across methods. A stronger relation labeller could change conclusion 3.
- **Unequal design effort.** M-IV′ and the dated M-II variants were designed after seeing earlier
  results, while the other baselines stayed at their P6 defaults.
- **Modest power.** Each study has 20 instances × 13 questions. P7b's equivalence margin of ±0.05 was
  not reached at B = 150 and B = 400.
- **Repeated studies on one benchmark.** Three confirmations ran on the same benchmark family. All are
  reported, including the negative ones.

## 9. Reproducing

```bash
.venv/bin/python scripts/run_p6.py        # then scripts/analyze_p6.py
.venv/bin/python scripts/run_p7a.py       # then scripts/analyze_p7a.py
.venv/bin/python scripts/run_p7b.py       # then scripts/analyze_p7b.py
```

**Run identifiers:**

| Study | Runs |
|---|---|
| P6 | `exp_6212599c60e7` (E1), `exp_80c829908d5d` (E2), `exp_be4c1789c4b0` (E3), `exp_7d09ce259856` (E4) |
| P7a | `exp_9783cca78e32` (E1), `exp_11e121811768` (S2) |
| P7b | `exp_9e2473544fef` |

Each run records its git commit, prompt ids, model digest, and the embedder and tokenizer revisions.
Dev runs are in `data/dev_runs/` and are never pooled with test results.
