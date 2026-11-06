# P6 pre-registration — memory compaction experiments

Written and committed **before** any P6 experiment ran. Code, prompts and parameters are frozen at
the commit that contains this file (each experiment also records its git commit, prompt ids, model
digest, embedder and tokenizer revisions in the `experiments` table).

## Research question
At an identical storage budget B, does provenance-aware typed graph compaction (M-IV) preserve more
research-critical information and support better long-horizon question answering than simpler memory
methods? M-IV is a hypothesis; a null or negative result is a valid outcome and will be reported as such.

## Primary hypothesis (H1)
On RMB test instances (seeds 100–119), at R = 400, for each B ∈ {150, 400, 1000}:
`acc_det(M-IV) − acc_det(X) > 0` for X ∈ {truncation, naive_summary, M-I, M-II, M-III}.

- Family: 5 baselines × 3 budgets = 15 comparisons, Holm–Bonferroni corrected, α = 0.05 (two-sided).
- Test: paired cluster bootstrap. Instances are resampled with replacement (10,000 resamples, seed 0),
  and the per-instance mean difference is taken over the same questions. We report the mean difference
  with its 95% percentile CI and the bootstrap p-value.
- `uncompacted` and `full_history` ignore B. They are reported as references, not as part of the H1 family.

## Secondary analyses (reported, not confirmatory)
- RMB retention of research-critical facts (memory-level, no LLM) vs B, stale-answer rate, and
  provenance-based evidence recall, using the same bootstrap.
- E2: accuracy vs R ∈ {150, 400, 800} at B = 400 (10 seeds, 100–109).
- E4: LongMemEval S, 18 questions (3 per type, seed 1, pilot questions excluded), answer sessions +
  2 distractors, user-turn extraction only, B = 1500, R = 600, scored with the Qwen judge. This is
  **not** the official LongMemEval_S setting. `single-session-assistant` questions are reported
  separately because claim-based methods never see assistant-turn content in this configuration.
- E5: agreement between the judge and the deterministic scorer on 300 seeded E1 rows (Cohen's κ).

## Exploratory
- E3: M-IV ablations at B = 400, R = 400 on seeds 100–109. Each run removes one component:
  consolidation, relation classification, dependency bundles, graph expansion, or update guards.
- Per-question-type breakdowns.

## Fixed design choices
- LLM: qwen2.5:7b (Q4_K_M) via Ollama, temperature 0, seed 42, num_ctx 8192. Requests are sequential.
- Extraction: prompt v2, chunked at 250 tokens, user turns only for RMB and E4.
- Retrieval: hybrid (BM25 + MiniLM, RRF k = 60), shared by M-I…M-IV.
- All method parameters are at their defaults. **No tuning in P6**, and dev seeds 0–19 are not used.

## Known threats to validity (stated in advance)
- RMB is synthetic and template-based. Results may not transfer to natural research conversations.
- The same 7B model extracts, classifies relations, summarizes, answers and judges, so its errors are
  correlated across methods. The judge may favor its own phrasing (E5 quantifies agreement with the
  deterministic scorer).
- One LLM, one embedder, and one tokenizer for budgets. Seeds vary the data, not the model.
- 20 instances × 13 questions is modest power. Differences of a few points will have wide CIs.
- The M-IV heuristics (salient-term pairing, update guards) were designed after observing pilot
  failures on separate probe and pilot data, not on test seeds 100–119.
