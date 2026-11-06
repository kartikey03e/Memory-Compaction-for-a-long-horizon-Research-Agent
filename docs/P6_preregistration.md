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

## Amendments

### A1 — 2026-11-07, infrastructure only (no change to methods, data, metrics or analysis)
- **E1 attempt 1 (`exp_2ef2bda977ae`) is void.** The embedding worker died silently about 6 minutes in
  (no traceback; the system was at 10.66 of 11.26 GB swap, consistent with a memory-pressure kill). Every
  M-I…M-IV build then failed while the non-embedding methods continued, giving 108 failed builds over 9
  instances. The run was then killed at 02:02 when the app session that launched it ended. Its rows are
  kept in the database and on disk, but excluded from all analysis.
- **Fixes:**
  - The embedding worker restarts itself and retries (up to 5 times, each logged). A test shows that
    vectors are identical after a `SIGKILL` and restart.
  - The runner stops after 3 consecutive build failures with the same error, so the run never continues
    in a lopsided way.
  - A detached launcher (`scripts/launch_detached.py`: own process session plus `caffeinate -i`) means the
    run no longer depends on the app session.
- E1–E5 restart from scratch on the amendment commit. Ingested scopes are reused: same instances,
  extraction procedure and model, hence identical inputs.

### A2 — 2026-11-07, infrastructure only; corrects the diagnosis in A1
- **A1's memory-pressure explanation was wrong.** E1 attempt 2 (`exp_5fb335dc2346`) showed the worker dying
  with **exit code -11 (SIGSEGV)** on the first M-I embedding, every time, including after each restart.
- **Root cause, reproduced:** `multiprocessing` *spawn* re-imports the parent's main script in the worker.
  `scripts/run_p6.py` imports `memcomp.bench.runner`, which imports faiss, so faiss's libomp was loaded next
  to torch's inside the worker and segfaulted. The pilots ran through the `memcomp` CLI, whose main module
  imports nothing heavy, so they were unaffected.
- **Fix:** the worker never imports the parent's `__main__`, and it refuses to start if faiss is present.
  A regression test with a driver-like script fails without the fix and passes with it.
- E1 attempt 2 is **void** (excluded from analysis, kept on record). E1–E5 restart from scratch on this
  commit. The self-healing worker and fail-fast from A1 stay in place: fail-fast is what stopped attempt 2
  after about 3 minutes instead of letting it run on lopsided for hours.
