# Memory Compaction for a Long-Horizon Research Agent

Research prototype for the question:

> At an identical storage budget **B**, does provenance-aware, typed graph-based memory
> compaction (M-IV) preserve more research-critical information and support better
> long-horizon reasoning than simpler memory approaches?

M-IV is a hypothesis under test, not an assumption. **Current status: P0–P7b complete.**
The hypothesis was **not supported**: neither M-IV (P6) nor its redesign M-IV′ (P7a) beat simpler methods
at every budget. Most of what worked came from a compact unit format and a date per fact, not from the
graph (P7b). See **[docs/REPORT.md](docs/REPORT.md)** for the full results and limitations (synthetic RMB
benchmark, one local 7B model). The sections below describe the system as built in P0–P5.

**Dashboard.** A web dashboard covers the whole system: service health, the research agent with
retrieved evidence, a memory explorer, the knowledge graph, compaction runs with their decisions, and
the experiment results. Start it with `.venv/bin/memcomp dashboard`; see **[docs/DASHBOARD.md](docs/DASHBOARD.md)**.

## Memory methods (P2)

Every method builds a sealed version from the **same inputs**: the scope's immutable episodes and the
memories extracted from them once, upstream. Each method declares a `render()` giving the exact retained
text of every unit. **Storage cost = Qwen tokens of that text** (checked against B at seal time).
Retrieval may show only rendered retained text, numbered `[1] …`, and the whole context string is counted
against R.

| Method | Retains | Selection under B (deterministic) | Retrieval within R |
|---|---|---|---|
| `uncompacted` | all claims, full structure + provenance + links | none (ignores B; reference) | newest first |
| `full_history` | all episodes verbatim | none (ignores B; reference) | newest contiguous |
| `truncation` | most recent episodes | newest contiguous suffix that fits B | newest contiguous |
| `naive_summary` | one rolling LLM summary over all sessions | target = B (code truncates if over) | summary, cut to R |
| **M-I** vector-only | claim text only | semantic near-dup removal (cos ≥ 0.90, newest wins), then recency | MiniLM + FAISS similarity |
| **M-II** typed flat | `[Type\|validity] claim` | exact dedup, then score = type prior + recency + confidence, × validity weight | same as M-I |
| **M-III** hierarchical | L2 project overview, L1 session summaries, L0 typed claims | L2 (15% B), newest L1s (≤35% B; older sessions survive only via L2), L0 by M-II score | L2 first, then L1/L0 by similarity |
| **M-IV** provenance graph | `alias [Type\|validity] claim (src dates)` + typed edges `SUPERSEDES/CONTRADICTS/DEPENDS_ON/SUPPORTS` | consolidation, validity reasoning, importance; bundle-constrained knapsack (below) | similarity seeds expanded to whole bundles |

### M-IV (P3) in detail

LLM steps are marked ✱; everything else is deterministic code (`methods/m4_engine.py`, no I/O).

1. **Candidate pairs:** exact duplicates, plus newer→older pairs with MiniLM cos ≥ 0.5 **or** a shared *salient*
   term (a content word in ≤ 30% of the scope's claims). The sparse path exists because a measured compound claim
   vs. an update of one of its attributes scored cos 0.33, the same as an unrelated pair.
2. ✱ **Relation labels** from Qwen (`same/update/contradiction/supports/depends_on/unrelated`), batched per new
   claim, stored write-once in `relation_judgments`, and reused across budget sweeps. Missing or failed labels are
   never fabricated.
3. **Rules decide what a label may change** (`apply_rules`):
   - `same` with different numbers is never merged; it becomes an unresolved contradiction.
   - `update` supersedes only if the newer claim is strictly newer in source time and the label is confident;
     otherwise it is an unresolved contradiction (nothing is silently overwritten).
   - An update that drops the older claim's values without stating new ones is rejected (lossy restatement).
   - An update covering < 60% of the older claim's content words is *partial*: the older claim becomes
     `outdated`, not `superseded`.
   - If the source itself marked the older claim historical, it becomes `historical`.

   The last three rules came from observed qwen2.5:7b mislabels. The exact cases are pinned as tests.
4. **Consolidation:** paraphrase clusters become a new `consolidation` memory with the newest wording (no LLM
   rewriting, so values are exact), the union of evidence, and `DERIVED_FROM` lineage. Originals are untouched.
   Consolidated memories are excluded from every method's input pool.
5. **Validity:** superseded / historical / outdated (partial update, or depends on superseded or outdated, applied
   transitively) / unresolved (contradiction). Among conflicting edges, the most conservative wins.
6. **Importance:** type prior, type-specific staleness (half-life in sessions; open questions and contradictions do
   not decay), confidence, corroboration (distinct source episodes) and centrality, scaled by validity.
7. **Bundles + optimizer:**
   - A claim requires its dependencies.
   - A superseded or outdated claim requires its replacement.
   - Contradictions are kept with both sides or neither.

   Selection is a greedy density knapsack over bundle closures, with an exact token check, repair and fill. On 150
   random small instances it reached a **mean 98.7% of the brute-force optimum, worst case 42.6%**. That is the
   heuristic's quality, not a research result.
8. **Fair rendering:** short aliases (unique ≥4-hex prefixes), source dates and every edge line are retained text
   and count against B. Edges are version-scoped (`link_scope=version`), so raw extraction links are not
   inherited unseen.

M-I…M-IV deliberately share one first-stage retriever, so differences reflect representation and selection
(plus graph expansion for M-IV, which is its hypothesis).
None of them reasons *across* memories (contradiction, supersession, dependencies); that is M-IV's
hypothesis. FAISS vectors are a derived index and count toward no method's B; only retained text does.
Each keep/drop/summarize choice is written to `compaction_decisions`. LLM summaries are write-once with
provenance (`summary_sources`) and cached by (prompt, model, target, inputs), so budget sweeps reuse them.

```python
from memcomp.methods import MethodContext, get_method
m = get_method("M-II", MethodContext(repo=repo, tok=tok, llm=llm))
v = m.build("my-project", budget_b=2000)       # sealed version, not activated
ctx = m.retrieve(v.version_id, "current dropout?", budget_r=512)
```
The agent builds a version with `MEMORY_METHOD` at each session end and retrieves with whichever method
built the active version.

## Integration (P4)

**Shared first-stage retrieval** (`retrieval.py`). `RETRIEVAL_MODE=hybrid` (default) fuses MiniLM/FAISS cosine
with BM25 by Reciprocal Rank Fusion (k = 60). BM25 tokens keep exact values (`0.912`, `resnet-18`, `3e-4`),
which MiniLM handles poorly. The mode is global: it applies identically to M-I…M-IV and is a natural ablation
(`dense` vs `hybrid`). Retrieval settings are not part of a version's config hash.

**M-IV graph expansion.** Each first-stage seed is expanded through the **graph store** (Neo4j, or NetworkX)
into its requirement bundle, with the same semantics as at build time. Bundles are fetched lazily, with neighbor
queries only for seeds actually considered while packing R. Before use, the graph projection is checked against
the snapshot fingerprint and re-projected if missing or stale.

**Derived stores are rebuildable and fingerprinted.**
- Neo4j writes nodes, edges and a `(:VersionProjection {fingerprint})` marker in **one transaction**, so a failed
  projection leaves the previous one intact (tested by injecting a bad edge).
- FAISS indexes persist to `data/faiss/` with a fingerprint (embedder name + revision + hash of every unit's
  text). They are loaded only if the fingerprint matches MySQL, and otherwise rebuilt (also when corrupt).

**Safe activation** (`versions.py`, `VersionManager`). Activating or rolling back a version first checks every
required derived store against MySQL (fingerprint plus exact key/node/edge sets), giving `ok`, `missing`, `stale`
or `error`. Anything not ok is rebuilt from MySQL and re-checked. If a store still can't be verified,
activation is **refused** and the active pointer does not move. The agent activates only through this path.
Fast-path retrieval trusts fingerprints; full verification happens on `check`, `activate` and `rollback`.

```bash
.venv/bin/memcomp verify  --scope my-project      # compare FAISS/graph with MySQL (exit 2 if inconsistent)
.venv/bin/memcomp repair  --version v_...         # rebuild derived stores from MySQL
.venv/bin/memcomp rollback --scope my-project     # previous version, stores re-verified first
```

## Evaluation (P5)

```bash
.venv/bin/memcomp bench rmb --seeds 0,1,2 --methods all --B 250,700 --R 400 --judge --no-assistant
.venv/bin/memcomp bench longmemeval --n 6 --distractors 2 --B 800,2500 --R 600 --judge
.venv/bin/memcomp bench report data/results/<experiment_id>
```

**Protocol.** Each instance is ingested **once** into an immutable scope: episodes carry the dataset's source time
(`occurred_at`), and memories are extracted with prompt v2. Every method then builds a version from that same
scope at each B, and answers every question at each R with the same answer prompt, LLM settings and date line.
Ingestion is idempotent; a complete ingest is marked by a write-once manifest, and partial ingests are never
reused.

**Data sets**
- **RMB (Research Memory Benchmark, `bench/rmb.py`).** Deterministic templates (seeded, no LLM), one multi-session
  research project per instance. Question types: exact_recall, current_value, previous_value, contradiction,
  decision, open_question, resolved_question, dependency, temporal and abstention. It includes distractors with
  confusable numbers and paraphrased repetitions. Each question has deterministic keys, stale values, evidence
  sessions and the research-critical facts a version should retain. Property-tested over 25 seeds.
- **LongMemEval S** (`bench/longmemeval.py`). Validated on all 500 records of `longmemeval_s_cleaned.json`
  (SHA-256 `d6f21ea9…`, downloaded to `data/datasets/`, git-ignored). Full haystacks (~48 sessions) are too slow
  for per-turn local extraction, so pilots use **answer sessions + k seeded distractors**. That is labelled in
  every result and is **not** the official LongMemEval_S setting; `--distractors -1` gives the full haystack.
- **LoCoMo** (`bench/locomo.py`). Written to the published layout but **unvalidated**: the data has not been
  downloaded, and it is tested only on a hand-made fixture.
- **MemoryAgentBench:** not implemented (deferred).

**Metrics (per question, raw JSONL rows).** The key/value scorers are primary; the judge is secondary.

| Metric | What it measures |
|---|---|
| `correct_det` | All key groups present (number-aware: `0.10 == 0.1`, `10,000 == 10000`); for abstention questions, "says it's unavailable" |
| `stale` | A superseded value given while the current one is missing |
| `judge_correct` | Qwen judge with a type-aware rubric (`judge@v1`). The judge is the same model as the answerer, so self-preference bias is possible |
| `retention` | Research-critical fact groups present in the version's **retained text** (memory-level, no LLM) |
| `evidence_retained` / `evidence_recall_context` | Share of answer sessions represented in the version / in the retrieved context, via provenance in MySQL (not via what the LLM sees) |
| cost | `stored_tokens`, `context_tokens`, build and answer seconds |

Results go to `data/results/<experiment_id>/` (`config.json`, `results.jsonl`, `builds.jsonl`, `summary*.csv`,
`report.md`). The full configuration (prompt ids, model digest, embedder and tokenizer revisions, git commit,
datasets and subsets) is stored in the `experiments` table.

**Pilot runs (descriptive only, far too small for conclusions).**
- RMB seed 0: 13 questions, `exp_e7233dcb3392`.
- LongMemEval: 2 questions with answer sessions + 2 distractors, `exp_777e84a48dd3`. All methods scored 0 here,
  but 28% of extractions had failed, so this run is a pipeline diagnostic, not a result.

Findings that shape P6:
- **LongMemEval extraction failures.** All 26 failures were long assistant turns (372–561 tokens) whose atomic
  extraction overflowed the output budget. Chunked extraction (≤250-token pieces; quotes still located in the
  full episode) cut this to 1/26.
- **Cost and noise of assistant-turn extraction.** Those 25 turns gave about 20 memories each, 24% of quotes were
  unverified, and extraction took about 90 s per turn. Full LongMemEval_S ingestion with local Qwen is not
  feasible, so P6 must decide the subset design and whether to extract from assistant turns.
- **RMB, as observations.** At B = 250, M-IV retained fewer critical facts than M-II (its aliases, dates and edge
  lines are charged to B, as designed). `full_history` is limited by R, not B: R = 400 shows only the latest
  sessions. With n = 13, none of this is evidence for or against the hypothesis.

**Extraction prompt v2** (default since P5; v1 kept). On a 6-message atomicity probe that is unrelated to any
benchmark (`scripts/extraction_probe.py`): compound claims dropped from 57% to 0%, quotes stayed 100% verified,
and "changed A→B" was split correctly in 1/2 cases (v1: 0/2). v2 yields about 3× more claims. The probe is too
small to be more than a sanity check.

## Layout

```
src/memcomp/
  config.py            Pydantic Settings (.env), research config hash
  logging_setup.py     central logging (text|json)
  db/models.py         authoritative SQLAlchemy schema (13 tables)
  db/immutability.py   write-once DB triggers (SQLite+MySQL) + ORM guard
  db/engine.py         MySQL-first connect, SQLite fallback, Alembic upgrade
  db/migrations/       Alembic: 0001 schema+triggers, 0002 summaries/version episodes, 0003 relation judgments, 0004 occurred_at
  tokenizer.py         the ONE token counter (real Qwen2.5 BPE) + canonical storage rendering
  llm.py               Ollama client (native /api/chat, JSON-schema output, num_ctx, seed)
  prompts/             versioned prompts; id = name@version#sha8
  extraction.py        Qwen proposes typed memories; code verifies quotes/spans/relations
  repository.py        all writes to the authoritative store; version lifecycle
  graph.py             derived graph store: atomic Neo4j projection or NetworkX; fingerprints; neighbors
  embeddings.py        sentence-transformers (MiniLM) in an isolated worker process
  vector_index.py      derived FAISS projection per version (persisted, fingerprint-checked)
  retrieval.py         shared first stage: BM25 + dense, RRF fusion
  versions.py          cross-store consistency check/repair, safe activate/rollback
  methods/             memory methods: base contract, baselines, M-I/M-II (claims.py), M-III, summarizer,
                       M-IV (m4.py pipeline + m4_engine.py deterministic core)
  agent.py             multi-session research agent; builds/retrieves via MEMORY_METHOD
  bench/               P5: schema, RMB generator, LongMemEval/LoCoMo adapters, ingest, runner, metrics, report
  cli.py               memcomp check | init-db | chat | memories | versions | dashboard | bench
  dashboard/           service layer for the web dashboard (runtime, queries, chat, compaction, graph, results)
dashboard/             Streamlit app: app.py, common.py, views/ (one module per page)
tests/                 mocked unit tests (FakeLLM)
tests/integration/     REAL Ollama tests (-m ollama), MySQL/Neo4j tests (opt-in)
```

## Architecture decisions

| Decision | Why |
|---|---|
| **Memories are immutable claims; versions are sealed membership sets** (`version_members` holds per-version validity/importance/storage tokens). | Compaction never edits or deletes. B-sweeps share memory rows instead of copying them, and consolidation will create new memories linked by `DERIVED_FROM` to their parents. |
| **Write-once enforced in the database** (triggers on episodes, sources, memories, evidence, links, decisions, activation log; no DELETE on sessions/versions/members). Every FK is `ON DELETE RESTRICT`. The Alembic downgrade below 0001 is disabled. | Original history must survive bugs, raw SQL and other tools, not just well-behaved Python. |
| **Version state machine** `building → ready | failed`. A version becomes `ready` only after storage tokens are counted, **B** is checked, and every projector (graph/vector) has projected *and verified* it. Only `ready` versions can be activated. Sealed versions are frozen by triggers. | A partially projected version can never become active. |
| **Exactly one active version per scope** via `active_versions(scope_id PK)`; every change is appended to `version_activations`; `rollback()` re-activates the previously active version. | Uniqueness is guaranteed by a primary key, not by flag discipline. |
| **B and R are separate settings.** B is checked at seal time over the canonical storage text. R caps the retrieved memory text sent to the LLM. | They measure different things. |
| **One tokenizer**: Qwen2.5 `tokenizer.json` (HF, revision recorded per version). **Storage cost = tokens of `render_member_for_storage`**: type, validity, origin, content, evidence episode ids, and every outgoing link. | Graph/typed methods pay for their structure; no hidden storage. Prompt-token counts were verified identical to Ollama's `prompt_eval_count`. |
| **LLM proposes, code decides.** The LLM extracts typed candidates with a verbatim quote. Code validates them with Pydantic (one retry with the error), locates spans (exact / normalised / none, with unverified spans flagged rather than trusted), forces `model_inferred` for assistant turns, and drops bad relations. `asserted_validity` (from the LLM) is stored separately from version validity (decided by code). | No LLM makes silent storage decisions. |
| **Ollama native API** rather than the `/v1` compatibility layer. | Allows `num_ctx` (prevents silent prompt truncation), JSON-schema-constrained output, and a fixed seed. Prompts are pre-checked against `num_ctx`. |
| MySQL is authoritative; **SQLite fallback** only when MySQL is unreachable (or `DB_BACKEND=sqlite`). Neo4j is derived; **NetworkX fallback**. Both report which backend is in use. | Development without Docker stays possible, and fallbacks are never silent. |

Reproducibility metadata recorded on each version: strategy, B, config hash and full research config, parent version, LLM model plus Ollama digest, tokenizer name plus HF revision, prompt ids (with content hash), and timestamps. Episodes store a SHA-256 hash and token count.

## Setup (macOS, Apple Silicon)

```bash
cd ~/Projects/memory-compaction-research
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e ".[dev]"
cp .env.example .env        # fill in passwords if you use MySQL/Neo4j
ollama pull qwen2.5:7b      # already installed on this machine
.venv/bin/memcomp check     # verifies DB, graph, tokenizer, Ollama for real
```

The Qwen tokenizer loads offline from `~/.cache/huggingface` (downloaded on first use if missing).

### MySQL 8 + Neo4j 5 (Colima)
```bash
brew install colima docker docker-compose        # done on this machine
colima start --cpu 2 --memory 4 --disk 30 --vm-type vz
docker compose --env-file .env up -d --wait
.venv/bin/memcomp check          # reports backend: mysql (fallback: false), graph: neo4j
```
The container MySQL listens on **host port 3307**. This machine also has a native macOS MySQL on 3306
(`/tmp/mysql.sock`), which is left untouched. In `DB_BACKEND=auto`, SQLite is used only when MySQL is
*unreachable*. An authentication or unknown-database error raises instead of falling back silently.

After a reboot: `colima start && docker compose --env-file .env up -d --wait`.

## Running

```bash
.venv/bin/memcomp chat --scope my-project   # /quit ends session -> sealed, activated snapshot
.venv/bin/memcomp memories --scope my-project
.venv/bin/memcomp versions --scope my-project
.venv/bin/memcomp dashboard                 # web dashboard at http://localhost:8501 (docs/DASHBOARD.md)
```

## Tests

```bash
.venv/bin/pytest -m "not ollama"   # mocked/unit: FakeLLM, real tokenizer, temp SQLite (~1 s)
.venv/bin/pytest -m ollama -s      # REAL qwen2.5:7b via Ollama (~45 s)

# Same suites on real MySQL (one throwaway schema per test) + live Neo4j/MySQL checks:
set -a; . ./.env; set +a
MEMCOMP_TEST_DB=mysql .venv/bin/pytest -m "not ollama"
MEMCOMP_TEST_DB=mysql .venv/bin/pytest -m ollama
MEMCOMP_LIVE_MYSQL=1 MEMCOMP_LIVE_NEO4J=1 .venv/bin/pytest tests/integration/test_servers_live.py
```
Unit tests clear every setting variable from the environment, so a developer's `.env` or shell can't affect them.

Mocked tests never claim LLM behaviour. Only `tests/integration/test_ollama_live.py` calls the model.

## Known limitations
- Verified on MySQL 8.4 and Neo4j 5 (Colima). The Neo4j projection is covered by a single live test; the agent's full end-to-end flow on Neo4j has not been exercised.
- **torch and faiss cannot share a process on this macOS setup.** Each ships its own `libomp`, and together they segfault or abort with OMP Error #15 (reproduced). The embedder therefore runs in a worker process, and `tests/test_native_stack.py` guards this. Never `import sentence_transformers`/`torch` in the main process, and don't set `KMP_DUPLICATE_LIB_OK`.
- MiniLM embeds at most 256 wordpieces per text, so long summaries are embedded from their first ~256 wordpieces (retrieval ranking only).
- Summary length is enforced by token truncation, which can cut mid-sentence (flagged `truncated`). Summary targets are capped by `LLM_NUM_CTX`: with 8192, the cap is ≈3.5k tokens, and a larger B is recorded as `target_capped`.
- M-II, M-III and M-IV weights, fractions and thresholds are hand-set defaults, not tuned. They are recorded in each version's config. Tuning must happen on a held-out split in P5/P6, not on test data.
- **M-IV depends on atomic claims.** qwen2.5:7b often extracts compound claims ("ResNet-18, SGD, lr 0.1, …, dropout 0.5"). The partial-update rule keeps them as `outdated` rather than losing valid parts, but a better extraction prompt that splits claims would help every method equally. That change should be decided before P5.
- The M-IV heuristics (salient-term pairing, coverage < 60%, lossy-restatement guard) are word and number based. They can miss non-numeric updates phrased with new vocabulary and are English-centric.
- Observed with real qwen2.5:7b: a relation label can link unrelated claims as a contradiction (e.g. a rerun
  result vs. a dropout decision), which makes a current claim `unresolved`. This is conservative (nothing is
  lost) but adds noise. A guard such as "contradictions need a shared term or value" is plausible, but it should
  be decided with evaluation data in P5, not tuned on single examples.
- Retrieval trusts store fingerprints on the fast path. Tampering inside a store (fingerprint intact) is caught by
  `memcomp verify` and at activation, not on every query.
- Memories extracted during a session become retrievable only once a version is built at session end; until then the dialogue window covers them.
- Extraction does not always split compound sentences (observed with Qwen 7B), and it ignores earlier sessions, so cross-session contradictions are left for P3.
- If extraction fails, the episode is kept but no retry queue exists yet.
- `rollback()` toggles between the last two activations (undo, then redo).
- The 0001 migration imports trigger DDL from code. Future trigger changes need a new migration.
