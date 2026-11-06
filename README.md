# Memory Compaction for a Long-Horizon Research Agent

Research prototype for the question:

> At an identical storage budget **B**, does provenance-aware, typed graph-based memory
> compaction (M-IV) preserve more research-critical information and support better
> long-horizon reasoning than simpler memory approaches?

M-IV is a hypothesis under test, not an assumption. **Current status: P0 + P1 only.**
No memory method (M-I…M-IV) and no compaction is implemented yet.

## Layout

```
src/memcomp/
  config.py            Pydantic Settings (.env), research config hash
  logging_setup.py     central logging (text|json)
  db/models.py         authoritative SQLAlchemy schema (13 tables)
  db/immutability.py   write-once DB triggers (SQLite+MySQL) + ORM guard
  db/engine.py         MySQL-first connect, SQLite fallback, Alembic upgrade
  db/migrations/       Alembic (0001 = schema + triggers)
  tokenizer.py         the ONE token counter (real Qwen2.5 BPE) + canonical storage rendering
  llm.py               Ollama client (native /api/chat, JSON-schema output, num_ctx, seed)
  prompts/             versioned prompts; id = name@version#sha8
  extraction.py        Qwen proposes typed memories; code verifies quotes/spans/relations
  repository.py        all writes to the authoritative store; version lifecycle
  graph.py             derived graph projection: Neo4j or NetworkX fallback
  agent.py             multi-session research agent (placeholder recency retrieval)
  cli.py               memcomp check | init-db | chat | memories | versions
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

## Known limitations (P0/P1)
- Verified on MySQL 8.4 and Neo4j 5 (Colima). The Neo4j projection is covered by a single live test; the agent's full end-to-end flow on Neo4j has not been exercised.
- Context retrieval is a recency placeholder; the real methods come in P2.
- Extraction does not always split compound sentences (observed with Qwen 7B), and it ignores earlier sessions, so cross-session contradictions are left for P3.
- If extraction fails, the episode is kept but no retry queue exists yet.
- `rollback()` toggles between the last two activations (undo, then redo).
- The 0001 migration imports trigger DDL from code. Future trigger changes need a new migration.
