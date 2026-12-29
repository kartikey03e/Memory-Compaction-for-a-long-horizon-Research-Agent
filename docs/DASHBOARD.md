# Dashboard

A Streamlit web dashboard for the research system. It is a thin UI over the existing backend:
it never duplicates compaction, retrieval or extraction, and it shows no number that the
backend did not store.

![System overview](dashboard/1_overview.png)

## Launch

```bash
.venv/bin/pip install -r requirements.txt     # adds streamlit + plotly
.venv/bin/memcomp dashboard                   # http://localhost:8501
```

`memcomp dashboard` runs `streamlit run dashboard/app.py` with the project's `.env`. Options:
`--port 8502`, `--headless` (do not open a browser), `--address` (default `localhost`; the
dashboard binds to the local machine only).

Full stack, from a cold start:

```bash
colima start && docker compose --env-file .env up -d --wait   # MySQL 8 + Neo4j 5
ollama serve &                                                # if Ollama is not already running
.venv/bin/memcomp check                                       # verifies every service for real
.venv/bin/memcomp dashboard
```

### Development database (no MySQL needed)

Every setting is the usual `.env` setting, so the dashboard can run against a separate SQLite
file. Fill it through the **real** pipeline (RMB dev seeds 0–19 only, real Qwen extraction,
real method builds):

```bash
DB_BACKEND=sqlite SQLITE_PATH=data/dashboard_dev.db GRAPH_BACKEND=networkx \
    .venv/bin/python scripts/seed_dashboard_dev.py --seeds 3,4
DB_BACKEND=sqlite SQLITE_PATH=data/dashboard_dev.db GRAPH_BACKEND=networkx \
    .venv/bin/memcomp dashboard
```

The research database is never touched by this. `data/` is git-ignored.

## Pages

| Page | What it shows | Backend it calls |
|---|---|---|
| **System overview** | Episodes, extracted and consolidated memories, counts by type, active version, budget utilization, live status of MySQL / Neo4j / FAISS / Qwen, recent versions and activations | `Repository`, `connect`, `connect_graph`, `OllamaClient.ping`, `get_embedder` |
| **Research agent** | Chat with the agent; for every answer the retrieved units, their type and validity (current / historical / superseded / unresolved), score, evidence quote, source episode, session and timestamp. Ending a session builds and activates a version | `ResearchAgent.ask`, `end_session`, `VersionManager` |
| **Memory explorer** | Searchable, filterable table (type, validity in a version, origin, confidence) with importance, storage cost, source and timestamp; per-memory detail with the source episode and the quoted span highlighted, relations, version history and consolidation parents | `Repository.list_memories`, `list_members`, `get_episode` |
| **Knowledge graph** | Nodes and SUPPORTS / CONTRADICTS / SUPERSEDES / DEPENDS_ON / DERIVED_FROM / RELATED edges of a version; filter by relation and type, colour by type or validity, click a node to see its connections and evidence | Neo4j projection (Cypher) → NetworkX projection → authoritative MySQL snapshot, in that order; the page says which one it read |
| **Memory compaction** | Choose method and B, run, see status; per version: decisions (keep / drop / merge / relate / validity / edge_drop) with reasons and scores, score distribution, before/after comparison, retained provenance and relations, full configuration | `VersionManager.method(name).build`, `VersionManager.activate`, `Repository.list_decisions`, `snapshot` |
| **Evaluation & results** | Per experiment: task-completion accuracy for every method across B (summary cards and chart); accuracy by question type, including contradiction handling and dependency preservation; all ablations; the pre-registered statistical tests (accuracy rows) | `data/results/*/` (runner outputs), `data/results/p*_manifest.json`, `docs/p*_results/*.csv` |

Activation is the existing guarded path: FAISS and the graph projection are verified against
MySQL first, and if that fails the previous version stays active (the page reports why).

### Scope of the results page

* The page shows **task-completion accuracy only**. The other metrics the runner records (fact
  retention, evidence recall, stale-answer rate, stored tokens and build time) stay in each
  experiment's `summary.csv` and `builds.jsonl`, and in the results reports under `docs/`.
* The retrieval budget R lists only the values an experiment was run with (R = 400 for the P6,
  P7a and P7b sweeps; P6 E2 is the R sweep).
* Each experiment includes only the methods its study needed, so a summary card for a method the
  study did not run shows **Not yet evaluated** (for example M-I and M-IV in P7b, which compared
  M-IV′ with dated M-II). P6 E1 has all four of M-I to M-IV.
* An experiment folder without `summary.csv` (a run still in progress) also shows **Not yet
  evaluated**. Runs marked void in a study manifest are hidden unless asked for, and labelled void.

## When a service is down

Each service is connected and verified for real at start-up and the result is shown on every page.

* **MySQL unreachable** with `DB_BACKEND=auto`: the existing SQLite fallback is used and shown as *fallback*.
* **MySQL reachable but rejecting the login** (or `DB_BACKEND=mysql`): pages that need the store show an
  error state with the server's message (passwords are never shown) and how to fix it; the
  evaluation page still works because it reads files.
* **Neo4j down**: the NetworkX store is used (existing fallback); the graph page reads the MySQL snapshot.
* **Ollama down**: the agent page explains how to start it; compaction methods that need no LLM still run.
* **Embeddings/FAISS down**: methods that need embeddings are disabled with the reason.

Press **Reconnect** in the sidebar after fixing a service.

![MySQL rejecting the login](dashboard/7_mysql_unavailable.png)

## Configuration

* `.env`: the same settings as the CLI (`DB_BACKEND`, `MYSQL_*`, `NEO4J_*`, `OLLAMA_BASE_URL`,
  `LLM_MODEL`, `STORAGE_BUDGET_B`, `RETRIEVAL_BUDGET_R`, `DEFAULT_SCOPE`, …). Credentials stay there.
* `.streamlit/config.toml`: theme (light, blue and lavender) and server settings (no
  usage statistics). The localhost-only binding comes from `memcomp dashboard`, not from this file. No secrets.
* Links: `?scope=<scope_id>` selects a project scope and `?version=<version_id>` a version on the
  explorer, graph and compaction pages, so a view can be bookmarked.

## Code layout

```
dashboard/app.py            entry point: page config, navigation, sidebar
dashboard/common.py         theme CSS, colours, cached runtime, scope picker, empty/error states
dashboard/views/*.py        one module per page (UI only)
src/memcomp/dashboard/      service layer (no Streamlit imports)
  runtime.py                connect every component like `memcomp chat`, record a status per service
  queries.py                read-only queries over the authoritative store
  chat.py                   ResearchAgent.ask + explanation of the retrieved context
  compaction.py             run existing builds, decisions, version comparison, provenance
  graphview.py              graph from Neo4j / NetworkX / MySQL snapshot, layout
  results.py                experiment outputs and pre-registered analyses
scripts/seed_dashboard_dev.py   fill a dev database through the real pipeline
tests/test_dashboard.py         service layer + every page rendered with Streamlit's AppTest
```

## Tests

```bash
.venv/bin/pytest tests/test_dashboard.py      # FakeLLM, fake embedder, temp SQLite (~3 s)
```

They check that what the services return matches what the backend stored, that compaction goes
through the existing build and activation, that unavailable services are reported without leaking
secrets, that missing results give "Not yet evaluated", and that every page renders (and shows an
error state when the store is down).

## Screenshots

Taken from the development database (RMB dev seed 3, real Qwen extraction) and the committed
experiment outputs.

| | |
|---|---|
| ![](dashboard/1_overview.png) System overview | ![](dashboard/2_research_agent.png) Research agent |
| ![](dashboard/3_memory_explorer.png) Memory explorer | ![](dashboard/4_knowledge_graph.png) Knowledge graph (M-IV, B = 1000) |
| ![](dashboard/5_compaction.png) Memory compaction | ![](dashboard/6_evaluation.png) Evaluation & results (P6 E1) |
