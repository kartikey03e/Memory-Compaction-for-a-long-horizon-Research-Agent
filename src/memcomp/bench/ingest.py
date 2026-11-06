"""Ingest a benchmark instance ONCE into an immutable scope that every method then builds from.

Idempotent: a complete ingest is marked by a write-once ``ingest_manifest`` source.
A partial ingest (crash) is never reused or deleted (history is immutable); the next
attempt simply uses a fresh scope suffix ``:a<n>``.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import timedelta

from memcomp.bench.schema import BenchInstance
from memcomp.extraction import MemoryExtractor
from memcomp.llm import LLMError
from memcomp.logging_setup import get_logger
from memcomp.repository import Repository
from memcomp.schemas import Role

log = get_logger("bench.ingest")


@dataclass
class IngestResult:
    scope_id: str
    reused: bool
    episodes: int
    extracted_episodes: int
    memories: int
    extraction_failures: int
    seconds: float
    session_map: dict[str, str]  # our session_id -> source session id


def instance_fingerprint(inst: BenchInstance) -> str:
    payload = [inst.dataset, inst.instance_id, inst.meta.get("subset"),
               [(s.session_id, s.date.isoformat(), [(t.role, t.content) for t in s.turns]) for s in inst.sessions]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _session_map(repo: Repository, scope: str) -> dict[str, str]:
    return {s.session_id: (s.meta or {}).get("source_session_id", s.session_id) for s in repo.list_sessions(scope)}


def ingest(repo: Repository, extractor: MemoryExtractor, inst: BenchInstance, *, extract_assistant: bool) -> IngestResult:
    fp = instance_fingerprint(inst)
    key = hashlib.sha256(json.dumps([fp, extractor.config_id, extractor.llm.model, extract_assistant]).encode()).hexdigest()
    base = f"bench:{inst.dataset}:{inst.instance_id}:{key[:10]}"
    attempt = 0
    while True:
        scope = f"{base}:a{attempt}"
        found = repo.find_source("ingest_manifest", scope)
        if found is not None:
            meta = found[1]
            return IngestResult(scope, True, meta["episodes"], meta["extracted_episodes"], meta["memories"],
                                meta["extraction_failures"], 0.0, _session_map(repo, scope))
        if not repo.list_sessions(scope):
            break
        log.warning("Scope %s holds a partial ingest; using a fresh attempt", scope)
        attempt += 1

    t0 = time.perf_counter()
    n_ep = n_ext = n_mem = n_fail = 0
    for s in inst.sessions:
        sess = repo.create_session(scope, title=s.session_id,
                                   meta={"source_session_id": s.session_id, "date": s.date.isoformat()})
        for i, t in enumerate(s.turns):
            role = Role.USER if t.role == "user" else Role.ASSISTANT
            # Turns inside a session keep their order in source time (1 s apart).
            ep = repo.record_episode(sess.session_id, role, t.content, occurred_at=s.date + timedelta(seconds=i))
            n_ep += 1
            if role == Role.USER or extract_assistant:
                n_ext += 1
                try:
                    outcome = extractor.extract(ep)
                    n_mem += len(repo.save_extraction(outcome))
                except LLMError as e:  # recorded, never hidden
                    n_fail += 1
                    log.warning("extraction failed for %s: %s", ep.episode_id, e)
        repo.end_session(sess.session_id)
    secs = time.perf_counter() - t0
    repo.add_source("ingest_manifest", uri=scope, title=f"{inst.dataset}/{inst.instance_id}",
                    meta={"instance_fingerprint": fp, "extraction_prompt": extractor.prompt.id,
                          "extraction_config": extractor.config_id,
                          "llm_model": extractor.llm.model, "extract_assistant": extract_assistant,
                          "episodes": n_ep, "extracted_episodes": n_ext, "memories": n_mem,
                          "extraction_failures": n_fail, "seconds": round(secs, 1)})
    log.info("Ingested %s into %s: %d episodes, %d memories, %d failures (%.0fs)",
             inst.instance_id, scope, n_ep, n_mem, n_fail, secs)
    return IngestResult(scope, False, n_ep, n_ext, n_mem, n_fail, secs, _session_map(repo, scope))
