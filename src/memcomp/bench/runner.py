"""Benchmark runner: ingest once -> build every method at every B -> answer at every R -> score.

Fairness: every method builds from the same ingested scope; every answer uses the same
answer prompt, LLM settings, question text and date line; retrieved context is capped
by the same R. Raw per-question rows are written to JSONL; the full configuration is
stored in the authoritative ``experiments`` table. Nothing is aggregated or dropped
at this stage.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel

from memcomp.agent import answer_messages
from memcomp.bench import metrics as MX
from memcomp.bench.ingest import IngestResult, ingest
from memcomp.bench.schema import BenchInstance, BenchQuestion
from memcomp.config import PROJECT_ROOT, config_hash
from memcomp.extraction import MemoryExtractor
from memcomp.llm import LLMError, chat_structured
from memcomp.logging_setup import get_logger
from memcomp.methods import MemoryMethod, MethodContext, RetrievedContext, get_method
from memcomp.prompts import ANSWER, EXTRACTION, load_prompt
from memcomp.repository import VersionSnapshot

log = get_logger("bench.runner")


class JudgeOut(BaseModel):
    correct: bool


@dataclass
class RunConfig:
    name: str
    methods: Sequence[str]
    budgets_b: Sequence[int]
    budgets_r: Sequence[int]
    judge: bool = False
    extract_assistant: bool = True
    method_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str | None = None


def _git() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


class Provenance:
    """Unit key -> source session ids, resolved through the authoritative store (not shown to the LLM)."""

    def __init__(self, repo, session_map: dict[str, str]):
        self.repo, self.smap = repo, session_map
        self._sum: dict[str, set[str]] = {}

    def _episodes_to_sessions(self, eps) -> set[str]:
        return {self.smap.get(sid, sid) for _, (_, sid) in self.repo.episode_times(eps).items()}

    def summary_sessions(self, summary_id: str) -> set[str]:
        if summary_id not in self._sum:
            out: set[str] = set()
            for kind, ref in self.repo.summary_sources(summary_id):
                if kind == "episode":
                    out |= self._episodes_to_sessions([ref])
                elif kind == "memory":
                    m = self.repo.get_memories([ref])[0]
                    out |= self._episodes_to_sessions([e.episode_id for e in m.evidence])
                else:
                    out |= self.summary_sessions(ref)
            self._sum[summary_id] = out
        return self._sum[summary_id]

    def unit_sessions(self, snap: VersionSnapshot) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for m in snap.members:
            out["m:" + m.memory.memory_id] = self._episodes_to_sessions([e.episode_id for e in m.memory.evidence])
        for e in snap.episodes:
            out["e:" + e.episode.episode_id] = {self.smap.get(e.episode.session_id, e.episode.session_id)}
        for x in snap.summaries:
            out["s:" + x.summary.summary_id] = self.summary_sessions(x.summary.summary_id)
        return out


def _covered(evidence: Sequence[str], keys: Sequence[str], unit_sessions: dict[str, set[str]]) -> float | None:
    if not evidence:
        return None
    got = set().union(*(unit_sessions.get(k, set()) for k in keys)) if keys else set()
    return sum(e in got for e in evidence) / len(evidence)


def question_text(q: BenchQuestion) -> str:
    return q.question + (f"\n(Today's date: {q.question_date:%Y-%m-%d})" if q.question_date else "")


def score(q: BenchQuestion, answer: str) -> dict[str, Any]:
    matched, total = MX.groups_matched(q.keys, answer)
    abst = MX.abstained(answer)
    if q.abstention:
        correct = abst
    elif q.keys:
        correct = matched == total
    else:
        correct = None  # no deterministic key: judge only
    return {"correct_det": correct, "keys_matched": matched, "keys_total": total, "abstained": abst,
            "stale": MX.stale_answer(q.stale, q.keys, answer) if q.stale else None,
            "token_f1": round(MX.token_f1(answer, q.answer), 4)}


class Runner:
    def __init__(self, mctx: MethodContext, out_root: Path | None = None):
        self.mctx = mctx
        self.repo, self.llm, self.tok = mctx.repo, mctx.require_llm(), mctx.tok
        self.out_root = out_root or PROJECT_ROOT / "data" / "results"
        self.answer_prompt = load_prompt(*ANSWER)
        self.judge_prompt = load_prompt("judge", "v1")
        self.extractor = MemoryExtractor(self.llm, load_prompt(*EXTRACTION))

    def experiment_config(self, cfg: RunConfig, instances: Sequence[BenchInstance]) -> dict[str, Any]:
        emb = self.mctx.require_vectors().embedder
        return {
            "run": {k: v for k, v in asdict(cfg).items() if k != "notes"},
            "research_config": self.mctx.settings.research_config(),
            "prompts": {"extraction": self.extractor.prompt.id, "extraction_config": self.extractor.config_id,
                        "answer": self.answer_prompt.id,
                        "judge": self.judge_prompt.id if cfg.judge else None},
            "llm": {"model": self.llm.model, "digest": self.llm.model_digest()},
            "embedder": {"name": emb.name, "revision": emb.revision},
            "tokenizer": {"name": self.tok.info.name, "revision": self.tok.info.revision},
            "instances": [{"dataset": i.dataset, "instance_id": i.instance_id, "meta": i.meta,
                           "questions": len(i.questions)} for i in instances],
            "git": _git(),
        }

    def judge(self, q: BenchQuestion, answer: str) -> bool | None:
        user = f"QUESTION: {q.question}\nTYPE: {q.qtype}\nGOLD: {q.answer}\nRESPONSE: {answer}"
        try:
            out, _ = chat_structured(self.llm, [{"role": "system", "content": self.judge_prompt.text},
                                                {"role": "user", "content": user}], JudgeOut)
            return out.correct
        except LLMError as e:
            log.warning("judge failed for %s: %s", q.question_id, e)
            return None

    def run(self, instances: Sequence[BenchInstance], cfg: RunConfig) -> tuple[str, Path]:
        conf = self.experiment_config(cfg, instances)
        exp_id = self.repo.create_experiment(cfg.name, conf, config_hash(conf), cfg.notes)
        out = self.out_root / exp_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(conf, indent=2, default=str))
        rows_path = out / "results.jsonl"
        builds_path = out / "builds.jsonl"
        log.info("Experiment %s -> %s", exp_id, out)
        with rows_path.open("w") as rows, builds_path.open("w") as builds:
            for inst in instances:
                ing = ingest(self.repo, self.extractor, inst, extract_assistant=cfg.extract_assistant)
                builds.write(json.dumps({"kind": "ingest", "instance_id": inst.instance_id, **asdict(ing)},
                                        default=str) + "\n")
                prov = Provenance(self.repo, ing.session_map)
                for name in cfg.methods:
                    m = get_method(name, self.mctx, **cfg.method_params.get(name, {}))
                    for b in ([None] if m.ignores_budget else cfg.budgets_b):
                        self._method_at_budget(exp_id, inst, ing, prov, m, b, cfg, rows, builds)
        return exp_id, out

    def _method_at_budget(self, exp_id, inst, ing: IngestResult, prov: Provenance, m: MemoryMethod, b, cfg,
                          rows, builds) -> None:
        t0 = time.perf_counter()
        try:
            v = m.build(ing.scope_id, b)
        except Exception as e:  # noqa: BLE001 - a failed build is a result, not a crash
            builds.write(json.dumps({"kind": "build_failed", "instance_id": inst.instance_id, "method": m.name,
                                     "budget_b": b, "error": f"{type(e).__name__}: {e}"[:500]}) + "\n")
            log.error("build %s B=%s failed: %s", m.name, b, e)
            return
        build_s = time.perf_counter() - t0
        snap = self.repo.render_snapshot(v.version_id, m.render)
        retained = "\n".join(snap.texts.values())
        units = prov.unit_sessions(snap)
        builds.write(json.dumps({"kind": "build", "instance_id": inst.instance_id, "method": m.name, "budget_b": b,
                                 "version_id": v.version_id, "stored_tokens": v.stored_tokens,
                                 "units": len(snap.texts), "build_seconds": round(build_s, 2)}) + "\n")
        for r in cfg.budgets_r:
            for q in inst.questions:
                t1 = time.perf_counter()
                ctx: RetrievedContext = m.retrieve(v.version_id, q.question, r)
                ans = self.llm.chat(answer_messages(self.answer_prompt.text, ctx, question_text(q))).text
                ans_s = time.perf_counter() - t1
                ret_m, ret_n = MX.retention(q.critical, retained)
                row = {
                    "experiment_id": exp_id, "dataset": inst.dataset, "instance_id": inst.instance_id,
                    "scope_id": ing.scope_id, "question_id": q.question_id, "qtype": q.qtype, "method": m.name,
                    "budget_b": b, "budget_r": r, "version_id": v.version_id, "stored_tokens": v.stored_tokens,
                    "units": len(snap.texts), "context_tokens": ctx.tokens, "context_units": len(ctx.unit_keys),
                    "question": q.question, "gold": q.answer, "answer": ans, **score(q, ans),
                    "judge_correct": self.judge(q, ans) if cfg.judge else None,
                    "retention_matched": ret_m, "retention_total": ret_n,
                    "evidence_recall_context": _covered(q.evidence_sessions, ctx.unit_keys, units),
                    "evidence_retained": _covered(q.evidence_sessions, list(units), units),
                    "build_seconds": round(build_s, 2), "answer_seconds": round(ans_s, 2),
                }
                rows.write(json.dumps(row, default=str) + "\n")
                rows.flush()
