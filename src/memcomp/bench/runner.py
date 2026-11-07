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


class SystemicFailureError(RuntimeError):
    """Raised when builds keep failing with the same error: continuing would only produce a lopsided
    experiment (observed in P6 E1 attempt 1). The run stops; completed rows are kept and resumable."""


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
        self.max_consecutive_build_failures = 3
        self._fail_streak: list[str] = []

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

    def run(self, instances: Sequence[BenchInstance], cfg: RunConfig,
            resume_dir: Path | None = None) -> tuple[str, Path]:
        """Run (or resume) an experiment. On resume, every (instance, method, B, R) already complete in
        ``results.jsonl`` is skipped; incomplete combinations are re-run with a fresh version."""
        if resume_dir is not None:
            out = Path(resume_dir)
            exp_id = out.name
            self.repo.get_experiment(exp_id)  # must exist in the authoritative store
            done = self._done(out)
            log.info("Resuming %s: %d complete combinations", exp_id, len(done))
        else:
            exp_id, out = self.register(instances, cfg)
            done = {}
        log.info("Experiment %s -> %s", exp_id, out)
        with (out / "results.jsonl").open("a") as rows, (out / "builds.jsonl").open("a") as builds:
            for inst in instances:
                ing = ingest(self.repo, self.extractor, inst, extract_assistant=cfg.extract_assistant)
                builds.write(json.dumps({"kind": "ingest", "instance_id": inst.instance_id, **asdict(ing)},
                                        default=str) + "\n")
                prov = Provenance(self.repo, ing.session_map)
                for spec in cfg.methods:
                    m = self.method_for(spec, cfg)
                    for b in ([None] if m.ignores_budget else cfg.budgets_b):
                        todo = [r for r in cfg.budgets_r
                                if done.get((inst.instance_id, spec, b, r), 0) < len(inst.questions)]
                        if todo:
                            self._method_at_budget(exp_id, inst, ing, prov, m, b, cfg, rows, builds, spec, todo)
                builds.flush()
        return exp_id, out

    def register(self, instances: Sequence[BenchInstance], cfg: RunConfig) -> tuple[str, Path]:
        """Record the full experiment configuration (incl. every instance) before anything runs."""
        conf = self.experiment_config(cfg, instances)
        exp_id = self.repo.create_experiment(cfg.name, conf, config_hash(conf), cfg.notes)
        out = self.out_root / exp_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(conf, indent=2, default=str))
        return exp_id, out

    def method_for(self, spec: str, cfg: RunConfig) -> MemoryMethod:
        """``name`` or ``name@variant`` (M-IV ablations); the spec string is the reported method label."""
        from memcomp.methods.m4 import ABLATIONS
        from memcomp.methods.m4v2 import ABLATIONS_V2

        name, _, variant = spec.partition("@")
        params = dict(cfg.method_params.get(name, {}))
        if variant:
            table = {"M-IV": ABLATIONS, "M-IV2": {**ABLATIONS, **ABLATIONS_V2},
                     "M-II": {"dated": {"dates": "first_md"},
                              "compact_dated": {"dates": "first_md", "render": "compact"}}}.get(name, {})
            if variant not in table:
                raise ValueError(f"unknown method variant {spec!r}")
            params.update(table[variant])
        return get_method(name, self.mctx, **params)

    @staticmethod
    def _done(out: Path) -> dict[tuple, int]:
        done: dict[tuple, int] = {}
        path = out / "results.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    k = (r["instance_id"], r["method"], r["budget_b"], r["budget_r"])
                    done[k] = done.get(k, 0) + 1
        return done

    def _method_at_budget(self, exp_id, inst, ing: IngestResult, prov: Provenance, m: MemoryMethod, b, cfg,
                          rows, builds, label: str | None = None, budgets_r: Sequence[int] | None = None) -> None:
        label = label or m.name
        t0 = time.perf_counter()
        try:
            v = m.build(ing.scope_id, b)
        except Exception as e:  # noqa: BLE001 - a failed build is a result, not a crash
            builds.write(json.dumps({"kind": "build_failed", "instance_id": inst.instance_id, "method": label,
                                     "budget_b": b, "error": f"{type(e).__name__}: {e}"[:500]}) + "\n")
            builds.flush()
            log.error("build %s B=%s failed: %s", m.name, b, e)
            self._fail_streak.append(type(e).__name__)
            streak = self._fail_streak[-self.max_consecutive_build_failures:]
            if len(streak) == self.max_consecutive_build_failures and len(set(streak)) == 1:
                raise SystemicFailureError(
                    f"{len(streak)} consecutive builds failed with {streak[0]}; stopping (resumable)") from e
            return
        self._fail_streak.clear()
        build_s = time.perf_counter() - t0
        snap = self.repo.render_snapshot(v.version_id, m.render)
        retained = "\n".join(snap.texts.values())
        units = prov.unit_sessions(snap)
        builds.write(json.dumps({"kind": "build", "instance_id": inst.instance_id, "method": label, "budget_b": b,
                                 "version_id": v.version_id, "stored_tokens": v.stored_tokens,
                                 "units": len(snap.texts), "build_seconds": round(build_s, 2)}) + "\n")
        for r in (budgets_r or cfg.budgets_r):
            for q in inst.questions:
                t1 = time.perf_counter()
                ctx: RetrievedContext = m.retrieve(v.version_id, q.question, r)
                ans = self.llm.chat(answer_messages(self.answer_prompt.text, ctx, question_text(q))).text
                ans_s = time.perf_counter() - t1
                ret_m, ret_n = MX.retention(q.critical, retained)
                row = {
                    "experiment_id": exp_id, "dataset": inst.dataset, "instance_id": inst.instance_id,
                    "scope_id": ing.scope_id, "question_id": q.question_id, "qtype": q.qtype, "method": label,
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
