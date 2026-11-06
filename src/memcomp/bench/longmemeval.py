"""LongMemEval adapter (validated against ``longmemeval_s_cleaned.json``, 500 questions).

Each LongMemEval question has its own haystack of sessions, so one question = one
``BenchInstance`` (= one memory scope). Full haystacks (~48 sessions, ~115k tokens)
are too slow for per-turn extraction with a local 7B model, so pilots use a
documented subset: the question's answer sessions plus ``distractors`` randomly
chosen haystack sessions (seeded). This is NOT the official LongMemEval_S setting;
results must be labelled with the subset string in ``meta['subset']``.
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path

from memcomp.bench.schema import BenchInstance, BenchQuestion, BenchSession, BenchTurn

DATASET = "longmemeval_s"
_DATE = re.compile(r"(\d{4})/(\d{2})/(\d{2}) \(\w+\) (\d{2}):(\d{2})")


def parse_date(s: str) -> datetime:
    m = _DATE.match(s.strip())
    if not m:
        raise ValueError(f"unrecognised LongMemEval date: {s!r}")
    y, mo, d, h, mi = map(int, m.groups())
    return datetime(y, mo, d, h, mi)


def load(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not data or "haystack_sessions" not in data[0]:
        raise ValueError("not a LongMemEval file")
    return data


def _short(ans: str) -> bool:
    return len(ans.split()) <= 4 or bool(re.fullmatch(r"[\d.,%$ ]+", ans))


def to_instance(raw: dict, distractors: int | None = 2, seed: int = 0) -> BenchInstance:
    """``distractors=None`` keeps the full haystack (official setting)."""
    ids, dates, sess = raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"]
    answer_ids = set(raw["answer_session_ids"])
    keep = list(range(len(ids)))
    subset = "full"
    if distractors is not None:
        others = [i for i in keep if ids[i] not in answer_ids]
        rng = random.Random(f"{DATASET}:{raw['question_id']}:{seed}")
        keep = sorted([i for i in keep if ids[i] in answer_ids] + rng.sample(others, min(distractors, len(others))))
        subset = f"answer_sessions+{distractors}_distractors(seed={seed})"
    sessions = [BenchSession(session_id=ids[i], date=parse_date(dates[i]),
                             turns=[BenchTurn(role=t["role"], content=t["content"]) for t in sess[i] if t.get("content")])
                for i in keep]
    sessions.sort(key=lambda s: (s.date, s.session_id))  # chronological ingestion
    ans = str(raw["answer"])
    abst = raw["question_id"].endswith("_abs")
    q = BenchQuestion(question_id=raw["question_id"], qtype=raw["question_type"] + ("_abs" if abst else ""),
                      question=raw["question"], answer=ans, question_date=parse_date(raw["question_date"]),
                      keys=[[ans]] if (_short(ans) and not abst) else [], abstention=abst,
                      evidence_sessions=[i for i in raw["answer_session_ids"] if i in {s.session_id for s in sessions}],
                      critical=[[ans]] if (_short(ans) and not abst) else [])
    return BenchInstance(dataset=DATASET, instance_id=raw["question_id"], sessions=sessions, questions=[q],
                         meta={"subset": subset, "question_type": raw["question_type"],
                               "haystack_sessions_total": len(ids)})


def sample(data: list[dict], n: int, seed: int = 0, types: list[str] | None = None) -> list[dict]:
    """Stratified (round-robin over question types), seeded, deterministic sample of ``n`` questions."""
    rng = random.Random(f"{DATASET}:sample:{seed}")
    by_type: dict[str, list[dict]] = {}
    for r in data:
        if types is None or r["question_type"] in types:
            by_type.setdefault(r["question_type"], []).append(r)
    for v in by_type.values():
        rng.shuffle(v)
    out, order = [], sorted(by_type)
    while len(out) < n and any(by_type.values()):
        for t in order:
            if by_type[t] and len(out) < n:
                out.append(by_type[t].pop())
    return out
