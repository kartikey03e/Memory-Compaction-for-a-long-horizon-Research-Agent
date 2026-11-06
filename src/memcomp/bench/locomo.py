"""LoCoMo adapter — UNVALIDATED.

Written against the published ``locomo10.json`` layout (sample_id; conversation with
speaker_a/speaker_b, session_N lists of {speaker, dia_id, text} and
session_N_date_time; qa list with question/answer/evidence/category). The real
file has not been downloaded (not approved yet), so this adapter is tested only on
a hand-written fixture in that layout. Validate it on the real file before use.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from memcomp.bench.schema import BenchInstance, BenchQuestion, BenchSession, BenchTurn

DATASET = "locomo10"
VALIDATED = False
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
_DT = re.compile(r"(\d{1,2}):(\d{2})\s*([ap]m)\s+on\s+(\d{1,2})\s+(\w+),?\s+(\d{4})", re.I)


def parse_date(s: str) -> datetime:
    m = _DT.search(s)
    if not m:
        raise ValueError(f"unrecognised LoCoMo date: {s!r}")
    h, mi, ap, d, mon, y = m.groups()
    h = int(h) % 12 + (12 if ap.lower() == "pm" else 0)
    return datetime.strptime(f"{d} {mon[:3]} {y}", "%d %b %Y").replace(hour=h, minute=int(mi))


def load(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def to_instance(raw: dict) -> BenchInstance:
    conv = raw["conversation"]
    nums = sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k))
    sessions, dia_session = [], {}
    for n in nums:
        turns = []
        for t in conv[f"session_{n}"]:
            dia_session[t["dia_id"]] = f"session_{n}"
            # Both speakers are people; keep names in the text and ingest all turns as user turns.
            turns.append(BenchTurn(role="user", content=f"{t['speaker']}: {t['text']}"))
        sessions.append(BenchSession(session_id=f"session_{n}", date=parse_date(conv[f"session_{n}_date_time"]),
                                     turns=turns))
    sessions.sort(key=lambda s: s.date)
    qs = []
    for i, qa in enumerate(raw["qa"]):
        cat = CATEGORIES.get(qa.get("category"), str(qa.get("category")))
        adv = cat == "adversarial"
        ans = str(qa.get("answer", qa.get("adversarial_answer", "")))
        qs.append(BenchQuestion(
            question_id=f"{raw['sample_id']}-{i}", qtype=cat, question=qa["question"],
            answer="Not mentioned in the conversation." if adv else ans,
            keys=[] if adv else ([[ans]] if len(ans.split()) <= 4 else []), abstention=adv,
            evidence_sessions=sorted({dia_session[e] for e in qa.get("evidence", []) if e in dia_session})))
    return BenchInstance(dataset=DATASET, instance_id=str(raw["sample_id"]), sessions=sessions, questions=qs,
                         meta={"validated": VALIDATED})
