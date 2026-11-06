"""Evaluation metrics. Deterministic metrics are primary; the LLM judge is secondary and recorded
with its prompt id (note: judge = answerer model here -> possible self-preference bias)."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence

from memcomp.methods.m4_engine import numbers

_ABSTAIN = re.compile(
    r"\b(do(?:es)? not know|don'?t know|not (?:mentioned|available|specified|stated|provided|in (?:the )?memory)|"
    r"no (?:information|record|mention|data)|cannot (?:find|determine|tell)|can't (?:find|determine|tell)|"
    r"unable to (?:find|determine)|not sure|unknown)\b", re.I)


def normalize(text: str) -> str:
    t = text.lower().replace(",", "")
    t = "".join(ch if ch not in string.punctuation or ch in ".%-" else " " for ch in t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _num(s: str) -> float | None:
    try:
        return round(float(s.replace(",", "").rstrip("%")), 9)
    except ValueError:
        return None


def key_present(key: str, text: str) -> bool:
    """Numeric keys match by value (0.10 == 0.1, '94.2%' == 94.2); others by normalised substring."""
    v = _num(key.strip())
    if v is not None:
        return v in numbers(text.replace("%", " "))
    k = normalize(key)
    return bool(k) and re.search(rf"(?<![\w.]){re.escape(k)}(?![\w])", normalize(text)) is not None


def groups_matched(groups: Sequence[Sequence[str]], text: str) -> tuple[int, int]:
    """(matched groups, total groups); a group matches if any alternative is present."""
    return sum(any(key_present(k, text) for k in g) for g in groups), len(groups)


def key_match(groups: Sequence[Sequence[str]], text: str) -> bool:
    m, n = groups_matched(groups, text)
    return n > 0 and m == n


def stale_answer(stale: Iterable[str], groups: Sequence[Sequence[str]], text: str) -> bool:
    """A stale value appears while the current answer does not."""
    return any(key_present(s, text) for s in stale) and not key_match(groups, text)


def abstained(text: str) -> bool:
    return bool(_ABSTAIN.search(text))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def retention(critical: Sequence[Sequence[str]], retained_text: str) -> tuple[int, int]:
    """How many research-critical fact groups survive in a version's retained text (no LLM)."""
    return groups_matched(critical, retained_text)
