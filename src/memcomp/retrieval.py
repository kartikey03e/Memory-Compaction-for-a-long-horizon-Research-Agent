"""Shared first-stage retrieval for every embedding-based method (M-I .. M-IV).

* dense  — FAISS cosine over the retained unit texts (MiniLM)
* sparse — BM25 over the same texts; tokens keep exact values (``0.912``, ``resnet-18``)
* hybrid — Reciprocal Rank Fusion of dense and sparse rankings

The mode is one global setting (``RETRIEVAL_MODE``) applied identically to all
methods, so differences between methods come from what they retain and (for
M-IV) graph expansion — not from a better first-stage retriever.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed set of documents (a sealed version's units)."""

    def __init__(self, docs: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.keys = sorted(docs)
        self.tf = {k: Counter(tokenize(docs[k])) for k in self.keys}
        self.len = {k: sum(c.values()) for k, c in self.tf.items()}
        self.avg = (sum(self.len.values()) / len(self.keys)) if self.keys else 0.0
        df: dict[str, int] = defaultdict(int)
        for c in self.tf.values():
            for t in c:
                df[t] += 1
        n = len(self.keys)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str) -> list[tuple[str, float]]:
        q = [t for t in tokenize(query) if t in self.idf]
        out = []
        for k in self.keys:
            tf, dl, s = self.tf[k], self.len[k], 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            if s > 0:
                out.append((k, s))
        out.sort(key=lambda kv: (-kv[1], kv[0]))
        return out


def rrf(rankings: Sequence[Sequence[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d)); deterministic tie-break by key."""
    score: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for r, (key, _) in enumerate(ranking, 1):
            score[key] += 1.0 / (k + r)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def fuse(dense: Sequence[tuple[str, float]], sparse: Sequence[tuple[str, float]], mode: str,
         k: int = 60, universe: Iterable[str] = ()) -> list[tuple[str, float]]:
    """First-stage ranking for ``mode`` in {dense, hybrid}; every unit of ``universe`` appears once."""
    if mode == "dense":
        ranked = list(dense)
    elif mode == "hybrid":
        ranked = rrf([dense, sparse], k)
    else:
        raise ValueError(f"unknown retrieval mode {mode!r}")
    seen = {key for key, _ in ranked}
    ranked += [(u, 0.0) for u in sorted(set(universe) - seen)]
    return ranked
