"""Memory methods registry.

Implemented: uncompacted, full_history, truncation, naive_summary, M-I, M-II, M-III (P2), M-IV (P3), M-IV2 = M-IV' (post-P6 redesign).
M-V (learned policy) is future work.
"""
from __future__ import annotations

from memcomp.methods.base import (BuildPlan, MemoryMethod, MethodContext, RetrievedContext, default_validity,
                                  format_context, pack_context)
from memcomp.methods.baselines import FullHistory, NaiveSummary, Truncation
from memcomp.methods.claims import TypedFlat, Uncompacted, VectorOnly
from memcomp.methods.hierarchical import Hierarchical
from memcomp.methods.m4 import ProvenanceGraph
from memcomp.methods.m4v2 import ProvenanceGraphV2

REGISTRY: dict[str, type[MemoryMethod]] = {
    cls.name: cls for cls in (Uncompacted, FullHistory, Truncation, NaiveSummary, VectorOnly, TypedFlat, Hierarchical,
                                  ProvenanceGraph, ProvenanceGraphV2)
}


def get_method(name: str, ctx: MethodContext, **params) -> MemoryMethod:
    try:
        return REGISTRY[name](ctx, **params)
    except KeyError:
        raise KeyError(f"unknown memory method {name!r}; known: {sorted(REGISTRY)}") from None


__all__ = ["REGISTRY", "get_method", "MemoryMethod", "MethodContext", "RetrievedContext", "BuildPlan",
           "default_validity", "format_context", "pack_context"]
