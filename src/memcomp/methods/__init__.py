"""Memory methods registry.

Implemented (P2): uncompacted, full_history, truncation, naive_summary, M-I, M-II, M-III.
M-IV arrives in P3; M-V (learned policy) is future work.
"""
from __future__ import annotations

from memcomp.methods.base import (BuildPlan, MemoryMethod, MethodContext, RetrievedContext, default_validity,
                                  format_context, pack_context)
from memcomp.methods.baselines import FullHistory, NaiveSummary, Truncation
from memcomp.methods.claims import TypedFlat, Uncompacted, VectorOnly
from memcomp.methods.hierarchical import Hierarchical

REGISTRY: dict[str, type[MemoryMethod]] = {
    cls.name: cls for cls in (Uncompacted, FullHistory, Truncation, NaiveSummary, VectorOnly, TypedFlat, Hierarchical)
}


def get_method(name: str, ctx: MethodContext, **params) -> MemoryMethod:
    try:
        return REGISTRY[name](ctx, **params)
    except KeyError:
        raise KeyError(f"unknown memory method {name!r}; known: {sorted(REGISTRY)}") from None


__all__ = ["REGISTRY", "get_method", "MemoryMethod", "MethodContext", "RetrievedContext", "BuildPlan",
           "default_validity", "format_context", "pack_context"]
