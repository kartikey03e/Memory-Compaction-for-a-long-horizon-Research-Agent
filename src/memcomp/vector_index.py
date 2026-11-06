"""FAISS projection of a version's retained units (derived, rebuildable).

One exact inner-product index per version over the *rendered retained text* of
each unit, i.e. exactly what the method stored. ``verify`` checks the index holds
exactly the version's units.
"""
from __future__ import annotations

import json
from pathlib import Path

# torch is never imported in this process: the embedding model runs in a worker
# process (see memcomp.embeddings) because torch and faiss ship conflicting libomp.
import faiss
import numpy as np

from memcomp.embeddings import Embedder
from memcomp.logging_setup import get_logger
from memcomp.repository import VersionSnapshot

log = get_logger("faiss")


class VectorIndexMismatchError(RuntimeError):
    pass


class FaissIndexStore:
    name = "faiss"

    def __init__(self, embedder: Embedder, export_dir: Path | None = None):
        self.embedder = embedder
        self.export_dir = export_dir
        self._idx: dict[str, tuple[faiss.Index, list[str]]] = {}

    def project(self, snap: VersionSnapshot) -> None:
        keys = sorted(snap.texts)
        vecs = self.embedder.embed([snap.texts[k] for k in keys]) if keys else np.zeros((0, self.embedder.dim), np.float32)
        index = faiss.IndexFlatIP(self.embedder.dim)
        if len(keys):
            index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self._idx[snap.version.version_id] = (index, keys)
        if self.export_dir:
            self.export_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(self.export_dir / f"{snap.version.version_id}.faiss"))
            (self.export_dir / f"{snap.version.version_id}.keys.json").write_text(json.dumps(keys))

    def verify(self, snap: VersionSnapshot) -> None:
        entry = self._idx.get(snap.version.version_id)
        if entry is None:
            raise VectorIndexMismatchError("version not indexed")
        index, keys = entry
        if index.ntotal != len(snap.texts) or set(keys) != set(snap.texts):
            raise VectorIndexMismatchError(f"faiss has {index.ntotal} vectors, version has {len(snap.texts)} units")

    def has(self, version_id: str) -> bool:
        return version_id in self._idx

    def drop(self, version_id: str) -> None:
        self._idx.pop(version_id, None)

    def search(self, version_id: str, query: str, k: int | None = None) -> list[tuple[str, float]]:
        """Units of a version ranked by cosine similarity to ``query`` (all units if ``k`` is None)."""
        index, keys = self._idx[version_id]
        if index.ntotal == 0:
            return []
        q = self.embedder.embed([query]).astype(np.float32)
        scores, ids = index.search(q, min(k or index.ntotal, index.ntotal))
        return [(keys[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
