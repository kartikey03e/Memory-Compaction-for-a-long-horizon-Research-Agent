"""FAISS projection of a version's retained units (derived, rebuildable, persisted).

One exact inner-product index per version over the *rendered retained text* of
each unit, i.e. exactly what the method stored. Each index carries a fingerprint
(embedder name + revision + hash of every unit's text); a saved index is reused
only when its fingerprint matches the authoritative snapshot, otherwise rebuilt.
"""
from __future__ import annotations

import hashlib
import json
import os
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


def vector_fingerprint(snap: VersionSnapshot, embedder: Embedder) -> str:
    units = sorted((k, hashlib.sha256(t.encode()).hexdigest()) for k, t in snap.texts.items())
    return hashlib.sha256(json.dumps([embedder.name, embedder.revision, embedder.dim, units]).encode()).hexdigest()


class FaissIndexStore:
    name = "faiss"

    def __init__(self, embedder: Embedder, export_dir: Path | None = None):
        self.embedder = embedder
        self.export_dir = export_dir
        self._idx: dict[str, tuple[faiss.Index, list[str], str]] = {}
        self.loads = 0  # indexes loaded from disk (observability / tests)
        self.builds = 0

    # -- persistence -------------------------------------------------------------
    def _paths(self, version_id: str) -> tuple[Path, Path]:
        assert self.export_dir is not None
        return self.export_dir / f"{version_id}.faiss", self.export_dir / f"{version_id}.meta.json"

    def _save(self, version_id: str, index: faiss.Index, keys: list[str], fp: str) -> None:
        if not self.export_dir:
            return
        self.export_dir.mkdir(parents=True, exist_ok=True)
        ipath, mpath = self._paths(version_id)
        tmp_i, tmp_m = ipath.with_suffix(".faiss.tmp"), mpath.with_suffix(".json.tmp")
        faiss.write_index(index, str(tmp_i))
        tmp_m.write_text(json.dumps({"keys": keys, "fingerprint": fp, "embedder": self.embedder.name,
                                     "revision": self.embedder.revision}))
        os.replace(tmp_i, ipath)  # atomic renames: a reader never sees a half-written pair
        os.replace(tmp_m, mpath)

    def _load(self, version_id: str, expected_fp: str) -> bool:
        if not self.export_dir:
            return False
        ipath, mpath = self._paths(version_id)
        if not (ipath.exists() and mpath.exists()):
            return False
        try:
            meta = json.loads(mpath.read_text())
            if meta.get("fingerprint") != expected_fp:
                log.warning("FAISS index for %s is stale on disk; rebuilding", version_id)
                return False
            index = faiss.read_index(str(ipath))
            if index.ntotal != len(meta["keys"]) or index.d != self.embedder.dim:
                return False
        except Exception as e:  # noqa: BLE001 - corrupt file -> rebuild
            log.warning("FAISS index for %s unreadable (%s); rebuilding", version_id, e)
            return False
        self._idx[version_id] = (index, meta["keys"], expected_fp)
        self.loads += 1
        return True

    # -- projector protocol ------------------------------------------------------------
    def project(self, snap: VersionSnapshot) -> None:
        keys = sorted(snap.texts)
        vecs = self.embedder.embed([snap.texts[k] for k in keys]) if keys else np.zeros((0, self.embedder.dim), np.float32)
        index = faiss.IndexFlatIP(self.embedder.dim)
        if len(keys):
            index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        fp = vector_fingerprint(snap, self.embedder)
        self._idx[snap.version.version_id] = (index, keys, fp)
        self.builds += 1
        self._save(snap.version.version_id, index, keys, fp)

    def verify(self, snap: VersionSnapshot) -> None:
        entry = self._idx.get(snap.version.version_id)
        if entry is None:
            raise VectorIndexMismatchError("version not indexed")
        index, keys, fp = entry
        if index.ntotal != len(snap.texts) or set(keys) != set(snap.texts):
            raise VectorIndexMismatchError(f"faiss has {index.ntotal} vectors, version has {len(snap.texts)} units")
        if fp != vector_fingerprint(snap, self.embedder):
            raise VectorIndexMismatchError("faiss fingerprint differs from the authoritative snapshot")

    def ensure(self, snap: VersionSnapshot) -> str:
        """Make the index for ``snap`` available and correct: 'memory' | 'disk' | 'rebuilt'."""
        vid = snap.version.version_id
        fp = vector_fingerprint(snap, self.embedder)
        entry = self._idx.get(vid)
        if entry is not None and entry[2] == fp:
            return "memory"
        if self._load(vid, fp):
            self.verify(snap)
            return "disk"
        self.project(snap)
        self.verify(snap)
        return "rebuilt"

    def has(self, version_id: str) -> bool:
        return version_id in self._idx

    def fingerprint(self, version_id: str) -> str | None:
        e = self._idx.get(version_id)
        return e[2] if e else None

    def drop(self, version_id: str) -> None:
        self._idx.pop(version_id, None)

    def search(self, version_id: str, query: str, k: int | None = None) -> list[tuple[str, float]]:
        """Units of a version ranked by cosine similarity to ``query`` (all units if ``k`` is None)."""
        index, keys, _ = self._idx[version_id]
        if index.ntotal == 0:
            return []
        q = self.embedder.embed([query]).astype(np.float32)
        scores, ids = index.search(q, min(k or index.ntotal, index.ntotal))
        return [(keys[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
