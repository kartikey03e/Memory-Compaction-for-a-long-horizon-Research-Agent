"""Cross-store consistency, repair, and safe activation / rollback.

MySQL is authoritative; FAISS and the graph store (Neo4j/NetworkX) are derived.
For a version this module:

* ``check``    — compares each required derived store with the MySQL snapshot
                 (fingerprint + exact key/node/edge sets): ok | missing | stale | error
* ``repair``   — rebuilds every non-ok store from MySQL and re-verifies it
* ``activate`` — READY versions only; checks, repairs if needed, re-checks, and only then
                 moves the active pointer. If any required store cannot be verified the
                 activation is refused and the previously active version stays active.
* ``rollback`` — the same guarantees for re-activating the previous version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from memcomp.logging_setup import get_logger
from memcomp.methods import MemoryMethod, MethodContext, get_method
from memcomp.repository import VersionSnapshot, VersionStateError
from memcomp.schemas import VersionRecord, VersionStatus

log = get_logger("versions")
Status = Literal["ok", "missing", "stale", "error"]


class ActivationRefusedError(VersionStateError):
    def __init__(self, report: "ConsistencyReport"):
        super().__init__(f"activation of {report.version_id} refused: {report.summary()}")
        self.report = report


@dataclass
class StoreCheck:
    store: str
    status: Status
    detail: str = ""


@dataclass
class ConsistencyReport:
    version_id: str
    strategy: str
    checks: list[StoreCheck] = field(default_factory=list)
    repaired: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.status == "ok" for c in self.checks)

    def summary(self) -> str:
        return ", ".join(f"{c.store}={c.status}" + (f" ({c.detail})" if c.detail and c.status != "ok" else "")
                         for c in self.checks) or "no derived stores required"


class VersionManager:
    def __init__(self, mctx: MethodContext):
        self.mctx = mctx
        self._methods: dict[str, MemoryMethod] = {}

    def method(self, strategy: str) -> MemoryMethod:
        if strategy not in self._methods:
            self._methods[strategy] = get_method(strategy, self.mctx)
        return self._methods[strategy]

    def required_stores(self, m: MemoryMethod) -> list:
        """Derived stores a version of this method must have before it may be active."""
        stores = []
        if m.uses_embeddings:
            stores.append(self.mctx.require_vectors())
        if m.uses_graph:
            stores.append(self.mctx.require_graph())
        for p in self.mctx.projectors:  # stores configured to receive every version (e.g. the agent's graph)
            if all(p is not s for s in stores):
                stores.append(p)
        return stores

    def _snapshot(self, v: VersionRecord) -> tuple[MemoryMethod, VersionSnapshot]:
        m = self.method(v.strategy)
        return m, self.mctx.repo.render_snapshot(v.version_id, m.render)

    # ------------------------------------------------------------------ check / repair
    def check(self, version_id: str) -> ConsistencyReport:
        v = self.mctx.repo.get_version(version_id)
        m, snap = self._snapshot(v)
        rep = ConsistencyReport(version_id, v.strategy)
        for store in self.required_stores(m):
            rep.checks.append(self._check_one(store, snap))
        return rep

    @staticmethod
    def _check_one(store, snap: VersionSnapshot) -> StoreCheck:
        vid = snap.version.version_id
        try:
            if store.name == "faiss" and not store.has(vid):
                from memcomp.vector_index import vector_fingerprint
                store._load(vid, vector_fingerprint(snap, store.embedder))  # a saved, matching index counts
            if not store.has(vid):
                return StoreCheck(store.name, "missing", "no projection for this version")
            store.verify(snap)
            return StoreCheck(store.name, "ok")
        except Exception as e:  # noqa: BLE001 - any mismatch/connection problem is reported, never hidden
            kind = "stale" if "mismatch" in str(e).lower() or "fingerprint" in str(e).lower() else "error"
            return StoreCheck(store.name, kind, f"{type(e).__name__}: {e}"[:300])

    def repair(self, version_id: str) -> ConsistencyReport:
        """Rebuild every non-ok derived store from MySQL, then re-check."""
        v = self.mctx.repo.get_version(version_id)
        if v.status != VersionStatus.READY:
            raise VersionStateError(f"only READY versions are projected ({version_id} is {v.status})")
        m, snap = self._snapshot(v)
        repaired = []
        for store in self.required_stores(m):
            if self._check_one(store, snap).status != "ok":
                try:
                    store.project(snap)
                    store.verify(snap)
                    repaired.append(store.name)
                    log.info("Repaired %s projection of %s", store.name, version_id)
                except Exception as e:  # noqa: BLE001
                    log.error("Repair of %s for %s failed: %s", store.name, version_id, e)
        rep = self.check(version_id)
        rep.repaired = repaired
        return rep

    # ------------------------------------------------------------------ activation
    def activate(self, version_id: str, reason: str | None = None, *, _action: str = "activate") -> VersionRecord:
        v = self.mctx.repo.get_version(version_id)
        if v.status != VersionStatus.READY:
            raise VersionStateError(f"only READY versions can be activated ({version_id} is {v.status})")
        rep = self.check(version_id)
        if not rep.ok:
            log.warning("Version %s not consistent (%s); repairing before activation", version_id, rep.summary())
            rep = self.repair(version_id)
        if not rep.ok:
            raise ActivationRefusedError(rep)  # active pointer untouched
        return self.mctx.repo.activate(version_id, reason, _action=_action)

    def rollback(self, scope_id: str, reason: str | None = None) -> VersionRecord:
        target = self.mctx.repo.rollback_target(scope_id)
        return self.activate(target, reason or "rollback", _action="rollback")

    def check_active(self, scope_id: str) -> ConsistencyReport | None:
        v = self.mctx.repo.active_version(scope_id)
        return self.check(v.version_id) if v else None
