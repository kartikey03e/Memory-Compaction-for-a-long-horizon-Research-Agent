"""Derived graph projections of a memory version (Neo4j, or NetworkX fallback).

The graph is never authoritative. Each projection is rebuilt from a MySQL
``VersionSnapshot`` and stamped with a **fingerprint** of that snapshot, so a
consistency check can tell "missing", "stale/tampered" and "ok" apart.

Neo4j projections are atomic: delete, nodes, edges and the fingerprint marker are
written in ONE transaction, so a partially projected version is never visible.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import networkx as nx

from memcomp.config import Settings, get_settings
from memcomp.logging_setup import get_logger
from memcomp.repository import VersionSnapshot

log = get_logger("graph")


class ProjectionMismatchError(RuntimeError):
    pass


def _expected(snap: VersionSnapshot) -> tuple[set[str], set[tuple[str, str, str]]]:
    nodes = {m.memory.memory_id for m in snap.members}
    edges = {(l.src_id, l.dst_id, l.rel.value) for l in snap.links}
    return nodes, edges


def graph_fingerprint(snap: VersionSnapshot) -> str:
    """Hash of everything the graph must reflect (nodes with type/validity, typed edges)."""
    nodes = sorted((m.memory.memory_id, m.memory.type.value, m.validity) for m in snap.members)
    edges = sorted((l.src_id, l.dst_id, l.rel.value) for l in snap.links)
    return hashlib.sha256(json.dumps([nodes, edges]).encode()).hexdigest()


Edge = tuple[str, str, str]  # (src, dst, REL)


class GraphStore(Protocol):
    name: str

    def project(self, snap: VersionSnapshot) -> None: ...

    def verify(self, snap: VersionSnapshot) -> None: ...

    def has(self, version_id: str) -> bool: ...

    def fingerprint(self, version_id: str) -> str | None: ...

    def neighbors(self, version_id: str, node_ids: Iterable[str], rels: Sequence[str]) -> list[Edge]:
        """All edges of type ``rels`` touching ``node_ids`` (either direction)."""
        ...

    def drop(self, version_id: str) -> None: ...


class NetworkXGraphStore:
    """In-process graph store; one ``MultiDiGraph`` per version, optional GraphML export."""

    name = "networkx"

    def __init__(self, export_dir: Path | None = None):
        self.graphs: dict[str, nx.MultiDiGraph] = {}
        self.export_dir = export_dir

    def project(self, snap: VersionSnapshot) -> None:
        g = nx.MultiDiGraph(version_id=snap.version.version_id, scope_id=snap.version.scope_id,
                            fingerprint=graph_fingerprint(snap))
        for m in snap.members:
            g.add_node(m.memory.memory_id, type=m.memory.type.value, validity=m.validity,
                       origin=m.memory.origin.value, importance=m.importance,
                       session_id=m.memory.session_id or "", content=m.memory.content)
        for l in snap.links:
            g.add_edge(l.src_id, l.dst_id, key=l.rel.value, rel=l.rel.value, origin=l.origin.value,
                       confidence=l.confidence)
        self.graphs[snap.version.version_id] = g  # single assignment: never partially visible
        if self.export_dir:
            self.export_dir.mkdir(parents=True, exist_ok=True)
            nx.write_graphml(g, self.export_dir / f"{snap.version.version_id}.graphml")

    def verify(self, snap: VersionSnapshot) -> None:
        g = self.graphs.get(snap.version.version_id)
        if g is None:
            raise ProjectionMismatchError("version not projected")
        nodes, edges = _expected(snap)
        got_edges = {(u, v, k) for u, v, k in g.edges(keys=True)}
        if (set(g.nodes) != nodes or got_edges != edges
                or g.graph.get("fingerprint") != graph_fingerprint(snap)):
            raise ProjectionMismatchError(
                f"networkx projection mismatch: nodes {len(g.nodes)}/{len(nodes)}, edges {len(got_edges)}/{len(edges)}")

    def has(self, version_id: str) -> bool:
        return version_id in self.graphs

    def fingerprint(self, version_id: str) -> str | None:
        g = self.graphs.get(version_id)
        return g.graph.get("fingerprint") if g is not None else None

    def neighbors(self, version_id: str, node_ids: Iterable[str], rels: Sequence[str]) -> list[Edge]:
        g = self.graphs[version_id]
        want, out = set(rels), set()
        for n in node_ids:
            if n not in g:
                continue
            for u, v, k in list(g.out_edges(n, keys=True)) + list(g.in_edges(n, keys=True)):
                if k in want:
                    out.add((u, v, k))
        return sorted(out)

    def drop(self, version_id: str) -> None:
        self.graphs.pop(version_id, None)

    def graph(self, version_id: str) -> nx.MultiDiGraph:
        return self.graphs[version_id]


class Neo4jGraphStore:
    """Neo4j 5 projection: ``(:Memory {version_id, memory_id})`` nodes, ``[:LINK {rel}]`` edges and a
    ``(:VersionProjection {version_id, fingerprint})`` marker written last in the same transaction."""

    name = "neo4j"

    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=3)
        self.driver.verify_connectivity()  # never claim it is up without checking
        with self.driver.session() as s:
            s.run("CREATE CONSTRAINT memory_key IF NOT EXISTS FOR (m:Memory) REQUIRE (m.version_id, m.memory_id) IS UNIQUE")
            s.run("CREATE CONSTRAINT projection_key IF NOT EXISTS FOR (p:VersionProjection) REQUIRE p.version_id IS UNIQUE")

    def project(self, snap: VersionSnapshot) -> None:
        vid = snap.version.version_id
        nodes = [{"memory_id": m.memory.memory_id, "type": m.memory.type.value, "validity": m.validity,
                  "origin": m.memory.origin.value, "importance": m.importance, "content": m.memory.content}
                 for m in snap.members]
        edges = [{"src": l.src_id, "dst": l.dst_id, "rel": l.rel.value, "origin": l.origin.value,
                  "confidence": l.confidence} for l in snap.links]
        fp = graph_fingerprint(snap)

        def tx_fn(tx) -> None:  # one transaction: all-or-nothing
            tx.run("MATCH (p:VersionProjection {version_id:$v}) DELETE p", v=vid).consume()
            tx.run("MATCH (m:Memory {version_id:$v}) DETACH DELETE m", v=vid).consume()
            tx.run("UNWIND $nodes AS n CREATE (m:Memory {version_id:$v}) SET m += n", v=vid, nodes=nodes).consume()
            res = tx.run("UNWIND $edges AS e MATCH (a:Memory {version_id:$v, memory_id:e.src}), "
                         "(b:Memory {version_id:$v, memory_id:e.dst}) "
                         "CREATE (a)-[:LINK {rel:e.rel, origin:e.origin, confidence:e.confidence}]->(b)",
                         v=vid, edges=edges).consume()
            if res.counters.relationships_created != len(edges):
                raise ProjectionMismatchError("not all edges could be created; rolling back")
            tx.run("CREATE (:VersionProjection {version_id:$v, fingerprint:$fp, nodes:$n, edges:$e, projected_at:$t})",
                   v=vid, fp=fp, n=len(nodes), e=len(edges),
                   t=datetime.now(timezone.utc).isoformat()).consume()

        with self.driver.session() as s:
            s.execute_write(tx_fn)

    def verify(self, snap: VersionSnapshot) -> None:
        vid = snap.version.version_id
        nodes, edges = _expected(snap)
        with self.driver.session() as s:
            fp = s.run("MATCH (p:VersionProjection {version_id:$v}) RETURN p.fingerprint AS fp", v=vid).single()
            got_nodes = {r["id"] for r in s.run("MATCH (m:Memory {version_id:$v}) RETURN m.memory_id AS id", v=vid)}
            got_edges = {(r["a"], r["b"], r["rel"]) for r in s.run(
                "MATCH (a:Memory {version_id:$v})-[r:LINK]->(b:Memory {version_id:$v}) "
                "RETURN a.memory_id AS a, b.memory_id AS b, r.rel AS rel", v=vid)}
        if fp is None:
            raise ProjectionMismatchError("neo4j: no projection marker (missing or partial)")
        if fp["fp"] != graph_fingerprint(snap) or got_nodes != nodes or got_edges != edges:
            raise ProjectionMismatchError(
                f"neo4j projection mismatch: nodes {len(got_nodes)}/{len(nodes)}, edges {len(got_edges)}/{len(edges)}")

    def has(self, version_id: str) -> bool:
        return self.fingerprint(version_id) is not None

    def fingerprint(self, version_id: str) -> str | None:
        with self.driver.session() as s:
            r = s.run("MATCH (p:VersionProjection {version_id:$v}) RETURN p.fingerprint AS fp", v=version_id).single()
            return r["fp"] if r else None

    def neighbors(self, version_id: str, node_ids: Iterable[str], rels: Sequence[str]) -> list[Edge]:
        with self.driver.session() as s:
            rows = s.run("MATCH (a:Memory {version_id:$v})-[r:LINK]-(b:Memory {version_id:$v}) "
                         "WHERE a.memory_id IN $ids AND r.rel IN $rels "
                         "RETURN startNode(r).memory_id AS s, endNode(r).memory_id AS d, r.rel AS rel",
                         v=version_id, ids=list(node_ids), rels=list(rels))
            return sorted({(r["s"], r["d"], r["rel"]) for r in rows})

    def drop(self, version_id: str) -> None:
        with self.driver.session() as s:
            s.execute_write(lambda tx: tx.run(
                "MATCH (n) WHERE (n:Memory OR n:VersionProjection) AND n.version_id = $v DETACH DELETE n",
                v=version_id).consume())

    def close(self) -> None:
        self.driver.close()


def connect_graph(settings: Settings | None = None) -> NetworkXGraphStore | Neo4jGraphStore:
    """Neo4j if configured and reachable, else NetworkX (when ``GRAPH_BACKEND=auto``)."""
    s = settings or get_settings()
    if s.graph_backend in ("auto", "neo4j"):
        try:
            if s.neo4j_password is None:
                raise RuntimeError("NEO4J_PASSWORD not set")
            store = Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value())
            log.info("Connected to Neo4j at %s", s.neo4j_uri)
            return store
        except Exception as e:  # noqa: BLE001
            if s.graph_backend == "neo4j":
                raise
            log.warning("Neo4j unavailable (%s). Using NetworkX fallback.", e)
    return NetworkXGraphStore()
