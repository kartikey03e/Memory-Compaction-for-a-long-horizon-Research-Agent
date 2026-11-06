"""Derived graph projections of a memory version.

The graph is never authoritative: it is rebuilt from a ``VersionSnapshot`` taken
from the relational store, and ``verify`` checks node/edge sets match exactly.
``NetworkXGraphStore`` is the fallback when Neo4j is unreachable.
"""
from __future__ import annotations

from pathlib import Path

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


class NetworkXGraphStore:
    """In-process graph store; one ``MultiDiGraph`` per version, optional GraphML export."""

    name = "networkx"

    def __init__(self, export_dir: Path | None = None):
        self.graphs: dict[str, nx.MultiDiGraph] = {}
        self.export_dir = export_dir

    def project(self, snap: VersionSnapshot) -> None:
        g = nx.MultiDiGraph(version_id=snap.version.version_id, scope_id=snap.version.scope_id)
        for m in snap.members:
            g.add_node(m.memory.memory_id, type=m.memory.type.value, validity=m.validity,
                       origin=m.memory.origin.value, importance=m.importance,
                       session_id=m.memory.session_id or "", content=m.memory.content)
        for l in snap.links:
            g.add_edge(l.src_id, l.dst_id, key=l.rel.value, rel=l.rel.value, origin=l.origin.value,
                       confidence=l.confidence)
        self.graphs[snap.version.version_id] = g
        if self.export_dir:
            self.export_dir.mkdir(parents=True, exist_ok=True)
            nx.write_graphml(g, self.export_dir / f"{snap.version.version_id}.graphml")

    def verify(self, snap: VersionSnapshot) -> None:
        g = self.graphs.get(snap.version.version_id)
        if g is None:
            raise ProjectionMismatchError("version not projected")
        nodes, edges = _expected(snap)
        got_edges = {(u, v, k) for u, v, k in g.edges(keys=True)}
        if set(g.nodes) != nodes or got_edges != edges:
            raise ProjectionMismatchError(
                f"networkx projection mismatch: nodes {len(g.nodes)}/{len(nodes)}, edges {len(got_edges)}/{len(edges)}")

    def graph(self, version_id: str) -> nx.MultiDiGraph:
        return self.graphs[version_id]


class Neo4jGraphStore:
    """Neo4j 5 projection. Nodes are ``(:Memory {version_id, memory_id})`` so versions coexist."""

    name = "neo4j"

    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=3)
        self.driver.verify_connectivity()  # never claim it is up without checking
        with self.driver.session() as s:
            s.run("CREATE CONSTRAINT memory_key IF NOT EXISTS FOR (m:Memory) REQUIRE (m.version_id, m.memory_id) IS UNIQUE")

    def project(self, snap: VersionSnapshot) -> None:
        vid = snap.version.version_id
        nodes = [{"memory_id": m.memory.memory_id, "type": m.memory.type.value, "validity": m.validity,
                  "origin": m.memory.origin.value, "importance": m.importance, "content": m.memory.content}
                 for m in snap.members]
        edges = [{"src": l.src_id, "dst": l.dst_id, "rel": l.rel.value, "origin": l.origin.value,
                  "confidence": l.confidence} for l in snap.links]
        with self.driver.session() as s:
            s.execute_write(lambda tx: tx.run("MATCH (m:Memory {version_id:$v}) DETACH DELETE m", v=vid).consume())
            s.execute_write(lambda tx: tx.run(
                "UNWIND $nodes AS n CREATE (m:Memory {version_id:$v}) SET m += n", v=vid, nodes=nodes).consume())
            s.execute_write(lambda tx: tx.run(
                "UNWIND $edges AS e MATCH (a:Memory {version_id:$v, memory_id:e.src}), "
                "(b:Memory {version_id:$v, memory_id:e.dst}) "
                "CREATE (a)-[:LINK {rel:e.rel, origin:e.origin, confidence:e.confidence}]->(b)",
                v=vid, edges=edges).consume())

    def verify(self, snap: VersionSnapshot) -> None:
        vid = snap.version.version_id
        nodes, edges = _expected(snap)
        with self.driver.session() as s:
            got_nodes = {r["id"] for r in s.run("MATCH (m:Memory {version_id:$v}) RETURN m.memory_id AS id", v=vid)}
            got_edges = {(r["a"], r["b"], r["rel"]) for r in s.run(
                "MATCH (a:Memory {version_id:$v})-[r:LINK]->(b:Memory {version_id:$v}) "
                "RETURN a.memory_id AS a, b.memory_id AS b, r.rel AS rel", v=vid)}
        if got_nodes != nodes or got_edges != edges:
            raise ProjectionMismatchError("neo4j projection mismatch")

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
