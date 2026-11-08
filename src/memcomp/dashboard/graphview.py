"""Knowledge-graph data for one memory version.

Source of the graph, in order of preference:

1. ``neo4j``    — the version's projection in the connected Neo4j store, read with Cypher
2. ``networkx`` — the version's projection in this process's NetworkX store
3. ``mysql``    — the authoritative snapshot (members + links) the projections are built from

The result says which one was used. All three hold the same nodes and edges for a verified
version, because projections are fingerprint-checked against MySQL before activation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from memcomp.repository import Repository

RELATIONS = ["SUPPORTS", "CONTRADICTS", "SUPERSEDES", "DEPENDS_ON", "DERIVED_FROM", "RELATED"]


@dataclass
class GraphData:
    version_id: str
    source: str  # neo4j | networkx | mysql
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    note: str = ""
    scope_links: list[dict[str, Any]] = field(default_factory=list)  # extraction-time links (not in the version)


def _from_neo4j(store, version_id: str) -> tuple[list[dict], list[dict]]:
    with store.driver.session() as s:
        nodes = [dict(r["m"]) for r in s.run("MATCH (m:Memory {version_id:$v}) RETURN m", v=version_id)]
        edges = [{"src": r["a"], "dst": r["b"], "rel": r["rel"], "origin": r["origin"], "confidence": r["conf"]}
                 for r in s.run("MATCH (a:Memory {version_id:$v})-[r:LINK]->(b:Memory {version_id:$v}) "
                                "RETURN a.memory_id AS a, b.memory_id AS b, r.rel AS rel, r.origin AS origin, "
                                "r.confidence AS conf", v=version_id)]
    return nodes, edges


def _from_networkx(store, version_id: str) -> tuple[list[dict], list[dict]]:
    g = store.graph(version_id)
    nodes = [{"memory_id": n, **d} for n, d in g.nodes(data=True)]
    edges = [{"src": u, "dst": v, "rel": d.get("rel", k), "origin": d.get("origin"), "confidence": d.get("confidence")}
             for u, v, k, d in g.edges(keys=True, data=True)]
    return nodes, edges


def _from_mysql(repo: Repository, version_id: str) -> tuple[list[dict], list[dict]]:
    snap = repo.snapshot(version_id)
    nodes = [{"memory_id": m.memory.memory_id, "type": m.memory.type.value, "validity": m.validity,
              "origin": m.memory.origin.value, "importance": m.importance, "content": m.memory.content,
              "session_id": m.memory.session_id or ""} for m in snap.members]
    edges = [{"src": l.src_id, "dst": l.dst_id, "rel": l.rel.value, "origin": l.origin.value,
              "confidence": l.confidence} for l in snap.links]
    return nodes, edges


def load_graph(repo: Repository, store, version_id: str) -> GraphData:
    note = ""
    try:
        if store is not None and store.name == "neo4j" and store.has(version_id):
            nodes, edges = _from_neo4j(store, version_id)
            return GraphData(version_id, "neo4j", nodes, edges)
        if store is not None and store.name == "networkx" and store.has(version_id):
            nodes, edges = _from_networkx(store, version_id)
            return GraphData(version_id, "networkx", nodes, edges)
        note = (f"Version not projected in {store.name}; showing the authoritative MySQL snapshot it is built from."
                if store is not None else "No graph store; showing the authoritative snapshot.")
    except Exception as e:  # noqa: BLE001  (a store failure never hides the graph)
        note = f"Graph store read failed ({type(e).__name__}); showing the authoritative snapshot."
    nodes, edges = _from_mysql(repo, version_id)
    return GraphData(version_id, "mysql", nodes, edges, note)


def layout(gd: GraphData, rels: set[str] | None = None, seed: int = 7) -> dict[str, tuple[float, float]]:
    g = nx.MultiDiGraph()
    g.add_nodes_from(n["memory_id"] for n in gd.nodes)
    for e in gd.edges:
        if rels is None or e["rel"] in rels:
            g.add_edge(e["src"], e["dst"])
    if not len(g):
        return {}
    # Lay out each connected component on its own and pack them in a grid, largest first, so a few
    # small clusters are not flung to the corners by the spring forces between unconnected parts.
    comps = sorted(nx.connected_components(nx.Graph(g)), key=lambda c: (-len(c), sorted(c)))
    cols = max(1, int(len(comps) ** 0.5 + 0.999))
    pos: dict[str, tuple[float, float]] = {}
    for i, comp in enumerate(comps):
        sub = nx.Graph(g.subgraph(comp))
        r = 0.42 * min(1.0, (len(comp) / max(len(c) for c in comps)) ** 0.5 + 0.25)
        local = ({next(iter(comp)): (0.0, 0.0)} if len(comp) == 1
                 else nx.spring_layout(sub, seed=seed, k=1.2 / len(comp) ** 0.5, iterations=200, scale=r))
        cx, cy = i % cols, -(i // cols)
        for n_, (x, y) in local.items():
            pos[n_] = (cx + float(x), cy + float(y))
    return pos


def neighbourhood(gd: GraphData, memory_id: str) -> list[dict[str, Any]]:
    content = {n["memory_id"]: n for n in gd.nodes}
    out = []
    for e in gd.edges:
        if memory_id in (e["src"], e["dst"]):
            other = e["dst"] if e["src"] == memory_id else e["src"]
            o = content.get(other, {})
            out.append({"direction": "out" if e["src"] == memory_id else "in", "rel": e["rel"],
                        "other_id": other, "other_type": o.get("type"), "other_validity": o.get("validity"),
                        "other_content": o.get("content"), "origin": e.get("origin"), "confidence": e.get("confidence")})
    return out
