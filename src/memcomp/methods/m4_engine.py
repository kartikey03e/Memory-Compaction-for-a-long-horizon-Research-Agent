"""M-IV deterministic core (no I/O, no LLM).

Turns raw claims + (LLM) relation judgments into a budget-constrained, provenance-
aware typed graph:

1. ``apply_rules``     — what an LLM relation label is allowed to mean for storage
2. ``cluster``         — paraphrase/duplicate clusters (union-find)
3. ``build_graph``     — node-level typed edges with conservative conflict resolution
4. ``assign_validity`` — superseded / historical / unresolved / outdated (dependency propagation)
5. ``score_nodes``     — importance: type, type-specific staleness, confidence, corroboration, centrality
6. ``requirements``    — dependency bundles that must be kept together
7. ``optimize``        — greedy density knapsack over bundles with exact repair + fill
8. ``render_units``    — exact retained text (every label, date and edge is charged against B)
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable, Sequence

from memcomp.methods.base import default_validity
from memcomp.schemas import JudgmentRecord, MemoryRecord, MemoryType, RelationLabel, RelationType, Validity

RENDERED_RELS = (RelationType.SUPERSEDES, RelationType.CONTRADICTS, RelationType.DEPENDS_ON, RelationType.SUPPORTS)
# When several relations connect the same two nodes, the most conservative wins.
REL_PRECEDENCE = {RelationType.CONTRADICTS: 4, RelationType.SUPERSEDES: 3, RelationType.DEPENDS_ON: 2,
                  RelationType.SUPPORTS: 1}

DEFAULT_PARAMS = {
    # Candidate pairs: dense (MiniLM cos >= 0.5) OR sparse (shared salient term). Calibrated on
    # measured MiniLM cosines: a compound claim vs an update of one of its attributes scored 0.33,
    # the same as an unrelated pair, so a cosine threshold alone cannot find such updates.
    "pair_min_cos": 0.5, "lexical_max_df": 0.3, "pair_top_k": 6, "batch_size": 8,
    "same_min_cos": 0.80, "same_min_conf": 0.6, "update_min_conf": 0.6, "support_min_conf": 0.6,
    # Update covering < this fraction of the older claim's content words is a partial update
    # (compound claim): the older claim becomes "outdated", not "superseded".
    "partial_coverage": 0.6,
    "weights": {"type": 0.35, "fresh": 0.25, "conf": 0.15, "corrob": 0.15, "central": 0.10},
    "type_weights": {"Decision": 1.0, "Fact": 0.9, "Contradiction": 0.9, "Evidence": 0.8, "Question": 0.7,
                     "Hypothesis": 0.6},
    "half_life_sessions": {"Decision": 8, "Fact": 6, "Evidence": 4, "Hypothesis": 3, "Question": None,
                           "Contradiction": None},
    "validity_weights": {"current": 1.0, "unresolved": 1.0, "historical": 0.6, "outdated": 0.5, "superseded": 0.4},
    "fill_tries": 50,
    # Ablation switches (P6). All True = the full M-IV method.
    "consolidate": True,       # merge paraphrase/duplicate clusters
    "relations": True,         # LLM relation classification (supersession / contradiction / support / dependency)
    "bundles": True,           # dependency bundles in the optimizer and at retrieval
    "graph_expansion": True,   # expand retrieval seeds through the graph store
    "update_guards": True,     # lossy-restatement and partial-update guards
}


# ---------------------------------------------------------------------------
# Claims and rules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Claim:
    """A raw extracted memory with source-time information."""

    mem: MemoryRecord
    t_first: datetime  # earliest time any evidence episode stated it
    session_ord: int  # ordinal of the latest session that stated it
    episodes: frozenset[str]

    @property
    def id(self) -> str:
        return self.mem.memory_id

    @property
    def asserted(self) -> Validity:
        return self.mem.asserted_validity or Validity.CURRENT

    def order_key(self) -> tuple:
        return (self.t_first, self.mem.created_at, self.mem.memory_id)


_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


_STOP = frozenset("""a an the and or of to in on for with from by at as is are was were be been being this that these
those it its we our you they their he she i not no yes do does did done has have had will would can could should
may might must now then than also very more most less used use using uses gave gives get got new old future runs run
""".split())
_WORD = re.compile(r"[a-z][a-z0-9-]{2,}")


def content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(text.lower()) if w not in _STOP)


def numbers(text: str) -> frozenset[float]:
    """Numeric values in a claim (``0.10`` == ``0.1``); used to block false paraphrase merges."""
    return frozenset(round(float(x), 9) for x in _NUM.findall(text.replace(",", "")))


@dataclass(frozen=True)
class Outcome:
    new_id: str
    old_id: str
    merge: bool
    rel: RelationType | None  # edge new -> old (SUPERSEDES/DEPENDS_ON/SUPPORTS) or CONTRADICTS
    reason: str
    label: str
    confidence: float
    partial: bool = False  # SUPERSEDES that only replaces part of a compound older claim


def apply_rules(j: JudgmentRecord, new: Claim, old: Claim, p: dict) -> Outcome:
    """Deterministic interpretation of one LLM judgment. Conservative by design:
    nothing is overwritten unless temporal order and confidence establish an update."""
    lab, conf, cos = j.label, j.confidence, (j.cosine if j.cosine is not None else 1.0)

    def out(merge: bool, rel: RelationType | None, reason: str, partial: bool = False) -> Outcome:
        return Outcome(new.id, old.id, merge, rel, reason, lab.value, conf, partial)

    old_hist = old.asserted == Validity.HISTORICAL and new.asserted != Validity.HISTORICAL
    if lab == RelationLabel.SAME:
        if numbers(new.mem.content) != numbers(old.mem.content):
            return out(False, RelationType.CONTRADICTS, "labelled same but numeric values differ -> unresolved")
        if conf < p["same_min_conf"] or cos < p["same_min_cos"]:
            return out(False, None, "same: below confidence/similarity threshold")
        if new.mem.type != old.mem.type:
            return out(False, RelationType.SUPPORTS if new.mem.type == MemoryType.EVIDENCE else None,
                       "same content but different types; not merged")
        return out(True, None, "paraphrase")
    if lab in (RelationLabel.UPDATE, RelationLabel.CONTRADICTION):
        if old_hist:
            return out(False, RelationType.SUPERSEDES, "source marks older claim as historical")
        if lab == RelationLabel.UPDATE and conf >= p["update_min_conf"] and new.t_first > old.t_first:
            n_old, n_new = numbers(old.mem.content), numbers(new.mem.content)
            if p.get("update_guards", True) and n_old and not n_new:
                return out(False, None, "update rejected: newer claim drops older values without stating new ones")
            w_old = content_words(old.mem.content)
            cover = len(w_old & content_words(new.mem.content)) / len(w_old) if w_old else 1.0
            if p.get("update_guards", True) and cover < p["partial_coverage"]:
                return out(False, RelationType.SUPERSEDES,
                           f"partial update of compound claim (covers {cover:.0%}) -> older outdated", True)
            return out(False, RelationType.SUPERSEDES, "update: newer statement replaces older")
        why = "contradiction" if lab == RelationLabel.CONTRADICTION else "update not established (order/confidence)"
        return out(False, RelationType.CONTRADICTS, why + " -> both kept, unresolved")
    if lab == RelationLabel.SUPPORTS and conf >= p["support_min_conf"]:
        return out(False, RelationType.SUPPORTS, "supports")
    if lab == RelationLabel.DEPENDS_ON and conf >= p["support_min_conf"]:
        return out(False, RelationType.DEPENDS_ON, "depends on older claim")
    return out(False, None, "unrelated or low confidence")


# ---------------------------------------------------------------------------
# Clustering and graph
# ---------------------------------------------------------------------------
def cluster(ids: Sequence[str], merges: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """Union-find. Returns root -> sorted members (root = smallest id, deterministic)."""
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in merges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    return {r: sorted(m) for r, m in groups.items()}


@dataclass
class Node:
    key: str  # memory_id stored in the version (original for singletons, consolidated otherwise)
    members: list[Claim]
    rep: Claim

    @property
    def mem(self) -> MemoryRecord:
        return self.rep.mem

    @property
    def episodes(self) -> frozenset[str]:
        return frozenset().union(*(c.episodes for c in self.members))

    @property
    def t_first(self) -> datetime:
        return min(c.t_first for c in self.members)

    @property
    def session_ord(self) -> int:
        return max(c.session_ord for c in self.members)

    @property
    def confidence(self) -> float:
        return max(c.mem.confidence for c in self.members)


def representative(members: Sequence[Claim]) -> Claim:
    """Newest statement wins; then higher confidence; then id (deterministic)."""
    return sorted(members, key=lambda c: (c.order_key(), c.mem.confidence, c.id))[-1]


@dataclass
class Graph:
    nodes: dict[str, Node]
    edges: dict[tuple[str, str], RelationType]  # (src, dst) -> rel; CONTRADICTS stored once per pair
    origin: dict[tuple[str, str], str] = field(default_factory=dict)  # (src, dst) -> extraction|classification
    partial: set[tuple[str, str]] = field(default_factory=set)  # SUPERSEDES edges that are partial updates
    dropped: list[tuple[str, str, str, str]] = field(default_factory=list)  # (src, dst, rel, reason)

    def out(self, key: str, rel: RelationType) -> list[str]:
        return [d for (s, d), r in self.edges.items() if s == key and r == rel]

    def into(self, key: str, rel: RelationType) -> list[str]:
        return [s for (s, d), r in self.edges.items() if d == key and r == rel]

    def contradicts(self, key: str) -> list[str]:
        return [d if s == key else s for (s, d), r in self.edges.items()
                if r == RelationType.CONTRADICTS and key in (s, d)]


def build_graph(nodes: dict[str, Node], member_of: dict[str, str],
                raw_edges: Iterable[tuple[str, str, RelationType, str]]) -> Graph:
    """Map memory-level edges ``(src, dst, rel, origin)`` to nodes; resolve conflicts conservatively."""
    g = Graph(nodes, {})
    by_pair: dict[frozenset, tuple[str, str, RelationType]] = {}
    origins: dict[tuple[str, str, RelationType], str] = {}
    partial_votes: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for a, b, rel, origin in raw_edges:
        if rel not in REL_PRECEDENCE:
            continue
        s, d = member_of[a], member_of[b]
        is_partial = origin.endswith(":partial")
        origin = origin.split(":", 1)[0]
        if rel == RelationType.SUPERSEDES and s != d:
            partial_votes[(s, d)].append(is_partial)
        if s == d:
            g.dropped.append((s, d, rel.value, "self-loop after consolidation"))
            continue
        pair = frozenset((s, d))
        key3 = (s, d, rel) if rel != RelationType.CONTRADICTS else (min(s, d), max(s, d), rel)
        if origins.get(key3) != "classification":
            origins[key3] = origin
        cur = by_pair.get(pair)
        if cur is None:
            by_pair[pair] = (s, d, rel)
            continue
        cs, cd, crel = cur
        if crel == rel and rel == RelationType.SUPERSEDES and (cs, cd) != (s, d):
            by_pair[pair] = (s, d, RelationType.CONTRADICTS)  # supersession both ways -> conflict
            g.dropped.append((s, d, rel.value, "opposite supersessions -> contradiction"))
        elif REL_PRECEDENCE[rel] > REL_PRECEDENCE[crel]:
            g.dropped.append((cs, cd, crel.value, f"overridden by {rel.value}"))
            by_pair[pair] = (s, d, rel)
        elif (cs, cd, crel) != (s, d, rel):
            g.dropped.append((s, d, rel.value, f"overridden by {crel.value}"))
    for s, d, rel in by_pair.values():
        if rel == RelationType.CONTRADICTS and s > d:
            s, d = d, s  # canonical direction for the symmetric relation
        g.edges[(s, d)] = rel
        g.origin[(s, d)] = origins.get((s, d, rel), "deterministic")
        if rel == RelationType.SUPERSEDES and partial_votes.get((s, d)) and all(partial_votes[(s, d)]):
            g.partial.add((s, d))  # partial only if every supporting judgment was partial
    return g


# ---------------------------------------------------------------------------
# Validity, scoring, bundles
# ---------------------------------------------------------------------------
def assign_validity(g: Graph) -> tuple[dict[str, Validity], list[tuple[str, str, str]]]:
    """Returns key -> validity and (key, validity, reason) changes from the extraction default."""
    v: dict[str, Validity] = {}
    why: list[tuple[str, str, str]] = []
    for k, n in g.nodes.items():
        base = default_validity(n.mem.type, n.mem.asserted_validity)
        new = base
        sups = g.into(k, RelationType.SUPERSEDES)
        if sups:
            if base == Validity.HISTORICAL:
                new = Validity.HISTORICAL
            elif all((s, k) in g.partial for s in sups):
                new = Validity.OUTDATED
            else:
                new = Validity.SUPERSEDED
            reason = ("partially updated by " if new == Validity.OUTDATED else "superseded by ") + ",".join(sorted(sups))
        elif base == Validity.CURRENT and g.contradicts(k):
            new, reason = Validity.UNRESOLVED, "in unresolved contradiction with " + ",".join(sorted(g.contradicts(k)))
        v[k] = new
        if new != base:
            why.append((k, new.value, reason))
    changed = True
    while changed:  # dependency propagation to a fixpoint
        changed = False
        for k in g.nodes:
            if v[k] != Validity.CURRENT:
                continue
            bad = [d for d in g.out(k, RelationType.DEPENDS_ON) if v[d] in (Validity.SUPERSEDED, Validity.OUTDATED)]
            if bad:
                v[k] = Validity.OUTDATED
                why.append((k, "outdated", "depends on " + ",".join(sorted(bad))))
                changed = True
    return v, why


def score_nodes(g: Graph, validity: dict[str, Validity], p: dict) -> dict[str, float]:
    w = p["weights"]
    latest = max((n.session_ord for n in g.nodes.values()), default=0)
    out = {}
    for k, n in g.nodes.items():
        t = n.mem.type.value
        hl = p["half_life_sessions"].get(t)
        age = latest - n.session_ord
        fresh = 1.0 if (hl is None or validity[k] == Validity.UNRESOLVED) else 0.5 ** (age / hl)
        corrob = min(1.0, math.log2(1 + len(n.episodes)) / 2)
        central = min(1.0, (len(g.into(k, RelationType.SUPPORTS)) + len(g.into(k, RelationType.DEPENDS_ON))) / 3)
        base = (w["type"] * p["type_weights"][t] + w["fresh"] * fresh + w["conf"] * n.confidence
                + w["corrob"] * corrob + w["central"] * central)
        out[k] = round(base * p["validity_weights"][validity[k].value], 6)
    return out


def requirements(g: Graph, validity: dict[str, Validity]) -> dict[str, set[str]]:
    """X -> nodes that must be kept whenever X is kept.

    * DEPENDS_ON: a claim needs what it depends on.
    * SUPERSEDES: a superseded/historical claim is never kept without its replacement.
    * CONTRADICTS: both sides together or neither (one side alone misleads).
    """
    req: dict[str, set[str]] = {k: set() for k in g.nodes}
    for (s, d), rel in g.edges.items():
        if rel == RelationType.DEPENDS_ON:
            req[s].add(d)
        elif rel == RelationType.SUPERSEDES:
            req[d].add(s)
        elif rel == RelationType.CONTRADICTS:
            req[s].add(d)
            req[d].add(s)
    return req


def closure(key: str, req: dict[str, set[str]]) -> frozenset[str]:
    seen, stack = {key}, [key]
    while stack:
        for nxt in req[stack.pop()]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return frozenset(seen)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
@dataclass
class OptimizeResult:
    selected: set[str]
    exact_tokens: int
    repairs: int
    fills: int


def optimize(keys: Sequence[str], score: dict[str, float], est_cost: dict[str, int], req: dict[str, set[str]],
             budget: int, exact_cost: Callable[[set[str]], int], fill_tries: int = 50) -> OptimizeResult:
    """Precedence-constrained knapsack, solved greedily by bundle density.

    ``est_cost`` must be an upper bound of a unit's rendered cost (all its edges drawn);
    ``exact_cost`` renders a candidate set exactly. The returned set always satisfies
    every requirement and ``exact_cost(selected) <= budget``.
    """
    clos = {k: closure(k, req) for k in keys}
    selected: set[str] = set()
    used = 0
    while True:
        best, best_key = None, None
        for k in keys:
            if k in selected:
                continue
            add = clos[k] - selected
            c = sum(est_cost[x] for x in add)
            if used + c > budget:
                continue
            s = sum(score[x] for x in add)
            cand = (s / max(c, 1), s, k)
            if best is None or cand > best:
                best, best_key = cand, k
        if best_key is None:
            break
        add = clos[best_key] - selected
        selected |= add
        used += sum(est_cost[x] for x in add)

    # Exact repair (estimates are upper bounds, so this rarely triggers)
    rev: dict[str, set[str]] = defaultdict(set)
    for k, rs in req.items():
        for r in rs:
            rev[r].add(k)

    def dependents(k: str) -> set[str]:
        seen, stack = {k}, [k]
        while stack:
            for nxt in rev[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    exact = exact_cost(selected)
    repairs = 0
    while selected and exact > budget:
        worst = min(selected, key=lambda k: (score[k] / max(est_cost[k], 1), k))
        selected -= dependents(worst) | clos[worst]
        exact = exact_cost(selected)
        repairs += 1
    # Fill leftover budget with exact checks
    fills = 0
    order = sorted((k for k in keys if k not in selected), key=lambda k: (-score[k] / max(est_cost[k], 1), k))
    for k in order[:fill_tries]:
        if k in selected:
            continue
        trial = selected | clos[k]
        c = exact_cost(trial)
        if c <= budget:
            selected, exact = trial, c
            fills += 1
    return OptimizeResult(selected, exact, repairs, fills)


def check_constraints(selected: set[str], req: dict[str, set[str]]) -> list[str]:
    return [f"{k} requires {r}" for k in selected for r in req.get(k, ()) if r not in selected]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def aliases(keys: Iterable[str], min_len: int = 4) -> dict[str, str]:
    """Shortest unique hex prefix (>= ``min_len``) per memory id: ``m_3fa2c1...`` -> ``m3fa2``."""
    keys = sorted(set(keys))
    hexes = {k: k.split("_", 1)[-1] for k in keys}
    out = {}
    for k in keys:
        n = min_len
        while any(o != k and hexes[o].startswith(hexes[k][:n]) for o in keys) and n < len(hexes[k]):
            n += 1
        out[k] = "m" + hexes[k][:n]
    return out


def render_unit(alias: str, type_: str, validity: str, content: str, origin: str, dates: Sequence[str],
                links: Sequence[tuple[str, str]]) -> str:
    head = f"{alias} [{type_}|{validity}] {content}"
    tail = []
    if dates:
        tail.append("src " + ",".join(dates))
    if origin == "model_inferred":
        tail.append("inferred")
    if tail:
        head += " (" + "; ".join(tail) + ")"
    return "\n".join([head] + [f"  {rel} {dst}" for rel, dst in links])


def render_units(members: Sequence[tuple[MemoryRecord, str]], links: Iterable[tuple[str, str, str]],
                 ep_dates: dict[str, str]) -> dict[str, str]:
    """Exact retained text for each member. ``links`` are (src, dst, REL) among members."""
    keys = [m.memory_id for m, _ in members]
    al = aliases(keys)
    owned: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_contra = set()
    member_set = set(keys)
    for s, d, rel in sorted(links):
        if s not in member_set or d not in member_set or rel not in {r.value for r in RENDERED_RELS}:
            continue
        if rel == RelationType.CONTRADICTS.value:
            pair = frozenset((s, d))
            if pair in seen_contra:
                continue
            seen_contra.add(pair)
            s, d = min(s, d), max(s, d)
        owned[s].append((rel, al[d]))
    out = {}
    for m, validity in members:
        dates = sorted({ep_dates[e.episode_id] for e in m.evidence if e.episode_id in ep_dates})
        out["m:" + m.memory_id] = render_unit(al[m.memory_id], m.type.value, validity, m.content,
                                              m.origin.value, dates, sorted(owned[m.memory_id]))
    return out
