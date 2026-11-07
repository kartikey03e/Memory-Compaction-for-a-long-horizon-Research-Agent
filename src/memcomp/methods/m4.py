"""M-IV — provenance-aware typed graph memory with budget-constrained compaction.

Build pipeline (LLM steps marked *, everything else deterministic):
  1. claims       extracted memories + source time (first evidence episode) + session ordinal
  2. pairs        exact duplicates; embedding neighbours (cos >= pair_min_cos, top-k), newer -> older
  3. classify *   Qwen labels each pair (same/update/contradiction/supports/depends_on/unrelated);
                  judgments are cached write-once in ``relation_judgments``
  4. rules        ``m4_engine.apply_rules`` decides what a label may change (conservative)
  5. consolidate  paraphrase clusters -> consolidated memory (union provenance, DERIVED_FROM lineage)
  6. graph        typed node edges; conflicts resolved conservatively
  7. validity     superseded / historical / unresolved / outdated (dependency propagation)
  8. score        importance with type-specific staleness
  9. optimize     dependency bundles under B (exact token check)
 10. render       alias, type, validity, content, source dates, edges — all charged against B

Retrieval: embedding seeds expanded to their dependency bundles (a superseded claim
never appears without its replacement; contradictions appear with both sides).
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from memcomp.extraction import normalize
from memcomp.llm import LLMError, chat_structured
from memcomp.logging_setup import get_logger
from memcomp.methods.base import (BuildPlan, MemoryMethod, RetrievedContext, format_context)
from memcomp.methods.baselines import _Cached
from memcomp.methods.m4_engine import (DEFAULT_PARAMS, RENDERED_RELS, Claim, Node, aliases, apply_rules,
                                       assign_validity, build_graph, check_constraints, closure, cluster, content_words,
                                       optimize, render_unit, render_units, representative, requirements,
                                       score_nodes)
from memcomp.prompts import load_prompt
from memcomp.repository import VersionSnapshot, sha256
from memcomp.schemas import (JudgmentRecord, LinkOrigin, NewLink, NewMember, RelationBatch, RelationLabel,
                             RelationType, Validity)

log = get_logger("m4")


def salient_terms(texts: Sequence[str], max_df: float) -> list[frozenset[str]]:
    """Per text: content words that occur in at most ``max_df`` of the texts (min 2).

    A shared salient term (e.g. ``dropout``) marks two claims as candidates even when
    their embeddings are far apart, which happens when one is a long compound claim.
    """
    toks = [content_words(t) for t in texts]
    df: dict[str, int] = defaultdict(int)
    for ts in toks:
        for w in ts:
            df[w] += 1
    limit = max(2, int(max_df * len(texts)))
    return [frozenset(w for w in ts if df[w] <= limit) for ts in toks]


ABLATIONS: dict[str, dict[str, bool]] = {
    "no_consolidation": {"consolidate": False},
    "no_relations": {"relations": False},
    "no_bundles": {"bundles": False},
    "no_graph_expansion": {"graph_expansion": False},
    "no_update_guards": {"update_guards": False},
}


class RelationClassifier:
    """Batched, cached LLM relation labelling of (new, older) claim pairs."""

    def __init__(self, ctx, batch_size: int):
        self.ctx = ctx
        self.prompt = load_prompt("relation", "v1")
        self.batch_size = batch_size
        self.stats = {"pairs": 0, "cached": 0, "llm_calls": 0, "failed_batches": 0, "missing": 0}

    @staticmethod
    def _line(c: Claim, date: str) -> str:
        return f"({c.mem.type.value}, first stated {date}) {c.mem.content}"

    def judge(self, scope_id: str, pairs: dict[str, list[tuple[str, float]]],
              claims: dict[str, Claim]) -> list[JudgmentRecord]:
        llm = self.ctx.require_llm()
        flat = [(n, o) for n, olds in pairs.items() for o, _ in olds]
        self.stats["pairs"] = len(flat)
        cached = self.ctx.repo.find_judgments(flat, self.prompt.id, llm.model)
        self.stats["cached"] = len(cached)
        out = list(cached.values())
        fresh: list[JudgmentRecord] = []
        for new_id, olds in pairs.items():
            todo = [(o, cos) for o, cos in olds if (new_id, o) not in cached]
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                new = claims[new_id]
                user = (f"NEW {self._line(new, f'{new.t_first:%Y-%m-%d}')}\n\nOLDER:\n" +
                        "\n".join(f"[{k}] {self._line(claims[o], f'{claims[o].t_first:%Y-%m-%d}')}"
                                  for k, (o, _) in enumerate(chunk, 1)))
                try:
                    res, _ = chat_structured(llm, [{"role": "system", "content": self.prompt.text},
                                                   {"role": "user", "content": user}], RelationBatch)
                    self.stats["llm_calls"] += 1
                except LLMError as e:  # unjudged pairs are treated as unrelated for this build only
                    self.stats["failed_batches"] += 1
                    log.warning("relation batch failed for %s: %s", new_id, e)
                    continue
                got: dict[int, Any] = {}
                for jd in res.judgments:
                    got.setdefault(jd.candidate, jd)
                for k, (o, cos) in enumerate(chunk, 1):
                    jd = got.get(k)
                    if jd is None:  # not stored: we never fabricate a judgment the model did not give
                        self.stats["missing"] += 1
                        continue
                    fresh.append(JudgmentRecord(new_memory_id=new_id, old_memory_id=o, label=jd.relation,
                                                confidence=jd.confidence, cosine=round(float(cos), 6),
                                                prompt_version=self.prompt.id, llm_model=llm.model))
        if fresh:
            self.ctx.repo.save_judgments(scope_id, fresh)
        return out + fresh


class ProvenanceGraph(_Cached, MemoryMethod):
    name = "M-IV"
    uses_embeddings = True
    uses_llm = True
    uses_graph = True
    params = DEFAULT_PARAMS

    def prompt_versions(self) -> dict[str, str]:
        return {"relation": load_prompt("relation", "v1").id}

    def config(self, budget_b):
        return {**super().config(budget_b), "link_scope": "version"}

    # ------------------------------------------------------------------ helpers
    def _dates(self, episode_ids) -> dict[str, str]:
        return {e: f"{t:%Y-%m-%d}" for e, (t, _) in self.ctx.repo.episode_times(episode_ids).items()}

    def _claims(self, scope_id: str) -> dict[str, Claim]:
        repo = self.ctx.repo
        mems = self.scope_memories(scope_id)
        times = repo.episode_times(e.episode_id for m in mems for e in m.evidence)
        sess_ord = {s.session_id: i for i, s in enumerate(repo.list_sessions(scope_id))}
        out = {}
        for m in mems:
            eps = frozenset(e.episode_id for e in m.evidence if e.episode_id in times)
            ts = [times[e][0] for e in eps]
            ords = [sess_ord.get(times[e][1], 0) for e in eps]
            out[m.memory_id] = Claim(m, min(ts) if ts else m.created_at,
                                     max(ords) if ords else sess_ord.get(m.session_id or "", 0), eps)
        return out

    def _pairs(self, ordered: list[Claim]) -> tuple[list[tuple[str, str]], dict[str, list[tuple[str, float]]]]:
        p = self.params
        exact: list[tuple[str, str]] = []
        first_by_key: dict[tuple[str, str], str] = {}
        for c in ordered:
            key = (c.mem.type.value, normalize(c.mem.content))
            if key in first_by_key:
                exact.append((c.id, first_by_key[key]))
            else:
                first_by_key[key] = c.id
        exact_set = {frozenset(x) for x in exact}
        if len(ordered) < 2:
            return exact, {}
        vecs = self.ctx.require_vectors().embedder.embed([c.mem.content for c in ordered])
        sims = vecs @ vecs.T
        terms = salient_terms([c.mem.content for c in ordered], p["lexical_max_df"])
        pairs: dict[str, list[tuple[str, float]]] = {}
        for i, new in enumerate(ordered):
            if i == 0:
                continue
            cand = []
            for j in range(i):
                if frozenset((new.id, ordered[j].id)) in exact_set:
                    continue
                shared = len(terms[i] & terms[j])
                cos = float(sims[i, j])
                if cos >= p["pair_min_cos"] or shared:  # dense OR sparse (shared salient term)
                    cand.append((j, cos, cos + 0.2 * shared))
            cand.sort(key=lambda t: (-t[2], ordered[t[0]].id))
            if cand:
                pairs[new.id] = [(ordered[j].id, cos) for j, cos, _ in cand[:p["pair_top_k"]]]
        return exact, pairs

    # ------------------------------------------------------------------ hooks (overridden by M-IV')
    def _outcome(self, j: JudgmentRecord, new: Claim, old: Claim):
        return apply_rules(j, new, old, self.params)

    def _requirements(self, g, validity) -> dict[str, set[str]]:
        return requirements(g, validity)

    def _render_units(self, members, links, ep_dates) -> dict[str, str]:
        return render_units(members, links, ep_dates)

    def _estimate_costs(self, nodes, validity, edge_list, ep_dates) -> dict[str, int]:
        """Upper bound of each unit's rendered cost (longest alias, all its edges drawn)."""
        tok = self.ctx.tok
        full_alias = {k: "m" + k.split("_", 1)[-1] for k in nodes}
        owned: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for s, d, r in edge_list:
            owned[min(s, d) if r == RelationType.CONTRADICTS.value else s].append(
                (r, full_alias[max(s, d) if r == RelationType.CONTRADICTS.value else d]))
        est = {}
        for k, n in nodes.items():
            dates = sorted({ep_dates[e] for e in n.episodes if e in ep_dates})
            est[k] = tok.count(render_unit(full_alias[k], n.mem.type.value, validity[k].value, n.mem.content,
                                           n.mem.origin.value, dates, owned[k])) + 1
        return est

    # ------------------------------------------------------------------ build
    def plan(self, scope_id: str, budget_b: int | None) -> BuildPlan:
        p, repo, tok = self.params, self.ctx.repo, self.ctx.tok
        claims = self._claims(scope_id)
        decisions: list[dict[str, Any]] = []
        if not claims:
            return BuildPlan(decisions=[{"action": "stats", "reason": "empty scope", "details": {}}])
        ordered = sorted(claims.values(), key=Claim.order_key)
        exact, pairs = self._pairs(ordered)
        clf = RelationClassifier(self.ctx, p["batch_size"])
        judgments = clf.judge(scope_id, pairs, claims) if (pairs and p["relations"]) else []
        outcomes = [self._outcome(j, claims[j.new_memory_id], claims[j.old_memory_id]) for j in judgments]
        for o in outcomes:
            if o.merge or o.rel is not None:
                decisions.append({"memory_id": o.new_id, "action": "relate", "reason": o.reason[:255],
                                  "score": o.confidence,
                                  "details": {"old": o.old_id, "label": o.label,
                                              "outcome": "merge" if o.merge else o.rel.value}})

        # Consolidation of paraphrase/duplicate clusters
        merges = (exact + [(o.new_id, o.old_id) for o in outcomes if o.merge]) if p["consolidate"] else []
        groups = cluster([c.id for c in ordered], merges)
        nodes: dict[str, Node] = {}
        member_of: dict[str, str] = {}
        exact_pairs = {frozenset(x) for x in exact}
        for members_ids in groups.values():
            members = [claims[i] for i in members_ids]
            rep = representative(members)
            if len(members) == 1:
                key, rep_claim = rep.id, rep
            else:
                ckey = sha256(json.dumps([sorted(members_ids), "M-IV/consolidation/v1"]))
                cm = repo.consolidate(scope_id=scope_id, parents=[c.mem for c in members], representative=rep.mem,
                                      key=ckey, method=self.name)
                key = cm.memory_id
                rep_claim = Claim(cm, min(c.t_first for c in members), max(c.session_ord for c in members),
                                  frozenset().union(*(c.episodes for c in members)))
                all_exact = all(frozenset((a, b)) in exact_pairs for a in members_ids for b in members_ids if a < b)
                decisions.append({"memory_id": key, "action": "merge",
                                  "reason": "exact duplicates" if all_exact else "paraphrase cluster",
                                  "details": {"parents": members_ids, "representative": rep.id}})
            nodes[key] = Node(key, members, rep_claim)
            for i in members_ids:
                member_of[i] = key

        raw_edges = [(o.new_id, o.old_id, o.rel, "classification:partial" if o.partial else "classification")
                     for o in outcomes if o.rel is not None]
        raw_edges += [(l.src_id, l.dst_id, l.rel, "extraction") for l in repo.list_links(list(claims))
                      if l.version_id is None and l.rel in RENDERED_RELS]
        g = build_graph(nodes, member_of, raw_edges)
        decisions += [{"memory_id": s, "action": "edge_drop", "reason": why[:255], "details": {"dst": d, "rel": r}}
                      for s, d, r, why in g.dropped]
        validity, vwhy = assign_validity(g)
        decisions += [{"memory_id": k, "action": "validity", "reason": why[:255], "details": {"validity": v}}
                      for k, v, why in vwhy]
        scores = score_nodes(g, validity, p)
        req = self._requirements(g, validity) if p["bundles"] else {k: set() for k in nodes}

        # Exact cost model = the renderer used at seal time
        ep_dates = self._dates({e for n in nodes.values() for e in n.episodes})
        edge_list = [(s, d, r.value) for (s, d), r in g.edges.items()]

        def exact_cost(sel: set[str]) -> int:
            texts = self._render_units([(nodes[k].mem, validity[k].value) for k in sorted(sel)],
                                       [e for e in edge_list if e[0] in sel and e[1] in sel], ep_dates)
            return sum(tok.count(t) for t in texts.values())

        est = self._estimate_costs(nodes, validity, edge_list, ep_dates)
        res = optimize(sorted(nodes), scores, est, req, budget_b, exact_cost, p["fill_tries"])
        violations = check_constraints(res.selected, req)
        if violations:  # cannot happen by construction; refuse to build a version that breaks the contract
            raise RuntimeError(f"bundle constraints violated: {violations[:5]}")

        sel = res.selected
        decisions += [{"memory_id": k, "action": "keep" if k in sel else "drop",
                       "reason": "selected by bundle optimizer" if k in sel else "not selected under B",
                       "score": scores[k], "details": {"bundle": sorted(closure(k, req)), "est_tokens": est[k]}}
                      for k in sorted(nodes)]
        decisions.append({"action": "stats", "reason": "M-IV build", "details": {
            "claims": len(claims), "nodes": len(nodes), "edges": len(g.edges), "exact_dupes": len(exact),
            **{f"judgments_{k}": v for k, v in clf.stats.items()},
            "selected": len(sel), "exact_tokens": res.exact_tokens, "repairs": res.repairs, "fills": res.fills}})
        members = [NewMember(memory_id=k, validity=validity[k], importance=min(scores[k], 1.0)) for k in sorted(sel)]
        links = [NewLink(src_id=s, dst_id=d, rel=r, confidence=1.0,
                         origin=LinkOrigin.CLASSIFICATION if g.origin.get((s, d)) == "classification"
                         else LinkOrigin.EXTRACTION if g.origin.get((s, d)) == "extraction"
                         else LinkOrigin.DETERMINISTIC)
                 for (s, d), r in sorted(g.edges.items()) if s in sel and d in sel]
        return BuildPlan(members=members, links=links, decisions=decisions)

    # ------------------------------------------------------------------ render / retrieve
    def render(self, snap: VersionSnapshot) -> dict[str, str]:
        ep_dates = self._dates({e.episode_id for m in snap.members for e in m.memory.evidence})
        return self._render_units([(m.memory, m.validity) for m in snap.members],
                            [(l.src_id, l.dst_id, l.rel.value) for l in snap.links], ep_dates)

    def _graph_ready(self, version_id: str):
        """Graph store holding this version's projection, (re)projected if missing or stale."""
        from memcomp.graph import graph_fingerprint

        g = self.ctx.require_graph()
        snap = self._snap(version_id)
        if g.fingerprint(version_id) != graph_fingerprint(snap):
            g.project(snap)
            g.verify(snap)
        return g

    def retrieve(self, version_id: str, query: str, budget_r: int) -> RetrievedContext:
        """Shared first stage (dense/hybrid), then each seed is expanded through the graph store into
        its requirement bundle (same semantics as at build time) and bundles are packed atomically."""
        snap = self._snap(version_id)
        hits = self._rank(version_id, query)
        rank = {k: i for i, (k, _) in enumerate(hits)}
        g = self._graph_ready(version_id) if (self.params["bundles"] and self.params["graph_expansion"]) else None
        reqs: dict[str, set[str]] = {}  # memory_id -> required memory_ids (fetched lazily)
        rels = [RelationType.DEPENDS_ON.value, RelationType.SUPERSEDES.value, RelationType.CONTRADICTS.value]

        def fetch(ids: set[str]) -> None:
            todo = {i for i in ids if i not in reqs}
            if not todo:
                return
            for i in todo:
                reqs[i] = set()
            for s_, d_, rel in g.neighbors(version_id, todo, rels):
                if rel == RelationType.DEPENDS_ON.value and s_ in todo:
                    reqs[s_].add(d_)
                elif rel == RelationType.SUPERSEDES.value and d_ in todo:
                    reqs[d_].add(s_)
                elif rel == RelationType.CONTRADICTS.value:
                    if s_ in todo:
                        reqs[s_].add(d_)
                    if d_ in todo:
                        reqs[d_].add(s_)

        def bundle(key: str) -> list[str]:
            seen, frontier = {key[2:]}, {key[2:]}
            while frontier:
                fetch(frontier)
                frontier = {r for f in frontier for r in reqs[f]} - seen
                seen |= frontier
            rest = sorted(("m:" + x for x in seen if "m:" + x != key), key=lambda x: rank.get(x, 1e9))
            return [key] + rest

        expand = self.params["bundles"] and self.params["graph_expansion"]
        return pack_bundles(self.ctx.tok, (bundle(k) if expand else [k] for k, _ in hits), snap.texts, budget_r,
                            provider=self.name,
                            version_id=version_id, scores=dict(hits))


def pack_bundles(tok, bundles: Iterable[Sequence[str]], texts: dict[str, str], budget: int, *, provider: str,
                 version_id: str | None = None, scores: dict[str, float] | None = None,
                 max_misses: int = 25) -> RetrievedContext:
    """Add whole bundles in rank order while they fit; never split a bundle.

    ``bundles`` may be lazy (graph expansion per seed); iteration stops once the budget is
    essentially full or ``max_misses`` consecutive bundles did not fit.
    """
    chosen: list[str] = []
    groups: list[list[str]] = []
    used = 0
    misses = 0
    for b in bundles:
        if used >= budget - 4 or misses >= max_misses:
            break
        add = [k for k in b if k not in chosen]
        if not add:
            continue
        est = sum(tok.count(f"[{len(chosen) + i + 1}] {texts[k]}") + 1 for i, k in enumerate(add))
        if used + est <= budget:
            chosen += add
            groups.append(add)
            used += est
            misses = 0
        else:
            misses += 1
    text = format_context([texts[k] for k in chosen])
    n = tok.count(text)
    while groups and n > budget:  # exact guarantee: drop whole trailing bundles
        for k in groups.pop():
            chosen.remove(k)
        text = format_context([texts[k] for k in chosen])
        n = tok.count(text)
    return RetrievedContext(text, chosen, n, provider, version_id,
                            {k: scores[k] for k in chosen if k in scores} if scores else {})
