"""Pure M-IV engine tests: rules, clustering, graph, validity, bundles, optimizer, rendering."""
import itertools
import random
from datetime import datetime, timedelta

import pytest

from memcomp.methods.m4_engine import (DEFAULT_PARAMS as P, Claim, Node, aliases, apply_rules, assign_validity,
                                       build_graph, check_constraints, closure, cluster, numbers, optimize,
                                       render_units, requirements)
from memcomp.schemas import (EvidenceMatch, EvidenceRecord, JudgmentRecord, MemoryRecord, MemoryType, Origin,
                             RelationLabel as L, RelationType as R, Validity)

T0 = datetime(2026, 1, 1)


def mem(i, content="x", type_="Fact", asserted="current", day=0, eps=("e0",)):
    return MemoryRecord(
        memory_id=f"m_{i:012x}", scope_id="p", session_id="s", type=MemoryType(type_), content=content,
        origin=Origin.SOURCE_STATED, confidence=0.9, asserted_validity=Validity(asserted), created_by="extraction",
        extraction_episode_id=eps[0], prompt_version="x", llm_model="x", content_hash="h", token_count=3,
        created_at=T0 + timedelta(days=day),
        evidence=tuple(EvidenceRecord(memory_id=f"m_{i:012x}", episode_id=e, source_id=None, span_start=None,
                                      span_end=None, quote="q", match=EvidenceMatch.NONE) for e in eps))


def claim(i, content="x", day=0, **kw):
    m = mem(i, content, day=day, **kw)
    return Claim(m, T0 + timedelta(days=day), day, frozenset(e.episode_id for e in m.evidence))


def judge(new, old, label, conf=0.9, cos=0.9):
    return JudgmentRecord(new_memory_id=new.id, old_memory_id=old.id, label=label, confidence=conf, cosine=cos,
                          prompt_version="r", llm_model="m")


def test_numbers_normalised():
    assert numbers("lr 0.10") == numbers("lr 0.1") == frozenset({0.1})
    assert numbers("lr 3e-4") == numbers("lr 0.0003")
    assert numbers("ResNet-18, batch 128k") == frozenset({18.0, 128.0})  # units glued on still count
    assert numbers("acc 94.2%") != numbers("acc 93.1%")
    assert numbers("1,000 steps") == frozenset({1000.0})


@pytest.mark.parametrize("label,old_kw,new_kw,conf,expect", [
    (L.SAME, {"content": "dropout is 0.5"}, {"content": "dropout = 0.5", "day": 1}, 0.9, "merge"),
    (L.SAME, {"content": "acc 94.2"}, {"content": "acc 93.1", "day": 1}, 0.9, "CONTRADICTS"),  # numbers differ
    (L.SAME, {"content": "a 1"}, {"content": "a 1", "day": 1}, 0.3, None),  # low confidence
    (L.UPDATE, {"content": "dropout 0.5"}, {"content": "dropout 0.1", "day": 1}, 0.9, "SUPERSEDES"),
    (L.UPDATE, {"content": "dropout 0.5"}, {"content": "dropout 0.1", "day": 0}, 0.9, "CONTRADICTS"),  # not newer
    (L.UPDATE, {"content": "dropout 0.5"}, {"content": "dropout 0.1", "day": 1}, 0.4, "CONTRADICTS"),  # unsure
    (L.CONTRADICTION, {"content": "acc 94"}, {"content": "acc 93", "day": 1}, 0.9, "CONTRADICTS"),
    (L.CONTRADICTION, {"content": "dropout was 0.5", "asserted": "historical"}, {"content": "dropout 0.1"}, 0.9,
     "SUPERSEDES"),  # source itself marks the old value historical (same episode)
    (L.SUPPORTS, {"content": "a"}, {"content": "b", "day": 1}, 0.9, "SUPPORTS"),
    (L.SUPPORTS, {"content": "a"}, {"content": "b", "day": 1}, 0.2, None),
    (L.UNRELATED, {"content": "a"}, {"content": "b", "day": 1}, 0.9, None),
])
def test_rules(label, old_kw, new_kw, conf, expect):
    old, new = claim(1, **old_kw), claim(2, **new_kw)
    o = apply_rules(judge(new, old, label, conf), new, old, P)
    got = "merge" if o.merge else (o.rel.value if o.rel else None)
    assert got == expect, o.reason


def test_cluster_is_transitive_and_deterministic():
    groups = cluster(["a", "b", "c", "d"], [("c", "b"), ("b", "a")])
    assert groups == {"a": ["a", "b", "c"], "d": ["d"]}


def _graph(edges, n=4, **node_kw):
    cs = {f"k{i}": claim(i, day=i, **node_kw.get(f"k{i}", {})) for i in range(n)}
    nodes = {k: Node(k, [c], c) for k, c in cs.items()}
    return build_graph(nodes, {c.id: k for k, c in cs.items()},
                       [(cs[a].id, cs[b].id, r, "classification") for a, b, r in edges])


def test_conflicting_edges_resolved_conservatively():
    g = _graph([("k1", "k0", R.SUPERSEDES), ("k0", "k1", R.CONTRADICTS), ("k2", "k3", R.SUPERSEDES),
                ("k3", "k2", R.SUPERSEDES)])
    assert g.edges[("k0", "k1")] == R.CONTRADICTS  # contradiction beats supersession
    assert R.CONTRADICTS in {g.edges.get(("k2", "k3")), g.edges.get(("k3", "k2"))}  # opposite supersessions
    assert len(g.dropped) == 2


def test_validity_and_dependency_propagation():
    # k1 supersedes k0; k2 depends on k0 -> outdated; k3 depends on k2 -> outdated (transitive)
    g = _graph([("k1", "k0", R.SUPERSEDES), ("k2", "k0", R.DEPENDS_ON), ("k3", "k2", R.DEPENDS_ON)])
    v, why = assign_validity(g)
    assert v == {"k0": Validity.SUPERSEDED, "k1": Validity.CURRENT, "k2": Validity.OUTDATED, "k3": Validity.OUTDATED}
    assert {k for k, _, _ in why} == {"k0", "k2", "k3"}
    g = _graph([("k1", "k0", R.CONTRADICTS)], **{"k3": {"asserted": "historical"}})
    v, _ = assign_validity(g)
    assert v["k0"] == v["k1"] == Validity.UNRESOLVED and v["k3"] == Validity.HISTORICAL


def test_requirements_bundle_semantics():
    g = _graph([("k1", "k0", R.SUPERSEDES), ("k2", "k3", R.CONTRADICTS)])
    v, _ = assign_validity(g)
    req = requirements(g, v)
    assert closure("k0", req) == {"k0", "k1"}  # stale claim never without its replacement
    assert closure("k1", req) == {"k1"}  # replacement may stand alone
    assert closure("k2", req) == closure("k3", req) == {"k2", "k3"}  # both sides or neither


def _brute(keys, score, cost, req, budget):
    best = 0.0
    for r in range(len(keys) + 1):
        for combo in itertools.combinations(keys, r):
            s = set(combo)
            if not check_constraints(s, req) and sum(cost[k] for k in s) <= budget:
                best = max(best, sum(score[k] for k in s))
    return best


def test_optimizer_feasible_and_near_optimal_on_random_instances():
    rng = random.Random(7)
    ratios = []
    for _ in range(150):
        keys = [f"k{i}" for i in range(rng.randint(3, 9))]
        score = {k: round(rng.uniform(0.1, 1.0), 3) for k in keys}
        cost = {k: rng.randint(5, 40) for k in keys}
        req = {k: set() for k in keys}
        for _ in range(rng.randint(0, len(keys))):
            a, b = rng.sample(keys, 2)
            req[a].add(b)
            if rng.random() < 0.3:
                req[b].add(a)
        budget = rng.randint(10, 150)
        res = optimize(keys, score, cost, req, budget, lambda s: sum(cost[k] for k in s))
        assert not check_constraints(res.selected, req)
        assert res.exact_tokens == sum(cost[k] for k in res.selected) <= budget
        opt = _brute(keys, score, cost, req, budget)
        ratios.append(sum(score[k] for k in res.selected) / opt if opt else 1.0)
    mean = sum(ratios) / len(ratios)
    print(f"\ngreedy/optimal score ratio over {len(ratios)} random instances: mean {mean:.3f}, min {min(ratios):.3f}")
    assert mean > 0.8  # heuristic quality check, not a research claim


def test_optimizer_repairs_when_estimates_are_too_low():
    keys = ["a", "b", "c"]
    est = {"a": 10, "b": 10, "c": 10}
    real = {"a": 30, "b": 30, "c": 30}  # estimate is wrong -> exact check must repair
    res = optimize(keys, {"a": 1, "b": 0.9, "c": 0.8}, est, {k: set() for k in keys}, 65,
                   lambda s: sum(real[k] for k in s))
    assert res.exact_tokens <= 65 and res.repairs >= 1 and len(res.selected) == 2


def test_aliases_unique_short_prefixes():
    ks = ["m_abcd11112222", "m_abcd11113333", "m_ffff00000000"]
    al = aliases(ks)
    assert len(set(al.values())) == 3 and al["m_ffff00000000"] == "mffff"
    assert all(len(a) >= 5 for a in al.values())


def test_render_units_charges_edges_once_and_only_among_members():
    a, b, c = mem(1, "dropout 0.5", eps=("e1",)), mem(2, "dropout 0.1", eps=("e2", "e3")), mem(3, "z")
    texts = render_units([(a, "superseded"), (b, "current")],
                         [(b.memory_id, a.memory_id, "SUPERSEDES"), (a.memory_id, b.memory_id, "CONTRADICTS"),
                          (b.memory_id, a.memory_id, "CONTRADICTS"), (b.memory_id, c.memory_id, "SUPPORTS")],
                         {"e1": "2026-01-01", "e2": "2026-01-02", "e3": "2026-01-02"})
    tb = texts["m:" + b.memory_id]
    joined = "\n".join(texts.values())
    assert "[Fact|current] dropout 0.1 (src 2026-01-02)" in tb and "SUPERSEDES" in tb
    assert joined.count("CONTRADICTS") == 1 and "SUPPORTS" not in joined  # c is not a member


def test_salient_terms_pair_compound_claims_with_updates():
    from memcomp.methods.m4 import salient_terms

    texts = ["ResNet-18, SGD, lr 0.1, batch 128, dropout 0.5 were used for CIFAR-10.",
             "We changed dropout from 0.5 to 0.1 because the model underfit.",
             "Mixup gave +0.6 points.", "Does label smoothing help?", "Test accuracy reached 94.2%.",
             "A rerun gave test accuracy 93.1%.", "AdamW is the optimizer.", "Weight decay is 0.05."]
    t = salient_terms(texts, 0.3)
    assert "dropout" in t[0] & t[1]  # the pair embeddings miss (measured MiniLM cos 0.33)
    assert not t[2] & t[3] and not t[0] & t[3]  # unrelated claims share nothing salient
    assert "the" not in t[0] and "were" not in t[0]


def test_update_guards_from_observed_qwen_failures():
    """Both cases were produced by real qwen2.5:7b labels (see tests/integration/test_m4_live.py)."""
    setup = claim(1, "ResNet-18, SGD, lr 0.1, batch 128, dropout 0.5 were used for CIFAR-10.")
    change = claim(2, "We changed dropout from 0.5 to 0.1 because the model underfit.", day=1)
    o = apply_rules(judge(change, setup, L.UPDATE), change, setup, P)
    assert o.rel == R.SUPERSEDES and o.partial  # partial: setup's other facts still hold
    detailed = claim(3, "we will use AdamW with weight decay 0.05 for all future runs.")
    restated = claim(4, "future runs use the AdamW optimizer", day=1)
    o = apply_rules(judge(restated, detailed, L.UPDATE), restated, detailed, P)
    assert o.rel is None and "drops older values" in o.reason  # lossy restatement never supersedes
    simple_old, simple_new = claim(5, "Dropout is 0.5."), claim(6, "Dropout is now 0.1.", day=1)
    o = apply_rules(judge(simple_new, simple_old, L.UPDATE), simple_new, simple_old, P)
    assert o.rel == R.SUPERSEDES and not o.partial  # genuine full update
    sgd, adam = claim(7, "We use SGD."), claim(8, "We switched from SGD to AdamW.", day=1)
    assert apply_rules(judge(adam, sgd, L.UPDATE), adam, sgd, P).rel == R.SUPERSEDES  # non-numeric change


def test_partial_supersession_makes_outdated_not_superseded():
    cs = {f"k{i}": claim(i, day=i) for i in range(3)}
    nodes = {k: Node(k, [c], c) for k, c in cs.items()}
    mo = {c.id: k for k, c in cs.items()}
    g = build_graph(nodes, mo, [(cs["k1"].id, cs["k0"].id, R.SUPERSEDES, "classification:partial")])
    v, _ = assign_validity(g)
    assert v["k0"] == Validity.OUTDATED
    assert closure("k0", requirements(g, v)) == {"k0", "k1"}  # still bundled with its replacement
    g = build_graph(nodes, mo, [(cs["k1"].id, cs["k0"].id, R.SUPERSEDES, "classification:partial"),
                                (cs["k2"].id, cs["k0"].id, R.SUPERSEDES, "classification")])
    v, _ = assign_validity(g)
    assert v["k0"] == Validity.SUPERSEDED  # one full update is enough
