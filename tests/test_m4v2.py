"""M-IV' (M-IV2) pure tests: attribute matching, compact rendering, cost upper bound, soft contradictions."""
import itertools
import random
from types import SimpleNamespace

import pytest

from memcomp.methods.m4_engine import Graph, Node
from memcomp.methods.m4v2 import (ABLATIONS_V2, PARAMS, ProvenanceGraphV2, attribute_words, render_compact,
                                  same_attribute)
from memcomp.schemas import RelationType as R, Validity
from memcomp.tokenizer import get_tokenizer
from tests.test_m4_engine import claim, mem

TAGS = PARAMS["type_tags"]
DATES = {"e0": "2024-01-08|Jan 8", "e1": "2024-01-18|Jan 18"}


def test_attribute_matching_requires_same_attribute_and_different_numbers():
    assert same_attribute("The learning rate was 0.05.", "The learning rate is 0.001.", 0.75)
    assert same_attribute("The weight decay was 0.05.", "The weight decay was changed to 0.0005.", 0.75)
    # shared word "rate" is not the same attribute
    assert not same_attribute("The learning rate is 0.001.", "A rerun gave a word error rate of 1.7%.", 0.75)
    # same value: nothing to update
    assert not same_attribute("The learning rate was 0.05.", "The learning rate is 0.05.", 0.75)
    # no numbers on one side
    assert not same_attribute("The optimizer is AdamW.", "The optimizer is now LAMB.", 0.75)
    assert attribute_words("The dropout was changed to 0.3") == frozenset({"dropout"})


def test_compact_render_aliases_only_referenced_units_and_hides_defaults():
    a = mem(1, "The learning rate was 0.05.", asserted="historical")
    b = mem(2, "The learning rate is 0.001.", eps=("e1",))
    c = mem(3, "Use AdamW.", type_="Decision")
    out = render_compact([(a, "superseded"), (b, "current"), (c, "current")],
                         [(b.memory_id, a.memory_id, R.SUPERSEDES.value)], DATES, TAGS)
    ta, tb, tc = out["m:" + a.memory_id], out["m:" + b.memory_id], out["m:" + c.memory_id]
    assert ta.startswith("#") and "[superseded] The learning rate was 0.05. (Jan 8)" in ta
    assert tb == "The learning rate is 0.001. (Jan 18) [replaces " + ta.split()[0] + "]"
    assert tc == "Decision: Use AdamW. (Jan 8)"  # Fact implicit, Decision tagged, current hidden


def test_compact_render_is_much_cheaper_than_m4_render():
    from memcomp.methods.m4_engine import render_units
    tok = get_tokenizer()
    ms = [(mem(i, f"The learning rate was 0.0{i}."), "current") for i in range(1, 8)]
    m4 = render_units(ms, [], {"e0": "2024-01-08"})
    v2 = render_compact(ms, [], DATES, TAGS)
    assert sum(map(tok.count, v2.values())) * 1.6 < sum(map(tok.count, m4.values()))


def _ctx():
    return SimpleNamespace(tok=get_tokenizer())


@pytest.mark.parametrize("seed", range(5))
def test_cost_estimate_is_an_upper_bound_for_every_subset(seed):
    rng = random.Random(seed)
    nodes, validity = {}, {}
    for i in range(7):
        c = claim(i + 1, f"Claim {i} says value {rng.randint(1, 99)}.", day=i, eps=(rng.choice(["e0", "e1"]),))
        nodes[c.id] = Node(c.id, [c], c)
        validity[c.id] = Validity(rng.choice(["current", "superseded", "unresolved"]))
    keys = sorted(nodes)
    rels = [R.SUPERSEDES.value, R.CONTRADICTS.value, R.DEPENDS_ON.value, R.SUPPORTS.value]
    edges = list({(a, b): rng.choice(rels) for a, b in itertools.permutations(keys, 2) if rng.random() < 0.25}.items())
    edge_list = [(a, b, r) for (a, b), r in edges]
    m = ProvenanceGraphV2.__new__(ProvenanceGraphV2)
    m.ctx, m.params = _ctx(), dict(PARAMS)
    est = m._estimate_costs(nodes, validity, edge_list, DATES)
    tok = m.ctx.tok
    for r in range(1, len(keys) + 1):
        for sub in itertools.combinations(keys, r):
            s = set(sub)
            texts = render_compact([(nodes[k].mem, validity[k].value) for k in sorted(s)],
                                   [e for e in edge_list if e[0] in s and e[1] in s], DATES, TAGS)
            assert all(tok.count(texts["m:" + k]) + 1 <= est[k] for k in s)


def test_soft_contradictions_keep_supersession_and_dependency_requirements():
    a, b, c, d = (claim(i, f"x{i}") for i in range(1, 5))
    nodes = {x.id: Node(x.id, [x], x) for x in (a, b, c, d)}
    g = Graph(nodes, {(a.id, b.id): R.CONTRADICTS, (c.id, a.id): R.SUPERSEDES, (d.id, c.id): R.DEPENDS_ON})
    m = ProvenanceGraphV2.__new__(ProvenanceGraphV2)
    m.params = dict(PARAMS)
    req = m._requirements(g, {})
    assert req[a.id] == {c.id} and req[b.id] == set() and req[d.id] == {c.id}
    m.params["contradiction_bundle"] = True
    req = m._requirements(g, {})
    assert b.id in req[a.id] and a.id in req[b.id]


def test_registered_and_variants_resolve():
    from memcomp.methods import REGISTRY
    assert "M-IV2" in REGISTRY and REGISTRY["M-IV"] is not REGISTRY["M-IV2"]
    for v in ABLATIONS_V2.values():
        assert set(v) <= set(PARAMS)
