"""M-IV' ("M-IV2") — M-IV redesigned after the P6 diagnosis (docs/M4_diagnosis.md).

Same pipeline as M-IV (claims -> pairs -> relation labels -> rules -> consolidation -> graph ->
validity -> scores -> budgeted optimizer), with three changes, each switchable for ablation:

1. Compact rendering (``render="compact"``). M-IV spent ~35 tokens per unit, about 4x the claim,
   mostly on ISO dates (10 tokens each with the Qwen tokenizer), aliases and edge lines. M-IV' writes
       ``#a1 Decision: [superseded] <content> (Jan 18) [replaces #b2]``
   where the alias appears only if another kept unit refers to it, "Fact" is implicit, validity is
   shown only when it is not current, and one compact date is kept (``date_style``).
   Everything is still charged against B; the exact renderer is the cost model.
2. Attribute pairing (``attr_pairs``). Two claims that both state numbers, with different values,
   about the same attribute (same content words once numbers and change-words are removed) are
   always sent to the relation classifier. If the classifier does not establish a relation for such
   a pair, a deterministic fallback (``attr_fallback``) applies.
3. Soft contradictions (``contradiction_bundle=False``). A contradiction is still labelled
   (both sides ``unresolved``) but no longer forces both sides into the same bundle; supersession
   keeps its hard rule (a superseded claim is never kept without its replacement).

Primary configuration (chosen on dev seeds 0-9 only, see docs/M4v2_dev.md): ``relations=False``.
Changes 2 and 3 only act when relations are on; they remain available as ``@with_relations*`` variants.

Cost estimates are tight upper bounds (aliases computed over all nodes are never shorter than over a
subset), instead of M-IV's full-id aliases.
"""
from __future__ import annotations

import re
from collections import defaultdict

from memcomp.methods.m4 import ProvenanceGraph
from memcomp.methods.m4_engine import (DEFAULT_PARAMS, RENDERED_RELS, Claim, Outcome, aliases, content_words, numbers,
                                       requirements)
from memcomp.schemas import JudgmentRecord, MemoryRecord, RelationType

PARAMS = {
    **DEFAULT_PARAMS,
    "relations": False,               # chosen on dev seeds 0-9 (docs/M4v2_dev.md): the Qwen relation layer
                                      # lowered accuracy; validity comes from the extractor's own marks
    "render": "compact",              # compact | m4 (M-IV renderer, for ablation)
    "date_style": "first_md",         # none | first_md ("Jan 18") | first_full ("Jan 18 2024")
    "type_tags": ("Decision", "Question", "Hypothesis", "Evidence", "Contradiction"),  # Fact is implicit
    "attr_pairs": True,
    "attr_overlap": 0.75,             # Jaccard |A n B| / |A u B| over attribute words
    "attr_fallback": "contradicts",   # none | update_if_newer | contradicts
    "contradiction_bundle": False,
}

# Words that describe a change or a report rather than the attribute itself.
_CHANGE = frozenset("""changed change changes switched switch updated update increased increase decreased decrease
reduced reduce raised lowered set setting now currently current earlier previous previously original originally
initial initially first second third last latest final rerun re-run reran another reported report reports result
results gave give gives showed show shows measured value values instead later went moved going""".split())

_REL_WORD = {RelationType.SUPERSEDES.value: "replaces", RelationType.CONTRADICTS.value: "conflicts",
             RelationType.DEPENDS_ON.value: "needs", RelationType.SUPPORTS.value: "supports"}
_NUMWORD = re.compile(r"^[\d.%x-]+$")


def attribute_words(text: str) -> frozenset[str]:
    return frozenset(w for w in content_words(text) if w not in _CHANGE and not _NUMWORD.match(w))


def same_attribute(a: str, b: str, overlap: float) -> bool:
    na, nb = numbers(a), numbers(b)
    if not na or not nb or na == nb:
        return False
    wa, wb = attribute_words(a), attribute_words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= overlap


def render_compact(members: list[tuple[MemoryRecord, str]], links, ep_dates: dict[str, str],
                   type_tags) -> dict[str, str]:
    keys = [m.memory_id for m, _ in members]
    member_set = set(keys)
    owned: dict[str, list[tuple[str, str]]] = defaultdict(list)
    referenced: set[str] = set()
    seen_contra = set()
    for s, d, rel in sorted(links):
        if s not in member_set or d not in member_set or rel not in {r.value for r in RENDERED_RELS}:
            continue
        if rel == RelationType.CONTRADICTS.value:
            if frozenset((s, d)) in seen_contra:
                continue
            seen_contra.add(frozenset((s, d)))
            s, d = min(s, d), max(s, d)
        owned[s].append((rel, d))
        referenced.add(d)
    al = {k: "#" + v[1:] for k, v in aliases(referenced, min_len=2).items()} if referenced else {}
    out = {}
    for m, validity in members:
        parts = []
        if m.memory_id in al:
            parts.append(al[m.memory_id])
        if m.type.value in type_tags:
            parts.append(m.type.value + ":")
        if validity != "current":
            parts.append(f"[{validity}]")
        parts.append(m.content)
        dates = sorted(ep_dates[e.episode_id] for e in m.evidence if e.episode_id in ep_dates)
        shown = dates[0].split("|", 1)[1] if dates and "|" in dates[0] else (dates[0] if dates else "")
        if shown:
            parts.append(f"({shown})")
        for rel, d in sorted(owned[m.memory_id], key=lambda x: (x[0], al[x[1]])):
            parts.append(f"[{_REL_WORD[rel]} {al[d]}]")
        out["m:" + m.memory_id] = " ".join(parts)
    return out


class ProvenanceGraphV2(ProvenanceGraph):
    name = "M-IV2"
    params = PARAMS

    # ---- dates: "YYYY-MM-DD|<display>" so ordering stays chronological
    def _dates(self, episode_ids) -> dict[str, str]:
        if self.params["render"] != "compact":
            return super()._dates(episode_ids)
        style = self.params["date_style"]
        fmt = {"none": None, "first_md": "%b %-d", "first_full": "%b %-d %Y"}[style]
        return {e: f"{t:%Y-%m-%d}|" + (f"{t:{fmt}}" if fmt else "")
                for e, (t, _) in self.ctx.repo.episode_times(episode_ids).items()}

    # ---- pairs
    def _pairs(self, ordered: list[Claim]):
        exact, pairs = super()._pairs(ordered)
        self._attr = set()
        if not self.params["attr_pairs"]:
            return exact, pairs
        ov = self.params["attr_overlap"]
        exact_set = {frozenset(x) for x in exact}
        for i, new in enumerate(ordered):
            forced = [o.id for o in ordered[:i]
                      if frozenset((new.id, o.id)) not in exact_set
                      and same_attribute(new.mem.content, o.mem.content, ov)]
            if not forced:
                continue
            self._attr.update((new.id, o) for o in forced)
            have = dict(pairs.get(new.id, []))
            rest = [(o, c) for o, c in pairs.get(new.id, []) if o not in forced]
            pairs[new.id] = [(o, have.get(o, 0.0)) for o in forced] + rest[:max(0, self.params["pair_top_k"])]
        return exact, pairs

    # ---- rules
    def _outcome(self, j: JudgmentRecord, new: Claim, old: Claim) -> Outcome:
        o = super()._outcome(j, new, old)
        fb = self.params["attr_fallback"]
        if fb == "none" or (new.id, old.id) not in getattr(self, "_attr", set()) or o.rel is not None or o.merge:
            return o
        if fb == "update_if_newer" and new.t_first > old.t_first:
            return Outcome(new.id, old.id, False, RelationType.SUPERSEDES,
                           "attribute fallback: same attribute, newer value", o.label, o.confidence)
        return Outcome(new.id, old.id, False, RelationType.CONTRADICTS,
                       "attribute fallback: same attribute, different values -> unresolved", o.label, o.confidence)

    def _requirements(self, g, validity):
        req = requirements(g, validity)
        if not self.params["contradiction_bundle"]:
            for (s, d), rel in g.edges.items():
                if rel == RelationType.CONTRADICTS:
                    req[s].discard(d)
                    req[d].discard(s)
            for (s, d), rel in g.edges.items():  # restore requirements that other relations imply
                if rel == RelationType.DEPENDS_ON:
                    req[s].add(d)
                elif rel == RelationType.SUPERSEDES:
                    req[d].add(s)
        return req

    # ---- rendering / cost model
    def _render_units(self, members, links, ep_dates):
        if self.params["render"] != "compact":
            return super()._render_units(members, links, ep_dates)
        return render_compact(list(members), links, ep_dates, self.params["type_tags"])

    def _estimate_costs(self, nodes, validity, edge_list, ep_dates):
        if self.params["render"] != "compact":
            return super()._estimate_costs(nodes, validity, edge_list, ep_dates)
        # Render all nodes with all edges: an upper bound for any subset. Fewer edges only remove text,
        # and aliases computed over the subset's referenced nodes are never longer than over all of them.
        tok = self.ctx.tok
        texts = render_compact([(n.mem, validity[k].value) for k, n in nodes.items()], edge_list, ep_dates,
                               self.params["type_tags"])
        return {k: tok.count(texts["m:" + k]) + 1 for k in nodes}


ABLATIONS_V2: dict[str, dict] = {
    "m4_render": {"render": "m4"},
    "with_relations": {"relations": True},
    "with_relations_no_attr_pairs": {"relations": True, "attr_pairs": False},
    "with_relations_hard_contradictions": {"relations": True, "contradiction_bundle": True},
}
