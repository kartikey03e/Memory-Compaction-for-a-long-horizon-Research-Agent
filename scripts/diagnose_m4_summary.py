"""Aggregate scripts/diagnose_m4.py outputs: why critical facts are dropped (dev seeds only)."""
from __future__ import annotations

import collections
import json
import sys

from memcomp.config import PROJECT_ROOT

D = PROJECT_ROOT / "data" / "diagnostics"
budget = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SPECS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["M-IV", "M-IV_no_relations"]


def cause(c: dict) -> str:
    if c["validity"] in ("superseded", "outdated"):
        return "demoted (superseded/outdated)"
    if c["bundle_size"] > 1 and c["bundle_tokens"] > 2 * c["est_tokens"]:
        return "bundle too costly"
    return "budget (plain unit not chosen)"


for spec in SPECS:
    files = sorted(D.glob(f"m4_seed*_B{budget}_{spec}.json"))
    rs = [json.loads(f.read_text()) for f in files]
    ret = sum(r["retained"] for r in rs)
    tot = sum(r["facts_total"] for r in rs)
    causes, by_q, nocarrier = collections.Counter(), collections.Counter(), 0
    for r in rs:
        for f in r["facts"]:
            if f["retained"]:
                continue
            by_q[f["qtype"]] += 1
            if not f["n_carriers"]:
                nocarrier += 1
                continue
            best = max(f["carriers"], key=lambda c: c["score"])  # noqa: B023
            causes[cause(best)] += 1
    print(f"== {spec} B={budget}: seeds={[r['seed'] for r in rs]}")
    print(f"   retention {ret}/{tot} = {ret / max(tot, 1):.2f}; selected/nodes "
          f"{sum(r['selected'] for r in rs)}/{sum(r['nodes'] for r in rs)}; "
          f"tokens/selected unit {sum(r['tokens_per_selected'] for r in rs) / len(rs):.1f}; "
          f"max bundle {max(r['max_bundle'] for r in rs)}")
    print(f"   dropped facts by cause: {dict(causes)}; no carrier extracted: {nocarrier}")
    print(f"   dropped by qtype: {dict(by_q)}")


# Validity assignment vs RMB ground truth (full M-IV): what each fact's carrier should be.
EXPECT = {"current_value": {"current"}, "contradiction": {"unresolved"}, "previous_value": {"superseded", "historical",
          "outdated"}, "exact_recall": {"current", "historical", "superseded", "outdated"}}
for spec in SPECS:
    tally = collections.Counter()
    for f in (D.glob(f"m4_seed*_B{budget}_{spec}.json")):
        for fact in json.loads(f.read_text())["facts"]:
            exp = EXPECT.get(fact["qtype"])
            if not exp or not fact.get("carriers"):
                continue
            vals = {c["validity"].replace("default", "current") for c in fact["carriers"]}
            tally[(fact["qtype"], "ok" if vals & exp else "wrong:" + ",".join(sorted(vals)))] += 1
    print(f"validity vs ground truth ({spec}):")
    for k, v in sorted(tally.items()):
        print("  ", k, v)
