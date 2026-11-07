# M-IV diagnosis after P6 (dev seeds only)

**Question.** Why does M-IV retain so few research-critical facts at B = 400 (0.43 in E1)? Is the
cause a weakness of the method or a defect in the implementation?

**Data.** RMB dev seeds 0–7, B = 400. The test seeds 100–119 are not used here; the scripts refuse to
run on them. Only the planner ran: no version was sealed or activated, and no P6 result is changed.

**Scripts.** `scripts/diagnose_m4.py` (per-seed trace) and `scripts/diagnose_m4_summary.py`
(aggregation). The raw traces are in `data/diagnostics/`.

## Findings

| | Full M-IV | M-IV without relations |
|---|---|---|
| Critical facts retained | 35/104 (0.34) | 57/104 (0.55) |
| Units selected / nodes | 88 / 164 | 90 / 178 |
| Tokens per stored unit | 34.8 | 33.8 |
| Dropped: bundle too costly | 36 | 3 |
| Dropped: plain budget pressure | 26 | 44 |
| Dropped: demoted (superseded/outdated) | 7 | 0 |

For comparison, E1 test seeds at B = 400 gave M-II a retention of 0.99, at about 16 tokens per unit.
The dev retention of 0.34 matches the E1 test value of 0.43 closely enough that the dev seeds look
representative.

### 1. Rendering overhead is the main limit (a design cost, not a bug)

A unit is rendered as `alias [Type|validity] content (src date,date)`, plus one line per edge. With
the Qwen tokenizer, digits split into single tokens.

**What each part of a unit costs:**

| Part | Tokens |
|---|---|
| One date `2024-01-08` | 10 |
| ` (src d1,d2)` | 25 |
| Alias | 5 |
| Header | 6 |
| Each edge line | 9–10 |

**Effect on a typical claim:** "The optimizer used was AdamW." is 7 tokens of content and 41 tokens
rendered. That is roughly 2.2× M-II's cost per fact, so only about 11 units fit in 400 tokens.

**Without relations:** M-IV still retains only 0.55, so the overhead alone is enough to explain most
of the gap to M-II.

### 2. The relation graph is mostly wrong and costs budget

Each critical fact's carrier was checked against the validity RMB expects for it. This table was
corrected on 2026-11-07: the first version counted every unchanged validity as `current` and
missed the `historical` marks that the extractor sets.

| Question type | Expected validity | Full M-IV | M-IV without relations |
|---|---|---|---|
| contradiction | unresolved | **2/16** | 7/16 |
| previous_value | superseded / historical | 16/16 | 15/16 |
| current_value | current | **11/16** | 16/16 |

**Where the correct labels come from:** the extractor already marks most old values as `historical`.
That is why previous values are right in both columns.

**What the relation layer does:** Qwen's labels make things worse. They mark 5 of 16 current values
as `unresolved` or `outdated`, and turn most real contradictions into supersessions. So the relation
stage is not just inaccurate; on these seeds it lowers validity accuracy compared with having no
relations at all.

**What it costs:** the wrong edges also make the costs worse. Bundles
(a contradiction keeps both sides; a superseded claim keeps its replacement) grow to 7 units and
about 300 tokens. Too-costly bundles account for 36 of the 69 dropped facts.

**Net effect:** the relation stage spends budget on structure that is mostly wrong. That is why
removing it helped in E3 (+0.19 retention) and on dev (+0.21).

### 3. No implementation defect found in the optimizer

- Every selected set satisfies its bundle constraints.
- The exact rendered cost uses nearly the whole budget (about 397 of 400).
- Every dropped fact had an extracted carrier, so extraction is not the bottleneck.

**One minor inefficiency:** the estimated cost per unit is an upper bound. It assumes a full-length
alias (about 16 tokens) and averages about 54 tokens, against about 35 actual. That distorts the
greedy density ordering, although the exact fill step recovers the budget.

## Verdict

M-IV underperforms because of **design**, not a coding bug:

1. Its structure is too expensive in tokens once structure is charged to B, which P6 pre-specified.
2. The relation layer on top, built from Qwen-7B labels, is too inaccurate to earn that cost.

The P6 result therefore stands as a valid negative result for M-IV as specified.

## What a revised method (M-IV′) would need (for a new pre-registration, not done yet)

**Cut the token cost of rendering:**
- Use session indices (`s3`) instead of ISO dates.
- Show an alias only when the unit is referenced by an edge.
- Use a one-token type tag.

**Detect updates more reliably:**
- Pair claims deterministically by attribute (for example, "learning rate") instead of relying on
  cosine similarity or shared terms.
- Treat the LLM label only as a tie-breaker.

**Make bundles soft:**
- Keep the newer side of a supersession without forcing both sides of an uncertain contradiction.
- Or charge edges only when both ends are kept.

**Process:** develop and tune on dev seeds 0–19 only. Then pre-register M-IV′ against the same
baselines on fresh seeds (for example 120–139). The P6 test seeds must not be reused for
confirmation.
