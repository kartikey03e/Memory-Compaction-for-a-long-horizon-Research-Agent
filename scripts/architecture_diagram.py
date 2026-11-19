"""Fig. 1 of the paper: the system architecture diagram (IEEE single column, 3.45 in wide).

    .venv/bin/python scripts/architecture_diagram.py            # writes docs/paper_figures/
    .venv/bin/python scripts/architecture_diagram.py OUT_DIR

Writes fig1_architecture.png (600 dpi), .pdf and .svg (vector). The diagram shows no data; its
content follows the code: episodes and claims in MySQL (repository.py), claim extraction
(extraction.py), memory methods (methods/), sealed versions under B (repository.finalize_version),
derived stores (vector_index.py, graph.py, versions.py), retrieval within R (retrieval.py, agent.py)
and the benchmark evaluation (bench/).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "svg.fonttype": "none", "pdf.fonttype": 42})

INK, SUB, MUTE = "#1b1f3b", "#3a4050", "#6a7080"
ROLE = {  # fill, edge
    "io": ("#f3f4f6", "#6a7080"),
    "store": ("#e7edfb", "#1f3a93"),
    "llm": ("#fff0dc", "#b85f00"),
    "logic": ("#ffffff", "#1b1f3b"),
    "derived": ("#efe9fa", "#5b3a9c"),
    "eval": ("#ebf6ee", "#2b7a3d"),
}

W, H = 3.45, 3.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 108.7)  # keeps 1 data unit the same physical size on both axes
ax.axis("off")
T, S = 5.9, 4.85  # title / subtitle font sizes (pt)


def band(y0, y1, label):
    ax.add_patch(Rectangle((0.8, y0), 98.4, y1 - y0, fc="#f8f9fc", ec="#ccd1de", lw=0.45, zorder=0))
    ax.text(2.4, y1 - 1.6, label, fontsize=5.0, color=MUTE, va="top", ha="left", fontweight="bold", zorder=1)


def box(x, y, w, h, title, sub=None, role="logic", tfs=T, sfs=S, ls="-"):
    fc, ec = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=0.7,
                                ls=ls, zorder=2))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, color=INK, fontweight="bold",
                linespacing=1.1, zorder=3)
    else:
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=tfs, color=INK, fontweight="bold",
                zorder=3)
        ax.text(x + w / 2, y + (h - 6.2) / 2 + 0.6, sub, ha="center", va="center", fontsize=sfs, color=SUB,
                linespacing=1.18, zorder=3)


def arrow(p0, p1, color="#2a2e44", lw=0.65, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=4))


def tag(x, y, t, ha="center", color=MUTE):
    ax.text(x, y, t, fontsize=4.5, ha=ha, va="center", color=color, fontstyle="italic", zorder=5)


# ---------------------------------------------------------------- 1. ingest
band(80.5, 107.8, "1   INGEST AND EXTRACTION")
box(3.0, 84.0, 16.5, 17.0, "Research\nsession", role="io")
box(23.0, 84.0, 22.5, 17.0, "Episode log", "MySQL, write-once\nturns + timestamps", "store")
box(49.0, 84.0, 24.0, 17.0, "Claim extraction", "Qwen 2.5 7B proposes;\ncode verifies schema\nand quote span", "llm")
box(76.5, 84.0, 20.5, 17.0, "Typed claims", "6 types, each with\nverified evidence\n(MySQL)", "store")
arrow((19.5, 92.5), (23.0, 92.5))
arrow((45.5, 92.5), (49.0, 92.5))
arrow((73.0, 92.5), (76.5, 92.5))

# ---------------------------------------------------------------- 2. compaction
band(41.0, 79.0, "2   COMPACTION UNDER STORAGE BUDGET B")
mx, my, mw, mh = 51.0, 52.0, 46.0, 22.5
fc, ec = ROLE["logic"]
ax.add_patch(FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=0.7, zorder=2))
ax.text(mx + mw / 2, my + mh - 2.4, "Memory method", ha="center", va="top", fontsize=T, color=INK, fontweight="bold",
        zorder=3)
ax.text(mx + mw / 2, my + mh - 7.6, "M-I · M-II · M-III · M-IV · M-IV′", ha="center", va="top", fontsize=S,
        color=SUB, zorder=3)
steps = [("relation\nlabels", "llm"), ("validity\nrules", "logic"), ("score +\nknapsack", "logic")]
sx, sw, gap = mx + 2.2, 12.6, 1.9
for i, (t, role) in enumerate(steps):
    f, e = ROLE[role]
    ax.add_patch(FancyBboxPatch((sx, my + 4.6), sw, 8.0, boxstyle="round,pad=0,rounding_size=0.9", fc=f, ec=e,
                                lw=0.5, zorder=3))
    ax.text(sx + sw / 2, my + 8.6, t, fontsize=4.6, ha="center", va="center", color=INK, linespacing=1.05, zorder=4)
    if i < 2:
        arrow((sx + sw, my + 8.6), (sx + sw + gap, my + 8.6), lw=0.5)
    sx += sw + gap
tag(mx + mw / 2, my + 2.3, "M-IV pipeline shown; M-IV′ drops relation labels")
arrow((86.75, 84.0), (86.75, my + mh))  # claims -> method

box(3.0, 52.0, 42.0, 22.5, "Sealed memory version", None, "store")
ax.texts[-1].set_position((24.0, 52.0 + 22.5 - 2.4))
ax.texts[-1].set_va("top")
ax.text(24.0, 63.2, r"$\mathrm{cost}(v)=\sum_{u\in v}|r(u)|_{\tau}\ \leq\ B$", fontsize=6.0, ha="center",
        va="center", color=INK, zorder=3)
ax.text(24.0, 56.4, "kept units, validity, importance;\nevery keep / drop / merge logged", fontsize=S, ha="center",
        va="center", color=SUB, linespacing=1.18, zorder=3)
arrow((mx, 63.25), (45.0, 63.25))
tag(48.0, 65.6, "build")

box(3.0, 43.0, 94.0, 6.0, "", None, "derived")
ax.text(50.0, 46.0, "Derived stores: FAISS index (MiniLM) · Neo4j graph projection — fingerprint-checked before "
        "activation", fontsize=4.9, ha="center", va="center", color=INK, zorder=3)
arrow((24.0, 52.0), (24.0, 49.0))
tag(26.0, 50.5, "project", ha="left")

# ---------------------------------------------------------------- 3. retrieval and answering
band(13.5, 39.5, "3   RETRIEVAL AND ANSWERING")
box(3.0, 17.0, 16.5, 16.5, "Research\nquestion", role="io")
box(23.0, 17.0, 36.0, 16.5, "Hybrid retrieval", "BM25 + dense, RRF fusion;\ngraph expansion for M-IV;\npacked within R tokens", "logic")
box(63.0, 17.0, 34.0, 16.5, "Grounded answer", "Qwen 2.5 7B, same prompt\nfor every method; stored\nback as a new episode", "llm")
arrow((19.5, 25.25), (23.0, 25.25))
arrow((59.0, 25.25), (63.0, 25.25))
arrow((41.0, 43.0), (41.0, 33.5))
tag(43.0, 38.2, "active version", ha="left")

# ---------------------------------------------------------------- evaluation (benchmark only)
box(3.0, 1.2, 94.0, 9.6, "", None, "eval", ls=(0, (3, 1.5)))
ax.text(50.0, 7.6, "Benchmark evaluation (RMB)", fontsize=5.4, ha="center", va="center", color=INK,
        fontweight="bold", zorder=3)
ax.text(50.0, 3.9, "answer keys · fact retention · evidence recall · staleness · compression ratio", fontsize=4.85,
        ha="center", va="center", color=SUB, zorder=3)
arrow((80.0, 17.0), (80.0, 10.8), color="#2b7a3d", ls=(0, (2.5, 1.4)))

# ---------------------------------------------------------------- legend
lx = 46.5
for role, name in (("store", "authoritative store"), ("llm", "LLM step"), ("derived", "derived store")):
    f, e = ROLE[role]
    ax.add_patch(Rectangle((lx, 104.2), 2.6, 2.0, fc=f, ec=e, lw=0.5, zorder=5))
    ax.text(lx + 3.4, 105.2, name, fontsize=4.4, va="center", color=MUTE, zorder=5)
    lx += 3.4 + len(name) * 0.95 + 2.5

for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
    fig.savefig(OUT / f"fig1_architecture.{ext}", **kw)
print(f"wrote fig1_architecture.png/.pdf/.svg to {OUT}")
