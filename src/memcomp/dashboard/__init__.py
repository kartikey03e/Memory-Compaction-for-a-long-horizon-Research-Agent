"""Service layer for the Streamlit dashboard (``dashboard/app.py``).

Everything here reuses the existing backend: ``Repository`` for the authoritative store,
``ResearchAgent`` for questions, ``VersionManager`` and the method registry for compaction,
the graph stores for the knowledge graph, and the files written by the benchmark runner and
the analysis scripts for results. The UI never talks to a database directly.
"""
