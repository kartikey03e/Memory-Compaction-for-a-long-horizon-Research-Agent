"""Hosted demo mode: point the dashboard at the files in ``demo/`` and at no live service.

Call ``enable()`` before anything reads the settings. It sets environment variables, which take
precedence over ``.env``, so the demo can never reach the research database.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parents[3] / "demo"
_FLAG = "MEMCOMP_DEMO"
_lock = threading.Lock()


def is_demo() -> bool:
    return os.environ.get(_FLAG) == "1"


def enable() -> None:
    """Idempotent: Streamlit re-runs the entry point on every interaction."""
    with _lock:
        if is_demo():
            return
        # SQLite needs a writable file (migrations check, WAL), so use a copy and keep the original unchanged.
        db = Path(tempfile.mkdtemp(prefix="memcomp_demo_")) / "memcomp_demo.db"
        shutil.copyfile(DEMO_DIR / "memcomp_demo.db", db)
        os.environ.update({"DB_BACKEND": "sqlite", "SQLITE_PATH": str(db), "GRAPH_BACKEND": "networkx",
                           "MEMCOMP_RESULTS_DIR": str(DEMO_DIR / "results"), _FLAG: "1"})
