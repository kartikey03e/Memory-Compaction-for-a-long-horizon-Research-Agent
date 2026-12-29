"""Hosted demo of the dashboard: prebuilt data, no live services. See demo/README.md.

    .venv/bin/streamlit run dashboard/demo.py --server.address localhost
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = str(HERE.parent / "src")
if SRC not in sys.path:  # the hosted demo does not install the memcomp package
    sys.path.insert(0, SRC)

from memcomp.dashboard.demo import enable  # noqa: E402

enable()
runpy.run_path(str(HERE / "app.py"), run_name="__main__")
