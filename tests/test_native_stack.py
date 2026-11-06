"""Regression: torch (embeddings) and faiss must never share a process.

Both ship their own libomp; together they abort with "OMP: Error #15". Runs in a
subprocess because the failure mode is a hard abort. Uses the real MiniLM model
from the local HF cache (no network, no LLM).
"""
import importlib.util
import subprocess
import sys

import pytest

SCRIPT = """
import sys
import faiss, numpy as np
import memcomp.vector_index
from memcomp.embeddings import SentenceTransformerEmbedder
e = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
v = e.embed([f"dropout is 0.{i}" for i in range(200)])
ix = faiss.IndexFlatIP(e.dim); ix.add(v)
faiss.omp_set_num_threads(4)                 # forces faiss's OpenMP runtime to initialise
D, I = ix.search(v, 5)                        # nq=200: BLAS + OpenMP code paths
v2 = e.embed(["optimizer is AdamW"])          # torch keeps working in its own process
assert "torch" not in sys.modules, "torch leaked into the FAISS process"
assert (I[:, 0] == np.arange(200)).all()
assert abs(float(np.linalg.norm(v2[0])) - 1.0) < 1e-5
print("OK", ix.ntotal)
e.close()
"""


def test_faiss_and_embedder_coexist_without_omp_abort():
    # find_spec, not importorskip: importing sentence_transformers here would load torch into
    # this (faiss-using) pytest process — exactly the clash this test guards against.
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers not installed")
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK 200" in r.stdout


def test_torch_never_loaded_in_test_process():
    """Runs after the method tests (file order): nothing in-process may have pulled in torch."""
    assert "torch" not in sys.modules


def test_embedder_recovers_from_killed_worker():
    """P6 incident: the worker was SIGKILLed (memory pressure). It must restart and give identical vectors."""
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers not installed")
    script = """
import os, signal, numpy as np
from memcomp.embeddings import SentenceTransformerEmbedder
e = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
a = e.embed(["dropout is 0.1"])
os.kill(e._proc.pid, signal.SIGKILL); e._proc.join(5)
b = e.embed(["optimizer is AdamW", "dropout is 0.1"])
e._cache.clear()
c = e.embed(["dropout is 0.1"])
assert e.restarts == 1, e.restarts
assert np.allclose(a[0], c[0], atol=1e-6)
print("OK", e.restarts)
e.close()
"""
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK 1" in r.stdout


def test_worker_survives_main_script_that_imports_faiss(tmp_path):
    """Root cause of both failed P6 E1 attempts: spawn re-imported the parent's main script, which
    imported faiss, into the torch worker -> SIGSEGV (-11) on the first encode."""
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers not installed")
    script = tmp_path / "driver_like_run_p6.py"
    script.write_text(
        "import faiss  # noqa\n"
        "import memcomp.bench.runner  # noqa  (imports faiss transitively, like scripts/run_p6.py)\n"
        "from memcomp.embeddings import SentenceTransformerEmbedder\n"
        "if __name__ == '__main__':\n"
        "    e = SentenceTransformerEmbedder('sentence-transformers/all-MiniLM-L6-v2', max_restarts=0)\n"
        "    print('OK', e.embed(['The optimizer is now LAMB.', 'Batch size 256.']).shape, e.restarts)\n"
        "    e.close()\n")
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK (2, 384) 0" in r.stdout
