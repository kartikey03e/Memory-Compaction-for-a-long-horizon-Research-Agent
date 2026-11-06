"""Sentence embeddings (derived data; never authoritative).

Default model: ``sentence-transformers/all-MiniLM-L6-v2`` (384-d, fast on Apple
Silicon CPU). Note its 256-wordpiece input limit: longer texts are truncated by
the model when embedded (their stored/retrieved text is not affected).

Process isolation: torch (used by sentence-transformers) and faiss-cpu each ship
their own, different ``libomp``. Two OpenMP runtimes in one process abort with
"OMP: Error #15" depending on which initialises first (reproduced on this
machine). The model therefore runs in a dedicated worker process; the main
process (FAISS) never imports torch. ``KMP_DUPLICATE_LIB_OK`` is deliberately not
used: it can silently produce incorrect results.
"""
from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
import sys
import threading
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from memcomp.config import get_settings
from memcomp.logging_setup import get_logger

log = get_logger("embeddings")


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    name: str
    revision: str | None
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """float32 array (n, dim), L2-normalised (so inner product = cosine)."""
        ...


def _worker(conn, name: str, revision: str | None, device: str, batch_size: int) -> None:  # pragma: no cover - child
    """Child process: owns torch + the model; answers embed requests over a pipe."""
    try:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(name, revision=revision, device=device, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached yet
            model = SentenceTransformer(name, revision=revision, device=device)
        dim = (model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension")
               else model.get_sentence_embedding_dimension())
        conn.send(("ready", int(dim), int(model.max_seq_length)))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", f"{type(e).__name__}: {e}"))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            break
        try:
            vecs = model.encode(list(msg), batch_size=batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
            conn.send(("ok", np.asarray(vecs, dtype=np.float32)))
        except Exception as e:  # noqa: BLE001
            conn.send(("error", f"{type(e).__name__}: {e}"))


class SentenceTransformerEmbedder:
    """sentence-transformers model served from an isolated worker process (with an in-process cache)."""

    def __init__(self, name: str, revision: str | None = None, device: str = "cpu", batch_size: int = 64,
                 startup_timeout_s: float = 300.0):
        self.name = name
        self.revision = revision or _cached_revision(name)
        self.device = device
        ctx = mp.get_context("spawn")  # fresh interpreter: no inherited faiss/OpenMP state
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, name, revision, device, batch_size), daemon=True,
                                 name="memcomp-embedder")
        with _no_pseudo_main_file():
            self._proc.start()
        child.close()
        if not self._conn.poll(startup_timeout_s):
            self.close()
            raise EmbeddingError(f"embedding worker did not start within {startup_timeout_s}s")
        try:
            msg = self._conn.recv()
        except EOFError as e:
            self.close()
            raise EmbeddingError(f"embedding worker exited during startup (exit code {self._proc.exitcode})") from e
        if msg[0] != "ready":
            self.close()
            raise EmbeddingError(f"embedding worker failed: {msg[1]}")
        self.dim, self.max_seq_length = msg[1], msg[2]
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)
        log.info("Embedder %s@%s ready in worker pid %s (dim=%d, max_seq=%d, device=%s)", name, self.revision,
                 self._proc.pid, self.dim, self.max_seq_length, device)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
            if missing:
                if not self._proc.is_alive():
                    raise EmbeddingError("embedding worker is not running")
                self._conn.send(missing)
                status, payload = self._conn.recv()
                if status != "ok":
                    raise EmbeddingError(payload)
                for t, v in zip(missing, payload):
                    self._cache[t] = v
            if not texts:
                return np.zeros((0, self.dim), dtype=np.float32)
            return np.stack([self._cache[t] for t in texts])

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.is_alive():
            try:
                self._conn.send(None)
            except (BrokenPipeError, OSError):
                pass
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()


@contextlib.contextmanager
def _no_pseudo_main_file():
    """``spawn`` re-imports ``__main__`` from its ``__file__``; for ``<stdin>``/``<string>`` that
    file does not exist and the child dies. The worker needs nothing from ``__main__``, so hide it."""
    main = sys.modules.get("__main__")
    f = getattr(main, "__file__", None)
    if f and f.startswith("<"):
        del main.__file__
        try:
            yield
        finally:
            main.__file__ = f
    else:
        yield


def _cached_revision(name: str) -> str | None:
    snaps = Path.home() / ".cache/huggingface/hub" / f"models--{name.replace('/', '--')}" / "snapshots"
    found = sorted(p.name for p in snaps.glob("*")) if snaps.exists() else []
    return found[0] if len(found) == 1 else None


_instance: SentenceTransformerEmbedder | None = None
_lock = threading.Lock()


def get_embedder() -> SentenceTransformerEmbedder:
    global _instance
    with _lock:
        if _instance is None:
            s = get_settings()
            _instance = SentenceTransformerEmbedder(s.embedding_model, s.embedding_revision, s.embedding_device)
        return _instance
