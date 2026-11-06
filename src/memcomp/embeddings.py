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
        if "faiss" in sys.modules:  # torch + faiss in one process segfaults (two libomp runtimes)
            raise RuntimeError("faiss is loaded in the embedding worker; refusing to start (libomp clash)")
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
    """sentence-transformers model served from an isolated worker process (with an in-process cache).

    Self-healing: if the worker dies (observed in P6: silent SIGKILL under heavy memory pressure),
    it is restarted and the request retried, up to ``max_restarts`` times. The model is
    deterministic on CPU, so a restart cannot change any embedding. Restarts are logged and counted.
    """

    def __init__(self, name: str, revision: str | None = None, device: str = "cpu", batch_size: int = 64,
                 startup_timeout_s: float = 300.0, max_restarts: int = 5):
        self.name = name
        self.revision = revision or _cached_revision(name)
        self.device = device
        self.batch_size = batch_size
        self.startup_timeout_s = startup_timeout_s
        self.max_restarts = max_restarts
        self.restarts = 0
        self._proc = None
        self._start()
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)
        log.info("Embedder %s@%s ready in worker pid %s (dim=%d, max_seq=%d, device=%s)", name, self.revision,
                 self._proc.pid, self.dim, self.max_seq_length, device)

    def _start(self) -> None:
        ctx = mp.get_context("spawn")  # fresh interpreter: no inherited faiss/OpenMP state
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, self.name, self.revision, self.device,
                                                       self.batch_size), daemon=True, name="memcomp-embedder")
        with _no_pseudo_main_file():
            self._proc.start()
        child.close()
        if not self._conn.poll(self.startup_timeout_s):
            self.close()
            raise EmbeddingError(f"embedding worker did not start within {self.startup_timeout_s}s")
        try:
            msg = self._conn.recv()
        except EOFError as e:
            self.close()
            raise EmbeddingError(f"embedding worker exited during startup (exit code {self._proc.exitcode})") from e
        if msg[0] != "ready":
            self.close()
            raise EmbeddingError(f"embedding worker failed: {msg[1]}")
        self.dim, self.max_seq_length = msg[1], msg[2]

    def _request(self, texts: list[str]) -> np.ndarray:
        for attempt in range(self.max_restarts + 1):
            try:
                if not self._proc.is_alive():
                    raise EOFError("worker not alive")
                self._conn.send(texts)
                status, payload = self._conn.recv()
                if status != "ok":
                    raise EmbeddingError(payload)  # a model error is not retried
                return payload
            except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as e:
                if attempt >= self.max_restarts:
                    raise EmbeddingError(f"embedding worker died {self.restarts} times; giving up") from e
                self.restarts += 1
                log.warning("Embedding worker (pid %s, exit code %s) died: %s. Restart %d/%d.",
                            self._proc.pid, self._proc.exitcode, type(e).__name__, self.restarts, self.max_restarts)
                self.close()
                self._start()
        raise AssertionError("unreachable")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
            if missing:
                for t, v in zip(missing, self._request(missing)):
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
    """Stop ``spawn`` from re-importing the parent's ``__main__`` in the worker.

    The worker needs nothing from ``__main__``. Re-importing it is harmful: a main script that
    imports faiss at top level (e.g. scripts/run_p6.py via memcomp.bench.runner) would load faiss's
    libomp next to torch's in the worker -> SIGSEGV (exit -11) on the first encode. This caused both
    failed P6 E1 attempts. It also breaks ``<stdin>``/``<string>`` mains, whose file does not exist.
    """
    main = sys.modules.get("__main__")
    saved = {k: getattr(main, k) for k in ("__file__", "__spec__") if main is not None and hasattr(main, k)}
    try:
        if main is not None:
            if "__file__" in saved:
                del main.__file__
            main.__spec__ = None
        yield
    finally:
        if main is not None:
            for k, v in saved.items():
                setattr(main, k, v)
            if "__spec__" not in saved and hasattr(main, "__spec__"):
                del main.__spec__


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
