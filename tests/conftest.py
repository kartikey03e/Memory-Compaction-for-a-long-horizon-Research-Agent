"""Shared fixtures.

Unit tests use ``FakeLLM`` (scripted responses) and never touch Ollama.
Tests that call the real local model live in ``tests/integration`` and are marked
``@pytest.mark.ollama``. The Qwen tokenizer is real everywhere (local, deterministic).
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Callable

import pytest

from memcomp.config import get_settings
from memcomp.llm import LLMResponse

ISOLATED_ENV = {
    "APP_ENV": "testing",
    "DB_BACKEND": "sqlite",
    "GRAPH_BACKEND": "networkx",
    "LOG_LEVEL": "WARNING",
    "STORAGE_BUDGET_B": "4096",
    "RETRIEVAL_BUDGET_R": "2048",
}


# Snapshot taken before any test runs (live-server fixtures need the real credentials).
REAL_ENV = dict(os.environ)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    """Every test gets its own env and SQLite file; a developer's .env / shell env is ignored."""
    from memcomp.config import Settings

    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    for k, v in ISOLATED_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "test.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def tok():
    from memcomp.tokenizer import QwenTokenizer

    return QwenTokenizer("Qwen/Qwen2.5-7B-Instruct")


TEST_DB = os.environ.get("MEMCOMP_TEST_DB", "sqlite")  # "mysql" runs the suite on real MySQL


def _mysql_admin_url(dbname: str = "") -> str:
    from urllib.parse import quote_plus

    pw = quote_plus(REAL_ENV["MYSQL_ROOT_PASSWORD"])
    host, port = REAL_ENV.get("MYSQL_HOST", "127.0.0.1"), REAL_ENV.get("MYSQL_PORT", "3307")
    return f"mysql+pymysql://root:{pw}@{host}:{port}/{dbname}?charset=utf8mb4"


@pytest.fixture
def db(tmp_path):
    """Fresh, migrated database per test: temp SQLite file, or a throwaway MySQL schema."""
    from memcomp.db.engine import Database, connect, init_db

    if TEST_DB != "mysql":
        d = connect(sqlite_path=tmp_path / "test.db")
        init_db(d)
        yield d
        return

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    from memcomp.db.immutability import install_orm_guard

    name = f"memcomp_test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(_mysql_admin_url())
    with admin.begin() as c:
        c.execute(text(f"CREATE DATABASE {name} CHARACTER SET utf8mb4"))
    eng = create_engine(_mysql_admin_url(name), pool_pre_ping=True)
    d = Database(eng, "mysql", False, sessionmaker(eng, expire_on_commit=False))
    install_orm_guard(d.session_factory)
    init_db(d)
    try:
        yield d
    finally:
        eng.dispose()
        with admin.begin() as c:  # throwaway test schema only
            c.execute(text(f"DROP DATABASE {name}"))
        admin.dispose()


@pytest.fixture
def repo(db, tok):
    from memcomp.repository import Repository

    return Repository(db, tok)


@dataclass
class FakeLLM:
    """Scripted stand-in for Ollama. ``extract`` maps message text -> extraction dict."""

    extract: Callable[[str], dict] = lambda text: {"memories": []}
    answer: Callable[[list[dict]], str] = lambda msgs: "OK (fake answer)"
    model: str = "fake-llm"
    calls: list[dict] = field(default_factory=list)
    raw_queue: list[str] = field(default_factory=list)  # forces raw text for structured calls

    def chat(self, messages, *, schema=None, max_tokens=None) -> LLMResponse:
        self.calls.append({"messages": messages, "schema": schema})
        if schema is not None:
            if self.raw_queue:
                text = self.raw_queue.pop(0)
            else:
                text = json.dumps(self.extract(messages[-1]["content"]))
        else:
            text = self.answer(messages)
        return LLMResponse(text=text, model=self.model, prompt_tokens=None, completion_tokens=None,
                           prompt_tokens_local=0, latency_s=0.0)

    def model_digest(self):
        return "fake-digest"


@pytest.fixture
def fake_llm():
    return FakeLLM()


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder (unit tests only; not semantic)."""

    name = "fake-bow"
    revision = "test"
    dim = 256

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        import re
        import zlib

        import numpy as np

        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
