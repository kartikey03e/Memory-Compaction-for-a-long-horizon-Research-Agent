"""Versioned prompt registry. A prompt's id is ``<name>@<version>#<sha8>`` so that
any edit to a prompt file changes its recorded identity."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:8]

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}#{self.sha}"


@cache
def load_prompt(name: str, version: str = "v1") -> Prompt:
    path = _DIR / f"{name}_{version}.txt"
    return Prompt(name, version, path.read_text(encoding="utf-8").strip())


EXTRACTION = ("extraction", "v2")  # v2: atomic claims (default since P5); v1 kept for reproduction
ANSWER = ("answer", "v2")
