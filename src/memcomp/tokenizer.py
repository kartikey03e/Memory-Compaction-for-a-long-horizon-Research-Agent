"""The single token counter used by every memory method.

Uses the real Qwen2.5 BPE (``tokenizer.json`` from the HF hub, cached locally) —
not tiktoken. ``render_member_for_storage`` is the canonical serialisation of a
stored memory: everything a method retains (type, validity, origin, content,
provenance pointers, relationship descriptions) is rendered as text and counted,
so structured/graph methods get no uncounted storage.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer

from memcomp.config import get_settings
from memcomp.logging_setup import get_logger

log = get_logger("tokenizer")
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class TokenizerUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class TokenizerInfo:
    name: str
    revision: str | None  # HF snapshot commit hash actually loaded
    vocab_size: int
    path: str


class QwenTokenizer:
    """Thin wrapper over ``tokenizers.Tokenizer``. Thread-safe for encoding."""

    def __init__(self, name: str, revision: str | None = None):
        from huggingface_hub import hf_hub_download

        try:  # offline first: reproducible and fast
            path = hf_hub_download(name, "tokenizer.json", revision=revision, local_files_only=True)
        except Exception:  # noqa: BLE001
            try:
                path = hf_hub_download(name, "tokenizer.json", revision=revision)
            except Exception as e:  # noqa: BLE001
                raise TokenizerUnavailableError(f"Cannot load tokenizer {name}@{revision}: {e}") from e
        self._tok = Tokenizer.from_file(path)
        snap = Path(path).parent.name  # .../snapshots/<commit>/tokenizer.json
        self.info = TokenizerInfo(name, snap if len(snap) == 40 else revision, self._tok.get_vocab_size(), path)
        if revision and self.info.revision != revision:
            raise TokenizerUnavailableError(f"Requested revision {revision}, loaded {self.info.revision}")
        log.info("Loaded tokenizer %s@%s (vocab=%d)", name, self.info.revision, self.info.vocab_size)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids if text else []

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=True)

    def count(self, text: str) -> int:
        """Number of Qwen tokens in ``text`` (no special tokens)."""
        return len(self.encode(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Prefix of ``text`` that fits in ``max_tokens``; cut on a token boundary."""
        if max_tokens <= 0:
            return ""
        enc = self._tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= max_tokens:
            return text
        end = enc.offsets[max_tokens - 1][1]
        return text[:end]

    def count_chat(self, messages: Iterable[dict[str, str]]) -> int:
        """Tokens of a chat prompt rendered with Qwen's ChatML template.

        ``<|im_start|>{role}\\n{content}<|im_end|>\\n`` per message plus the
        assistant generation prefix. Matches Ollama's qwen2.5 template for plain
        (tool-free) chats; verified against Ollama in the integration tests.
        Like that template, a default system message is injected when none is given.
        """
        messages = list(messages)
        if not messages or messages[0]["role"] != "system":
            messages = [{"role": "system", "content": QWEN_DEFAULT_SYSTEM}, *messages]
        rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        rendered += "<|im_start|>assistant\n"
        return len(self._tok.encode(rendered, add_special_tokens=False).ids)


_lock = threading.Lock()
_instance: QwenTokenizer | None = None


def get_tokenizer() -> QwenTokenizer:
    """Process-wide tokenizer configured by ``TOKENIZER_NAME`` / ``TOKENIZER_REVISION``."""
    global _instance
    with _lock:
        if _instance is None:
            s = get_settings()
            _instance = QwenTokenizer(s.tokenizer_name, s.tokenizer_revision)
        return _instance


# ---------------------------------------------------------------------------
# Canonical storage serialisation (shared by all methods M-I .. M-IV)
# ---------------------------------------------------------------------------
def render_member_for_storage(
    *,
    memory_id: str,
    type: str,
    validity: str,
    origin: str,
    content: str,
    evidence_refs: Sequence[str] = (),
    links: Sequence[tuple[str, str]] = (),
) -> str:
    """Text form of one retained memory; its token count is its storage cost.

    ``links`` are ``(REL, dst_memory_id)`` pairs owned by this memory (outgoing).
    Methods that do not keep a field simply pass an empty value — and pay nothing for it.
    """
    lines = [f"[{memory_id}|{type}|{validity}|{origin}] {content}"]
    if evidence_refs:
        lines.append("  src: " + ",".join(evidence_refs))
    for rel, dst in links:
        lines.append(f"  {rel}->{dst}")
    return "\n".join(lines)
