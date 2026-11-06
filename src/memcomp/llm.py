"""Local LLM client (Ollama native ``/api/chat``).

Why the native endpoint rather than ``/v1`` (OpenAI-compatible): it lets us set
``num_ctx`` (Ollama otherwise silently truncates long prompts to its default
context) and pass a JSON Schema as ``format`` for constrained structured output.
The ``LLMClient`` protocol keeps callers independent of the transport.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from memcomp.config import Settings, get_settings
from memcomp.logging_setup import get_logger
from memcomp.tokenizer import QwenTokenizer, get_tokenizer

log = get_logger("llm")
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMUnavailableError(LLMError):
    pass


class ContextOverflowError(LLMError):
    pass


class StructuredOutputError(LLMError):
    def __init__(self, msg: str, raw: list[str]):
        super().__init__(msg)
        self.raw = raw


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None  # as reported by Ollama
    completion_tokens: int | None
    prompt_tokens_local: int  # counted with our tokenizer before sending
    latency_s: float
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]], *, schema: dict | None = None,
             max_tokens: int | None = None) -> LLMResponse: ...

    def model_digest(self) -> str | None: ...


class OllamaClient:
    """Deterministic-by-default (temperature 0, fixed seed) Ollama chat client."""

    def __init__(self, settings: Settings | None = None, tokenizer: QwenTokenizer | None = None,
                 transport: httpx.BaseTransport | None = None):
        self.s = settings or get_settings()
        self.model = self.s.llm_model
        self.tok = tokenizer or get_tokenizer()
        self._http = httpx.Client(base_url=self.s.ollama_base_url, timeout=self.s.llm_timeout_s,
                                  transport=transport)
        self._digest: str | None = None

    # -- health / reproducibility -------------------------------------------------
    def ping(self) -> dict[str, Any]:
        """Return Ollama version and whether the configured model is installed."""
        try:
            ver = self._http.get("/api/version", timeout=5).json().get("version")
            tags = self._http.get("/api/tags", timeout=5).json().get("models", [])
        except httpx.HTTPError as e:
            raise LLMUnavailableError(f"Ollama not reachable at {self.s.ollama_base_url}: {e}") from e
        m = next((t for t in tags if t.get("name") == self.model or t.get("model") == self.model), None)
        if m is None:
            raise LLMUnavailableError(f"Model {self.model!r} not installed in Ollama (ollama pull {self.model})")
        self._digest = m.get("digest")
        return {"ollama_version": ver, "model": self.model, "digest": self._digest,
                "quantization": m.get("details", {}).get("quantization_level"),
                "parameter_size": m.get("details", {}).get("parameter_size")}

    def model_digest(self) -> str | None:
        if self._digest is None:
            try:
                self.ping()
            except LLMUnavailableError:
                return None
        return self._digest

    # -- chat ------------------------------------------------------------------------
    def chat(self, messages: list[dict[str, str]], *, schema: dict | None = None,
             max_tokens: int | None = None) -> LLMResponse:
        max_out = max_tokens or self.s.llm_max_output_tokens
        n_prompt = self.tok.count_chat(messages)
        if n_prompt + max_out > self.s.llm_num_ctx:
            raise ContextOverflowError(
                f"Prompt {n_prompt} + max output {max_out} tokens exceeds num_ctx={self.s.llm_num_ctx}")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.s.llm_temperature, "seed": self.s.llm_seed,
                        "num_ctx": self.s.llm_num_ctx, "num_predict": max_out},
        }
        if schema is not None:
            body["format"] = schema
        last: Exception | None = None
        for attempt in range(self.s.llm_max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self._http.post("/api/chat", json=body)
                r.raise_for_status()
                data = r.json()
                return LLMResponse(
                    text=data["message"]["content"], model=data.get("model", self.model),
                    prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
                    prompt_tokens_local=n_prompt, latency_s=time.perf_counter() - t0, raw=data)
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last = e
                log.warning("Ollama call failed (attempt %d): %s", attempt + 1, e)
                time.sleep(min(2 ** attempt, 8))
        raise LLMUnavailableError(f"Ollama chat failed after retries: {last}") from last

    def close(self) -> None:
        self._http.close()


def chat_structured(client: LLMClient, messages: list[dict[str, str]], model_cls: type[T],
                    *, retries: int = 1, max_tokens: int | None = None) -> tuple[T, LLMResponse]:
    """Ask for JSON matching ``model_cls`` and validate it with Pydantic.

    On invalid output, the validation error is fed back once per retry. Never
    returns unvalidated data; raises ``StructuredOutputError`` with all raw outputs.
    """
    schema = model_cls.model_json_schema()
    raws: list[str] = []
    msgs = list(messages)
    for _ in range(retries + 1):
        resp = client.chat(msgs, schema=schema, max_tokens=max_tokens)
        raws.append(resp.text)
        try:
            return model_cls.model_validate(json.loads(resp.text)), resp
        except (json.JSONDecodeError, ValidationError) as e:
            err = str(e)[:1500]
            log.warning("Structured output invalid: %s", err.splitlines()[0])
            msgs = list(messages) + [
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": f"Your JSON was invalid:\n{err}\nReturn corrected JSON only."},
            ]
    raise StructuredOutputError(f"Model output failed {model_cls.__name__} validation", raws)
