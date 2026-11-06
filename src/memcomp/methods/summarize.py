"""LLM summarisation with deterministic guard rails.

* Input is chunked so prompt + output always fit ``LLM_NUM_CTX`` (rolling over chunks).
* Output length is enforced by code: if the model exceeds ``target_tokens`` the
  text is cut on a token boundary and the summary is marked ``truncated``.
* Every summary is persisted write-once with its sources (episodes / memories /
  child summaries) and a ``cache_key`` over (prompt id, model, target, prior, inputs),
  so identical requests reuse the stored summary instead of calling the LLM again.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from memcomp.logging_setup import get_logger
from memcomp.prompts import Prompt
from memcomp.repository import sha256
from memcomp.schemas import SummaryRecord

log = get_logger("summarize")

WORDS_PER_TOKEN = 0.7  # rough English ratio used only to phrase the instruction
CHAT_SLACK = 48  # tokens reserved for template/rounding


@dataclass(frozen=True)
class SummaryInput:
    source_kind: str  # episode | memory | summary
    ref: str
    text: str


def max_summary_target(num_ctx: int, min_input: int = 512) -> int:
    """Largest target such that prior summary + some input + output fit in ``num_ctx``."""
    return max((num_ctx - 600 - min_input) // 2, 64)


class Summarizer:
    def __init__(self, ctx):  # MethodContext (import cycle avoided)
        self.ctx = ctx
        self.calls = 0  # LLM calls made (cache hits excluded)
        self.cache_hits = 0

    def summarize(self, *, scope_id: str, kind: str, level: int, prompt: Prompt, target_tokens: int,
                  inputs: Sequence[SummaryInput], prior: SummaryRecord | None = None,
                  session_id: str | None = None) -> SummaryRecord | None:
        tok, s = self.ctx.tok, self.ctx.settings
        llm = self.ctx.require_llm()
        cap = max_summary_target(s.llm_num_ctx)
        if target_tokens > cap:
            raise ValueError(f"summary target {target_tokens} > {cap} allowed by LLM_NUM_CTX={s.llm_num_ctx}")
        system = prompt.text.format(max_words=max(int(target_tokens * WORDS_PER_TOKEN), 10))
        max_out = target_tokens + max(32, target_tokens // 8)
        queue = list(inputs)
        while queue:
            prior_text = prior.content if prior else "(none yet)"
            fixed = tok.count_chat([{"role": "system", "content": system},
                                    {"role": "user", "content": f"CURRENT SUMMARY:\n{prior_text}\n\nNEW MATERIAL:\n"}])
            avail = s.llm_num_ctx - fixed - max_out - CHAT_SLACK
            if avail < 64:
                raise ValueError("no room for input; raise LLM_NUM_CTX or lower the summary target")
            chunk: list[SummaryInput] = []
            cut_refs: list[str] = []
            used = 0
            while queue:
                item = queue[0]
                n = tok.count(item.text) + 1
                if used + n <= avail:
                    chunk.append(queue.pop(0))
                    used += n
                elif not chunk:  # single oversized input: cut it, record that we did
                    queue.pop(0)
                    chunk.append(SummaryInput(item.source_kind, item.ref, tok.truncate(item.text, avail - 1)))
                    cut_refs.append(item.ref)
                    break
                else:
                    break
            key = sha256(json.dumps([prompt.id, llm.model, target_tokens, kind,
                                     prior.summary_id if prior else None,
                                     [(c.source_kind, c.ref) for c in chunk], cut_refs]))
            cached = self.ctx.repo.find_summary(key)
            if cached is not None:
                self.cache_hits += 1
                prior = cached
                continue
            body = "\n".join(c.text for c in chunk)
            resp = llm.chat([{"role": "system", "content": system},
                             {"role": "user", "content": f"CURRENT SUMMARY:\n{prior_text}\n\nNEW MATERIAL:\n{body}"}],
                            max_tokens=max_out)
            self.calls += 1
            text = resp.text.strip()
            truncated = tok.count(text) > target_tokens
            if truncated:
                text = tok.truncate(text, target_tokens)
            sources = [(c.source_kind, c.ref) for c in chunk] + ([("summary", prior.summary_id)] if prior else [])
            prior = self.ctx.repo.save_summary(
                scope_id=scope_id, kind=kind, level=level, content=text, target_tokens=target_tokens,
                truncated=truncated, prompt_version=prompt.id, llm_model=llm.model, cache_key=key,
                sources=sources, session_id=session_id,
                meta={"cut_inputs": cut_refs} if cut_refs else None)
            log.info("%s summary %s: %d tokens (target %d%s)", kind, prior.summary_id, prior.token_count,
                     target_tokens, ", truncated" if truncated else "")
        return prior
