"""Atomicity probe for extraction prompts (real Qwen). Probe messages are deliberately unrelated to
any benchmark content so prompt choices are not tuned on evaluation data.

Usage: .venv/bin/python scripts/extraction_probe.py v1 v2
"""
import re
import sys
from datetime import datetime

from memcomp.extraction import MemoryExtractor
from memcomp.llm import OllamaClient
from memcomp.methods.m4_engine import numbers
from memcomp.prompts import load_prompt
from memcomp.schemas import EpisodeRecord

PROBES = [
    # (message, [(old_value, new_value)] changes that must split into historical old + current new)
    ("For the speech model we used Conformer-M, AdamW, peak lr 0.002, 300k steps and SpecAugment.", []),
    ("We changed the warmup from 10k to 25k steps after the loss spiked.", [("10", "25")]),
    ("The graph benchmark: GAT on ogbn-arxiv, 3 layers, hidden size 256, accuracy 71.9%.", []),
    ("I moved to Lisbon in March, my sister lives in Porto, and I prefer window seats on flights.", []),
    ("Weight decay went from 0.01 to 0.1, and validation loss dropped to 1.83.", [("0.01", "0.1")]),
    ("Remember: the deadline is 14 May, the venue is NeurIPS, and reviewers asked for an ablation on depth.", []),
]


def main(versions: list[str]) -> None:
    llm = OllamaClient()
    for v in versions:
        ex = MemoryExtractor(llm, load_prompt("extraction", v))
        n = compound = verified = 0
        change_ok = change_total = 0
        for i, (msg, changes) in enumerate(PROBES):
            ep = EpisodeRecord(episode_id=f"ep_{i}", session_id="s", scope_id="p", turn_idx=0, role="user",
                               content=msg, content_hash="h", token_count=1, source_id=None,
                               created_at=datetime(2026, 1, 1))
            mems = ex.extract(ep).memories
            n += len(mems)
            compound += sum(len(numbers(m.content)) >= 2 or m.content.count(",") >= 2 for m in mems)
            verified += sum(m.evidence.match != "none" for m in mems)
            for old, new in changes:
                change_total += 1
                hist = [m for m in mems if m.asserted_validity.value == "historical"
                        and re.search(rf"(?<![\d.]){re.escape(old)}(?![\d.])", m.content)
                        and not re.search(rf"(?<![\d.]){re.escape(new)}(?![\d.])", m.content)]
                cur = [m for m in mems if m.asserted_validity.value == "current"
                       and re.search(rf"(?<![\d.]){re.escape(new)}(?![\d.])", m.content)]
                change_ok += bool(hist and cur)
        print(f"{v} ({load_prompt('extraction', v).id}): claims={n} compound={compound} ({compound / max(n, 1):.0%}) "
              f"verified_quotes={verified / max(n, 1):.0%} changes_split={change_ok}/{change_total}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1", "v2"])
