"""Centralised logging. Call ``configure_logging()`` once at program start."""
from __future__ import annotations

import json
import logging
import sys

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str | None = None, fmt: str | None = None, force: bool = False) -> None:
    """Configure the ``memcomp`` logger hierarchy (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    from memcomp.config import get_settings

    s = get_settings()
    root = logging.getLogger("memcomp")
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    if (fmt or s.log_format) == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel((level or s.log_level).upper())
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``memcomp`` logger."""
    return logging.getLogger(name if name.startswith("memcomp") else f"memcomp.{name}")
