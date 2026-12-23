"""Logging setup with secret scrubbing.

Configures root logging and installs a filter that redacts API-key-like tokens
from log records so credentials never reach logs.
"""

import logging
import os
import re

_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{8,})"),
    re.compile(r"((?i:api[_-]?key|authorization|bearer|password|token)[\"'\s:=]+)([^\s\"',;]+)"),
]


def _scrub(text: str) -> str:
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 2:
            text = pat.sub(lambda m: f"{m.group(1)}***", text)
        else:
            text = pat.sub("***", text)
    return text


class SecretScrubFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = _scrub(record.msg)
            if record.args:
                record.args = tuple(
                    _scrub(a) if isinstance(a, str) else a for a in record.args
                )
        except Exception:  # noqa: BLE001 - never let logging break the app
            pass
        return True


def configure_logging(level: str | None = None) -> None:
    level = level or os.environ.get("LOG_LEVEL", "INFO")
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    handler.addFilter(SecretScrubFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
