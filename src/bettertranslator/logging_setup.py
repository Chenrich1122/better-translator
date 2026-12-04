from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from .config import log_dir

_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]+")


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _KEY_RE.sub("sk-***", str(record.msg))
        if isinstance(record.args, Mapping):
            record.args = {
                key: _KEY_RE.sub("sk-***", value) if isinstance(value, str) else value
                for key, value in record.args.items()
            }
        elif record.args:
            record.args = tuple(
                _KEY_RE.sub("sk-***", str(arg)) if isinstance(arg, str) else arg
                for arg in record.args
            )
        return True


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return _KEY_RE.sub("sk-***", super().format(record))


def _is_own_handler(handler: logging.Handler, path: Path) -> bool:
    return isinstance(handler, TimedRotatingFileHandler) and os.path.abspath(
        handler.baseFilename
    ) == os.path.abspath(str(path))


def setup_logging() -> None:
    path = log_dir() / "app.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if any(_is_own_handler(handler, path) for handler in root.handlers):
        return
    handler = TimedRotatingFileHandler(
        path,
        when="midnight",
        backupCount=7,
        encoding="utf-8",
    )
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    root.addHandler(handler)
