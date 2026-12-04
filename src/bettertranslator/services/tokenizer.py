from __future__ import annotations

import re

_WORD_CHAR = r"(?:[^\W\d]|\d(?!\d*(?:[.,]\d|%)))"
_WORD = (
    r"(?:[^\W\d_]{1,3}\.){2,}"
    r"|\d+(?:[.,]\d+)*%?"
    rf"|{_WORD_CHAR}+(?:[’'\-]{_WORD_CHAR}+)*"
)
_PART_RE = re.compile(_WORD + r"|[^\s\w]+", re.UNICODE)
_WORD_RE = re.compile(_WORD, re.UNICODE)
_OPENING = set("\"'“‘«([{<")


def tokenize_line(text: str) -> list[str]:
    parts = _PART_RE.findall(text)
    tokens: list[str] = []
    pending_prefix = ""
    for part in parts:
        if _WORD_RE.fullmatch(part):
            tokens.append(pending_prefix + part)
            pending_prefix = ""
        elif set(part) <= _OPENING:
            pending_prefix += part
        elif tokens:
            tokens[-1] += part
        else:
            pending_prefix += part
    if pending_prefix:
        if tokens:
            tokens[-1] += pending_prefix
        else:
            return []
    return tokens
