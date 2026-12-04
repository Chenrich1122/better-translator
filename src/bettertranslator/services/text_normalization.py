from __future__ import annotations

import re
import unicodedata

_NON_WORD_RE = re.compile(r"[^\w]+")


def normalize_text(text: str) -> str:
    """Normalize text for tolerant comparison (case/punctuation/width-insensitive)."""
    return _NON_WORD_RE.sub("", unicodedata.normalize("NFC", text).lower())
