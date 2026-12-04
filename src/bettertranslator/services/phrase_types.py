"""Data models shared by the phrase-segmentation pipeline.

These types are the canonical contract between the analyzer (spaCy or
fallback), the MWE matcher, the scorer/segmenter and the translation service.
Offsets are Python code-point indices into the raw line text, so
``text[token.start:token.end] == token.text`` for every token and
``text[chunk.start:chunk.end] == chunk.text`` for every chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EngineName = Literal["spacy", "fallback"]
MweLevel = Literal["hard", "strong", "soft"]

__all__ = [
    "CoreSegmentation",
    "EngineName",
    "LineAnalysis",
    "MweLevel",
    "PhraseChunk",
    "PhraseInput",
    "SegToken",
    "SegmentationKey",
    "SegmentedLine",
]


@dataclass(frozen=True)
class SegToken:
    text: str
    start: int  # Python code points, raw source
    end: int
    lemma: str
    pos: str
    tag: str
    dep: str | None
    head: int | None  # index into the same tuple
    is_punct: bool


@dataclass(frozen=True)
class LineAnalysis:
    tokens: tuple[SegToken, ...]
    engine: EngineName
    model_version: str


@dataclass(frozen=True)
class PhraseChunk:
    text: str  # raw[start:end]
    start: int
    end: int
    token_start: int
    token_end: int  # exclusive
    mwe_level: MweLevel | None = None
    gloss_optional: bool = False


@dataclass(frozen=True)
class PhraseInput:
    i: int
    text: str
    start: int
    end: int
    token_start: int
    token_end: int
    gloss_optional: bool = False


@dataclass(frozen=True)
class CoreSegmentation:
    text: str
    tokens: tuple[SegToken, ...]
    chunks: tuple[PhraseChunk, ...]
    hard_mwe_spans: tuple[tuple[int, int], ...]
    engine: EngineName
    segmentation_version: str
    dictionary_version: str
    scoring_version: str
    model_version: str


@dataclass(frozen=True)
class SegmentedLine:
    line_id: int
    text: str
    tokens: tuple[SegToken, ...]
    chunks: tuple[PhraseChunk, ...]
    hard_mwe_spans: tuple[tuple[int, int], ...]
    engine: EngineName
    segmentation_version: str
    dictionary_version: str
    scoring_version: str
    model_version: str


@dataclass(frozen=True)
class SegmentationKey:
    segmentation_version: str
    dictionary_version: str
    scoring_version: str
    model_version: str
    engine: EngineName
