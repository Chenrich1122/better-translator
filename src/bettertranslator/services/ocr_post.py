"""Deterministic OCR post-processing with raw/corrected provenance.

Only mechanical, rule-based cleanups are applied: Unicode NFKC normalization,
whitespace cleanup, line-break dehyphenation and duplicate suppression. No
language model, dictionary or spell checker is consulted, so proper nouns,
formulas and code are left untouched beyond those mechanical rules.

Duplicate suppression keeps the first detection in reading order, because that
preserves the most complete provenance; suppressed line IDs are recorded in the
surviving record's ``corrections``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]

CorrectionKind = Literal[
    "unicode_normalization",
    "whitespace_cleanup",
    "dehyphenation",
    "duplicate_removal",
]

DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.6

DUPLICATE_IOU_THRESHOLD = 0.5
DUPLICATE_CONTAINMENT_THRESHOLD = 0.8
DUPLICATE_HORIZONTAL_OVERLAP_RATIO = 0.5
DUPLICATE_ADJACENT_GAP_RATIO = 0.5


class Correction(BaseModel):
    """One deterministic rewrite applied to an OCR line, with its reason."""

    kind: CorrectionKind
    original: str
    replacement: str
    reason: str


class OcrTextRecord(BaseModel):
    """One OCR line with both raw and corrected text.

    ``raw_text`` is never modified. ``corrected_text``, ``corrections``,
    ``low_confidence`` and ``source_line_ids`` are (re)derived by
    :func:`postprocess_ocr_lines`; any incoming values for those fields are
    ignored so the result depends only on the raw input.
    """

    page: int = Field(ge=0)
    line_id: int | str
    bbox: BBox | None = None
    raw_text: str
    corrected_text: str = ""
    confidence: float | None = Field(default=None, ge=0, le=1)
    low_confidence: bool = False
    corrections: list[Correction] = Field(default_factory=list)
    source_line_ids: list[int | str] = Field(default_factory=list)


def _clean_whitespace(text: str) -> str:
    return " ".join(text.split())


def _normalize_record(record: OcrTextRecord) -> OcrTextRecord:
    """Apply NFKC normalization and whitespace cleanup to one line."""

    current = record.raw_text
    corrections: list[Correction] = []

    normalized = unicodedata.normalize("NFKC", current)
    if normalized != current:
        corrections.append(
            Correction(
                kind="unicode_normalization",
                original=current,
                replacement=normalized,
                reason="apply Unicode NFKC normalization",
            )
        )
        current = normalized

    cleaned = _clean_whitespace(current)
    if cleaned != current:
        corrections.append(
            Correction(
                kind="whitespace_cleanup",
                original=current,
                replacement=cleaned,
                reason="collapse whitespace runs and strip line edges",
            )
        )

    return record.model_copy(
        update={
            "raw_text": record.raw_text,
            "corrected_text": cleaned,
            "low_confidence": False,
            "corrections": corrections,
            "source_line_ids": [record.line_id],
        }
    )


def _should_dehyphenate(left: OcrTextRecord, right: OcrTextRecord) -> bool:
    if left.page != right.page:
        return False
    left_text = left.corrected_text.rstrip()
    if len(left_text) < 2 or not left_text.endswith("-"):
        return False
    # Only join when the hyphen is attached to a word, not a spaced minus sign
    # such as "x = y -" at the end of a formula/code line.
    if not left_text[-2].isalpha():
        return False
    right_text = right.corrected_text.lstrip()
    if not right_text:
        return False
    return right_text[0].islower()


def _union_bbox(first: BBox | None, second: BBox | None) -> BBox | None:
    if first is None:
        return second
    if second is None:
        return first
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _min_confidence(
    first: float | None,
    second: float | None,
) -> float | None:
    values = [value for value in (first, second) if value is not None]
    return min(values) if values else None


def _merge_dehyphenation(left: OcrTextRecord, right: OcrTextRecord) -> OcrTextRecord:
    joined = left.corrected_text.rstrip()[:-1] + right.corrected_text.lstrip()
    correction = Correction(
        kind="dehyphenation",
        original=f"{left.corrected_text}\n{right.corrected_text}",
        replacement=joined,
        reason=(
            f"remove line-break hyphen between source lines {left.line_id} and {right.line_id}"
        ),
    )
    return left.model_copy(
        update={
            "raw_text": f"{left.raw_text}\n{right.raw_text}",
            "corrected_text": joined,
            "bbox": _union_bbox(left.bbox, right.bbox),
            "confidence": _min_confidence(left.confidence, right.confidence),
            "corrections": [*left.corrections, *right.corrections, correction],
            "source_line_ids": [*left.source_line_ids, *right.source_line_ids],
        }
    )


def _dedup_key(text: str) -> str:
    return _clean_whitespace(unicodedata.normalize("NFKC", text)).casefold()


def _boxes_are_duplicate(first: BBox, second: BBox) -> bool:
    """True when two boxes overlap or are vertically adjacent (same line)."""

    width_first = max(first[2] - first[0], 0.0)
    height_first = max(first[3] - first[1], 0.0)
    width_second = max(second[2] - second[0], 0.0)
    height_second = max(second[3] - second[1], 0.0)
    if width_first <= 0 or height_first <= 0 or width_second <= 0 or height_second <= 0:
        return False

    overlap_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    overlap_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = overlap_width * overlap_height
    area_first = width_first * height_first
    area_second = width_second * height_second
    union = area_first + area_second - intersection
    min_area = min(area_first, area_second)

    if union > 0 and intersection / union >= DUPLICATE_IOU_THRESHOLD:
        return True
    if min_area > 0 and intersection / min_area >= DUPLICATE_CONTAINMENT_THRESHOLD:
        return True

    # A second OCR pass may place the same line just above/below the first one
    # with no pixel overlap. Require significant horizontal overlap so
    # side-by-side repeated text (for example two columns) is preserved.
    min_width = min(width_first, width_second)
    if overlap_width > 0 and overlap_width / min_width >= DUPLICATE_HORIZONTAL_OVERLAP_RATIO:
        vertical_gap = max(first[1], second[1]) - min(first[3], second[3])
        min_height = min(height_first, height_second)
        if 0 <= vertical_gap <= min_height * DUPLICATE_ADJACENT_GAP_RATIO:
            return True

    return False


def _suppress_duplicates(records: list[OcrTextRecord]) -> list[OcrTextRecord]:
    kept: list[OcrTextRecord] = []
    kept_keys: list[str] = []
    for record in records:
        key = _dedup_key(record.corrected_text)
        duplicate_index: int | None = None
        if key and record.bbox is not None:
            for index, kept_record in enumerate(kept):
                if kept_keys[index] != key or kept_record.page != record.page:
                    continue
                if kept_record.bbox is not None and _boxes_are_duplicate(
                    kept_record.bbox, record.bbox
                ):
                    duplicate_index = index
                    break
        if duplicate_index is None:
            kept.append(record)
            kept_keys.append(key)
            continue

        survivor = kept[duplicate_index]
        note = Correction(
            kind="duplicate_removal",
            original=record.raw_text,
            replacement=survivor.corrected_text,
            reason=(
                f"duplicate line {record.line_id} at bbox {record.bbox} "
                f"suppressed in favor of line {survivor.line_id}"
            ),
        )
        kept[duplicate_index] = survivor.model_copy(
            update={"corrections": [*survivor.corrections, note]}
        )
    return kept


def postprocess_ocr_lines(
    records: Sequence[OcrTextRecord],
    *,
    low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
) -> list[OcrTextRecord]:
    """Clean OCR lines deterministically and keep raw/corrected provenance.

    Rules, in order: NFKC normalization, whitespace collapse/strip, join
    hyphenated line breaks (only when the next line starts lowercase), then
    suppress duplicate lines with the same normalized text and overlapping or
    vertically adjacent bboxes. Identical text in distant page regions is left
    alone.

    ``low_confidence_threshold`` flags records whose confidence is below the
    threshold. No model calls or dictionary lookups are made. Incoming
    ``corrected_text``/``corrections`` values are ignored and re-derived from
    ``raw_text`` so repeated calls are deterministic.
    """

    if not 0.0 <= low_confidence_threshold <= 1.0:
        raise ValueError("low_confidence_threshold must be between 0 and 1")

    normalized = [_normalize_record(record) for record in records]

    merged: list[OcrTextRecord] = []
    for record in normalized:
        if merged and _should_dehyphenate(merged[-1], record):
            merged[-1] = _merge_dehyphenation(merged[-1], record)
        else:
            merged.append(record)

    deduped = _suppress_duplicates(merged)
    return [
        record.model_copy(
            update={
                "low_confidence": (
                    record.confidence is not None and record.confidence < low_confidence_threshold
                )
            }
        )
        for record in deduped
    ]
