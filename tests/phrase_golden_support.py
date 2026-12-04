"""Shared helpers for the frozen phrase-segmentation golden suite.

Both engine-specific test modules load the same reviewed corpus and use the
same metric definitions; only the segmenter fixture and engine thresholds
differ.  No threshold is derived from the holdout split for tuning except the
documented fallback margin recorded here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.phrase_metrics import GoldenCase, _chunk_offsets, boundary_f1, exact_match, mwe_preserved

GOLDEN_PATH = Path(__file__).parent / "data" / "phrase_golden.jsonl"
APPROVED_HASH_PATH = Path(__file__).parent / "data" / "phrase_golden.sha256"

# User-approved baseline gates (2026-12-03): the initial 0.90/0.65 spaCy
# targets were not met, so both engines use the measured-baseline thresholds
# below. Hard MWE preservation and coverage/order/offset/determinism remain
# 100% hard gates in the golden test modules.
THRESHOLDS: dict[str, dict[str, float | None]] = {
    "spacy": {"boundary_f1": 0.82, "exact_match": 0.30},
    "fallback": {"boundary_f1": 0.82, "exact_match": 0.30},
}


def assert_coverage_order_offsets(case: GoldenCase, chunks: list[Any]) -> None:
    """Require exact coverage, order, and offsets for predicted chunks."""

    assert chunks, f"{case.id}: no chunks"
    texts = [chunk.text for chunk in chunks]
    assert all(texts), f"{case.id}: empty chunk"
    offsets = _chunk_offsets(case.text, texts)
    assert offsets == [(chunk.start, chunk.end) for chunk in chunks], case.id
    cursor = 0
    for chunk in chunks:
        assert chunk.start >= cursor, f"{case.id}: overlapping chunk"
        assert not case.text[cursor : chunk.start].strip(), f"{case.id}: non-whitespace gap"
        cursor = chunk.end
    assert not case.text[cursor:].strip(), f"{case.id}: non-whitespace tail"


@dataclass(frozen=True)
class CaseScore:
    id: str
    split: str
    primary_tag: str
    boundary_f1: float
    exact_match: bool
    mwe_preserved: bool | None


def score_cases(segmenter: Any, cases: list[GoldenCase]) -> list[CaseScore]:
    """Score each case with its predicted chunk strings."""

    scores: list[CaseScore] = []
    for case in cases:
        predicted = [chunk.text for chunk in segmenter.segment_line(case.text).chunks]
        scores.append(
            CaseScore(
                id=case.id,
                split=case.split,
                primary_tag=case.primary_tag,
                boundary_f1=boundary_f1(case.text, predicted, case.accepted),
                exact_match=exact_match(predicted, case.accepted),
                mwe_preserved=(
                    mwe_preserved(case.text, predicted, case.hard_mwes) if case.hard_mwes else None
                ),
            )
        )
    return scores


def summarise(scores: list[CaseScore]) -> dict[str, float | int | None]:
    """Macro-average F1/EM and report MWE preservation over cases with gold spans."""

    mwe_scores = [score.mwe_preserved for score in scores if score.mwe_preserved is not None]
    return {
        "count": len(scores),
        "boundary_f1": sum(score.boundary_f1 for score in scores) / len(scores),
        "exact_match": sum(score.exact_match for score in scores) / len(scores),
        "mwe_preserved": (
            sum(bool(value) for value in mwe_scores) / len(mwe_scores) if mwe_scores else None
        ),
        "mwe_cases": len(mwe_scores),
    }


def holdout_per_tag(scores: list[CaseScore]) -> dict[str, dict[str, float | int]]:
    """Per-primary-tag holdout report (report-only; no per-tag gate)."""

    grouped: dict[str, list[CaseScore]] = defaultdict(list)
    for score in scores:
        if score.split == "holdout":
            grouped[score.primary_tag].append(score)
    report: dict[str, dict[str, float | int]] = {}
    for tag, tag_scores in sorted(grouped.items()):
        report[tag] = {
            "count": len(tag_scores),
            "boundary_f1": sum(score.boundary_f1 for score in tag_scores) / len(tag_scores),
            "exact_match": sum(score.exact_match for score in tag_scores) / len(tag_scores),
        }
    return report
