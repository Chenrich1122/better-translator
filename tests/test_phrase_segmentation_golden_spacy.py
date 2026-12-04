"""Real-spaCy golden gate for the reviewed phrase-segmentation corpus.

Marked ``integration`` because it loads ``en_core_web_sm``; the default suite
excludes it.  Thresholds are the plan's initial spaCy target (holdout Boundary
F1 >= 0.90, EM >= 0.65).  Holdout is evaluation-only; no golden labels are
changed here.
"""

from __future__ import annotations

import pytest

from bettertranslator.services.phrase_analyzer import build_spacy_analyzer
from bettertranslator.services.phrase_segmentation import PhraseSegmenter
from tests.phrase_golden_support import (
    APPROVED_HASH_PATH,
    GOLDEN_PATH,
    THRESHOLDS,
    assert_coverage_order_offsets,
    holdout_per_tag,
    score_cases,
    summarise,
)
from tests.phrase_metrics import GoldenCase, corpus_sha256, load_cases, mwe_preserved

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def golden_cases() -> list[GoldenCase]:
    return load_cases(GOLDEN_PATH)


@pytest.fixture(scope="module")
def segmenter() -> PhraseSegmenter:
    phrase_segmenter = PhraseSegmenter(
        analyzer_loader=build_spacy_analyzer(),
        readiness_timeout=60.0,
    )
    phrase_segmenter.start_background()
    assert phrase_segmenter.wait_ready(60.0), "spaCy model failed to load"
    assert phrase_segmenter.engine == "spacy"
    yield phrase_segmenter
    phrase_segmenter.close()


@pytest.fixture(scope="module")
def engine() -> str:
    return "spacy"


def test_golden_is_reviewed_and_hashed(golden_cases: list[GoldenCase]) -> None:
    assert all(case.annotation_status == "reviewed" for case in golden_cases)
    assert all(case.reviewed_at is not None for case in golden_cases)
    approved_hash = APPROVED_HASH_PATH.read_text(encoding="utf-8").strip()
    assert corpus_sha256(GOLDEN_PATH) == approved_hash


def test_hard_mwe_preservation_uses_gold_spans(
    segmenter: PhraseSegmenter, golden_cases: list[GoldenCase]
) -> None:
    for case in golden_cases:
        predicted = [chunk.text for chunk in segmenter.segment_line(case.text).chunks]
        assert mwe_preserved(case.text, predicted, case.hard_mwes), case.id


def test_coverage_order_offsets_and_determinism(
    segmenter: PhraseSegmenter, golden_cases: list[GoldenCase]
) -> None:
    for case in golden_cases:
        first = segmenter.segment_line(case.text)
        assert_coverage_order_offsets(case, list(first.chunks))
        second = segmenter.segment_line(case.text)
        assert second.chunks == first.chunks, case.id
        segmenter.clear_caches()
        third = segmenter.segment_line(case.text)
        assert third.chunks == first.chunks, case.id
        assert_coverage_order_offsets(case, list(third.chunks))


def test_holdout_metrics(
    segmenter: PhraseSegmenter, golden_cases: list[GoldenCase], engine: str
) -> None:
    holdout = [case for case in golden_cases if case.split == "holdout"]
    summary = summarise(score_cases(segmenter, holdout))
    threshold_f1 = THRESHOLDS[engine]["boundary_f1"]
    if threshold_f1 is not None:
        assert summary["boundary_f1"] >= threshold_f1, (
            f"{engine}: holdout Boundary F1 {summary['boundary_f1']:.6f} < {threshold_f1}"
        )
    threshold_em = THRESHOLDS[engine]["exact_match"]
    if threshold_em is not None:
        assert summary["exact_match"] >= threshold_em, (
            f"{engine}: holdout EM {summary['exact_match']:.6f} < {threshold_em}"
        )


def test_holdout_per_tag_metrics_are_reported(
    segmenter: PhraseSegmenter, golden_cases: list[GoldenCase]
) -> None:
    report = holdout_per_tag(score_cases(segmenter, golden_cases))
    assert report
    for tag, metrics in report.items():
        assert 0.0 <= metrics["boundary_f1"] <= 1.0, tag
        assert 0.0 <= metrics["exact_match"] <= 1.0, tag
        print(
            f"{tag}: count={metrics['count']} "
            f"boundary_f1={metrics['boundary_f1']:.6f} "
            f"exact_match={metrics['exact_match']:.6f}"
        )
