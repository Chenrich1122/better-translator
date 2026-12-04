from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.phrase_metrics import (
    FixedWindowSegmenter,
    GoldenCase,
    _chunk_offsets,
    boundary_f1,
    exact_match,
    isolated_function_word_ratio,
    length_distribution,
    load_cases,
    mwe_preserved,
)

CORPUS_PATH = Path(__file__).parent / "data" / "phrase_candidates.jsonl"

EXPECTED_OVERALL = {
    "count": 160,
    "boundary_f1": 0.3156658420108336,
    "exact_match": 0.0,
    "mwe_preserved": 0.7142857142857143,
    "mwe_cases": 35,
    "isolated_function_word_ratio": 0.0,
    "length_distribution": {"0": 40, "1": 33, "2_5": 392, "6_plus": 0, "total": 465},
}

EXPECTED_BY_SPLIT = {
    "dev": {
        "count": 120,
        "boundary_f1": 0.32159747418789775,
        "exact_match": 0.0,
        "mwe_preserved": 0.7037037037037037,
        "mwe_cases": 27,
        "isolated_function_word_ratio": 0.0,
        "length_distribution": {"0": 30, "1": 23, "2_5": 297, "6_plus": 0, "total": 350},
    },
    "holdout": {
        "count": 40,
        "boundary_f1": 0.29787094547964116,
        "exact_match": 0.0,
        "mwe_preserved": 0.75,
        "mwe_cases": 8,
        "isolated_function_word_ratio": 0.0,
        "length_distribution": {"0": 10, "1": 10, "2_5": 95, "6_plus": 0, "total": 115},
    },
}


@pytest.fixture(scope="module")
def cases() -> list[GoldenCase]:
    return load_cases(CORPUS_PATH)


def summarise(cases: list[GoldenCase], segmenter: FixedWindowSegmenter) -> dict[str, Any]:
    f1_scores: list[float] = []
    exact_matches = 0
    mwe_total = 0
    mwe_kept = 0
    chunks: list[str] = []
    for case in cases:
        predicted = segmenter.segment(case.text)
        f1_scores.append(boundary_f1(case.text, predicted, case.accepted))
        exact_matches += int(exact_match(predicted, case.accepted))
        if case.hard_mwes:
            mwe_total += 1
            mwe_kept += int(mwe_preserved(case.text, predicted, case.hard_mwes))
        chunks.extend(predicted)
    return {
        "count": len(cases),
        "boundary_f1": sum(f1_scores) / len(f1_scores),
        "exact_match": exact_matches / len(cases),
        "mwe_preserved": mwe_kept / mwe_total,
        "mwe_cases": mwe_total,
        "isolated_function_word_ratio": sum(
            isolated_function_word_ratio([chunk]) for chunk in chunks
        )
        / len(chunks),
        "length_distribution": length_distribution(chunks),
    }


def _assert_exact_whitespace_coverage(text: str, chunks: list[str]) -> None:
    assert all(chunk for chunk in chunks)
    offsets = _chunk_offsets(text, chunks)
    cursor = 0
    for (start, end), chunk in zip(offsets, chunks, strict=True):
        assert not text[cursor:start].strip()
        assert text[start:end] == chunk
        cursor = end
    assert not text[cursor:].strip()


def test_fixed_window_splits_every_four_tokens() -> None:
    segmenter = FixedWindowSegmenter()
    assert segmenter.segment("") == []
    assert segmenter.segment("   ") == []
    assert segmenter.segment("one two three four five six seven eight nine") == [
        "one two three four",
        "five six seven eight",
        "nine",
    ]
    assert segmenter.segment("Hello, world! It's 3.14.") == ["Hello, world!", "It's 3.14."]
    assert FixedWindowSegmenter(window=2).segment("one two three") == ["one two", "three"]
    with pytest.raises(ValueError):
        FixedWindowSegmenter(window=0)


def test_fixed_window_covers_every_candidate_text_exactly(cases: list[GoldenCase]) -> None:
    segmenter = FixedWindowSegmenter()
    for case in cases:
        _assert_exact_whitespace_coverage(case.text, segmenter.segment(case.text))


def test_baseline_metrics_are_deterministic_and_match_recorded_values(
    cases: list[GoldenCase],
) -> None:
    summary = summarise(cases, FixedWindowSegmenter())
    assert summary == summarise(cases, FixedWindowSegmenter())
    assert summary["count"] == EXPECTED_OVERALL["count"]
    assert summary["boundary_f1"] == pytest.approx(EXPECTED_OVERALL["boundary_f1"])
    assert summary["exact_match"] == pytest.approx(EXPECTED_OVERALL["exact_match"])
    assert summary["mwe_preserved"] == pytest.approx(EXPECTED_OVERALL["mwe_preserved"])
    assert summary["mwe_cases"] == EXPECTED_OVERALL["mwe_cases"]
    assert summary["isolated_function_word_ratio"] == pytest.approx(
        EXPECTED_OVERALL["isolated_function_word_ratio"]
    )
    assert summary["length_distribution"] == EXPECTED_OVERALL["length_distribution"]
    # Sanity floor, not a quality target.
    assert summary["boundary_f1"] < 0.5
    assert summary["exact_match"] < 0.5


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_baseline_split_metrics_match_recorded_values(cases: list[GoldenCase], split: str) -> None:
    subset = [case for case in cases if case.split == split]
    summary = summarise(subset, FixedWindowSegmenter())
    expected = EXPECTED_BY_SPLIT[split]
    assert summary["count"] == expected["count"]
    assert summary["boundary_f1"] == pytest.approx(expected["boundary_f1"])
    assert summary["exact_match"] == pytest.approx(expected["exact_match"])
    assert summary["mwe_preserved"] == pytest.approx(expected["mwe_preserved"])
    assert summary["mwe_cases"] == expected["mwe_cases"]
    assert summary["isolated_function_word_ratio"] == pytest.approx(
        expected["isolated_function_word_ratio"]
    )
    assert summary["length_distribution"] == expected["length_distribution"]
