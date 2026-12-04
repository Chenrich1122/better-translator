from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tests.phrase_metrics import GoldenCase, _chunk_offsets, load_cases, mwe_preserved

CORPUS_PATH = Path(__file__).parent / "data" / "phrase_candidates.jsonl"

EXPECTED_PRIMARY_TAGS = {
    "mwe",
    "to_infinitive",
    "to_preposition",
    "copula_collocation",
    "used_to",
    "would_like",
    "do_support",
    "contractions",
    "hyphen_abbrev",
    "numbers_punct",
    "unicode_astral",
    "long_line",
}

EXPECTED_DOMAIN_TAGS = {
    "domain_cs_ai",
    "domain_data",
    "domain_medicine",
    "domain_engineering",
    "domain_business",
}


@pytest.fixture(scope="module")
def cases() -> list[GoldenCase]:
    return load_cases(CORPUS_PATH)


def test_corpus_size_and_unique_ids_and_texts(cases: list[GoldenCase]) -> None:
    assert 100 <= len(cases) <= 200
    assert len(cases) == 160

    ids = [case.id for case in cases]
    assert len(set(ids)) == len(ids), "duplicate case id"
    texts = [case.text for case in cases]
    assert len(set(texts)) == len(texts), "duplicate case text"
    assert all(case.id and case.text for case in cases)


def test_split_counts(cases: list[GoldenCase]) -> None:
    splits = Counter(case.split for case in cases)
    assert splits == {"dev": 120, "holdout": 40}
    assert set(splits) == {"dev", "holdout"}


def test_each_primary_tag_has_at_least_ten_dev_cases(cases: list[GoldenCase]) -> None:
    assert {case.primary_tag for case in cases} == EXPECTED_PRIMARY_TAGS
    dev_counts = Counter(case.primary_tag for case in cases if case.split == "dev")
    assert set(dev_counts) == EXPECTED_PRIMARY_TAGS
    for tag, count in dev_counts.items():
        assert count >= 10, f"primary tag {tag!r} has only {count} dev cases"


def test_accepted_chunks_are_exact_substrings_with_whitespace_gaps(
    cases: list[GoldenCase],
) -> None:
    for case in cases:
        assert case.accepted, f"{case.id}: accepted is empty"
        for sequence in case.accepted:
            assert sequence, f"{case.id}: accepted sequence is empty"
            assert all(chunk for chunk in sequence), f"{case.id}: accepted chunk is empty"
            offsets = _chunk_offsets(case.text, sequence)
            pieces: list[str] = []
            cursor = 0
            for (start, end), chunk in zip(offsets, sequence, strict=True):
                gap = case.text[cursor:start]
                assert not gap.strip(), f"{case.id}: non-whitespace gap {gap!r} before {chunk!r}"
                assert case.text[start:end] == chunk, f"{case.id}: span mismatch for {chunk!r}"
                pieces.extend((gap, chunk))
                cursor = end
            tail = case.text[cursor:]
            assert not tail.strip(), f"{case.id}: non-whitespace tail {tail!r}"
            pieces.append(tail)
            assert "".join(pieces) == case.text, f"{case.id}: chunks do not rebuild text exactly"


def test_hard_mwes_are_independent_exact_spans_and_preserved(cases: list[GoldenCase]) -> None:
    for case in cases:
        for span in case.hard_mwes:
            assert 0 <= span.start < span.end <= len(case.text), f"{case.id}: bad span"
            assert case.text[span.start : span.end] == span.text, f"{case.id}: span text mismatch"
            assert span.text.strip() == span.text, f"{case.id}: MWE has edge whitespace"
            assert span.level in {"hard", "strong", "soft"}, f"{case.id}: unknown MWE level"
        for sequence in case.accepted:
            assert mwe_preserved(case.text, sequence, case.hard_mwes), (
                f"{case.id}: accepted segmentation splits a gold MWE"
            )


def test_each_case_has_exactly_one_domain_tag(cases: list[GoldenCase]) -> None:
    for case in cases:
        domain_tags = set(case.tags) & EXPECTED_DOMAIN_TAGS
        assert len(domain_tags) == 1, f"{case.id}: expected one domain tag, got {domain_tags}"
    assert {tag for case in cases for tag in case.tags if tag in EXPECTED_DOMAIN_TAGS} == (
        EXPECTED_DOMAIN_TAGS
    )


def test_annotation_status_is_candidate_or_reviewed(cases: list[GoldenCase]) -> None:
    assert all(case.annotation_status in {"candidate", "reviewed"} for case in cases)
    # Task 8 v2 delivers candidates only; this must remain true until the user review.
    assert all(case.annotation_status == "candidate" for case in cases)
    assert all(case.reviewed_at is None for case in cases)


def test_tags_include_primary_tag(cases: list[GoldenCase]) -> None:
    for case in cases:
        assert case.tags, f"{case.id}: tags are empty"
        assert case.primary_tag in case.tags, f"{case.id}: primary_tag missing from tags"
        assert len(set(case.tags)) == len(case.tags), f"{case.id}: duplicate tags"
