import pytest

from bettertranslator.services.ocr_post import (
    Correction,
    OcrTextRecord,
    postprocess_ocr_lines,
)

BBox = tuple[float, float, float, float]


def make_record(
    line_id: int,
    text: str,
    *,
    page: int = 0,
    bbox: BBox | None = None,
    confidence: float | None = 0.95,
) -> OcrTextRecord:
    return OcrTextRecord(
        page=page,
        line_id=line_id,
        bbox=bbox,
        raw_text=text,
        confidence=confidence,
    )


def test_nfkc_and_whitespace_cleanup_preserves_raw() -> None:
    raw = "  ＡＢＣ\t  ｄｅｆ \n "  # noqa: RUF001 - full-width input is the test fixture
    [record] = postprocess_ocr_lines([make_record(7, raw)])

    assert record.raw_text == raw
    assert record.corrected_text == "ABC def"
    assert [correction.kind for correction in record.corrections] == [
        "unicode_normalization",
        "whitespace_cleanup",
    ]
    assert record.corrections[0].original == raw
    assert record.corrections[0].replacement == "  ABC\t  def \n "
    assert record.corrections[1].original == "  ABC\t  def \n "
    assert record.corrections[1].replacement == "ABC def"
    assert record.source_line_ids == [7]


def test_clean_text_is_unchanged() -> None:
    [record] = postprocess_ocr_lines(
        [make_record(3, "Hello world.", bbox=(10, 20, 110, 30), confidence=0.91)]
    )

    assert record.raw_text == "Hello world."
    assert record.corrected_text == "Hello world."
    assert record.corrections == []
    assert record.low_confidence is False
    assert record.line_id == 3
    assert record.bbox == (10, 20, 110, 30)
    assert record.confidence == 0.91
    assert record.source_line_ids == [3]


def test_hyphenated_line_break_is_joined_with_provenance() -> None:
    records = [
        make_record(0, "inter-", bbox=(10, 10, 110, 20), confidence=0.9),
        make_record(1, "national cooperation", bbox=(10, 20, 200, 30), confidence=0.7),
    ]

    [record] = postprocess_ocr_lines(records)

    assert record.corrected_text == "international cooperation"
    assert record.raw_text == "inter-\nnational cooperation"
    assert record.source_line_ids == [0, 1]
    assert record.line_id == 0
    assert record.bbox == (10, 10, 200, 30)
    assert record.confidence == 0.7
    dehyphenation = [c for c in record.corrections if c.kind == "dehyphenation"]
    assert len(dehyphenation) == 1
    assert dehyphenation[0].original == "inter-\nnational cooperation"
    assert dehyphenation[0].replacement == "international cooperation"


def test_hyphen_join_works_across_a_sequence_of_lines() -> None:
    [record] = postprocess_ocr_lines(
        [
            make_record(0, "un-"),
            make_record(1, "believ-"),
            make_record(2, "able"),
        ]
    )

    assert record.corrected_text == "unbelievable"
    assert record.source_line_ids == [0, 1, 2]
    assert [c.kind for c in record.corrections] == ["dehyphenation", "dehyphenation"]


def test_hyphen_is_not_removed_when_next_line_starts_uppercase() -> None:
    records = [make_record(0, "Self-"), make_record(1, "Esteem")]

    processed = postprocess_ocr_lines(records)

    assert [record.corrected_text for record in processed] == ["Self-", "Esteem"]
    assert all(not record.corrections for record in processed)


def test_hyphen_is_not_removed_from_spaced_operators() -> None:
    records = [make_record(0, "x = y -"), make_record(1, "z")]

    processed = postprocess_ocr_lines(records)

    assert [record.corrected_text for record in processed] == ["x = y -", "z"]
    assert all(not record.corrections for record in processed)


def test_hyphen_is_not_joined_across_pages_or_before_digits() -> None:
    across_pages = postprocess_ocr_lines(
        [make_record(0, "co-", page=0), make_record(1, "operate", page=1)]
    )
    before_digit = postprocess_ocr_lines([make_record(0, "3-"), make_record(1, "4")])

    assert [record.corrected_text for record in across_pages] == ["co-", "operate"]
    assert [record.corrected_text for record in before_digit] == ["3-", "4"]


def test_overlapping_duplicate_lines_are_suppressed_with_provenance() -> None:
    records = [
        make_record(0, "Repeated heading", bbox=(10, 10, 200, 20), confidence=0.9),
        make_record(1, "Repeated  heading", bbox=(12, 11, 201, 21), confidence=0.8),
    ]

    [record] = postprocess_ocr_lines(records)

    assert record.corrected_text == "Repeated heading"
    assert record.line_id == 0
    assert record.source_line_ids == [0]
    assert [correction.kind for correction in record.corrections] == ["duplicate_removal"]
    assert record.corrections[0].original == "Repeated  heading"
    assert "line 1" in record.corrections[0].reason


def test_vertically_adjacent_duplicate_lines_are_suppressed() -> None:
    records = [
        make_record(0, "Figure 1", bbox=(10, 10, 100, 20)),
        make_record(1, "Figure 1", bbox=(10, 20.5, 100, 30.5)),
    ]

    [record] = postprocess_ocr_lines(records)

    assert record.line_id == 0
    assert record.corrections[-1].kind == "duplicate_removal"


def test_repeated_text_in_distant_or_side_by_side_regions_is_kept() -> None:
    records = [
        make_record(0, "Chapter", bbox=(10, 10, 100, 20)),
        make_record(1, "Chapter", bbox=(10, 500, 100, 510)),
        make_record(2, "Chapter", bbox=(150, 10, 240, 20)),
    ]

    processed = postprocess_ocr_lines(records)

    assert [record.line_id for record in processed] == [0, 1, 2]
    assert all(not record.corrections for record in processed)


def test_duplicate_detection_requires_a_bbox() -> None:
    records = [
        make_record(0, "Same text", bbox=None),
        make_record(1, "Same text", bbox=None),
    ]

    processed = postprocess_ocr_lines(records)

    assert [record.line_id for record in processed] == [0, 1]


def test_same_bbox_on_different_pages_is_not_a_duplicate() -> None:
    records = [
        make_record(0, "Header", page=0, bbox=(10, 10, 100, 20)),
        make_record(1, "Header", page=1, bbox=(10, 10, 100, 20)),
    ]

    processed = postprocess_ocr_lines(records)

    assert [record.line_id for record in processed] == [0, 1]


def test_low_confidence_flag_is_configurable() -> None:
    records = [
        make_record(0, "faint text", confidence=0.4),
        make_record(1, "clear text", confidence=0.9),
        make_record(2, "unknown confidence", confidence=None),
    ]

    default = postprocess_ocr_lines(records)
    permissive = postprocess_ocr_lines(records, low_confidence_threshold=0.3)
    strict = postprocess_ocr_lines(records, low_confidence_threshold=0.95)

    assert [record.low_confidence for record in default] == [True, False, False]
    assert [record.low_confidence for record in permissive] == [False, False, False]
    assert [record.low_confidence for record in strict] == [True, True, False]
    assert all(not record.corrections for record in default)


def test_merged_line_uses_most_conservative_confidence() -> None:
    records = [
        make_record(0, "low-", confidence=0.9),
        make_record(1, "confidence", confidence=0.4),
    ]

    [record] = postprocess_ocr_lines(records)

    assert record.corrected_text == "lowconfidence"
    assert record.confidence == 0.4
    assert record.low_confidence is True


def test_invalid_low_confidence_threshold_raises() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        postprocess_ocr_lines([], low_confidence_threshold=1.5)


@pytest.mark.parametrize(
    "text",
    [
        "E = mc^2",
        "if (x != y) { return x; }",
        "Albert Einstein",
        "Müller",
        "teh",
    ],
)
def test_formulas_code_proper_nouns_and_spelling_are_not_autocorrected(text: str) -> None:
    [record] = postprocess_ocr_lines([make_record(0, text)])

    assert record.corrected_text == text
    assert record.corrections == []


def test_empty_input_returns_empty_list() -> None:
    assert postprocess_ocr_lines([]) == []


def test_deterministic_output_and_input_not_mutated() -> None:
    records = [
        make_record(0, "  Ａ  heading", bbox=(10, 10, 100, 20)),  # noqa: RUF001
        make_record(1, "line  test", bbox=(10, 20, 120, 30)),
        make_record(2, "line test", bbox=(10, 20.5, 120, 30.5)),
    ]
    snapshot = [record.model_copy(deep=True) for record in records]

    first = postprocess_ocr_lines(records)
    second = postprocess_ocr_lines(records)

    assert [record.model_dump() for record in first] == [record.model_dump() for record in second]
    assert records == snapshot
    assert all(
        isinstance(correction, Correction) for record in first for correction in record.corrections
    )
    assert [record.line_id for record in first] == [0, 1]
    assert first[0].corrected_text == "A heading"


def test_corrections_are_typed_records_with_raw_chain() -> None:
    [record] = postprocess_ocr_lines([make_record(0, "  ﬁle  name ")])

    assert record.raw_text == "  ﬁle  name "
    assert record.corrected_text == "file name"
    assert [correction.kind for correction in record.corrections] == [
        "unicode_normalization",
        "whitespace_cleanup",
    ]
    assert record.corrections[0].original == "  ﬁle  name "
    assert record.corrections[0].replacement == "  file  name "
    assert record.corrections[1].original == "  file  name "
    assert record.corrections[1].replacement == "file name"
