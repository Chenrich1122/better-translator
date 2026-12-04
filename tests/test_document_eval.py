from __future__ import annotations

import json
from pathlib import Path

import pytest

from bettertranslator.services.document_eval import (
    METRIC_NAMES,
    OPTIONAL_CASE_IDS,
    REQUIRED_CASE_IDS,
    BlockDef,
    CorpusDef,
    LineDef,
    PageDef,
    evaluate,
    evaluate_page,
    load_corpus,
    load_samples,
    normalize_text,
    render_json,
    validate_corpus,
    write_case_pdf,
)
from bettertranslator.services.document_ir import BlockIR, LineIR, PageIR

CORPUS_PATH = Path(__file__).parent / "data" / "document_eval" / "corpus.json"
SOURCE = "native"
BBox = tuple[float, float, float, float]


def expected_line(
    line_id: str,
    text: str,
    bbox: BBox,
    paragraph: int = 0,
) -> LineDef:
    return LineDef(
        id=line_id,
        text=text,
        bbox=bbox,
        origin=(0.0, 0.0),
        font_size=11.0,
        paragraph=paragraph,
    )


def expected_block(
    block_id: str,
    block_type: str,
    order: int,
    lines: list[LineDef],
) -> BlockDef:
    return BlockDef(
        id=block_id,
        type=block_type,
        reading_order=order,
        lines=lines,
    )


def expected_page(blocks: list[BlockDef]) -> PageDef:
    return PageDef(page=1, width=595, height=842, blocks=blocks)


def predicted_line(line_id: str, text: str, bbox: BBox, order: int) -> LineIR:
    return LineIR(
        line_id=line_id,
        page=1,
        bbox=bbox,
        text=text,
        raw_text=text,
        order=order,
        source=SOURCE,
    )


def predicted_block(
    block_id: str,
    block_type: str,
    bbox: BBox,
    order: int,
    lines: list[LineIR],
    anchor_id: str | None = None,
) -> BlockIR:
    return BlockIR(
        block_id=block_id,
        page=1,
        type=block_type,
        bbox=bbox,
        reading_order=order,
        source=SOURCE,
        raw_text="\n".join(line.raw_text for line in lines),
        text="\n".join(line.text for line in lines),
        lines=lines,
        anchor_id=anchor_id,
    )


def predicted_page(
    blocks: list[BlockIR],
    anchors: dict[str, str] | None = None,
) -> PageIR:
    ordered = sorted(blocks, key=lambda block: block.reading_order)
    if anchors is None:
        anchors = {
            block.anchor_id: block.block_id for block in ordered if block.anchor_id is not None
        }
    return PageIR(
        page=1,
        width=595,
        height=842,
        source=SOURCE,
        blocks=blocks,
        reading_order=[block.block_id for block in ordered],
        anchors=anchors,
    )


def test_normalize_text_uses_nfkc_and_collapses_whitespace() -> None:
    fullwidth = "".join(chr(code) for code in (0xFF21, 0xFF22, 0xFF23))
    assert normalize_text(f"  {fullwidth}\t one \n two  ") == "ABC one two"


def test_perfect_match_metrics_are_perfect() -> None:
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                0,
                [
                    expected_line("l0", "Alpha line one.", (10, 10, 100, 20), 0),
                    expected_line("l1", "Alpha line two.", (10, 20, 100, 30), 0),
                ],
            ),
            expected_block(
                "b1",
                "paragraph",
                1,
                [expected_line("l2", "Beta line one.", (10, 40, 100, 50), 1)],
            ),
        ]
    )
    lines = [
        predicted_line("p0", "Alpha line one.", (10, 10, 100, 20), 0),
        predicted_line("p1", "Alpha line two.", (10, 20, 100, 30), 1),
        predicted_line("p2", "Beta line one.", (10, 40, 100, 50), 2),
    ]
    page = predicted_page(
        [
            predicted_block("p1.b0", "paragraph", (10, 10, 100, 30), 0, lines[:2], "a0"),
            predicted_block("p1.b1", "paragraph", (10, 40, 100, 50), 1, lines[2:], "a1"),
        ]
    )

    result = evaluate_page(page_def, page)

    assert result.metrics == {
        "text_coverage": 1.0,
        "cer": 0.0,
        "line_match_rate": 1.0,
        "reading_order_accuracy": 1.0,
        "block_type_accuracy": 1.0,
        "paragraph_precision": 1.0,
        "paragraph_recall": 1.0,
        "paragraph_f1": 1.0,
        "anchor_coverage": 1.0,
        "anchor_iou_mean": 1.0,
        "anchor_broken": 0.0,
    }
    assert result.expected_blocks == 2
    assert result.predicted_blocks == 2
    assert result.expected_lines == 3
    assert result.predicted_lines == 3


def test_empty_page_metrics_are_vacuously_perfect() -> None:
    page_def = expected_page([])
    page = predicted_page([])

    result = evaluate_page(page_def, page)

    assert result.metrics["text_coverage"] == 1.0
    assert result.metrics["cer"] == 0.0
    assert result.metrics["line_match_rate"] == 1.0
    assert result.metrics["reading_order_accuracy"] == 1.0
    assert result.metrics["block_type_accuracy"] == 1.0
    assert result.metrics["paragraph_f1"] == 1.0
    assert result.metrics["anchor_coverage"] == 1.0
    assert result.metrics["anchor_iou_mean"] == 1.0
    assert result.metrics["anchor_broken"] == 0.0
    assert result.expected_blocks == 0
    assert result.predicted_blocks == 0


def test_empty_expected_page_with_predicted_text_penalizes_cer() -> None:
    page_def = expected_page([])
    line = predicted_line("p0", "Unexpected text.", (10, 10, 100, 20), 0)
    page = predicted_page(
        [predicted_block("p1.b0", "paragraph", (10, 10, 100, 20), 0, [line], "a0")]
    )

    result = evaluate_page(page_def, page)

    assert result.metrics["text_coverage"] == 1.0
    assert result.metrics["cer"] == 1.0
    assert result.metrics["line_match_rate"] == 1.0
    assert result.metrics["reading_order_accuracy"] == 1.0


def test_order_swap_reduces_reading_order_accuracy() -> None:
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                0,
                [expected_line("l0", "Alpha text.", (10, 10, 100, 20), 0)],
            ),
            expected_block(
                "b1",
                "paragraph",
                1,
                [expected_line("l1", "Beta text.", (10, 30, 100, 40), 1)],
            ),
        ]
    )
    alpha = predicted_line("p0", "Alpha text.", (10, 10, 100, 20), 0)
    beta = predicted_line("p1", "Beta text.", (10, 30, 100, 40), 1)
    page = predicted_page(
        [
            predicted_block("p1.b1", "paragraph", (10, 30, 100, 40), 0, [beta], "a1"),
            predicted_block("p1.b0", "paragraph", (10, 10, 100, 20), 1, [alpha], "a0"),
        ]
    )

    result = evaluate_page(page_def, page)

    assert result.metrics["text_coverage"] == 1.0
    assert result.metrics["cer"] > 0.0
    assert result.metrics["reading_order_accuracy"] == 0.5


def test_merged_paragraphs_reduce_paragraph_recall() -> None:
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                0,
                [
                    expected_line("l0", "First paragraph line.", (10, 10, 100, 20), 0),
                    expected_line("l1", "First paragraph line two.", (10, 20, 100, 30), 0),
                ],
            ),
            expected_block(
                "b1",
                "paragraph",
                1,
                [expected_line("l2", "Second paragraph line.", (10, 40, 100, 50), 1)],
            ),
        ]
    )
    lines = [
        predicted_line("p0", "First paragraph line.", (10, 10, 100, 20), 0),
        predicted_line("p1", "First paragraph line two.", (10, 20, 100, 30), 1),
        predicted_line("p2", "Second paragraph line.", (10, 40, 100, 50), 2),
    ]
    page = predicted_page(
        [predicted_block("p1.b0", "paragraph", (10, 10, 100, 50), 0, lines, "a0")]
    )

    result = evaluate_page(page_def, page)

    assert result.metrics["paragraph_precision"] == 1.0
    assert result.metrics["paragraph_recall"] == 0.0
    assert result.metrics["paragraph_f1"] == 0.0


def test_anchor_corruption_is_counted() -> None:
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                order,
                [
                    expected_line(
                        f"l{order}", f"Line {order}.", (10, order * 10, 100, order * 10 + 8), order
                    )
                ],
            )
            for order in range(4)
        ]
    )
    lines = [
        predicted_line(f"p{order}", f"Line {order}.", (10, order * 10, 100, order * 10 + 8), order)
        for order in range(4)
    ]
    blocks = [
        predicted_block("p1.b0", "paragraph", (10, 0, 100, 8), 0, [lines[0]], "a0"),
        predicted_block("p1.b1", "paragraph", (10, 10, 100, 18), 1, [lines[1]], None),
        predicted_block("p1.b2", "paragraph", (10, 20, 100, 28), 2, [lines[2]], "a0"),
        predicted_block("p1.b3", "paragraph", (10, 30, 100, 38), 3, [lines[3]], "a3"),
    ]
    page = predicted_page(blocks, anchors={"a0": "p1.b0", "a3": "somewhere-else"})

    result = evaluate_page(page_def, page)

    # A duplicated anchor invalidates both blocks; the missing and mismatched
    # anchors invalidate the remaining two, so no block has a unique valid anchor.
    assert result.metrics["anchor_coverage"] == 0.0
    assert result.metrics["anchor_broken"] == 4.0


def test_invalid_block_bbox_counts_as_broken() -> None:
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                0,
                [expected_line("l0", "Only line.", (10, 10, 100, 20), 0)],
            )
        ]
    )
    line = predicted_line("p0", "Only line.", (10, 10, 100, 20), 0)
    page = predicted_page([predicted_block("p1.b0", "paragraph", (0, 0, 0, 0), 0, [line], "a0")])

    result = evaluate_page(page_def, page)

    assert result.metrics["anchor_coverage"] == 1.0
    assert result.metrics["anchor_broken"] == 1.0


def test_nfkc_expected_text_matches_ascii_prediction() -> None:
    fullwidth = "".join(chr(code) for code in (0xFF21, 0xFF22, 0xFF23))
    page_def = expected_page(
        [
            expected_block(
                "b0",
                "paragraph",
                0,
                [expected_line("l0", fullwidth, (10, 10, 100, 20), 0)],
            )
        ]
    )
    line = predicted_line("p0", "ABC", (10, 10, 100, 20), 0)
    page = predicted_page(
        [predicted_block("p1.b0", "paragraph", (10, 10, 100, 20), 0, [line], "a0")]
    )

    result = evaluate_page(page_def, page)

    assert result.metrics["text_coverage"] == 1.0
    assert result.metrics["cer"] == 0.0
    assert result.metrics["line_match_rate"] == 1.0


def test_default_corpus_is_valid_and_covers_required_cases() -> None:
    corpus = load_corpus(CORPUS_PATH)
    validate_corpus(corpus)

    case_ids = {case.id for case in corpus.cases}
    assert set(REQUIRED_CASE_IDS) <= case_ids
    assert set(OPTIONAL_CASE_IDS) <= case_ids
    for case in corpus.cases:
        assert case.pages
        for page in case.pages:
            assert page.blocks
            assert all(block.lines for block in page.blocks)
            for block in page.blocks:
                for line in block.lines:
                    assert line.bbox[2] > line.bbox[0]
                    assert line.bbox[3] > line.bbox[1]


def test_corpus_validation_rejects_duplicate_case_ids() -> None:
    corpus = load_corpus(CORPUS_PATH)
    corpus.cases[1] = corpus.cases[1].model_copy(update={"id": corpus.cases[0].id})

    with pytest.raises(ValueError, match="用例 ID 重复"):
        validate_corpus(corpus)


def test_corpus_validation_rejects_incomplete_reading_order() -> None:
    corpus = load_corpus(CORPUS_PATH)
    case = corpus.cases[0].model_copy(deep=True)
    case.pages[0].blocks[0].reading_order = 99

    with pytest.raises(ValueError, match="reading_order"):
        validate_corpus(CorpusDef(cases=[case]))


def test_corpus_validation_rejects_invalid_line_bbox() -> None:
    corpus = load_corpus(CORPUS_PATH)
    case = corpus.cases[0].model_copy(deep=True)
    case.pages[0].blocks[0].lines[0].bbox = (0.0, 0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="bbox 无效"):
        validate_corpus(CorpusDef(cases=[case]))


def test_native_pipeline_smoke_without_ocr() -> None:
    corpus = load_corpus(CORPUS_PATH)
    case = next(case for case in corpus.cases if case.id == "native-single-column")

    result = evaluate(CorpusDef(cases=[case]), no_ocr=True)

    assert result.summary.evaluated_cases == 1
    case_result = result.cases[0]
    assert case_result.status == "evaluated"
    page = case_result.pages[0]
    assert page.source == "native"
    assert page.expected_blocks == 3
    assert page.predicted_blocks > 0
    assert set(page.metrics) == set(METRIC_NAMES)
    payload = json.loads(render_json(result))
    assert payload["cases"][0]["id"] == "native-single-column"
    assert payload["environment"]["ir_version"]


def test_two_native_runs_produce_identical_json() -> None:
    corpus = load_corpus(CORPUS_PATH)
    native_cases = [case for case in corpus.cases if case.kind == "native"]

    first = evaluate(CorpusDef(cases=native_cases), no_ocr=True)
    second = evaluate(CorpusDef(cases=native_cases), no_ocr=True)

    assert render_json(first) == render_json(second)


def test_samples_mode_pairs_annotations_and_skips_unannotated(tmp_path: Path) -> None:
    corpus = load_corpus(CORPUS_PATH)
    source_case = next(case for case in corpus.cases if case.id == "native-single-column")
    sample_case = source_case.model_copy(update={"id": "real-sample", "kind": "sample"})
    write_case_pdf(
        sample_case.model_copy(update={"kind": "native"}),
        tmp_path / "real-sample.pdf",
    )
    expected = sample_case.model_dump(mode="json")
    (tmp_path / "real-sample.expected.json").write_text(
        json.dumps(expected),
        encoding="utf-8",
    )
    write_case_pdf(
        source_case.model_copy(update={"kind": "native"}),
        tmp_path / "unannotated.pdf",
    )

    sample_cases, skipped = load_samples(tmp_path)

    assert [case.id for case in sample_cases] == ["real-sample"]
    assert skipped == [("unannotated", "没有标注文件")]

    result = evaluate(
        CorpusDef(cases=[]),
        sample_cases=sample_cases,
        skipped_samples=skipped,
    )

    assert [case.id for case in result.cases] == ["real-sample", "unannotated"]
    assert result.corpus.real_sample_count == 1
    assert result.cases[0].status == "evaluated"
    assert result.cases[1].status == "skipped"


@pytest.mark.integration
def test_scanned_and_mixed_pipeline_metrics() -> None:
    corpus = load_corpus(CORPUS_PATH)
    cases = [
        case for case in corpus.cases if case.id in {"scanned-single-column", "mixed-region-ocr"}
    ]

    result = evaluate(CorpusDef(cases=cases))

    assert {case.id for case in result.cases} == {
        "scanned-single-column",
        "mixed-region-ocr",
    }
    for case_result in result.cases:
        assert case_result.status == "evaluated", case_result.skip_reason
        page = case_result.pages[0]
        assert page.source in {"ocr", "mixed"}
        assert set(page.metrics) == set(METRIC_NAMES)
        assert page.predicted_blocks > 0
