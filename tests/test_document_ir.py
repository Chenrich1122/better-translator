from typing import Literal

from bettertranslator.models import PageLines, SourceLine
from bettertranslator.services.document_ir import (
    Document,
    PageIR,
    QualityReport,
    can_merge_cross_page,
    ir_from_page_lines,
    page_ir_from_layout,
)
from bettertranslator.services.document_layout import (
    LayoutBlock,
    LayoutBlockType,
    PageLayout,
)


def make_line(
    line_id: int,
    text: str,
    *,
    bbox: tuple[float, float, float, float],
    paragraph: int | None = None,
) -> SourceLine:
    return SourceLine(
        id=line_id,
        text=text,
        tokens=text.split(),
        bbox=bbox,
        paragraph=paragraph,
    )


def make_page_lines(
    lines: list[SourceLine],
    *,
    page: int = 1,
    source: Literal["text", "ocr"] = "text",
    width: float = 595.0,
    height: float = 842.0,
) -> PageLines:
    return PageLines(
        page=page,
        source=source,
        width=width,
        height=height,
        lines=lines,
    )


def test_groups_consecutive_lines_by_paragraph() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "First line.", bbox=(10, 10, 100, 20), paragraph=0),
            make_line(1, "Second line.", bbox=(10, 20, 110, 30), paragraph=0),
            make_line(2, "Next paragraph.", bbox=(10, 40, 120, 50), paragraph=1),
            make_line(3, "Its second line.", bbox=(10, 50, 120, 60), paragraph=1),
            make_line(4, "Tail.", bbox=(10, 80, 60, 90), paragraph=2),
        ]
    )

    page_ir = ir_from_page_lines(page_lines, source="native")

    assert [len(block.lines) for block in page_ir.blocks] == [2, 2, 1]
    assert all(block.type == "paragraph" for block in page_ir.blocks)
    assert page_ir.blocks[0].text == "First line.\nSecond line."
    assert page_ir.blocks[0].raw_text == "First line.\nSecond line."
    assert page_ir.blocks[2].text == "Tail."


def test_null_paragraph_gives_one_block_per_line() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "No paragraph A.", bbox=(0, 0, 10, 10)),
            make_line(1, "No paragraph B.", bbox=(0, 10, 10, 20)),
            make_line(2, "Paragraph C1.", bbox=(0, 20, 10, 30), paragraph=0),
            make_line(3, "Paragraph C2.", bbox=(0, 30, 10, 40), paragraph=0),
        ]
    )

    page_ir = ir_from_page_lines(page_lines, source="native")

    assert [len(block.lines) for block in page_ir.blocks] == [1, 1, 2]


def test_non_consecutive_paragraph_ids_are_not_merged() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "A", bbox=(0, 0, 10, 10), paragraph=3),
            make_line(1, "B", bbox=(0, 10, 10, 20), paragraph=4),
            make_line(2, "C", bbox=(0, 20, 10, 30), paragraph=3),
        ]
    )

    page_ir = ir_from_page_lines(page_lines, source="native")

    assert [len(block.lines) for block in page_ir.blocks] == [1, 1, 1]


def test_bbox_union_reading_order_and_ids() -> None:
    page_lines = make_page_lines(
        [
            make_line(7, "One.", bbox=(10, 10, 100, 20), paragraph=0),
            make_line(9, "Two.", bbox=(5, 20, 120, 30), paragraph=0),
            make_line(11, "Three.", bbox=(20, 40, 80, 50), paragraph=1),
        ]
    )

    page_ir = ir_from_page_lines(page_lines, source="native")

    assert page_ir.blocks[0].bbox == (5, 10, 120, 30)
    assert page_ir.blocks[1].bbox == (20, 40, 80, 50)
    assert page_ir.reading_order == [block.block_id for block in page_ir.blocks]
    assert [block.reading_order for block in page_ir.blocks] == [0, 1]
    assert [line.order for line in page_ir.blocks[0].lines] == [0, 1]
    assert [line.order for line in page_ir.blocks[1].lines] == [2]
    assert [line.source_line_ids for block in page_ir.blocks for line in block.lines] == [
        [7],
        [9],
        [11],
    ]
    assert page_ir.blocks[0].source_line_ids == [7, 9]
    assert page_ir.blocks[1].source_line_ids == [11]

    block_ids = [block.block_id for block in page_ir.blocks]
    line_ids = [line.line_id for block in page_ir.blocks for line in block.lines]
    assert len(set(block_ids)) == len(block_ids)
    assert len(set(line_ids)) == len(line_ids)
    assert all(block_id.startswith("p1.b") for block_id in block_ids)
    assert all(line_id.startswith("p1.l") for line_id in line_ids)
    assert page_ir.anchors == {
        block.anchor_id: block.block_id for block in page_ir.blocks if block.anchor_id is not None
    }


def test_empty_page() -> None:
    page_ir = ir_from_page_lines(make_page_lines([]), source="native")

    assert page_ir.page == 1
    assert page_ir.width == 595.0
    assert page_ir.height == 842.0
    assert page_ir.blocks == []
    assert page_ir.regions == []
    assert page_ir.reading_order == []
    assert page_ir.anchors == {}
    assert page_ir.model_dump_json()


def test_json_roundtrip() -> None:
    page_ir = ir_from_page_lines(
        make_page_lines(
            [make_line(0, "Hello world.", bbox=(10, 10, 100, 20), paragraph=0)],
            source="ocr",
        ),
        source="ocr",
        quality=QualityReport(needs_enhancement=True, laplacian_variance=1.5),
    )
    document = Document(
        doc_id="doc-1",
        page_count=1,
        metadata={"title": "Sample"},
        pages=[page_ir],
    )

    document_json = document.model_dump_json()
    restored = Document.model_validate_json(document_json)

    assert restored == document
    assert restored.pages[0].quality is not None
    assert restored.pages[0].quality.laplacian_variance == 1.5
    assert restored.pages[0].blocks[0].lines[0].spans[0].text == "Hello world."


def test_source_line_provenance_and_text_preserved() -> None:
    page_lines = make_page_lines(
        [
            make_line(42, "  Raw OCR text? ", bbox=(1.5, 2.5, 30.5, 40.5), paragraph=0),
        ]
    )

    page_ir = ir_from_page_lines(page_lines, source="ocr")

    line = page_ir.blocks[0].lines[0]
    assert page_ir.source == "ocr"
    assert line.source == "ocr"
    assert line.source_line_ids == [42]
    assert line.bbox == (1.5, 2.5, 30.5, 40.5)
    assert line.text == "  Raw OCR text? "
    assert line.raw_text == "  Raw OCR text? "
    assert line.confidence is None
    assert len(line.spans) == 1
    assert line.spans[0].text == line.text
    assert line.spans[0].bbox == line.bbox


def test_text_source_is_normalized_to_native() -> None:
    page_lines = make_page_lines(
        [make_line(0, "Native text.", bbox=(0, 0, 10, 10), paragraph=0)],
        source="text",
    )

    page_ir = ir_from_page_lines(page_lines, source="text")

    assert page_ir.source == "native"
    assert page_ir.blocks[0].source == "native"
    assert page_ir.blocks[0].lines[0].source == "native"


def test_deterministic_output() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "Alpha.", bbox=(0, 0, 50, 10), paragraph=0),
            make_line(1, "Beta.", bbox=(0, 10, 60, 20), paragraph=0),
            make_line(2, "Gamma.", bbox=(0, 30, 70, 40)),
        ]
    )

    first = ir_from_page_lines(page_lines, source="native")
    second = ir_from_page_lines(page_lines, source="native")

    assert first.model_dump_json() == second.model_dump_json()
    assert [block.block_id for block in first.blocks] == [block.block_id for block in second.blocks]


def make_layout(
    page_lines: PageLines,
    blocks: list[tuple[LayoutBlockType, tuple[int, ...], tuple[float, float, float, float]]],
) -> PageLayout:
    by_id = {line.id: line for line in page_lines.lines}
    layout_blocks = [
        LayoutBlock(
            id=f"p{page_lines.page}.lb{index}.test",
            type=block_type,
            bbox=bbox,
            line_ids=line_ids,
            text="\n".join(by_id[line_id].text for line_id in line_ids),
            reading_order=index,
            confidence=0.77,
            reasons=("test_layout",),
        )
        for index, (block_type, line_ids, bbox) in enumerate(blocks)
    ]
    return PageLayout(
        page=page_lines.page,
        width=page_lines.width,
        height=page_lines.height,
        blocks=tuple(layout_blocks),
        order=tuple(block.id for block in layout_blocks),
    )


def test_page_ir_from_layout_splits_paragraphs_and_preserves_provenance() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "Alpha beta", bbox=(50, 100, 550, 112), paragraph=0),
            make_line(1, "gamma delta.", bbox=(50, 114, 550, 126), paragraph=0),
            make_line(2, "New paragraph.", bbox=(50, 160, 550, 172), paragraph=0),
        ],
        source="ocr",
    )
    layout = make_layout(page_lines, [("paragraph", (0, 1, 2), (50, 100, 550, 172))])

    page_ir = page_ir_from_layout(page_lines, layout, source="ocr")

    assert [block.type for block in page_ir.blocks] == ["paragraph", "paragraph"]
    assert [block.text for block in page_ir.blocks] == [
        "Alpha beta gamma delta.",
        "New paragraph.",
    ]
    assert [block.raw_text for block in page_ir.blocks] == [
        "Alpha beta\ngamma delta.",
        "New paragraph.",
    ]
    assert [block.bbox for block in page_ir.blocks] == [
        (50, 100, 550, 126),
        (50, 160, 550, 172),
    ]
    assert [block.reading_order for block in page_ir.blocks] == [0, 1]
    assert [block.source_line_ids for block in page_ir.blocks] == [[0, 1], [2]]
    assert [line.order for block in page_ir.blocks for line in block.lines] == [0, 1, 2]
    assert [line.source_line_ids for block in page_ir.blocks for line in block.lines] == [
        [0],
        [1],
        [2],
    ]
    assert all(line.source == "ocr" for block in page_ir.blocks for line in block.lines)
    assert page_ir.source == "ocr"
    assert page_ir.reading_order == [block.block_id for block in page_ir.blocks]
    assert page_ir.anchors == {
        block.anchor_id: block.block_id for block in page_ir.blocks if block.anchor_id is not None
    }
    assert all(block.block_id.startswith("p1.b") for block in page_ir.blocks)
    assert len({block.block_id for block in page_ir.blocks}) == 2
    assert len({line.line_id for block in page_ir.blocks for line in block.lines}) == 3


def test_page_ir_from_layout_uses_detection_when_layout_is_missing() -> None:
    page_lines = make_page_lines(
        [
            make_line(1, "Document Understanding", bbox=(100, 40, 500, 70), paragraph=0),
            make_line(2, "First body line starts the text.", bbox=(50, 100, 550, 112), paragraph=1),
            make_line(3, "and continues here.", bbox=(50, 114, 550, 126), paragraph=1),
        ]
    )

    page_ir = page_ir_from_layout(page_lines, source="text")

    assert [block.type for block in page_ir.blocks] == ["title", "paragraph"]
    assert page_ir.blocks[0].text == "Document Understanding"
    assert page_ir.blocks[1].text == "First body line starts the text. and continues here."
    assert page_ir.blocks[1].raw_text == ("First body line starts the text.\nand continues here.")
    assert page_ir.source == "native"
    assert [line.source_line_ids for block in page_ir.blocks for line in block.lines] == [
        [1],
        [2],
        [3],
    ]


def test_page_ir_from_layout_list_items_stay_separate() -> None:
    page_lines = make_page_lines(
        [
            make_line(1, "• First item", bbox=(50, 100, 300, 112), paragraph=0),
            make_line(2, "2. Second item", bbox=(50, 120, 300, 132), paragraph=1),
            make_line(3, "Body text follows here.", bbox=(50, 160, 500, 172), paragraph=2),
        ]
    )

    page_ir = page_ir_from_layout(page_lines, source="text")

    assert [block.type for block in page_ir.blocks] == [
        "list_item",
        "list_item",
        "paragraph",
    ]
    assert [len(block.lines) for block in page_ir.blocks] == [1, 1, 1]
    assert [block.text for block in page_ir.blocks] == [
        "• First item",
        "2. Second item",
        "Body text follows here.",
    ]


def test_page_ir_from_layout_table_keeps_rows_and_has_no_cell_model() -> None:
    page_lines = make_page_lines(
        [
            make_line(1, "Name    Age    City", bbox=(50, 100, 500, 112), paragraph=0),
            make_line(2, "Alice   30     NYC", bbox=(50, 112, 500, 124), paragraph=0),
            make_line(3, "Bob     25     LA", bbox=(50, 124, 500, 136), paragraph=0),
        ]
    )
    layout = make_layout(page_lines, [("table", (1, 2, 3), (50, 100, 500, 136))])

    page_ir = page_ir_from_layout(page_lines, layout, source="text")

    assert len(page_ir.blocks) == 1
    table = page_ir.blocks[0]
    assert table.type == "table"
    assert table.table is None
    assert [line.source_line_ids for line in table.lines] == [[1], [2], [3]]
    assert table.raw_text == "Name    Age    City\nAlice   30     NYC\nBob     25     LA"
    assert table.text == "Name    Age    City\nAlice   30     NYC\nBob     25     LA"


def test_page_ir_from_layout_real_cv_education_entries_stay_independent() -> None:
    # Exact lines 9-20 from ``WEI YI_CV.pdf`` page 1 with their native paragraph
    # buckets: EDUCATION and the first degree share one bucket, the second
    # degree and ``In Progress`` share another.
    page_lines = make_page_lines(
        [
            make_line(9, "EDUCATION", bbox=(36.0, 184.2, 99.6, 195.3), paragraph=1),
            make_line(
                10,
                "National University of Singapore",
                bbox=(36.0, 196.5, 178.8, 207.5),
                paragraph=1,
            ),
            make_line(
                11,
                "Aug 2026 – Aug 2027",  # noqa: RUF001
                bbox=(484.1, 196.5, 577.2, 207.5),
                paragraph=1,
            ),
            make_line(
                12,
                "Master of Technology in Artificial Intelligence System",
                bbox=(36.0, 208.0, 261.0, 219.0),
                paragraph=1,
            ),
            make_line(13, "• In Progress", bbox=(38.5, 219.0, 100.3, 231.1), paragraph=2),
            make_line(
                14,
                "National University of Singapore",
                bbox=(36.0, 243.2, 178.8, 254.2),
                paragraph=2,
            ),
            make_line(
                15,
                "Jan 2025 – Jan 2026",  # noqa: RUF001
                bbox=(488.5, 243.2, 577.2, 254.2),
                paragraph=2,
            ),
            make_line(
                16,
                "Graduate Diploma in Systems Analysis",
                bbox=(36.0, 254.7, 196.3, 265.7),
                paragraph=2,
            ),
            make_line(17, "• GPA: 4.01/5.00", bbox=(38.5, 265.8, 118.2, 278.0), paragraph=3),
            make_line(
                18,
                "University of Electronic Science and Technology of China",
                bbox=(36.0, 289.9, 284.4, 300.9),
                paragraph=3,
            ),
            make_line(
                19,
                "Sept 2021 – Jun 2025",  # noqa: RUF001
                bbox=(484.7, 289.9, 577.2, 300.9),
                paragraph=3,
            ),
            make_line(
                20,
                "Bachelor of Engineering in Computer Science and Technology",
                bbox=(36.0, 301.4, 290.4, 312.4),
                paragraph=3,
            ),
        ],
        width=611.280029296875,
        height=790.5599975585938,
    )

    page_ir = page_ir_from_layout(page_lines, source="text")

    assert [block.type for block in page_ir.blocks] == [
        "paragraph",
        "paragraph",
        "list_item",
        "paragraph",
        "list_item",
        "paragraph",
    ]
    assert [block.source_line_ids for block in page_ir.blocks] == [
        [9],
        [10, 11, 12],
        [13],
        [14, 15, 16],
        [17],
        [18, 19, 20],
    ]
    assert [block.text for block in page_ir.blocks] == [
        "EDUCATION",
        "National University of Singapore Aug 2026 – Aug 2027 "  # noqa: RUF001
        "Master of Technology in Artificial Intelligence System",
        "• In Progress",
        "National University of Singapore Jan 2025 – Jan 2026 "  # noqa: RUF001
        "Graduate Diploma in Systems Analysis",
        "• GPA: 4.01/5.00",
        "University of Electronic Science and Technology of China "
        "Sept 2021 – Jun 2025 "  # noqa: RUF001
        "Bachelor of Engineering in Computer Science and Technology",
    ]
    assert [line.source_line_ids for block in page_ir.blocks for line in block.lines] == [
        [line_id] for line_id in range(9, 21)
    ]
    assert [line.order for block in page_ir.blocks for line in block.lines] == list(range(12))
    assert page_ir.reading_order == [block.block_id for block in page_ir.blocks]
    assert page_ir.source == "native"

    in_progress = next(block for block in page_ir.blocks if "In Progress" in block.text)
    assert in_progress.source_line_ids == [13]
    assert "Graduate Diploma" not in in_progress.text


def test_page_ir_from_layout_empty_page() -> None:
    page_ir = page_ir_from_layout(make_page_lines([]), source="native")

    assert page_ir.page == 1
    assert page_ir.blocks == []
    assert page_ir.reading_order == []
    assert page_ir.anchors == {}
    assert page_ir.model_dump_json()


def test_page_ir_from_layout_json_roundtrip() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "Alpha beta", bbox=(50, 100, 550, 112), paragraph=0),
            make_line(1, "gamma delta.", bbox=(50, 114, 550, 126), paragraph=0),
        ],
        source="ocr",
    )
    layout = make_layout(page_lines, [("paragraph", (0, 1), (50, 100, 550, 126))])
    page_ir = page_ir_from_layout(
        page_lines,
        layout,
        source="ocr",
        quality=QualityReport(needs_enhancement=True, resolution_dpi=144),
    )
    document = Document(doc_id="doc-layout", page_count=1, pages=[page_ir])

    restored = Document.model_validate_json(document.model_dump_json())

    assert restored == document
    assert restored.pages[0].blocks[0].text == "Alpha beta gamma delta."
    assert restored.pages[0].quality is not None
    assert restored.pages[0].quality.resolution_dpi == 144


def test_page_ir_from_layout_is_deterministic() -> None:
    page_lines = make_page_lines(
        [
            make_line(0, "Alpha beta", bbox=(50, 100, 550, 112), paragraph=0),
            make_line(1, "gamma delta.", bbox=(50, 114, 550, 126), paragraph=0),
        ]
    )
    layout = make_layout(page_lines, [("paragraph", (0, 1), (50, 100, 550, 126))])

    first = page_ir_from_layout(page_lines, layout, source="native")
    second = page_ir_from_layout(page_lines, layout, source="native")

    assert first.model_dump_json() == second.model_dump_json()


def page_with_block_type(
    page: int,
    text: str,
    block_type: LayoutBlockType,
    *,
    line_id: int = 1,
    bbox: tuple[float, float, float, float] = (50, 100, 550, 112),
) -> PageIR:
    page_lines = make_page_lines(
        [make_line(line_id, text, bbox=bbox, paragraph=0)],
        page=page,
    )
    layout = make_layout(page_lines, [(block_type, (line_id,), bbox)])
    return page_ir_from_layout(page_lines, layout, source="native")


def test_can_merge_cross_page_positive() -> None:
    previous = page_with_block_type(1, "The paragraph continues", "paragraph")
    following = page_with_block_type(2, "onto the next page.", "paragraph")

    assert can_merge_cross_page(previous, following)


def test_can_merge_cross_page_requires_unfinished_previous_sentence() -> None:
    previous = page_with_block_type(1, "The paragraph ends here.", "paragraph")
    following = page_with_block_type(2, "onto the next page.", "paragraph")

    assert not can_merge_cross_page(previous, following)


def test_can_merge_cross_page_requires_lowercase_continuation() -> None:
    previous = page_with_block_type(1, "The paragraph continues", "paragraph")
    following = page_with_block_type(2, "Onto the next page.", "paragraph")

    assert not can_merge_cross_page(previous, following)


def test_can_merge_cross_page_rejects_header_footer_and_other_types() -> None:
    previous = page_with_block_type(1, "The paragraph continues", "paragraph")
    following = page_with_block_type(2, "onto the next page.", "paragraph")
    footer = page_with_block_type(1, "the footer text", "footer")
    header = page_with_block_type(2, "the header text", "header")
    list_item = page_with_block_type(1, "a list item continuation", "list_item")

    assert not can_merge_cross_page(footer, following)
    assert not can_merge_cross_page(previous, header)
    assert not can_merge_cross_page(list_item, following)


def test_can_merge_cross_page_rejects_empty_pages() -> None:
    previous = page_with_block_type(1, "The paragraph continues", "paragraph")
    following = page_with_block_type(2, "onto the next page.", "paragraph")
    empty = page_ir_from_layout(make_page_lines([], page=2), source="native")

    assert not can_merge_cross_page(empty, following)
    assert not can_merge_cross_page(previous, empty)
