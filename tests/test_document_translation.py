from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from bettertranslator.models import LineGloss, TokenGloss
from bettertranslator.services.cache import TranslationCache
from bettertranslator.services.document_ir import (
    BBox,
    BlockIR,
    ElementType,
    PageIR,
    SourceKind,
)
from bettertranslator.services.document_translation import (
    MAX_UNIT_CHARS,
    GlossMappingResult,
    TranslationUnit,
    map_unit_glosses,
    synthetic_page_lines,
    units_from_page_ir,
)
from bettertranslator.services.tokenizer import tokenize_line
from bettertranslator.services.translation_service import TranslationService
from tests.conftest import FakeSegmenter, drain
from tests.conftest import make_page_lines as make_plain_page_lines
from tests.test_translation_service import FakeClient, make_completion


def make_block(
    block_id: str,
    block_type: ElementType,
    text: str,
    *,
    page: int = 1,
    reading_order: int = 0,
    bbox: BBox = (10.0, 20.0, 110.0, 40.0),
    anchor_id: str | None = None,
    source_line_ids: tuple[int, ...] = (),
) -> BlockIR:
    return BlockIR(
        block_id=block_id,
        page=page,
        type=block_type,
        bbox=bbox,
        reading_order=reading_order,
        source="native",
        raw_text=text,
        text=text,
        anchor_id=anchor_id,
        source_line_ids=list(source_line_ids),
    )


def make_page(
    blocks: list[BlockIR],
    *,
    page: int = 1,
    source: SourceKind = "native",
    reading_order: list[str] | None = None,
) -> PageIR:
    return PageIR(
        page=page,
        width=595.0,
        height=842.0,
        source=source,
        blocks=blocks,
        reading_order=(
            [block.block_id for block in blocks] if reading_order is None else reading_order
        ),
    )


def long_paragraph_text() -> str:
    return " ".join(["A" * 300 + ".", "B" * 300 + ".", "C" * 300 + "."])


def make_gloss(
    index: int,
    text: str,
    *,
    start: int = 0,
    sentence_zh: str | None = "译文。",
) -> LineGloss:
    return LineGloss(
        id=index,
        tokens=[
            TokenGloss(
                en=text,
                zh="译",
                pos="短语",
                start=start,
                end=start + len(text),
            )
        ],
        sentence_zh=sentence_zh,
    )


def test_units_include_supported_types_and_skip_formula() -> None:
    supported: list[ElementType] = [
        "title",
        "heading",
        "paragraph",
        "list_item",
        "caption",
        "table",
        "header",
        "footer",
        "footnote",
    ]
    skipped: list[ElementType] = ["formula", "figure", "column", "unknown"]
    types = supported + skipped
    blocks = [
        make_block(f"p1.b{index}", block_type, f"Text {block_type}.", reading_order=index)
        for index, block_type in enumerate(types)
    ]
    page_ir = make_page(blocks)

    units = units_from_page_ir(page_ir)

    assert [unit.kind for unit in units] == supported
    expected_ids = [block.block_id for block in blocks[: len(supported)]]
    assert [unit.unit_id for unit in units] == expected_ids
    formula = page_ir.blocks[len(supported)]
    assert formula.type == "formula"
    assert formula.text == "Text formula."
    assert all(unit.block_id != formula.block_id for unit in units)


def test_units_skip_empty_and_whitespace_only_blocks() -> None:
    page_ir = make_page(
        [
            make_block("p1.b0", "paragraph", "", reading_order=0),
            make_block("p1.b1", "heading", " \n\t ", reading_order=1),
            make_block("p1.b2", "paragraph", "Kept.", reading_order=2),
        ]
    )

    units = units_from_page_ir(page_ir)

    assert [unit.text for unit in units] == ["Kept."]
    assert units[0].unit_id == "p1.b2"


def test_unit_text_normalizes_whitespace_and_newlines() -> None:
    page_ir = make_page(
        [make_block("p1.b0", "paragraph", "  First  line.\n\nSecond\tline.  ", reading_order=0)]
    )

    units = units_from_page_ir(page_ir)

    assert len(units) == 1
    assert units[0].text == "First line. Second line."


def test_long_unit_splits_at_sentence_boundaries() -> None:
    text = long_paragraph_text()
    page_ir = make_page(
        [
            make_block(
                "p1.b0",
                "paragraph",
                text,
                reading_order=0,
                anchor_id="p1.anchor",
                source_line_ids=(5, 6, 7),
                bbox=(1.0, 2.0, 3.0, 4.0),
            )
        ]
    )

    units = units_from_page_ir(page_ir)

    assert [unit.unit_id for unit in units] == ["p1.b0#0", "p1.b0#1"]
    assert all(unit.block_id == "p1.b0" for unit in units)
    assert all(unit.kind == "paragraph" for unit in units)
    assert all(len(unit.text) <= MAX_UNIT_CHARS for unit in units)
    assert all(unit.text.endswith(".") for unit in units)
    assert " ".join(unit.text for unit in units) == text
    assert all(unit.anchor_id == "p1.anchor" for unit in units)
    assert all(unit.source_line_ids == (5, 6, 7) for unit in units)
    assert all(unit.bbox == (1.0, 2.0, 3.0, 4.0) for unit in units)


def test_long_unit_splits_at_word_boundaries_without_sentence_breaks() -> None:
    text = " ".join(["word"] * 200)
    page_ir = make_page([make_block("p1.b0", "paragraph", text, reading_order=0)])

    units = units_from_page_ir(page_ir)

    assert len(units) == 2
    assert all(len(unit.text) <= MAX_UNIT_CHARS for unit in units)
    assert all(set(unit.text.split()) == {"word"} for unit in units)
    assert " ".join(unit.text for unit in units) == text


def test_units_follow_reading_order_and_are_deterministic() -> None:
    blocks = [
        make_block("p1.b0", "paragraph", "A.", reading_order=0),
        make_block("p1.b1", "paragraph", "B.", reading_order=1),
        make_block("p1.b2", "paragraph", "C.", reading_order=2),
    ]
    page_ir = make_page(blocks, reading_order=["p1.b2", "p1.b0", "p1.b1"])

    first = units_from_page_ir(page_ir)
    second = units_from_page_ir(page_ir)

    assert [unit.text for unit in first] == ["C.", "A.", "B."]
    assert first == second

    partial = make_page(blocks, reading_order=["p1.b1"])
    assert [unit.text for unit in units_from_page_ir(partial)] == ["B.", "A.", "C."]


def test_empty_page_has_no_units_and_empty_synthetic_lines() -> None:
    page_ir = make_page([], page=3)

    units = units_from_page_ir(page_ir)
    page_lines = synthetic_page_lines(units, page_ir)

    assert units == ()
    assert page_lines.page == 3
    assert page_lines.source == "text"
    assert page_lines.width == 595.0
    assert page_lines.height == 842.0
    assert page_lines.lines == []


def test_synthetic_page_lines_bind_units_in_order() -> None:
    page_ir = make_page(
        [
            make_block("p1.b0", "paragraph", long_paragraph_text(), reading_order=0),
            make_block(
                "p1.b1",
                "heading",
                "A heading",
                reading_order=1,
                bbox=(20.0, 30.0, 200.0, 50.0),
            ),
        ]
    )
    units = units_from_page_ir(page_ir)

    page_lines = synthetic_page_lines(units, page_ir)

    assert [line.id for line in page_lines.lines] == list(range(len(units)))
    assert [line.text for line in page_lines.lines] == [unit.text for unit in units]
    assert [line.tokens for line in page_lines.lines] == [
        tokenize_line(unit.text) for unit in units
    ]
    assert [line.bbox for line in page_lines.lines] == [unit.bbox for unit in units]
    assert all(line.paragraph is None for line in page_lines.lines)
    assert page_lines.page == 1
    assert page_lines.width == 595.0
    assert page_lines.height == 842.0
    assert page_lines.source == "text"


def test_synthetic_page_lines_map_ir_source_to_compatibility_source() -> None:
    for ir_source, page_source in (
        ("native", "text"),
        ("ocr", "ocr"),
        ("mixed", "mixed"),
    ):
        page_ir = make_page(
            [make_block("p1.b0", "paragraph", "Body.", reading_order=0)],
            source=ir_source,
        )
        units = units_from_page_ir(page_ir)

        assert synthetic_page_lines(units, page_ir).source == page_source


def test_map_unit_glosses_combines_parts_and_rebases_offsets() -> None:
    page_ir = make_page(
        [
            make_block(
                "p1.b0",
                "paragraph",
                long_paragraph_text(),
                reading_order=0,
                anchor_id="p1.b0",
                source_line_ids=(1, 2),
            ),
            make_block(
                "p1.b1",
                "heading",
                "Title",
                reading_order=1,
                anchor_id="p1.b1",
                source_line_ids=(9,),
            ),
        ]
    )
    units = units_from_page_ir(page_ir)
    assert [unit.unit_id for unit in units] == ["p1.b0#0", "p1.b0#1", "p1.b1"]

    result = map_unit_glosses(
        units,
        [
            make_gloss(0, "First", sentence_zh="第一句。"),
            make_gloss(1, "Second", sentence_zh="第二句。"),
            make_gloss(2, "Title", sentence_zh="标题。"),
        ],
    )

    assert isinstance(result, GlossMappingResult)
    assert result.unmapped_count == 0
    assert result.rejected_count == 0
    assert [translation.block_id for translation in result.translations] == ["p1.b0", "p1.b1"]

    paragraph, heading = result.translations
    assert paragraph.unit_ids == ("p1.b0#0", "p1.b0#1")
    assert [part.unit_id for part in paragraph.parts] == ["p1.b0#0", "p1.b0#1"]
    assert [part.unit_index for part in paragraph.parts] == [0, 1]
    assert paragraph.text == units[0].text + " " + units[1].text
    assert [token.en for token in paragraph.tokens] == ["First", "Second"]
    second_base = len(units[0].text) + 1
    assert paragraph.tokens[1].start == second_base
    assert paragraph.tokens[1].end == second_base + len("Second")
    assert paragraph.sentence_zh == "第一句。 第二句。"
    assert paragraph.source_line_ids == (1, 2)
    assert paragraph.anchor_id == "p1.b0"

    assert heading.unit_ids == ("p1.b1",)
    assert heading.parts[0].unit_index == 2
    assert heading.tokens[0].start == 0
    assert heading.sentence_zh == "标题。"

    assert sum(len(translation.tokens) for translation in result.translations) == 3


def test_map_unit_glosses_reports_rejected_duplicate_and_missing_ids() -> None:
    page_ir = make_page(
        [
            make_block("p1.b0", "paragraph", "One.", reading_order=0),
            make_block("p1.b1", "paragraph", "Two.", reading_order=1),
            make_block("p1.b2", "heading", "Three", reading_order=2),
        ]
    )
    units = units_from_page_ir(page_ir)

    result = map_unit_glosses(
        units,
        [
            make_gloss(0, "One", sentence_zh="一。"),
            make_gloss(0, "Duplicate", sentence_zh="重复。"),
            make_gloss(3, "Out of range", sentence_zh="越界。"),
            make_gloss(-1, "Negative", sentence_zh="负数。"),
        ],
    )

    assert result.rejected_gloss_ids == (0, 3, -1)
    assert result.rejected_count == 3
    assert result.unmapped_unit_ids == ("p1.b1", "p1.b2")
    assert result.unmapped_count == 2
    assert [translation.block_id for translation in result.translations] == ["p1.b0"]
    assert [token.en for token in result.translations[0].tokens] == ["One"]


def test_map_unit_glosses_keeps_full_block_text_when_a_part_is_unmapped() -> None:
    text = long_paragraph_text()
    page_ir = make_page([make_block("p1.b0", "paragraph", text, reading_order=0)])
    units = units_from_page_ir(page_ir)

    result = map_unit_glosses(units, [make_gloss(0, "First")])

    assert result.unmapped_unit_ids == ("p1.b0#1",)
    assert len(result.translations) == 1
    translation = result.translations[0]
    assert translation.text == text
    assert [part.unit_id for part in translation.parts] == ["p1.b0#0"]
    assert [token.en for token in translation.tokens] == ["First"]


async def _completed(value):
    return value


async def _no_sleep(delay: float) -> None:
    return


async def test_units_flow_through_existing_phrase_pipeline_and_cache(tmp_path) -> None:
    page_ir = make_page(
        [
            make_block("p1.b0", "paragraph", long_paragraph_text(), reading_order=0),
            make_block("p1.b1", "heading", "Title", reading_order=1),
        ]
    )
    units = units_from_page_ir(page_ir)
    page_lines = synthetic_page_lines(units, page_ir)
    client = FakeClient(lambda user, call: _completed(make_completion(user, sentence_zh="译文。")))
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        segmenter=FakeSegmenter(),
        sleep=_no_sleep,
    )

    def glosses_from(events) -> list[LineGloss]:
        return [
            LineGloss.model_validate(item)
            for event in events
            if event.event == "chunk"
            for item in event.data["lines"]
        ]

    events = await drain(service, page_lines, granularity="phrase", sentence=True)
    event_names = [event.event for event in events]
    assert event_names[0] == "meta"
    assert event_names[-1] == "done"
    assert event_names.count("chunk") >= 1
    assert "chunk_error" not in event_names
    assert "error" not in event_names
    first_calls = len(client.calls)
    result = map_unit_glosses(units, glosses_from(events))
    assert result.unmapped_count == 0
    assert result.rejected_count == 0
    assert [translation.block_id for translation in result.translations] == ["p1.b0", "p1.b1"]
    assert len(result.translations[0].parts) == 2
    assert result.translations[0].sentence_zh == "译文。 译文。"

    cached = await drain(service, page_lines, granularity="phrase", sentence=True)
    assert len(client.calls) == first_calls
    assert cached[-1].data["cached_chunks"] == event_names.count("chunk")


async def test_existing_line_translation_is_unchanged(tmp_path) -> None:
    page = make_plain_page_lines(["The cat.", "The dog."])
    client = FakeClient(lambda user, call: _completed(make_completion(user, sentence_zh="行译。")))
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        segmenter=FakeSegmenter(),
        sleep=_no_sleep,
    )

    events = await drain(service, page, granularity="phrase", sentence=True)

    chunks = [event for event in events if event.event == "chunk"]
    assert len(chunks) == 1
    assert [line["id"] for line in chunks[0].data["lines"]] == [0, 1]
    assert all(line["sentence_zh"] == "行译。" for line in chunks[0].data["lines"])
    assert events[-1].event == "done"


def test_translation_unit_is_frozen() -> None:
    unit = TranslationUnit(
        unit_id="u",
        block_id="b",
        page=1,
        kind="paragraph",
        text="Text.",
        bbox=(0, 0, 1, 1),
        anchor_id=None,
        source_line_ids=(),
    )
    with pytest.raises(FrozenInstanceError):
        unit.text = "Changed"  # type: ignore[misc]
