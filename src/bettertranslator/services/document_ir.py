"""Document IR types and the PageLines compatibility adapter.

The IR is the stable cross-layer contract for layout, translation and rendering.
It depends on the rule-based layout types but has no dependency on OCR, the API
or service integrations.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from ..models import PageLines, SourceLine
from .document_layout import PageLayout, detect_page_layout
from .document_paragraphs import (
    block_text,
    is_sentence_terminal,
    split_paragraph_lines,
    starts_lowercase,
)

BBox = tuple[float, float, float, float]

ElementType = Literal[
    "title",
    "heading",
    "paragraph",
    "list_item",
    "table",
    "figure",
    "caption",
    "formula",
    "header",
    "footer",
    "footnote",
    "column",
    "unknown",
]
SourceKind = Literal["native", "ocr", "mixed"]
PageSource = SourceKind | Literal["text"]

IR_VERSION = "1"


class QualityReport(BaseModel):
    """Page/region image quality metrics produced by the preprocessing gate."""

    score: float | None = Field(default=None, ge=0, le=1)
    needs_enhancement: bool = False
    laplacian_variance: float | None = None
    tenengrad: float | None = None
    skew_degrees: float | None = None
    orientation: int | None = None
    noise: float | None = None
    contrast: float | None = None
    resolution_dpi: float | None = None
    flags: list[str] = Field(default_factory=list)


class SpanIR(BaseModel):
    span_id: str | None = None
    text: str
    bbox: BBox
    order: int = 0
    font_name: str | None = None
    font_size: float | None = None
    bold: bool = False
    italic: bool = False
    color: str | None = None
    source: SourceKind
    confidence: float | None = Field(default=None, ge=0, le=1)


class LineIR(BaseModel):
    line_id: str
    page: int = Field(ge=0)
    bbox: BBox
    text: str
    raw_text: str
    order: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)
    source: SourceKind
    spans: list[SpanIR] = Field(default_factory=list)
    source_line_ids: list[int] = Field(default_factory=list)


class TableCellIR(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    rowspan: int = Field(default=1, ge=1)
    colspan: int = Field(default=1, ge=1)
    bbox: BBox | None = None
    text: str = ""
    lines: list[LineIR] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)


class TableIR(BaseModel):
    rows: int = Field(ge=0)
    cols: int = Field(ge=0)
    cells: list[TableCellIR] = Field(default_factory=list)
    header_rows: int = Field(default=0, ge=0)


class BlockIR(BaseModel):
    block_id: str
    page: int = Field(ge=0)
    type: ElementType = "paragraph"
    bbox: BBox
    reading_order: int = Field(ge=0)
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    source: SourceKind
    raw_text: str = ""
    text: str = ""
    lines: list[LineIR] = Field(default_factory=list)
    table: TableIR | None = None
    image_ref: str | None = None
    anchor_id: str | None = None
    source_line_ids: list[int] = Field(default_factory=list)


class RegionIR(BaseModel):
    region_id: str
    page: int = Field(ge=0)
    bbox: BBox
    kind: ElementType = "unknown"
    reading_order: int = Field(ge=0)
    block_ids: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)


class PageIR(BaseModel):
    page: int = Field(ge=0)
    width: float = Field(ge=0)
    height: float = Field(ge=0)
    rotation: float = 0.0
    source: SourceKind
    quality: QualityReport | None = None
    blocks: list[BlockIR] = Field(default_factory=list)
    regions: list[RegionIR] = Field(default_factory=list)
    reading_order: list[str] = Field(default_factory=list)
    anchors: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    doc_id: str
    page_count: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    pipeline_version: str = IR_VERSION
    pages: list[PageIR] = Field(default_factory=list)


def _normalize_source(source: PageSource) -> SourceKind:
    if source == "text":
        return "native"
    return source


def _digest(*parts: object) -> str:
    payload = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _line_ir(page: int, order: int, line: SourceLine, source: SourceKind) -> LineIR:
    line_id = f"p{page}.l{order}.{_digest(page, order, line.id, line.bbox, line.text, source)}"
    span = SpanIR(
        span_id=f"{line_id}.s0",
        text=line.text,
        bbox=line.bbox,
        source=source,
    )
    return LineIR(
        line_id=line_id,
        page=page,
        bbox=line.bbox,
        text=line.text,
        raw_text=line.text,
        order=order,
        source=source,
        spans=[span],
        source_line_ids=[line.id],
    )


def _union_bbox(boxes: list[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _group_lines(page_lines: PageLines, lines: list[LineIR]) -> list[list[LineIR]]:
    groups: list[list[LineIR]] = []
    for index, source_line in enumerate(page_lines.lines):
        previous = page_lines.lines[index - 1].paragraph if index else None
        if source_line.paragraph is not None and previous == source_line.paragraph:
            groups[-1].append(lines[index])
        else:
            groups.append([lines[index]])
    return groups


def ir_from_page_lines(
    page_lines: PageLines,
    *,
    source: PageSource,
    quality: QualityReport | None = None,
) -> PageIR:
    """Build a PageIR from an existing PageLines without changing its data.

    Each SourceLine becomes one LineIR. Consecutive SourceLines sharing the same
    non-null paragraph become one paragraph BlockIR; lines without a paragraph
    stay in their own block. IDs and reading order are deterministic.
    """
    page_source = _normalize_source(source)
    lines = [
        _line_ir(page_lines.page, order, line, page_source)
        for order, line in enumerate(page_lines.lines)
    ]

    blocks: list[BlockIR] = []
    for block_order, group in enumerate(_group_lines(page_lines, lines)):
        block_id = (
            f"p{page_lines.page}.b{block_order}."
            f"{_digest(page_lines.page, block_order, [line.line_id for line in group])}"
        )
        block = BlockIR(
            block_id=block_id,
            page=page_lines.page,
            type="paragraph",
            bbox=_union_bbox([line.bbox for line in group]),
            reading_order=block_order,
            source=page_source,
            raw_text="\n".join(line.raw_text for line in group),
            text="\n".join(line.text for line in group),
            lines=group,
            anchor_id=f"p{page_lines.page}.b{block_order}",
            source_line_ids=[
                source_line_id for line in group for source_line_id in line.source_line_ids
            ],
        )
        blocks.append(block)

    return PageIR(
        page=page_lines.page,
        width=page_lines.width,
        height=page_lines.height,
        source=page_source,
        quality=quality,
        blocks=blocks,
        reading_order=[block.block_id for block in blocks],
        anchors={
            block.anchor_id: block.block_id for block in blocks if block.anchor_id is not None
        },
    )


def _layout_block_id(
    page: int,
    index: int,
    layout_block_id: str,
    group: list[LineIR],
) -> str:
    digest = _digest(page, index, layout_block_id, [line.line_id for line in group])
    return f"p{page}.b{index}.{digest}"


def page_ir_from_layout(
    page_lines: PageLines,
    layout: PageLayout | None = None,
    *,
    source: PageSource,
    quality: QualityReport | None = None,
) -> PageIR:
    """Build the final ``PageIR`` from a page and its rule-based layout.

    When ``layout`` is omitted it is produced with
    :func:`detect_page_layout`.  Layout block line IDs are resolved to
    ``SourceLine`` objects in layout order, so reading order, source IDs,
    bounding boxes and provenance are preserved.

    ``paragraph`` layout blocks are refined into one or more logical
    paragraphs by :mod:`document_paragraphs`; every other block type keeps one
    ``BlockIR`` matching the layout block.  Tables remain plain ``table``
    blocks with their lines and no invented cell structure.
    """

    page = page_lines.page
    page_source = _normalize_source(source)
    page_layout = layout if layout is not None else detect_page_layout(page_lines)
    source_by_id = {line.id: line for line in page_lines.lines}

    blocks: list[BlockIR] = []
    line_order = 0
    for layout_block in page_layout.blocks:
        try:
            source_lines = [source_by_id[line_id] for line_id in layout_block.line_ids]
        except KeyError as error:
            raise ValueError(
                f"layout block {layout_block.id!r} references unknown line id {error.args[0]!r}"
            ) from error

        line_irs: list[LineIR] = []
        for source_line in source_lines:
            line_irs.append(_line_ir(page, line_order, source_line, page_source))
            line_order += 1

        block_type = cast(ElementType, layout_block.type)
        groups = split_paragraph_lines(
            line_irs,
            block_type=block_type,
            page_width=page_lines.width,
        )
        for group in groups:
            index = len(blocks)
            block = BlockIR(
                block_id=_layout_block_id(page, index, layout_block.id, group),
                page=page,
                type=block_type,
                bbox=_union_bbox([line.bbox for line in group]),
                reading_order=index,
                confidence=layout_block.confidence,
                source=page_source,
                raw_text="\n".join(line.raw_text for line in group),
                text=block_text(group, block_type=block_type),
                lines=group,
                anchor_id=f"p{page}.b{index}",
                source_line_ids=[
                    source_line_id for line in group for source_line_id in line.source_line_ids
                ],
            )
            blocks.append(block)

    return PageIR(
        page=page,
        width=page_lines.width,
        height=page_lines.height,
        source=page_source,
        quality=quality,
        blocks=blocks,
        reading_order=[block.block_id for block in blocks],
        anchors={
            block.anchor_id: block.block_id for block in blocks if block.anchor_id is not None
        },
    )


def _edge_line_text(block: BlockIR, *, first: bool) -> str | None:
    lines = block.lines if first else list(reversed(block.lines))
    for line in lines:
        text = line.text.strip()
        if text:
            return text
    return None


def can_merge_cross_page(previous_page: PageIR, next_page: PageIR) -> bool:
    """Conservatively decide whether two page-boundary paragraphs continue.

    The helper only reports the possibility; it never mutates or merges the
    pages.  The previous page's last block and the next page's first block must
    both be ``paragraph`` blocks (so headers, footers, footnotes, titles and
    tables all veto a merge), the previous paragraph's last line must lack
    sentence-final punctuation, and the next paragraph's first line must start
    with a lowercase letter.
    """

    if not previous_page.blocks or not next_page.blocks:
        return False

    previous = previous_page.blocks[-1]
    following = next_page.blocks[0]
    if previous.type != "paragraph" or following.type != "paragraph":
        return False

    previous_text = _edge_line_text(previous, first=False)
    following_text = _edge_line_text(following, first=True)
    if previous_text is None or following_text is None:
        return False

    return not is_sentence_terminal(previous_text) and starts_lowercase(following_text)
