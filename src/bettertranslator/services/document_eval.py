"""Deterministic evaluation harness for the document-understanding pipeline.

The harness owns four responsibilities:

* the checked-in corpus schema (lines, blocks, gold paragraph IDs and bboxes),
* deterministic synthetic PDF generation (native, scanned and mixed pages),
* metric computation over the production ``PageIR``, and
* Markdown/JSON report rendering.

Gold annotations come from the corpus manifest.  Line/block bounding boxes are
declared in the manifest and were calibrated once from PyMuPDF's raw native
text extraction of the generated PDF, before layout or IR code runs.  The
metrics are descriptive: no quality threshold or pass/fail gate lives here.
"""

from __future__ import annotations

import difflib
import json
import math
import platform
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from statistics import fmean
from typing import Any, Final, Literal, cast

import pymupdf as fitz
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__ as PACKAGE_VERSION
from .document_ir import IR_VERSION, BlockIR, ElementType, PageIR
from .document_layout import LAYOUT_VERSION
from .ocr_service import OcrService
from .page_service import MIXED_MAX_NATIVE_COVERAGE, PageService
from .pdf_service import PdfService

BBox = tuple[float, float, float, float]
Point = tuple[float, float]

SCHEMA_VERSION = 1
LINE_MATCH_THRESHOLD = 0.6
SCAN_RENDER_SCALE = 2.0
MIXED_RENDER_SCALE = 2.0
MIXED_REGION_MARGIN = 6.0
DETAIL_TEXT_LIMIT = 160

METRIC_NAMES: Final[tuple[str, ...]] = (
    "text_coverage",
    "cer",
    "line_match_rate",
    "reading_order_accuracy",
    "block_type_accuracy",
    "paragraph_precision",
    "paragraph_recall",
    "paragraph_f1",
    "anchor_coverage",
    "anchor_iou_mean",
    "anchor_broken",
)

REQUIRED_CASE_IDS: Final[tuple[str, ...]] = (
    "native-single-column",
    "native-two-column",
    "native-caption",
    "native-table",
    "native-header-footer-footnote",
    "native-list",
    "resume-title-body",
    "scanned-single-column",
)

OPTIONAL_CASE_IDS: Final[tuple[str, ...]] = ("mixed-region-ocr",)

NOTES: Final[tuple[str, ...]] = (
    "当前为规则基线，未设通过阈值；所有指标仅记录，不用于判定通过或失败。",
    "仓库内无真实课件/扫描样本，真实文档准确率未验证；可用 --samples DIR 追加标注样本。",
    "金标准文本与块结构来自语料清单；行/块 bbox 来自清单，"
    "由生成 PDF 的 PyMuPDF 原始文本提取校准，未使用布局/IR 代码。",
    "行匹配使用归一化文本的 SequenceMatcher 相似度，阈值 0.6；该阈值仅用于配对，不是质量门禁。",
    "扫描/混合用例走内置 PP-OCRv6 Small OCR 路径；--no-ocr 时跳过并标记。",
)


# ---------------------------------------------------------------------------
# Corpus schema
# ---------------------------------------------------------------------------


class LineDef(BaseModel):
    """One expected physical line and the parameters used to draw it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    bbox: BBox
    origin: Point
    font_size: float = Field(default=11.0, gt=0)
    bold: bool = False
    paragraph: int = Field(ge=0)


class BlockDef(BaseModel):
    """Expected block with a fixed reading order and semantic type."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: ElementType
    reading_order: int = Field(ge=0)
    render: Literal["native", "image"] = "native"
    lines: list[LineDef] = Field(min_length=1)


class PageDef(BaseModel):
    """One expected page; ``page`` is the 1-based PDF page number."""

    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    blocks: list[BlockDef] = Field(default_factory=list)


class CaseDef(BaseModel):
    """One evaluation case: generated synthetic PDF or annotated real PDF."""

    model_config = ConfigDict(extra="forbid")

    id: str = ""
    kind: Literal["native", "scanned", "mixed", "sample"] = "sample"
    description: str = ""
    pages: list[PageDef]
    # Samples point at a real PDF; never serialized.
    pdf_path: Path | None = Field(default=None, exclude=True)


class CorpusDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    cases: list[CaseDef]


# ---------------------------------------------------------------------------
# Result schema
# ---------------------------------------------------------------------------


class Environment(BaseModel):
    python: str
    pymupdf: str
    rapidocr: str
    onnxruntime: str
    opencv: str
    pydantic: str
    bettertranslator: str
    ir_version: str
    layout_version: str


class CorpusInfo(BaseModel):
    path: str
    case_count: int
    real_sample_count: int
    real_sample_ids: list[str] = Field(default_factory=list)
    skipped_sample_ids: list[str] = Field(default_factory=list)
    no_ocr: bool = False


class MatchingInfo(BaseModel):
    normalization: str = "NFKC + whitespace collapse"
    line_similarity_threshold: float = LINE_MATCH_THRESHOLD
    block_mapping: str = "greedy one-to-one by matched-line count"
    gold_bbox_source: str = (
        "corpus manifest; calibrated from PyMuPDF raw native extraction before layout"
    )


class PageResult(BaseModel):
    page: int
    status: Literal["evaluated", "skipped"] = "evaluated"
    skip_reason: str | None = None
    source: str | None = None
    expected_blocks: int = 0
    predicted_blocks: int = 0
    expected_lines: int = 0
    predicted_lines: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    expected_block_types: list[str] = Field(default_factory=list)
    predicted_block_types: list[str] = Field(default_factory=list)
    block_matches: list[dict[str, Any]] = Field(default_factory=list)
    predicted_block_details: list[dict[str, str]] = Field(default_factory=list)
    unmatched_expected_lines: list[str] = Field(default_factory=list)
    unmatched_predicted_lines: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    id: str
    kind: str
    description: str = ""
    status: Literal["evaluated", "skipped"] = "evaluated"
    skip_reason: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    pages: list[PageResult] = Field(default_factory=list)


class Summary(BaseModel):
    evaluated_cases: int
    skipped_cases: list[str] = Field(default_factory=list)
    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)


class EvalResult(BaseModel):
    schema_version: int = SCHEMA_VERSION
    environment: Environment
    corpus: CorpusInfo
    matching: MatchingInfo
    cases: list[CaseResult]
    summary: Summary
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC-normalize and collapse all whitespace runs to single spaces."""

    return " ".join(unicodedata.normalize("NFKC", text).split())


def levenshtein_distance(first: str, second: str) -> int:
    """Return the character-level edit distance between two strings."""

    if len(first) < len(second):
        first, second = second, first
    if not second:
        return len(first)
    previous = list(range(len(second) + 1))
    for row, first_char in enumerate(first, start=1):
        current = [row]
        for column, second_char in enumerate(second, start=1):
            insert = current[column - 1] + 1
            delete = previous[column] + 1
            replace = previous[column - 1] + int(first_char != second_char)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def bbox_iou(first: BBox, second: BBox) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    first_area = max(first[2] - first[0], 0.0) * max(first[3] - first[1], 0.0)
    second_area = max(second[2] - second[0], 0.0) * max(second[3] - second[1], 0.0)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _valid_bbox(bbox: Any) -> bool:
    try:
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError):
        return False
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return False
    x0, y0, x1, y1 = values
    return x1 > x0 and y1 > y0


def _union_bbox(boxes: Sequence[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _round(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0.0 else rounded


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 1.0
    return numerator / denominator


def _shorten(text: str, limit: int = DETAIL_TEXT_LIMIT) -> str:
    normalized = normalize_text(text)
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Corpus loading and validation
# ---------------------------------------------------------------------------


def load_corpus(path: str | Path) -> CorpusDef:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return CorpusDef.model_validate(raw)


def validate_corpus(corpus: CorpusDef) -> None:
    """Raise ``ValueError`` when IDs, references or reading orders are broken."""

    errors: list[str] = []
    if corpus.schema_version != SCHEMA_VERSION:
        errors.append(f"schema_version 必须为 {SCHEMA_VERSION}，实际为 {corpus.schema_version}")

    case_ids: set[str] = set()
    for case in corpus.cases:
        if not case.id:
            errors.append("存在空用例 ID")
        elif case.id in case_ids:
            errors.append(f"用例 ID 重复：{case.id}")
        case_ids.add(case.id)
        if not case.pages:
            errors.append(f"{case.id}: 至少需要一页")
            continue

        page_numbers: set[int] = set()
        block_ids: set[str] = set()
        line_ids: set[str] = set()
        for page in case.pages:
            prefix = f"{case.id}/p{page.page}"
            if page.page in page_numbers:
                errors.append(f"{prefix}: 页码重复")
            page_numbers.add(page.page)
            orders = [block.reading_order for block in page.blocks]
            if sorted(orders) != list(range(len(page.blocks))):
                errors.append(
                    f"{prefix}: reading_order 必须是 0..{len(page.blocks) - 1} 的完整排列"
                )

            for block in page.blocks:
                block_prefix = f"{prefix}/{block.id}"
                if block.id in block_ids:
                    errors.append(f"{block_prefix}: 块 ID 重复")
                block_ids.add(block.id)
                if not block.lines:
                    errors.append(f"{block_prefix}: 块必须至少有一行")
                for line in block.lines:
                    line_prefix = f"{block_prefix}/{line.id}"
                    if line.id in line_ids:
                        errors.append(f"{line_prefix}: 行 ID 重复")
                    line_ids.add(line.id)
                    if not line.text.strip():
                        errors.append(f"{line_prefix}: 文本为空")
                    if not _valid_bbox(line.bbox):
                        errors.append(f"{line_prefix}: bbox 无效 {line.bbox!r}")
                    else:
                        x0, y0, x1, y1 = line.bbox
                        if x0 < -1 or y0 < -1 or x1 > page.width + 1 or y1 > page.height + 1:
                            errors.append(f"{line_prefix}: bbox 超出页面范围")
                    if not all(math.isfinite(value) for value in line.origin):
                        errors.append(f"{line_prefix}: origin 必须是有限数值")

            if case.kind == "mixed":
                renders = {block.render for block in page.blocks}
                if "image" not in renders or "native" not in renders:
                    errors.append(f"{prefix}: mixed 用例必须同时包含 native 与 image 块")
            elif case.kind in {"native", "scanned"} and any(
                block.render != "native" for block in page.blocks
            ):
                errors.append(f"{prefix}: 只有 mixed 用例可以使用 image 渲染块")

    if errors:
        raise ValueError("语料清单校验失败：\n" + "\n".join(errors))


def load_sample_expected(path: str | Path, stem: str) -> CaseDef:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "cases" in raw:
        raise ValueError(f"样本标注应为单个用例对象，而不是语料集合：{path}")
    case = CaseDef.model_validate(raw)
    if not case.pages:
        raise ValueError(f"样本标注没有 pages：{path}")
    if not case.id:
        case = case.model_copy(update={"id": stem})
    if case.kind != "sample":
        case = case.model_copy(update={"kind": "sample"})
    validate_corpus(CorpusDef(cases=[case]))
    return case


def load_samples(directory: str | Path) -> tuple[list[CaseDef], list[tuple[str, str]]]:
    """Load ``<stem>.pdf`` + ``<stem>.expected.json`` pairs.

    PDFs without an expected file are returned as skipped entries; an expected
    file without its PDF is a harness error.
    """

    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"样本目录不存在：{root}")

    cases: list[CaseDef] = []
    skipped: list[tuple[str, str]] = []
    annotated_stems: set[str] = set()
    for expected in sorted(root.glob("*.expected.json")):
        stem = expected.name[: -len(".expected.json")]
        pdf_path = root / f"{stem}.pdf"
        if not pdf_path.is_file():
            raise ValueError(f"样本缺少 PDF：{pdf_path}")
        case = load_sample_expected(expected, stem)
        cases.append(case.model_copy(update={"pdf_path": pdf_path}))
        annotated_stems.add(stem)

    for pdf_path in sorted(root.glob("*.pdf")):
        if pdf_path.stem not in annotated_stems:
            skipped.append((pdf_path.stem, "没有标注文件"))
    return cases, skipped


# ---------------------------------------------------------------------------
# Synthetic PDF generation
# ---------------------------------------------------------------------------


def _font_name(line: LineDef) -> str:
    return "hebo" if line.bold else "helv"


def _draw_lines(page: fitz.Page, blocks: Iterable[BlockDef]) -> None:
    for block in sorted(blocks, key=lambda item: item.reading_order):
        for line in block.lines:
            page.insert_text(
                line.origin,
                line.text,
                fontsize=line.font_size,
                fontname=_font_name(line),
            )


def _render_page_png(
    path: Path,
    page_index: int,
    scale: float,
    clip: BBox | None = None,
) -> bytes:
    document = fitz.open(path)
    try:
        page = document.load_page(page_index)
        clip_rect = fitz.Rect(*clip) if clip is not None else None
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=clip_rect,
            alpha=False,
        )
        return cast(bytes, pixmap.tobytes("png"))
    finally:
        document.close()


def _text_source_pdf(case: CaseDef, path: Path, *, only_image: bool = False) -> None:
    document = fitz.open()
    try:
        for page_def in case.pages:
            page = document.new_page(width=page_def.width, height=page_def.height)
            blocks = (
                [block for block in page_def.blocks if block.render == "image"]
                if only_image
                else page_def.blocks
            )
            _draw_lines(page, blocks)
        document.save(path)
    finally:
        document.close()


def _image_region(page_def: PageDef) -> BBox:
    boxes = [
        line.bbox for block in page_def.blocks if block.render == "image" for line in block.lines
    ]
    if not boxes:
        raise ValueError(f"页码 {page_def.page} 的 mixed 用例没有 image 块")
    union = _union_bbox(boxes)
    return (
        max(0.0, union[0] - MIXED_REGION_MARGIN),
        max(0.0, union[1] - MIXED_REGION_MARGIN),
        min(page_def.width, union[2] + MIXED_REGION_MARGIN),
        min(page_def.height, union[3] + MIXED_REGION_MARGIN),
    )


def write_case_pdf(case: CaseDef, destination: str | Path) -> Path:
    """Generate the deterministic PDF for one corpus case."""

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if case.kind == "sample":
        raise ValueError("真实样本不生成 PDF")
    if not case.pages:
        raise ValueError(f"{case.id}: 至少需要一页")

    if case.kind == "native":
        _text_source_pdf(case, dest)
        return dest

    source_path = dest.with_name(dest.stem + ".source.pdf")
    _text_source_pdf(case, source_path, only_image=case.kind == "mixed")
    try:
        output = fitz.open()
        try:
            for index, page_def in enumerate(case.pages):
                if case.kind == "scanned":
                    png = _render_page_png(source_path, index, SCAN_RENDER_SCALE)
                    page = output.new_page(width=page_def.width, height=page_def.height)
                    page.insert_image(page.rect, stream=png)
                    continue

                region = _image_region(page_def)
                png = _render_page_png(
                    source_path,
                    index,
                    MIXED_RENDER_SCALE,
                    clip=region,
                )
                page = output.new_page(width=page_def.width, height=page_def.height)
                page.insert_image(fitz.Rect(*region), stream=png)
                _draw_lines(page, [block for block in page_def.blocks if block.render == "native"])
            output.save(dest)
        finally:
            output.close()
    finally:
        source_path.unlink(missing_ok=True)
    return dest


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ExpectedLine:
    text: str
    paragraph: int
    block_index: int
    block_id: str
    bbox: BBox


@dataclass(frozen=True, slots=True)
class _ExpectedBlock:
    id: str
    type: str
    reading_order: int
    bbox: BBox
    lines: tuple[_ExpectedLine, ...]


def _expected_page(page_def: PageDef) -> tuple[list[_ExpectedBlock], list[_ExpectedLine]]:
    blocks: list[_ExpectedBlock] = []
    all_lines: list[_ExpectedLine] = []
    for block in sorted(page_def.blocks, key=lambda item: item.reading_order):
        lines = tuple(
            _ExpectedLine(
                text=line.text,
                paragraph=line.paragraph,
                block_index=len(blocks),
                block_id=block.id,
                bbox=line.bbox,
            )
            for line in block.lines
        )
        blocks.append(
            _ExpectedBlock(
                id=block.id,
                type=block.type,
                reading_order=block.reading_order,
                bbox=_union_bbox([line.bbox for line in lines]),
                lines=lines,
            )
        )
        all_lines.extend(lines)
    return blocks, all_lines


def ordered_blocks(page: PageIR) -> list[BlockIR]:
    """Return blocks in ``page.reading_order``, appending any unreferenced blocks."""

    by_id = {block.block_id: block for block in page.blocks}
    ordered = [by_id[block_id] for block_id in page.reading_order if block_id in by_id]
    seen = {block.block_id for block in ordered}
    ordered.extend(
        sorted(
            (block for block in page.blocks if block.block_id not in seen),
            key=lambda block: (block.reading_order, block.block_id),
        )
    )
    return ordered


def _line_similarity(first: str, second: str) -> float:
    return difflib.SequenceMatcher(None, first, second, autojunk=False).ratio()


def _match_lines(
    expected: Sequence[_ExpectedLine],
    predicted: Sequence[str],
) -> dict[int, int]:
    """Greedy one-to-one line matching by normalized text similarity."""

    candidates: list[tuple[float, int, int]] = []
    for expected_index, line in enumerate(expected):
        expected_text = normalize_text(line.text)
        for predicted_index, predicted_text in enumerate(predicted):
            similarity = _line_similarity(
                expected_text,
                normalize_text(predicted_text),
            )
            if similarity >= LINE_MATCH_THRESHOLD:
                candidates.append((similarity, expected_index, predicted_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matches: dict[int, int] = {}
    used_predicted: set[int] = set()
    for _similarity, expected_index, predicted_index in candidates:
        if expected_index in matches or predicted_index in used_predicted:
            continue
        matches[expected_index] = predicted_index
        used_predicted.add(predicted_index)
    return matches


def _map_blocks(
    expected_blocks: Sequence[_ExpectedBlock],
    expected_lines: Sequence[_ExpectedLine],
    predicted_block_index: Sequence[int],
    matches: Mapping[int, int],
) -> dict[int, int]:
    """Map expected blocks to predicted blocks by matched-line overlap."""

    counts: dict[int, Counter[int]] = {}
    for expected_index, predicted_index in matches.items():
        expected_block = expected_lines[expected_index].block_index
        predicted_block = predicted_block_index[predicted_index]
        counts.setdefault(expected_block, Counter())[predicted_block] += 1

    candidates: list[tuple[int, int, int]] = []
    for expected_block, counter in counts.items():
        for predicted_block, score in counter.items():
            candidates.append((-score, expected_block, predicted_block))
    candidates.sort()

    mapping: dict[int, int] = {}
    used_predicted: set[int] = set()
    for _negative_score, expected_block, predicted_block in candidates:
        if expected_block in mapping or predicted_block in used_predicted:
            continue
        mapping[expected_block] = predicted_block
        used_predicted.add(predicted_block)
    return mapping


def _lcs_length(first: Sequence[int], second: Sequence[int]) -> int:
    if not first or not second:
        return 0
    previous = [0] * (len(second) + 1)
    for first_value in first:
        current = [0]
        for index, second_value in enumerate(second, start=1):
            if first_value == second_value:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def evaluate_page(expected_page: PageDef, predicted: PageIR) -> PageResult:
    """Compute every contract metric for one page (descriptive only)."""

    expected_blocks, expected_lines = _expected_page(expected_page)
    predicted_blocks = ordered_blocks(predicted)
    predicted_lines = [line for block in predicted_blocks for line in block.lines]
    predicted_block_index: list[int] = [
        block_index for block_index, block in enumerate(predicted_blocks) for _line in block.lines
    ]

    expected_text = normalize_text("\n".join(line.text for line in expected_lines))
    predicted_text = normalize_text("\n".join(line.text for line in predicted_lines))

    expected_counter = Counter(expected_text)
    predicted_counter = Counter(predicted_text)
    if expected_text:
        covered = sum((expected_counter & predicted_counter).values())
        text_coverage = covered / len(expected_text)
    else:
        text_coverage = 1.0

    distance = levenshtein_distance(expected_text, predicted_text)
    cer = distance / len(expected_text) if expected_text else (0.0 if not predicted_text else 1.0)

    matches = _match_lines(expected_lines, [line.text for line in predicted_lines])
    line_match_rate = len(matches) / len(expected_lines) if expected_lines else 1.0

    block_mapping = _map_blocks(
        expected_blocks,
        expected_lines,
        predicted_block_index,
        matches,
    )
    if not expected_blocks:
        block_type_accuracy = 1.0
    elif not block_mapping:
        block_type_accuracy = 0.0
    else:
        correct = sum(
            1
            for expected_index, predicted_index in block_mapping.items()
            if expected_blocks[expected_index].type == predicted_blocks[predicted_index].type
        )
        block_type_accuracy = correct / len(block_mapping)

    expected_sequence = list(range(len(expected_blocks)))
    predicted_to_expected = {
        predicted_index: expected_index for expected_index, predicted_index in block_mapping.items()
    }
    observed = [
        predicted_to_expected[index]
        for index in range(len(predicted_blocks))
        if index in predicted_to_expected
    ]
    if expected_blocks:
        reading_order_accuracy = _lcs_length(observed, expected_sequence) / len(expected_blocks)
    else:
        reading_order_accuracy = 1.0

    true_positive = false_positive = false_negative = 0
    for index in range(len(expected_lines) - 1):
        if index not in matches or index + 1 not in matches:
            continue
        first = expected_lines[index]
        second = expected_lines[index + 1]
        first_predicted_block = predicted_block_index[matches[index]]
        second_predicted_block = predicted_block_index[matches[index + 1]]
        expected_boundary = first.paragraph != second.paragraph
        predicted_boundary = first_predicted_block != second_predicted_block
        if expected_boundary and predicted_boundary:
            true_positive += 1
        elif predicted_boundary:
            false_positive += 1
        elif expected_boundary:
            false_negative += 1

    paragraph_precision = _safe_ratio(
        true_positive,
        true_positive + false_positive,
    )
    paragraph_recall = _safe_ratio(
        true_positive,
        true_positive + false_negative,
    )
    if paragraph_precision + paragraph_recall > 0:
        paragraph_f1 = (
            2 * paragraph_precision * paragraph_recall / (paragraph_precision + paragraph_recall)
        )
    else:
        paragraph_f1 = 0.0

    anchor_counts = Counter(block.anchor_id for block in predicted_blocks if block.anchor_id)
    valid_anchors = 0
    broken_anchors = 0
    for block in predicted_blocks:
        anchor_id = block.anchor_id
        anchor_ok = (
            anchor_id is not None
            and anchor_id != ""
            and anchor_counts[anchor_id] == 1
            and predicted.anchors.get(anchor_id) == block.block_id
        )
        if anchor_ok:
            valid_anchors += 1
        if not anchor_ok or not _valid_bbox(block.bbox):
            broken_anchors += 1
    anchor_coverage = valid_anchors / len(predicted_blocks) if predicted_blocks else 1.0

    if block_mapping:
        iou_total = sum(
            bbox_iou(
                expected_blocks[expected_index].bbox,
                predicted_blocks[predicted_index].bbox,
            )
            for expected_index, predicted_index in block_mapping.items()
        )
        anchor_iou_mean = iou_total / len(block_mapping)
    else:
        anchor_iou_mean = 1.0 if not expected_blocks else 0.0

    metrics = {
        "text_coverage": _round(text_coverage),
        "cer": _round(cer),
        "line_match_rate": _round(line_match_rate),
        "reading_order_accuracy": _round(reading_order_accuracy),
        "block_type_accuracy": _round(block_type_accuracy),
        "paragraph_precision": _round(paragraph_precision),
        "paragraph_recall": _round(paragraph_recall),
        "paragraph_f1": _round(paragraph_f1),
        "anchor_coverage": _round(anchor_coverage),
        "anchor_iou_mean": _round(anchor_iou_mean),
        "anchor_broken": _round(float(broken_anchors)),
    }

    block_matches = [
        {
            "expected_id": expected_blocks[expected_index].id,
            "predicted_id": predicted_blocks[predicted_index].block_id,
            "expected_type": expected_blocks[expected_index].type,
            "predicted_type": predicted_blocks[predicted_index].type,
            "iou": _round(
                bbox_iou(
                    expected_blocks[expected_index].bbox,
                    predicted_blocks[predicted_index].bbox,
                )
            ),
        }
        for expected_index, predicted_index in sorted(block_mapping.items())
    ]

    matched_expected = set(matches)
    matched_predicted = set(matches.values())
    return PageResult(
        page=expected_page.page,
        status="evaluated",
        source=predicted.source,
        expected_blocks=len(expected_blocks),
        predicted_blocks=len(predicted_blocks),
        expected_lines=len(expected_lines),
        predicted_lines=len(predicted_lines),
        metrics=metrics,
        expected_block_types=[block.type for block in expected_blocks],
        predicted_block_types=[block.type for block in predicted_blocks],
        block_matches=block_matches,
        predicted_block_details=[
            {
                "id": block.block_id,
                "type": block.type,
                "text": _shorten(block.text),
            }
            for block in predicted_blocks
        ],
        unmatched_expected_lines=[
            line.text for index, line in enumerate(expected_lines) if index not in matched_expected
        ],
        unmatched_predicted_lines=[
            line.text
            for index, line in enumerate(predicted_lines)
            if index not in matched_predicted
        ],
    )


def _aggregate_pages(pages: Sequence[PageResult]) -> dict[str, float]:
    evaluated = [page for page in pages if page.status == "evaluated"]
    if not evaluated:
        return {}
    return {name: _round(fmean(page.metrics[name] for page in evaluated)) for name in METRIC_NAMES}


# ---------------------------------------------------------------------------
# Environment and pipeline execution
# ---------------------------------------------------------------------------


def _package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unavailable"


def _opencv_version() -> str:
    try:
        import cv2
    except ImportError:
        return "unavailable"
    return str(cv2.__version__)


def collect_environment() -> Environment:
    return Environment(
        python=platform.python_version(),
        pymupdf=_package_version("pymupdf"),
        rapidocr=_package_version("rapidocr"),
        onnxruntime=_package_version("onnxruntime"),
        opencv=_opencv_version(),
        pydantic=_package_version("pydantic"),
        bettertranslator=PACKAGE_VERSION,
        ir_version=IR_VERSION,
        layout_version=LAYOUT_VERSION,
    )


def _native_coverage(lines: Iterable[Any], width: float, height: float) -> float:
    page_area = width * height
    if page_area <= 0:
        return 1.0
    covered = 0.0
    for line in lines:
        x0 = max(0.0, min(line.bbox[0], width))
        y0 = max(0.0, min(line.bbox[1], height))
        x1 = max(0.0, min(line.bbox[2], width))
        y1 = max(0.0, min(line.bbox[3], height))
        covered += max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
    return min(covered / page_area, 1.0)


def _page_requires_ocr(pdf: PdfService, doc_id: str, page: int) -> bool:
    data = pdf.extract_page_data(doc_id, page)
    if data.lines is None:
        return True
    if data.image_regions:
        coverage = _native_coverage(data.lines.lines, data.width, data.height)
        return coverage < MIXED_MAX_NATIVE_COVERAGE
    return False


def _evaluate_pdf_case(
    case: CaseDef,
    path: Path,
    pdf: PdfService,
    service: PageService,
    *,
    no_ocr: bool,
) -> CaseResult:
    info = pdf.open(path)
    pages: list[PageResult] = []
    for page_def in sorted(case.pages, key=lambda item: item.page):
        if page_def.page > info.page_count:
            raise ValueError(f"{case.id}: 期望页码 {page_def.page} 超出 PDF 页数 {info.page_count}")
        if no_ocr and _page_requires_ocr(pdf, info.doc_id, page_def.page):
            pages.append(
                PageResult(
                    page=page_def.page,
                    status="skipped",
                    skip_reason="--no-ocr：该页需要 OCR",
                )
            )
            continue
        predicted = service.get_page_ir(info.doc_id, page_def.page)
        pages.append(evaluate_page(page_def, predicted))

    evaluated = [page for page in pages if page.status == "evaluated"]
    if not evaluated:
        return CaseResult(
            id=case.id,
            kind=case.kind,
            description=case.description,
            status="skipped",
            skip_reason="所有页均因 --no-ocr 跳过",
            pages=pages,
        )
    return CaseResult(
        id=case.id,
        kind=case.kind,
        description=case.description,
        status="evaluated",
        metrics=_aggregate_pages(pages),
        pages=pages,
    )


def _evaluate_cases(
    cases: Sequence[CaseDef],
    *,
    no_ocr: bool,
    work_dir: Path,
) -> list[CaseResult]:
    pdf = PdfService()
    ocr = OcrService()
    service = PageService(pdf, ocr)
    results: list[CaseResult] = []
    try:
        for case in sorted(cases, key=lambda item: item.id):
            if case.kind in {"scanned", "mixed"} and no_ocr:
                results.append(
                    CaseResult(
                        id=case.id,
                        kind=case.kind,
                        description=case.description,
                        status="skipped",
                        skip_reason="--no-ocr：跳过需要 OCR 的用例",
                    )
                )
                continue
            if case.kind == "sample":
                if case.pdf_path is None:
                    raise ValueError(f"{case.id}: 真实样本缺少 PDF 路径")
                path = case.pdf_path
            else:
                path = write_case_pdf(case, work_dir / f"{case.id}.pdf")
            results.append(
                _evaluate_pdf_case(
                    case,
                    path,
                    pdf,
                    service,
                    no_ocr=no_ocr,
                )
            )
    finally:
        service.close()
        ocr.close()
        pdf.close()
    return results


def _summarize(results: Sequence[CaseResult]) -> Summary:
    evaluated = [case for case in results if case.status == "evaluated"]
    metrics: dict[str, dict[str, float]] = {}
    for name in METRIC_NAMES:
        values = [case.metrics[name] for case in evaluated if name in case.metrics]
        if values:
            metrics[name] = {
                "mean": _round(fmean(values)),
                "min": _round(min(values)),
            }
    return Summary(
        evaluated_cases=len(evaluated),
        skipped_cases=[case.id for case in results if case.status != "evaluated"],
        metrics=metrics,
    )


def evaluate(
    corpus: CorpusDef,
    *,
    corpus_label: str = "",
    sample_cases: Sequence[CaseDef] = (),
    skipped_samples: Sequence[tuple[str, str]] = (),
    no_ocr: bool = False,
    work_dir: str | Path | None = None,
) -> EvalResult:
    """Run every case and return the structured, deterministic result."""

    all_cases = [*corpus.cases, *sample_cases]
    ids = [case.id for case in all_cases]
    if len(set(ids)) != len(ids):
        raise ValueError("用例 ID 重复，无法合并语料与真实样本")

    def run(directory: Path) -> list[CaseResult]:
        results = _evaluate_cases(all_cases, no_ocr=no_ocr, work_dir=directory)
        results.extend(
            CaseResult(
                id=case_id,
                kind="sample",
                status="skipped",
                skip_reason=reason,
            )
            for case_id, reason in skipped_samples
        )
        results.sort(key=lambda case: case.id)
        return results

    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="bettertranslator-eval-") as temp:
            results = run(Path(temp))
    else:
        directory = Path(work_dir)
        directory.mkdir(parents=True, exist_ok=True)
        results = run(directory)

    return EvalResult(
        environment=collect_environment(),
        corpus=CorpusInfo(
            path=corpus_label,
            case_count=len(corpus.cases),
            real_sample_count=len(sample_cases),
            real_sample_ids=[case.id for case in sample_cases],
            skipped_sample_ids=[case_id for case_id, _reason in skipped_samples],
            no_ocr=no_ocr,
        ),
        matching=MatchingInfo(),
        cases=results,
        summary=_summarize(results),
        notes=list(NOTES),
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def render_json(result: EvalResult) -> str:
    payload = result.model_dump(mode="json")
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _format_metric(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.4f}"


def _case_row(case: CaseResult) -> str:
    if case.status != "evaluated":
        return (
            f"| `{case.id}` | {case.kind} | skipped | — | — | — | — | — | — | — | — | — | — |"
            " — | — |"
        )
    metrics = case.metrics
    expected_blocks = sum(page.expected_blocks for page in case.pages if page.status == "evaluated")
    predicted_blocks = sum(
        page.predicted_blocks for page in case.pages if page.status == "evaluated"
    )
    expected_lines = sum(page.expected_lines for page in case.pages if page.status == "evaluated")
    predicted_lines = sum(page.predicted_lines for page in case.pages if page.status == "evaluated")
    sources = sorted({page.source or "—" for page in case.pages if page.status == "evaluated"})
    source = ",".join(sources)
    paragraph = (
        f"{metrics['paragraph_precision']:.4f}/"
        f"{metrics['paragraph_recall']:.4f}/"
        f"{metrics['paragraph_f1']:.4f}"
    )
    return (
        f"| `{case.id}` | {case.kind} | evaluated | {source} "
        f"| {_format_metric(metrics['text_coverage'])} "
        f"| {_format_metric(metrics['cer'])} "
        f"| {_format_metric(metrics['line_match_rate'])} "
        f"| {_format_metric(metrics['reading_order_accuracy'])} "
        f"| {_format_metric(metrics['block_type_accuracy'])} "
        f"| {paragraph} "
        f"| {_format_metric(metrics['anchor_coverage'])} "
        f"| {_format_metric(metrics['anchor_iou_mean'])} "
        f"| {_format_metric(metrics['anchor_broken'])} "
        f"| {expected_blocks}/{predicted_blocks} "
        f"| {expected_lines}/{predicted_lines} |"
    )


def _difference_cases(cases: Sequence[CaseResult]) -> list[CaseResult]:
    """Cases with any observable difference (descriptive, never a gate)."""

    result: list[CaseResult] = []
    for case in cases:
        if case.status != "evaluated":
            continue
        metrics = case.metrics
        differs = (
            metrics["text_coverage"] < 1.0
            or metrics["cer"] > 0.0
            or metrics["line_match_rate"] < 1.0
            or metrics["reading_order_accuracy"] < 1.0
            or metrics["block_type_accuracy"] < 1.0
            or metrics["paragraph_f1"] < 1.0
            or metrics["anchor_coverage"] < 1.0
            or metrics["anchor_broken"] > 0.0
        )
        if differs:
            result.append(case)
    return result


def _render_case_evidence(case: CaseResult) -> list[str]:
    lines = [f"### `{case.id}`", ""]
    lines.append(
        "指标："
        + "、".join(f"{name}={_format_metric(case.metrics.get(name))}" for name in METRIC_NAMES)
    )
    lines.append("")
    for page in case.pages:
        if page.status != "evaluated":
            continue
        lines.append(f"- 页码 {page.page}（source=`{page.source}`）")
        lines.append("  - 期望块类型：" + " → ".join(page.expected_block_types))
        lines.append("  - 预测块类型：" + " → ".join(page.predicted_block_types))
        if page.block_matches:
            pairs = [
                f"{match['expected_type']}→{match['predicted_type']}"
                for match in page.block_matches
            ]
            lines.append("  - 已匹配块类型：" + "、".join(pairs))
        if page.unmatched_expected_lines:
            titles = "; ".join(_shorten(text) for text in page.unmatched_expected_lines[:3])
            lines.append(f"  - 未匹配期望行：{titles}")
        if page.unmatched_predicted_lines:
            titles = "; ".join(_shorten(text) for text in page.unmatched_predicted_lines[:3])
            lines.append(f"  - 未匹配预测行：{titles}")
        merged = [detail for detail in page.predicted_block_details if len(detail["text"]) > 90]
        for detail in merged[:2]:
            lines.append(
                f"  - 预测块 `{detail['id']}`（{detail['type']}）：{_shorten(detail['text'])}"
            )
    lines.append("")
    return lines


def _sample_summary(count: int) -> str:
    return f"已提供 {count} 个" if count else "未提供"


def render_markdown(result: EvalResult) -> str:
    environment = result.environment
    summary = result.summary
    lines: list[str] = [
        "# Document Understanding v2 — 规则基线评测",
        "",
        "> 本文件由 `scripts/document_eval.py` 自动生成；请勿手工编辑。",
        "",
        "**结论说明：** 当前为规则基线，未设通过阈值。以下指标只记录现状，"
        "不表示任何通过/失败结论。仓库内无真实课件/扫描样本，真实文档准确率未验证；"
        "可用 `--samples DIR` 追加标注样本。",
        "",
        "## 环境与版本",
        "",
        "| 组件 | 版本 |",
        "|---|---|",
        f"| Python | {environment.python} |",
        f"| PyMuPDF | {environment.pymupdf} |",
        f"| RapidOCR | {environment.rapidocr} |",
        f"| ONNX Runtime | {environment.onnxruntime} |",
        f"| OpenCV | {environment.opencv} |",
        f"| Pydantic | {environment.pydantic} |",
        f"| BetterTranslator | {environment.bettertranslator} |",
        f"| IR_VERSION | {environment.ir_version} |",
        f"| LAYOUT_VERSION | {environment.layout_version} |",
        "",
        "## 语料与方法",
        "",
        f"- 语料清单：`{result.corpus.path}`，共 {result.corpus.case_count} 个合成用例。",
        "- PDF 在运行时由 PyMuPDF 生成到临时目录，仓库不提交二进制样本。",
        "- 金标准文本、块类型、阅读顺序和段落 ID 来自语料清单；行/块 bbox 来自清单，"
        "由生成 PDF 的 PyMuPDF 原始文本提取校准，未使用布局/IR 代码。",
        f"- 真实标注样本：{_sample_summary(result.corpus.real_sample_count)}。",
    ]
    if result.corpus.real_sample_ids:
        lines.append(
            "  - 样本 ID：" + "、".join(f"`{name}`" for name in result.corpus.real_sample_ids)
        )
    if result.corpus.skipped_sample_ids:
        lines.append(
            "  - 无标注样本：" + "、".join(f"`{name}`" for name in result.corpus.skipped_sample_ids)
        )
    if result.corpus.no_ocr:
        lines.append("- 本次使用 `--no-ocr`：需要 OCR 的用例已跳过并在下表中标记。")
    lines.extend(
        [
            "",
            "文本归一化为 NFKC + 空白折叠。行匹配使用归一化文本的 "
            f"SequenceMatcher 相似度，阈值 {result.matching.line_similarity_threshold}；"
            "该阈值仅用于配对，不是质量门禁。块映射为按匹配行数的一对一贪心映射。",
            "",
            "指标定义：",
            "",
            "- `text_coverage`：期望字符多重集被预测文本覆盖的比例（与顺序无关）。",
            "- `cer`：按阅读顺序拼接后的字符编辑距离 / 期望字符数。",
            "- `line_match_rate`：一对一匹配上的期望行比例。",
            "- `reading_order_accuracy`：已映射块序列与期望块序列的 LCS / 期望块数。",
            "- `block_type_accuracy`：已匹配块中类型一致的比例。",
            "- `paragraph_precision/recall/f1`：期望相邻行对上的段落边界准确率。",
            "- `anchor_coverage`：预测块中锚点非空、唯一且指回自身的比例。",
            "- `anchor_iou_mean`：已匹配块上预测 bbox 与期望 bbox 的平均 IoU。",
            "- `anchor_broken`：锚点缺失/重复/映射不一致或 bbox 无效的预测块数。",
            "",
            "## 逐用例指标",
            "",
            "| 用例 | 类型 | 状态 | source | coverage | CER | line | order | type | P/R/F1 "
            "| anchor_cov | anchor_iou | broken | blocks exp/pred | lines exp/pred |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|",
        ]
    )
    lines.extend(_case_row(case) for case in result.cases)
    lines.extend(
        [
            "",
            "## 汇总（按用例算术平均 / 最小值）",
            "",
            f"- 已评估用例：{summary.evaluated_cases}",
            f"- 跳过用例：{('、'.join(summary.skipped_cases) if summary.skipped_cases else '无')}",
        ]
    )
    for case in result.cases:
        if case.status != "evaluated":
            lines.append(f"  - `{case.id}`：{case.skip_reason or '已跳过'}")
    lines.extend(
        [
            "",
            "| 指标 | mean | min |",
            "|---|---:|---:|",
        ]
    )
    for name in METRIC_NAMES:
        values = summary.metrics.get(name)
        if values is None:
            lines.append(f"| `{name}` | — | — |")
        else:
            lines.append(
                f"| `{name}` | {_format_metric(values['mean'])} | {_format_metric(values['min'])} |"
            )

    differences = _difference_cases(result.cases)
    lines.extend(
        [
            "",
            "## 差异样例（描述性，非门禁）",
            "",
            ("以下用例存在可观测差异；列出期望/预测块序列与未匹配行，仅用于定位当前规则的限制。"),
            "",
        ]
    )
    if differences:
        for case in differences:
            lines.extend(_render_case_evidence(case))
    else:
        lines.extend(["本次运行未观察到指标差异。", ""])

    lines.extend(
        [
            "## 已知限制",
            "",
            "- 语料是确定性合成页面，只覆盖少量版式；真实课件/扫描文档的准确率未验证。",
            "- `resume-title-body` 记录当前已知的标题/正文合并限制，T1 只量化、不修复。",
            "- 表格按平铺 `table` 块评测，不要求单元格结构。",
            "- OCR 用例使用内置 PP-OCRv6 Small，CPU 推理；结果与渲染质量相关。",
            "- 未设置任何质量阈值，指标不能作为回归门禁使用。",
            "",
            "## 复现命令",
            "",
            "```bash",
            "uv run python scripts/document_eval.py",
            "uv run python scripts/document_eval.py --no-ocr",
            "uv run python scripts/document_eval.py --samples <annotated-dir>",
            "```",
            "",
            "连续运行两次应生成字节一致的 JSON 与 Markdown。",
            "",
        ]
    )
    return "\n".join(lines)
