from __future__ import annotations

import math
import statistics
import threading
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path
from typing import Any, cast

from ..models import PageLines, SourceLine
from .errors import OcrUnavailableError
from .tokenizer import tokenize_line

Box = Sequence[Sequence[float]]
BBox = tuple[float, float, float, float]
Entry = tuple[BBox, str, float]

DEDUP_IOU_THRESHOLD = 0.5
PARAGRAPH_GAP_RATIO = 0.75
PARAGRAPH_INDENT_RATIO = 0.75
PARAGRAPH_INDENT_MARGIN_RATIO = 0.25

OCR_DATA_PACKAGE = "bettertranslator"
OCR_DATA_DIRECTORY = ("data", "ocr")
OCR_MODEL_FILES = (
    "PP-OCRv6_det_small.onnx",
    "PP-OCRv6_rec_small.onnx",
    "ppocrv6_dict.txt",
)


def _bbox(box: Box, scale: float) -> BBox:
    xs = [point[0] / scale for point in box]
    ys = [point[1] / scale for point in box]
    return (min(xs), min(ys), max(xs), max(ys))


def _column_split(entries: list[Entry], page_width: float) -> list[list[Entry]]:
    if len(entries) < 4 or page_width <= 0:
        return [entries]
    left = [entry for entry in entries if entry[0][2] < page_width * 0.55]
    right = [entry for entry in entries if entry[0][0] > page_width * 0.45]
    if len(left) >= 2 and len(right) >= 2 and len(left) + len(right) == len(entries):
        max_right = max(entry[0][2] for entry in left)
        min_left = min(entry[0][0] for entry in right)
        if max_right < min_left - page_width * 0.02:
            return [left, right]
    return [entries]


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.split()).casefold()


def _iou(first: BBox, second: BBox) -> float:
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


def _dedupe_entries(
    entries: list[Entry],
    iou_threshold: float = DEDUP_IOU_THRESHOLD,
) -> list[Entry]:
    """Drop overlapping OCR results with the same normalized text.

    Only boxes that overlap (IoU) are treated as duplicates, so repeated text
    elsewhere on the page is preserved. The higher-confidence result wins.
    """

    kept: list[Entry] = []
    kept_keys: list[str] = []
    for entry in entries:
        key = _normalized_text(entry[1])
        duplicate: int | None = None
        for index, kept_key in enumerate(kept_keys):
            if kept_key == key and _iou(entry[0], kept[index][0]) >= iou_threshold:
                duplicate = index
                break
        if duplicate is None:
            kept.append(entry)
            kept_keys.append(key)
        elif entry[2] > kept[duplicate][2]:
            kept[duplicate] = entry
    return kept


def _median_line_height(lines: list[SourceLine]) -> float:
    heights = [line.bbox[3] - line.bbox[1] for line in lines if line.bbox[3] > line.bbox[1]]
    return statistics.median(heights) if heights else 1.0


def _assign_paragraphs(lines: list[SourceLine]) -> None:
    """Assign local paragraph IDs to an ordered column of lines.

    A paragraph break happens when the vertical gap exceeds the line height or
    when a line is indented relative to the column margin (or dedents back to
    it). The metadata is heuristic; it only needs to separate blocks that are
    visibly apart.
    """

    if not lines:
        return
    line_height = max(_median_line_height(lines), 1e-6)
    base_left = min(line.bbox[0] for line in lines)
    paragraph = 0
    previous = lines[0]
    previous.paragraph = paragraph
    for line in lines[1:]:
        gap = line.bbox[1] - previous.bbox[3]
        previous_indent = previous.bbox[0] - base_left
        indent = line.bbox[0] - base_left
        new_paragraph = gap > line_height * PARAGRAPH_GAP_RATIO
        if not new_paragraph:
            margin_limit = line_height * PARAGRAPH_INDENT_MARGIN_RATIO
            indent_limit = line_height * PARAGRAPH_INDENT_RATIO
            if (previous_indent <= margin_limit and indent > indent_limit) or (
                previous_indent > indent_limit and indent <= margin_limit
            ):
                new_paragraph = True
        if new_paragraph:
            paragraph += 1
        line.paragraph = paragraph
        previous = line


def _group_rows(entries: list[Entry]) -> list[list[Entry]]:
    ordered = sorted(
        entries,
        key=lambda entry: ((entry[0][1] + entry[0][3]) / 2, entry[0][0]),
    )
    rows: list[list[Entry]] = []
    for entry in ordered:
        top, bottom = entry[0][1], entry[0][3]
        center_y = (top + bottom) / 2
        placed = False
        for row in rows:
            row_top = min(item[0][1] for item in row)
            row_bottom = max(item[0][3] for item in row)
            row_center = (row_top + row_bottom) / 2
            row_height = max(row_bottom - row_top, 0.0)
            overlap = min(bottom, row_bottom) - max(top, row_top)
            min_height = min(bottom - top, row_bottom - row_top)
            same_band = abs(center_y - row_center) <= max(bottom - top, row_height) * 0.6
            if min_height > 0 and (
                overlap / min_height >= 0.5 or row_top <= center_y <= row_bottom or same_band
            ):
                row.append(entry)
                placed = True
                break
        if not placed:
            rows.append([entry])
    rows.sort(key=lambda row: (min(item[0][1] for item in row), min(item[0][0] for item in row)))
    for row in rows:
        row.sort(key=lambda item: item[0][0])
    return rows


def _row_lines(entries: list[Entry]) -> list[SourceLine]:
    lines: list[SourceLine] = []
    for row in _group_rows(entries):
        text = " ".join(item[1] for item in row)
        tokens = tokenize_line(text)
        if not tokens:
            continue
        bbox = (
            min(item[0][0] for item in row),
            min(item[0][1] for item in row),
            max(item[0][2] for item in row),
            max(item[0][3] for item in row),
        )
        lines.append(SourceLine(id=0, text=text, tokens=tokens, bbox=bbox))
    _assign_paragraphs(lines)
    return lines


def group_ocr_boxes(
    items: list[tuple[Box, str, float]],
    scale: float = 1.0,
    page_width: float = 0.0,
) -> tuple[list[SourceLine], float | None]:
    if scale <= 0:
        raise ValueError("scale 必须大于 0")
    for _, _, score in items:
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"OCR 置信度超出范围：{score}")
    entries: list[Entry] = [
        (_bbox(box, scale), text.strip(), float(score))
        for box, text, score in items
        if text.strip()
    ]
    entries = _dedupe_entries(entries)
    if not entries:
        return [], None
    width = page_width or max(entry[0][2] for entry in entries)
    columns = _column_split(entries, width)
    lines: list[SourceLine] = []
    paragraph_offset = 0
    for column in columns:
        column_lines = _row_lines(column)
        for line in column_lines:
            paragraph = None if line.paragraph is None else line.paragraph + paragraph_offset
            lines.append(line.model_copy(update={"id": len(lines), "paragraph": paragraph}))
        if column_lines:
            local_max = max(line.paragraph for line in column_lines if line.paragraph is not None)
            paragraph_offset += local_max + 1
    mean_conf = sum(entry[2] for entry in entries) / len(entries)
    return lines, mean_conf


def bundled_ocr_dir() -> Path:
    """Return the on-disk directory containing the bundled PP-OCRv6 models."""

    return Path(str(resources.files(OCR_DATA_PACKAGE).joinpath(*OCR_DATA_DIRECTORY)))


def _create_default_engine() -> object:
    from rapidocr import ModelType, OCRVersion, RapidOCR

    data_dir = bundled_ocr_dir()
    missing = [name for name in OCR_MODEL_FILES if not (data_dir / name).is_file()]
    if missing:
        raise OcrUnavailableError("缺少内置 OCR 模型：" + ", ".join(missing))
    params = {
        "Global.use_cls": False,
        "Global.log_level": "warning",
        "Det.model_path": str(data_dir / "PP-OCRv6_det_small.onnx"),
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_path": str(data_dir / "PP-OCRv6_rec_small.onnx"),
        "Rec.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.rec_keys_path": str(data_dir / "ppocrv6_dict.txt"),
    }
    return RapidOCR(params=params)


def _output_items(raw_result: object) -> list[tuple[Box, str, float]]:
    """Normalize RapidOCR outputs and the fake engines used by tests."""

    if isinstance(raw_result, tuple):
        raw_result = raw_result[0]
    if raw_result is None:
        return []
    if hasattr(raw_result, "boxes") or hasattr(raw_result, "txts") or hasattr(raw_result, "scores"):
        boxes = getattr(raw_result, "boxes", None)
        texts = getattr(raw_result, "txts", None)
        scores = getattr(raw_result, "scores", None)
        if boxes is None or texts is None or scores is None:
            return []
        return [
            (box, str(text), float(score))
            for box, text, score in zip(boxes, texts, scores, strict=True)
        ]
    try:
        entries = cast(Iterable[Sequence[Any]], raw_result)
        return [(entry[0], str(entry[1]), float(entry[2])) for entry in entries]
    except TypeError as exc:
        raise TypeError(f"无法识别的 OCR 输出类型：{type(raw_result).__name__}") from exc


class OcrService:
    def __init__(
        self,
        engine_factory: Callable[[], object] | None = None,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-worker")
        self._engine_factory = engine_factory
        self._engine: object | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _get_engine(self) -> object:
        if self._engine is None:
            if self._engine_factory is not None:
                self._engine = self._engine_factory()
            else:
                self._engine = _create_default_engine()
        return self._engine

    def recognize_png(
        self,
        png: bytes,
        page: int,
        width: float,
        height: float,
        scale: float = 1.0,
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> PageLines:
        with self._lock:
            if self._closed:
                raise OcrUnavailableError("OCR 服务已关闭")
            future = self._executor.submit(
                self._recognize_impl,
                png,
                page,
                width,
                height,
                scale,
                offset,
            )
        return future.result()

    def _recognize_impl(
        self,
        png: bytes,
        page: int,
        width: float,
        height: float,
        scale: float,
        offset: tuple[float, float],
    ) -> PageLines:
        if not all(math.isfinite(value) for value in offset):
            raise ValueError("offset 必须为有限数值")
        try:
            engine = self._get_engine()
            raw_result = engine(png)  # type: ignore[operator]
        except OcrUnavailableError:
            raise
        except Exception as exc:
            raise OcrUnavailableError(f"OCR 识别失败：{exc}") from exc
        items = _output_items(raw_result)
        lines, mean_conf = group_ocr_boxes(items, scale=scale, page_width=width)
        dx, dy = float(offset[0]), float(offset[1])
        if dx != 0.0 or dy != 0.0:
            lines = [
                line.model_copy(
                    update={
                        "bbox": (
                            line.bbox[0] + dx,
                            line.bbox[1] + dy,
                            line.bbox[2] + dx,
                            line.bbox[3] + dy,
                        )
                    }
                )
                for line in lines
            ]
        low = mean_conf is not None and mean_conf < 0.6
        return PageLines(
            page=page,
            source="ocr",
            width=width,
            height=height,
            ocr_quality_low=low,
            lines=lines,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=False)
