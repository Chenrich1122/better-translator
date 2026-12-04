from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

import pymupdf as fitz

from ..models import DocumentInfo, PageLines, SourceLine
from .errors import (
    DocumentNotFoundError,
    PageOutOfRangeError,
    UnsupportedDocumentError,
)
from .tokenizer import tokenize_line

logger = logging.getLogger(__name__)

T = TypeVar("T")
BBox = tuple[float, float, float, float]
MAX_LINE_CHARS = 600
IMAGE_BLOCK_TYPE = 1
MIN_IMAGE_REGION_AREA_RATIO = 0.01
_OPENING = "([{“‘\"'"
_CLOSING = ",.;:!?)]}\"'”’%°"


@dataclass(frozen=True)
class DocumentHandle:
    doc_id: str
    path: Path
    page_count: int


@dataclass(frozen=True)
class PageData:
    """Native extraction and image regions for one page.

    ``lines`` is the existing native extraction result, including its quality
    gate (``None`` means the page should be OCRed). ``image_regions`` contains
    only non-decorative PyMuPDF image-block bboxes in page points.
    """

    lines: PageLines | None
    width: float
    height: float
    image_regions: list[BBox]


def _join_spans(spans: list[dict]) -> str:
    text = ""
    for span in spans:
        part = str(span.get("text", ""))
        if not part:
            continue
        if (
            text
            and not text[-1].isspace()
            and not part[0].isspace()
            and (text[-1].isalnum() or text[-1] in _CLOSING)
            and (part[0].isalnum() or part[0] in _OPENING)
        ):
            text += " "
        text += part
    return " ".join(text.split())


def split_long_line(text: str, max_chars: int = MAX_LINE_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = text.replace("\n", " ").split(". ")
    chunks: list[str] = []
    current = ""
    for index, sentence in enumerate(sentences):
        if index < len(sentences) - 1:
            sentence += "."
        for word in sentence.split():
            for start in range(0, len(word), max_chars):
                piece = word[start : start + max_chars]
                candidate = f"{current} {piece}".strip()
                if current and len(candidate) > max_chars:
                    chunks.append(current)
                    current = piece
                else:
                    current = candidate
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


# Backwards-compatible alias for tests and existing imports.
_split_long_line = split_long_line


def _item_box(item: Any) -> BBox:
    return cast(BBox, item[0])


def _detect_columns[ItemT](lines: list[ItemT], page_width: float) -> list[list[ItemT]]:
    if len(lines) < 4 or page_width <= 0:
        return [lines]
    left = [item for item in lines if _item_box(item)[2] < page_width * 0.55]
    right = [item for item in lines if _item_box(item)[0] > page_width * 0.45]
    if len(left) < 2 or len(right) < 2 or len(left) + len(right) != len(lines):
        return [lines]
    max_right = max(_item_box(item)[2] for item in left)
    min_left = min(_item_box(item)[0] for item in right)
    if max_right < min_left - page_width * 0.02:
        return [left, right]
    return [lines]


def _x_disjoint(first: BBox, second: BBox) -> bool:
    return first[2] <= second[0] + 0.5 or second[2] <= first[0] + 0.5


def _x_gap(first: BBox, second: BBox) -> float:
    if first[2] <= second[0]:
        return second[0] - first[2]
    if second[2] <= first[0]:
        return first[0] - second[2]
    return 0.0


def _merge_row_lines(
    lines: list[tuple[BBox, str, int]],
    max_gap: float = 60.0,
) -> list[tuple[BBox, str, int]]:
    """Join close disjoint text boxes that share a visual row (e.g. table cells).

    Lines with overlapping x ranges are left separate (split long-line parts).
    A large horizontal gap is treated as a column gutter, not a table cell
    gap, so two-column layouts are not collapsed into one line.
    """

    ordered = sorted(lines, key=lambda item: (_item_box(item)[1], _item_box(item)[0]))
    rows: list[list[tuple[BBox, str, int]]] = []
    for item in ordered:
        box = _item_box(item)
        height = max(box[3] - box[1], 0.0)
        center = (box[1] + box[3]) / 2
        placed = False
        for row in rows:
            row_top = min(_item_box(other)[1] for other in row)
            row_bottom = max(_item_box(other)[3] for other in row)
            row_center = (row_top + row_bottom) / 2
            row_height = max(row_bottom - row_top, 0.0)
            same_band = abs(center - row_center) <= max(height, row_height) * 0.6
            if not same_band:
                continue
            if all(_x_disjoint(box, _item_box(other)) for other in row) and all(
                _x_gap(box, _item_box(other)) <= max_gap for other in row
            ):
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    merged: list[tuple[BBox, str, int]] = []
    for row in rows:
        row.sort(key=lambda item: _item_box(item)[0])
        bbox = (
            min(_item_box(item)[0] for item in row),
            min(_item_box(item)[1] for item in row),
            max(_item_box(item)[2] for item in row),
            max(_item_box(item)[3] for item in row),
        )
        text = " ".join(item[1] for item in row)
        paragraph = min(item[2] for item in row)
        merged.append((bbox, text, paragraph))
    merged.sort(key=lambda item: (_item_box(item)[1], _item_box(item)[0]))
    return merged


def _needs_ocr(lines: list[SourceLine]) -> bool:
    text = "\n".join(line.text for line in lines)
    alnum = sum(ch.isalnum() for ch in text)
    if alnum < 20:
        return True
    total = max(len(text), 1)
    replacement = text.count("�")
    non_printable = sum(1 for ch in text if not ch.isprintable() and ch not in "\n\t")
    if replacement / total > 0.05 or non_printable / total > 0.1:
        return True
    return len(text) > 50 and alnum / total < 0.2


def _page_lines_from_dict(
    data: dict,
    page: int,
    width: float,
    height: float,
) -> PageLines | None:
    raw: list[tuple[BBox, str, int]] = []
    paragraph_index = 0
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        block_lines: list[tuple[BBox, str]] = []
        for line in block.get("lines", []):
            text = _join_spans(line.get("spans", []))
            if not text:
                continue
            bbox_values = tuple(float(value) for value in line.get("bbox", (0, 0, 0, 0)))
            bbox = (bbox_values[0], bbox_values[1], bbox_values[2], bbox_values[3])
            for part in split_long_line(text):
                block_lines.append((bbox, part))
        if not block_lines:
            continue
        # Every PyMuPDF text block is one paragraph; split parts keep the ID.
        for bbox, part in block_lines:
            raw.append((bbox, part, paragraph_index))
        paragraph_index += 1
    raw.sort(key=lambda item: (round(_item_box(item)[1], 1), _item_box(item)[0]))
    columns = _detect_columns(raw, width)
    ordered: list[tuple[BBox, str, int]] = []
    for column in columns:
        ordered.extend(
            _merge_row_lines(
                sorted(
                    column,
                    key=lambda item: (round(_item_box(item)[1], 1), _item_box(item)[0]),
                ),
                max_gap=max(width * 0.12, 1.0),
            )
        )
    paragraph_ids: dict[int, int] = {}
    lines: list[SourceLine] = []
    for bbox, text, block_paragraph in ordered:
        tokens = tokenize_line(text)
        if not tokens:
            continue
        paragraph = paragraph_ids.setdefault(block_paragraph, len(paragraph_ids))
        lines.append(
            SourceLine(
                id=len(lines),
                text=text,
                tokens=tokens,
                bbox=bbox,
                paragraph=paragraph,
            )
        )
    if _needs_ocr(lines):
        return None
    return PageLines(page=page, source="text", width=width, height=height, lines=lines)


def _image_regions_from_dict(
    data: dict,
    width: float,
    height: float,
) -> list[BBox]:
    """Extract significant image-block bboxes from a PyMuPDF text dict.

    Decorative images (area below ``MIN_IMAGE_REGION_AREA_RATIO`` of the page)
    are skipped so icons, rules and bullets do not trigger region OCR. Results
    are clipped to the page and sorted by their top-left corner.
    """

    page_area = width * height
    if page_area <= 0:
        return []
    regions: list[BBox] = []
    for block in data.get("blocks", []):
        if block.get("type") != IMAGE_BLOCK_TYPE:
            continue
        values = block.get("bbox")
        if values is None or len(values) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in values)
        except (TypeError, ValueError):
            continue
        x0 = max(0.0, min(x0, width))
        y0 = max(0.0, min(y0, height))
        x1 = max(0.0, min(x1, width))
        y1 = max(0.0, min(y1, height))
        if x1 <= x0 or y1 <= y0:
            continue
        if (x1 - x0) * (y1 - y0) / page_area < MIN_IMAGE_REGION_AREA_RATIO:
            continue
        regions.append((x0, y0, x1, y1))
    regions.sort(key=lambda bbox: (round(bbox[1], 1), bbox[0]))
    return regions


def _close_quietly(doc: fitz.Document | None) -> None:
    if doc is None:
        return
    try:
        doc.close()
    except Exception:
        logger.debug("关闭 PDF 句柄失败", exc_info=True)


class PdfService:
    def __init__(self, max_open_docs: int = 8, render_cache_size: int = 10) -> None:
        if max_open_docs < 1:
            raise ValueError("max_open_docs 必须至少为 1")
        if render_cache_size < 1:
            raise ValueError("render_cache_size 必须为正数")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-worker")
        self._docs: dict[str, DocumentHandle] = {}
        self._open_docs: OrderedDict[str, fitz.Document] = OrderedDict()
        self._render_cache: OrderedDict[tuple[str, int, float], bytes] = OrderedDict()
        self._max_open_docs = max_open_docs
        self._render_cache_size = render_cache_size
        self._lock = threading.Lock()
        self._closed = False

    def _submit(self, fn: Callable[[], T]) -> T:
        with self._lock:
            if self._closed:
                raise RuntimeError("PDF 服务已关闭")
            future = self._executor.submit(fn)
        return future.result()

    def open(self, path: str | Path) -> DocumentInfo:
        return self._submit(lambda: self._open_impl(path))

    def _open_impl(self, path: str | Path) -> DocumentInfo:
        resolved = Path(path).expanduser().resolve()
        if resolved.suffix.lower() != ".pdf":
            raise UnsupportedDocumentError("只支持 PDF 文件")
        if not resolved.exists():
            raise DocumentNotFoundError(f"文件不存在：{resolved}")
        stat = resolved.stat()
        raw_id = f"{resolved}|{stat.st_mtime_ns}|{stat.st_size}".encode()
        doc_id = hashlib.sha1(raw_id).hexdigest()[:12]
        if doc_id in self._docs:
            return DocumentInfo(doc_id=doc_id, page_count=self._docs[doc_id].page_count)
        doc: fitz.Document | None = None
        page_count = 0
        try:
            doc = fitz.open(resolved)
            if doc.needs_pass:
                raise UnsupportedDocumentError("PDF 已加密，暂不支持")
            page_count = doc.page_count
        except UnsupportedDocumentError:
            _close_quietly(doc)
            raise
        except Exception as exc:
            _close_quietly(doc)
            logger.exception("读取 PDF 失败：%s", resolved)
            raise UnsupportedDocumentError(f"无法读取 PDF：{exc}") from exc
        assert doc is not None
        self._docs[doc_id] = DocumentHandle(doc_id, resolved, page_count)
        self._open_docs[doc_id] = doc
        self._evict_docs()
        return DocumentInfo(doc_id=doc_id, page_count=page_count)

    def _evict_docs(self) -> None:
        while len(self._open_docs) > self._max_open_docs:
            _, doc = self._open_docs.popitem(last=False)
            doc.close()

    def _get_doc(self, doc_id: str) -> tuple[fitz.Document, DocumentHandle]:
        handle = self._docs.get(doc_id)
        if handle is None:
            raise DocumentNotFoundError("文档不存在")
        doc = self._open_docs.get(doc_id)
        if doc is None:
            try:
                doc = fitz.open(handle.path)
            except (fitz.FileDataError, RuntimeError) as exc:
                raise UnsupportedDocumentError(f"无法读取 PDF：{exc}") from exc
            self._open_docs[doc_id] = doc
            self._open_docs.move_to_end(doc_id)
            self._evict_docs()
        else:
            self._open_docs.move_to_end(doc_id)
        return doc, handle

    def _validate_page(self, handle: DocumentHandle, page: int) -> None:
        if page < 1 or page > handle.page_count:
            raise PageOutOfRangeError(f"页码超出范围：{page}")

    def page_size(self, doc_id: str, page: int) -> tuple[float, float]:
        return self._submit(lambda: self._page_size_impl(doc_id, page))

    def _page_size_impl(self, doc_id: str, page: int) -> tuple[float, float]:
        doc, handle = self._get_doc(doc_id)
        self._validate_page(handle, page)
        rect = doc.load_page(page - 1).rect
        return float(rect.width), float(rect.height)

    def render_page_png(self, doc_id: str, page: int, scale: float = 2.0) -> bytes:
        return self._submit(lambda: self._render_impl(doc_id, page, scale))

    def _render_impl(self, doc_id: str, page: int, scale: float) -> bytes:
        doc, handle = self._get_doc(doc_id)
        self._validate_page(handle, page)
        key = (doc_id, page, float(scale))
        cached = self._render_cache.get(key)
        if cached is not None:
            self._render_cache.move_to_end(key)
            return cached
        pix = doc.load_page(page - 1).get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        png = pix.tobytes("png")
        self._render_cache[key] = png
        self._render_cache.move_to_end(key)
        while len(self._render_cache) > self._render_cache_size:
            self._render_cache.popitem(last=False)
        return png

    def render_region_png(
        self,
        doc_id: str,
        page: int,
        bbox: BBox,
        scale: float = 2.5,
    ) -> bytes:
        return self._submit(lambda: self._render_region_impl(doc_id, page, bbox, scale))

    def _render_region_impl(
        self,
        doc_id: str,
        page: int,
        bbox: BBox,
        scale: float,
    ) -> bytes:
        if scale <= 0:
            raise ValueError("scale 必须大于 0")
        x0, y0, x1, y1 = (float(value) for value in bbox)
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise ValueError("bbox 必须为有限数值")
        if x1 <= x0 or y1 <= y0:
            raise ValueError("bbox 必须具有正面积")
        doc, handle = self._get_doc(doc_id)
        self._validate_page(handle, page)
        pdf_page = doc.load_page(page - 1)
        clip = fitz.Rect(x0, y0, x1, y1) & pdf_page.rect
        if clip.width <= 0 or clip.height <= 0:
            raise ValueError("bbox 超出页面范围")
        pix = pdf_page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=clip,
            alpha=False,
        )
        return pix.tobytes("png")

    def extract_lines(self, doc_id: str, page: int) -> PageLines | None:
        return self._submit(lambda: self._extract_impl(doc_id, page))

    def _extract_impl(self, doc_id: str, page: int) -> PageLines | None:
        doc, handle = self._get_doc(doc_id)
        self._validate_page(handle, page)
        pdf_page = doc.load_page(page - 1)
        width = float(pdf_page.rect.width)
        height = float(pdf_page.rect.height)
        return _page_lines_from_dict(pdf_page.get_text("dict"), page, width, height)

    def extract_page_data(self, doc_id: str, page: int) -> PageData:
        return self._submit(lambda: self._extract_page_data_impl(doc_id, page))

    def _extract_page_data_impl(self, doc_id: str, page: int) -> PageData:
        doc, handle = self._get_doc(doc_id)
        self._validate_page(handle, page)
        pdf_page = doc.load_page(page - 1)
        width = float(pdf_page.rect.width)
        height = float(pdf_page.rect.height)
        data = pdf_page.get_text("dict")
        return PageData(
            lines=_page_lines_from_dict(data, page, width, height),
            width=width,
            height=height,
            image_regions=_image_regions_from_dict(data, width, height),
        )

    def _close_documents(self) -> None:
        for doc in self._open_docs.values():
            doc.close()
        self._open_docs.clear()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            future = self._executor.submit(self._close_documents)
        try:
            future.result(timeout=10)
        except TimeoutError:
            logger.warning("PDF worker 未在 10 秒内关闭所有文档")
        finally:
            self._executor.shutdown(wait=False)
