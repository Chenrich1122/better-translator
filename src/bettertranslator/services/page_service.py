from __future__ import annotations

import logging
import threading
import time
import unicodedata
import weakref
from collections import OrderedDict

from ..models import PageLines, SourceLine
from .document_ir import PageIR, page_ir_from_layout
from .document_quality import assess_quality, enhance_for_ocr
from .ocr_service import OcrService
from .pdf_service import BBox, PageData, PdfService

logger = logging.getLogger(__name__)

Key = tuple[str, int]
RegionKey = tuple[str, int, BBox, float]
OCR_SCALE = 2.5
MIXED_MAX_NATIVE_COVERAGE = 0.15
MERGE_DEDUPE_IOU_THRESHOLD = 0.5
DEFAULT_REGION_CACHE_SIZE = 32


def _normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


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


def _native_coverage(lines: list[SourceLine], width: float, height: float) -> float:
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


def _should_use_mixed(data: PageData) -> bool:
    if data.lines is None or not data.image_regions:
        return False
    coverage = _native_coverage(data.lines.lines, data.width, data.height)
    return coverage < MIXED_MAX_NATIVE_COVERAGE


def _merge_lines(
    native: list[SourceLine],
    ocr: list[SourceLine],
) -> list[SourceLine]:
    """Merge native and region OCR lines, dropping overlapping duplicates.

    Native lines win over OCR lines with the same normalized text and a
    significant bbox overlap, preserving the more accurate text layer.
    """

    kept: list[tuple[SourceLine, bool]] = []
    kept_keys: list[str] = []
    candidates = [(line, True) for line in native] + [(line, False) for line in ocr]
    for line, is_native in candidates:
        key = _normalized_text(line.text)
        duplicate: int | None = None
        for index, kept_key in enumerate(kept_keys):
            if (
                kept_key == key
                and _iou(line.bbox, kept[index][0].bbox) >= MERGE_DEDUPE_IOU_THRESHOLD
            ):
                duplicate = index
                break
        if duplicate is None:
            kept.append((line, is_native))
            kept_keys.append(key)
        elif is_native and not kept[duplicate][1]:
            kept[duplicate] = (line, is_native)
    return [line for line, _ in kept]


def _prepare_image_for_ocr(png: bytes) -> bytes:
    """Run the Task 3 quality gate, enhancing only when it is warranted.

    Fake/undecodable payloads are passed through unchanged so the OCR engine
    remains the single source of truth for input errors.
    """

    try:
        report = assess_quality(png)
    except ValueError:
        logger.debug("跳过图像质量评估：无法解码渲染图", exc_info=True)
        return png
    if not report.needs_enhancement:
        return png
    try:
        return enhance_for_ocr(png, report)
    except ValueError:
        logger.debug("跳过 OCR 图像增强：无法处理渲染图", exc_info=True)
        return png


class PageService:
    def __init__(
        self,
        pdf: PdfService,
        ocr: OcrService,
        cache_size: int = 20,
        region_cache_size: int = DEFAULT_REGION_CACHE_SIZE,
    ) -> None:
        if cache_size < 0:
            raise ValueError("cache_size 不能为负")
        if region_cache_size < 0:
            raise ValueError("region_cache_size 不能为负")
        self._pdf = pdf
        self._ocr = ocr
        self._cache: OrderedDict[Key, PageLines] = OrderedDict()
        self._region_cache: OrderedDict[RegionKey, PageLines] = OrderedDict()
        self._ir_cache: OrderedDict[Key, PageIR] = OrderedDict()
        self._cache_size = cache_size
        self._region_cache_size = region_cache_size
        self._cache_lock = threading.Lock()
        self._page_locks: weakref.WeakValueDictionary[Key, threading.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._page_locks_lock = threading.Lock()

    def _page_lock(self, key: Key) -> threading.Lock:
        with self._page_locks_lock:
            lock = self._page_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._page_locks[key] = lock
            return lock

    def _cached(self, key: Key) -> PageLines | None:
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached.model_copy(update={"from_cache": True})
        return None

    def _full_page_ocr(
        self,
        doc_id: str,
        page: int,
        width: float,
        height: float,
    ) -> PageLines:
        png = self._pdf.render_page_png(doc_id, page, scale=OCR_SCALE)
        return self._ocr.recognize_png(
            _prepare_image_for_ocr(png),
            page=page,
            width=width,
            height=height,
            scale=OCR_SCALE,
        )

    def _region_ocr(self, doc_id: str, page: int, bbox: BBox) -> PageLines:
        key: RegionKey = (doc_id, page, bbox, OCR_SCALE)
        with self._cache_lock:
            cached = self._region_cache.get(key)
            if cached is not None:
                self._region_cache.move_to_end(key)
                return cached.model_copy(deep=True)
        png = self._pdf.render_region_png(doc_id, page, bbox, scale=OCR_SCALE)
        result = self._ocr.recognize_png(
            _prepare_image_for_ocr(png),
            page=page,
            width=bbox[2] - bbox[0],
            height=bbox[3] - bbox[1],
            scale=OCR_SCALE,
            offset=(bbox[0], bbox[1]),
        )
        with self._cache_lock:
            self._region_cache[key] = result.model_copy(deep=True)
            self._region_cache.move_to_end(key)
            while len(self._region_cache) > self._region_cache_size:
                self._region_cache.popitem(last=False)
        return result

    def _mixed_page_lines(self, doc_id: str, page: int, data: PageData) -> PageLines:
        assert data.lines is not None
        native = data.lines.lines
        native_max = max(
            (line.paragraph for line in native if line.paragraph is not None),
            default=-1,
        )
        paragraph_base = native_max + 1
        ocr_lines: list[SourceLine] = []
        quality_low = data.lines.ocr_quality_low
        for bbox in data.image_regions:
            region = self._region_ocr(doc_id, page, bbox)
            quality_low = quality_low or region.ocr_quality_low
            local_max = max(
                (line.paragraph for line in region.lines if line.paragraph is not None),
                default=-1,
            )
            for line in region.lines:
                paragraph = None if line.paragraph is None else line.paragraph + paragraph_base
                ocr_lines.append(line.model_copy(update={"paragraph": paragraph}))
            paragraph_base += local_max + 1

        merged = _merge_lines(native, ocr_lines)
        merged.sort(key=lambda line: (round(line.bbox[1], 1), line.bbox[0]))
        lines = [line.model_copy(update={"id": index}) for index, line in enumerate(merged)]
        return PageLines(
            page=page,
            source="mixed",
            width=data.width,
            height=data.height,
            ocr_quality_low=quality_low,
            lines=lines,
        )

    def get_page_lines(
        self,
        doc_id: str,
        page: int,
        force_ocr: bool = False,
    ) -> PageLines:
        key = (doc_id, page)
        if not force_ocr:
            cached = self._cached(key)
            if cached is not None:
                return cached
        lock = self._page_lock(key)
        with lock:
            if not force_ocr:
                cached = self._cached(key)
                if cached is not None:
                    return cached
            started = time.perf_counter()
            if force_ocr:
                width, height = self._pdf.page_size(doc_id, page)
                lines = self._full_page_ocr(doc_id, page, width, height)
            else:
                data = self._pdf.extract_page_data(doc_id, page)
                if data.lines is None:
                    lines = self._full_page_ocr(doc_id, page, data.width, data.height)
                elif _should_use_mixed(data):
                    lines = self._mixed_page_lines(doc_id, page, data)
                else:
                    lines = data.lines
            elapsed = int((time.perf_counter() - started) * 1000)
            result = lines.model_copy(update={"extract_ms": elapsed, "from_cache": False})
            with self._cache_lock:
                self._cache[key] = result
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
                if force_ocr:
                    self._ir_cache.pop(key, None)
            return result

    def get_page_ir(self, doc_id: str, page: int) -> PageIR:
        """Return the layout-aware IR for one page.

        The page lines come from :meth:`get_page_lines` (and its cache); the
        resulting ``PageIR`` is additionally cached in an LRU sized like the
        page-line cache.  Existing page-line behavior is untouched.
        """

        key = (doc_id, page)
        with self._cache_lock:
            cached = self._ir_cache.get(key)
            if cached is not None:
                self._ir_cache.move_to_end(key)
                return cached
        page_lines = self.get_page_lines(doc_id, page)
        result = page_ir_from_layout(page_lines, source=page_lines.source)
        with self._cache_lock:
            self._ir_cache[key] = result
            self._ir_cache.move_to_end(key)
            while len(self._ir_cache) > self._cache_size:
                self._ir_cache.popitem(last=False)
        return result

    def clear_page(self, doc_id: str, page: int) -> None:
        with self._cache_lock:
            self._cache.pop((doc_id, page), None)
            self._ir_cache.pop((doc_id, page), None)
            for region_key in list(self._region_cache):
                if region_key[0] == doc_id and region_key[1] == page:
                    del self._region_cache[region_key]

    def clear_all(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self._region_cache.clear()
            self._ir_cache.clear()

    def close(self) -> None:
        self.clear_all()
