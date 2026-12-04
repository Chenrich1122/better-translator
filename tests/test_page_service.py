import gc
import threading
import time

import pytest

import bettertranslator.services.page_service as page_service_module
from bettertranslator.models import PageLines, SourceLine
from bettertranslator.services.ocr_service import OcrService
from bettertranslator.services.page_service import PageService
from bettertranslator.services.pdf_service import PageData


def make_text_page(page: int = 1) -> PageLines:
    return PageLines(
        page=page,
        source="text",
        width=595,
        height=842,
        lines=[
            SourceLine(
                id=0,
                text="Hello world.",
                tokens=["Hello", "world."],
                bbox=(0, 0, 10, 10),
            )
        ],
    )


class FakePdf:
    def __init__(
        self,
        lines: PageLines | None,
        image_regions: list[tuple[float, float, float, float]] | None = None,
    ):
        self.lines = lines
        self.image_regions = list(image_regions or [])
        self.extract_calls = 0
        self.render_scales: list[float] = []
        self.region_renders: list[tuple[int, tuple[float, float, float, float], float]] = []

    def extract_lines(self, doc_id: str, page: int) -> PageLines | None:
        self.extract_calls += 1
        time.sleep(0.01)
        return self.lines

    def extract_page_data(self, doc_id: str, page: int) -> PageData:
        self.extract_calls += 1
        time.sleep(0.01)
        return PageData(
            lines=self.lines,
            width=595.0,
            height=842.0,
            image_regions=list(self.image_regions),
        )

    def page_size(self, doc_id: str, page: int) -> tuple[float, float]:
        return 595.0, 842.0

    def render_page_png(self, doc_id: str, page: int, scale: float = 2.0) -> bytes:
        self.render_scales.append(scale)
        return b"png"

    def render_region_png(
        self,
        doc_id: str,
        page: int,
        bbox: tuple[float, float, float, float],
        scale: float = 2.5,
    ) -> bytes:
        self.region_renders.append((page, bbox, scale))
        return b"png"


class CountingEngine:
    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, image):
        with self.lock:
            self.calls += 1
        time.sleep(0.05)
        return [([(0, 0), (100, 0), (100, 20), (0, 20)], "OCR text", 0.9)], None


class RecordingOcr:
    def __init__(self, inner: OcrService):
        self.inner = inner
        self.scales: list[float] = []

    def recognize_png(self, png, page, width, height, scale=1.0):
        self.scales.append(scale)
        return self.inner.recognize_png(png, page=page, width=width, height=height, scale=scale)


class CloseSpyPdf(FakePdf):
    def __init__(self, lines: PageLines | None):
        super().__init__(lines)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class CloseSpyOcr:
    def __init__(self):
        self.closed = False

    def recognize_png(self, *args, **kwargs):
        raise AssertionError("OCR should not be called")

    def close(self) -> None:
        self.closed = True


def test_text_page_cache_hit():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        first = service.get_page_lines("doc", 1)
        second = service.get_page_lines("doc", 1)
        assert first.from_cache is False
        assert second.from_cache is True
        assert pdf.extract_calls == 1
        assert first.extract_ms >= 5
        assert second.extract_ms == first.extract_ms
    finally:
        service.close()
        ocr.close()


def test_scanned_page_ocr_once_under_concurrency():
    pdf = FakePdf(None)
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    recording = RecordingOcr(ocr)
    service = PageService(pdf, recording)
    results: list[PageLines] = []
    try:
        threads = [
            threading.Thread(target=lambda: results.append(service.get_page_lines("doc", 1)))
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert engine.calls == 1
        assert len(results) == 2
        assert all(result.source == "ocr" for result in results)
        assert pdf.render_scales == [2.5]
        assert recording.scales == [2.5]
    finally:
        service.close()
        ocr.close()


def test_force_ocr_bypasses_text_layer_and_cache():
    pdf = FakePdf(make_text_page())
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    recording = RecordingOcr(ocr)
    service = PageService(pdf, recording)
    try:
        service.get_page_lines("doc", 1)
        extract_calls_before_force = pdf.extract_calls
        forced = service.get_page_lines("doc", 1, force_ocr=True)
        assert pdf.extract_calls == extract_calls_before_force
        assert forced.source == "ocr"
        assert forced.from_cache is False
        assert engine.calls == 1
        assert pdf.render_scales == [2.5]
        assert recording.scales == [2.5]
        cached = service.get_page_lines("doc", 1)
        assert cached.source == "ocr"
        assert cached.from_cache is True
    finally:
        service.close()
        ocr.close()


def test_lru_eviction():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr, cache_size=2)
    try:
        service.get_page_lines("doc", 1)
        service.get_page_lines("doc", 2)
        service.get_page_lines("doc", 3)
        service.get_page_lines("doc", 1)
        assert pdf.extract_calls == 4
    finally:
        service.close()
        ocr.close()


def test_negative_cache_size_rejected():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    try:
        with pytest.raises(ValueError, match="cache_size 不能为负"):
            PageService(pdf, ocr, cache_size=-1)
    finally:
        ocr.close()


def test_zero_cache_size_disables_caching():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr, cache_size=0)
    try:
        service.get_page_lines("doc", 1)
        service.get_page_lines("doc", 1)
        assert pdf.extract_calls == 2
    finally:
        service.close()
        ocr.close()


def test_page_lock_registry_releases_unused_locks():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        key = ("doc", 1)
        lock = service._page_lock(key)
        assert key in service._page_locks
        del lock
        gc.collect()
        assert key not in service._page_locks
    finally:
        service.close()
        ocr.close()


def test_clear_page_forces_recomputation():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        service.get_page_lines("doc", 1)
        service.clear_page("doc", 1)
        service.get_page_lines("doc", 1)
        assert pdf.extract_calls == 2
    finally:
        service.close()
        ocr.close()


def test_clear_all_forces_recomputation():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        service.get_page_lines("doc", 1)
        service.get_page_lines("doc", 2)
        service.clear_all()
        service.get_page_lines("doc", 1)
        assert pdf.extract_calls == 3
    finally:
        service.close()
        ocr.close()


def test_close_does_not_close_injected_services():
    pdf = CloseSpyPdf(make_text_page())
    ocr = CloseSpyOcr()
    service = PageService(pdf, ocr)
    service.get_page_lines("doc", 1)
    service.close()
    assert pdf.closed is False
    assert ocr.closed is False


def test_get_page_ir_native_page():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        page_ir = service.get_page_ir("doc", 1)
        assert page_ir.page == 1
        assert page_ir.width == 595
        assert page_ir.height == 842
        assert page_ir.source == "native"
        assert page_ir.blocks
        assert all(block.source == "native" for block in page_ir.blocks)
        assert all(line.source == "native" for block in page_ir.blocks for line in block.lines)
        assert page_ir.reading_order == [block.block_id for block in page_ir.blocks]
        assert page_ir.anchors == {
            block.anchor_id: block.block_id
            for block in page_ir.blocks
            if block.anchor_id is not None
        }
        assert [line.text for block in page_ir.blocks for line in block.lines] == ["Hello world."]
        assert pdf.extract_calls == 1
    finally:
        service.close()
        ocr.close()


def test_get_page_ir_ocr_page():
    pdf = FakePdf(None)
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        page_ir = service.get_page_ir("doc", 1)
        assert page_ir.source == "ocr"
        assert all(block.source == "ocr" for block in page_ir.blocks)
        assert [line.text for block in page_ir.blocks for line in block.lines] == ["OCR text"]
        assert engine.calls == 1
    finally:
        service.close()
        ocr.close()


def test_get_page_ir_mixed_page():
    native = PageLines(
        page=1,
        source="text",
        width=595,
        height=842,
        lines=[
            SourceLine(
                id=0,
                text="Native line.",
                tokens=["Native", "line."],
                bbox=(72, 100, 200, 114),
                paragraph=0,
            )
        ],
    )
    pdf = FakePdf(native, [(72.0, 200.0, 300.0, 300.0)])
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        page_ir = service.get_page_ir("doc", 1)
        assert page_ir.source == "mixed"
        assert all(block.source == "mixed" for block in page_ir.blocks)
        assert [line.text for block in page_ir.blocks for line in block.lines] == [
            "Native line.",
            "OCR text",
        ]
        assert engine.calls == 1
    finally:
        service.close()
        ocr.close()


def test_get_page_ir_empty_page():
    empty = PageLines(page=1, source="text", width=595, height=842, lines=[])
    pdf = FakePdf(empty)
    ocr = OcrService()
    service = PageService(pdf, ocr)
    try:
        page_ir = service.get_page_ir("doc", 1)
        assert page_ir.source == "native"
        assert page_ir.blocks == []
        assert page_ir.reading_order == []
        assert page_ir.anchors == {}
    finally:
        service.close()
        ocr.close()


def test_ir_cache_reused_and_invalidated(monkeypatch):
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr)
    calls: list[PageLines] = []
    original = page_service_module.page_ir_from_layout

    def counting(page_lines, *args, **kwargs):
        calls.append(page_lines)
        return original(page_lines, *args, **kwargs)

    monkeypatch.setattr(page_service_module, "page_ir_from_layout", counting)
    try:
        first = service.get_page_ir("doc", 1)
        second = service.get_page_ir("doc", 1)
        assert first is second
        assert len(calls) == 1
        assert pdf.extract_calls == 1

        service.clear_page("doc", 1)
        assert not service._ir_cache
        third = service.get_page_ir("doc", 1)
        assert third is not first
        assert len(calls) == 2
        assert pdf.extract_calls == 2

        service.clear_all()
        assert not service._ir_cache
        service.get_page_ir("doc", 1)
        assert len(calls) == 3

        service.close()
        assert not service._ir_cache
    finally:
        service.close()
        ocr.close()


def test_force_ocr_invalidates_ir_cache():
    pdf = FakePdf(make_text_page())
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        native = service.get_page_ir("doc", 1)
        assert native.source == "native"
        assert service._ir_cache

        forced = service.get_page_lines("doc", 1, force_ocr=True)
        assert forced.source == "ocr"
        assert not service._ir_cache

        page_ir = service.get_page_ir("doc", 1)
        assert page_ir.source == "ocr"
        assert [line.text for block in page_ir.blocks for line in block.lines] == ["OCR text"]
    finally:
        service.close()
        ocr.close()


def test_ir_cache_respects_lru_size():
    pdf = FakePdf(make_text_page())
    ocr = OcrService()
    service = PageService(pdf, ocr, cache_size=2)
    try:
        service.get_page_ir("doc", 1)
        service.get_page_ir("doc", 2)
        service.get_page_ir("doc", 3)
        assert list(service._ir_cache) == [("doc", 2), ("doc", 3)]
    finally:
        service.close()
        ocr.close()
