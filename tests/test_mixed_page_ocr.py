from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

import bettertranslator.services.page_service as page_service_module
from bettertranslator.models import PageLines, SourceLine
from bettertranslator.services.document_quality import QualityReport
from bettertranslator.services.ocr_service import OcrService
from bettertranslator.services.page_service import PageService
from bettertranslator.services.pdf_service import PageData, PdfService


def make_line(
    line_id: int,
    text: str,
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


def make_text_page(lines: list[SourceLine]) -> PageLines:
    return PageLines(
        page=1,
        source="text",
        width=595.0,
        height=842.0,
        lines=lines,
    )


class FakePdf:
    def __init__(self, data: PageData):
        self.data = data
        self.extract_calls = 0
        self.page_renders: list[float] = []
        self.region_renders: list[tuple[float, float, float, float]] = []

    def extract_page_data(self, doc_id: str, page: int) -> PageData:
        self.extract_calls += 1
        return self.data

    def page_size(self, doc_id: str, page: int) -> tuple[float, float]:
        return self.data.width, self.data.height

    def render_page_png(self, doc_id: str, page: int, scale: float = 2.0) -> bytes:
        self.page_renders.append(scale)
        return b"page-png"

    def render_region_png(
        self,
        doc_id: str,
        page: int,
        bbox: tuple[float, float, float, float],
        scale: float = 2.5,
    ) -> bytes:
        self.region_renders.append(bbox)
        return b"region-png"


EngineResult = list[tuple[list[list[float]], str, float]]


class RecordingEngine:
    def __init__(self, results: list[EngineResult]):
        self.results = results
        self.calls = 0
        self.images: list[bytes] = []

    def __call__(self, image: bytes) -> tuple[EngineResult, None]:
        self.images.append(image)
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return result, None


class FailingEngine:
    def __call__(self, image: bytes) -> None:
        raise AssertionError("OCR should not be called")


def _box(left: float, top: float, right: float, bottom: float) -> list[list[float]]:
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def _write_mixed_pdf(path: Path) -> Path:
    source = fitz.open()
    try:
        image_page = source.new_page(width=400, height=150)
        image_page.insert_text(
            (20, 80),
            "Embedded caption text",
            fontsize=28,
            fontname="helv",
        )
        png = image_page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
    finally:
        source.close()

    doc = fitz.open()
    try:
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (72, 100),
            "Sparse native text only.",
            fontsize=14,
            fontname="helv",
        )
        page.insert_text(
            (72, 120),
            "Second native line here.",
            fontsize=14,
            fontname="helv",
        )
        page.insert_image(fitz.Rect(100, 300, 500, 450), stream=png)
        doc.save(path)
    finally:
        doc.close()
    return path


def test_native_page_is_not_ocred(text_pdf: Path) -> None:
    pdf = PdfService()
    ocr = OcrService(engine_factory=lambda: FailingEngine())
    service = PageService(pdf, ocr)
    try:
        info = pdf.open(text_pdf)
        page = service.get_page_lines(info.doc_id, 1)
        assert page.source == "text"
        assert page.lines
    finally:
        service.close()
        ocr.close()
        pdf.close()


def test_scanned_page_uses_full_page_ocr_once(scanned_pdf: Path) -> None:
    pdf = PdfService()
    engine = RecordingEngine([[(_box(0, 0, 100, 40), "Scanned line", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        info = pdf.open(scanned_pdf)
        first = service.get_page_lines(info.doc_id, 1)
        second = service.get_page_lines(info.doc_id, 1)
        assert first.source == "ocr"
        assert first.from_cache is False
        assert second.from_cache is True
        assert engine.calls == 1
    finally:
        service.close()
        ocr.close()
        pdf.close()


def test_mixed_page_ocres_only_image_regions(tmp_path: Path) -> None:
    path = _write_mixed_pdf(tmp_path / "mixed.pdf")
    pdf = PdfService()
    engine = RecordingEngine([[(_box(0, 0, 500, 35), "Embedded caption text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        info = pdf.open(path)
        page = service.get_page_lines(info.doc_id, 1)
        assert page.source == "mixed"
        assert [line.text for line in page.lines] == [
            "Sparse native text only.",
            "Second native line here.",
            "Embedded caption text",
        ]
        assert engine.calls == 1
    finally:
        service.close()
        ocr.close()
        pdf.close()


class RecordingPdfService(PdfService):
    def __init__(self) -> None:
        super().__init__()
        self.page_renders: int = 0
        self.region_renders: list[tuple[float, float, float, float]] = []

    def render_page_png(self, doc_id: str, page: int, scale: float = 2.0) -> bytes:
        self.page_renders += 1
        return super().render_page_png(doc_id, page, scale)

    def render_region_png(
        self,
        doc_id: str,
        page: int,
        bbox: tuple[float, float, float, float],
        scale: float = 2.5,
    ) -> bytes:
        self.region_renders.append(bbox)
        return super().render_region_png(doc_id, page, bbox, scale)


def test_mixed_page_never_renders_the_full_page(tmp_path: Path) -> None:
    path = _write_mixed_pdf(tmp_path / "mixed-render.pdf")
    pdf = RecordingPdfService()
    engine = RecordingEngine([[(_box(0, 0, 500, 35), "Embedded caption text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        info = pdf.open(path)
        page = service.get_page_lines(info.doc_id, 1)
        assert page.source == "mixed"
        assert pdf.page_renders == 0
        assert pdf.region_renders == [(100.0, 300.0, 500.0, 450.0)]
    finally:
        service.close()
        ocr.close()
        pdf.close()


def test_merge_dedupes_overlapping_normalized_text_and_sorts_by_y() -> None:
    native_lines = [
        make_line(0, "Shared  Paragraph.", (72.0, 150.0, 300.0, 164.0), paragraph=0),
        make_line(1, "Native only line.", (72.0, 200.0, 300.0, 214.0), paragraph=0),
    ]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 100.0, 300.0, 260.0)],
    )
    engine = RecordingEngine(
        [
            [
                (_box(0, 0, 570, 35), "Region top line.", 0.92),
                (_box(0, 125, 570, 160), "shared paragraph.", 0.9),
            ]
        ]
    )
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(FakePdf(data), ocr)
    try:
        page = service.get_page_lines("doc", 1)
        assert page.source == "mixed"
        assert [line.text for line in page.lines] == [
            "Region top line.",
            "Shared  Paragraph.",
            "Native only line.",
        ]
        assert [line.id for line in page.lines] == [0, 1, 2]
        assert page.lines[1].tokens == ["Shared", "Paragraph."]
        assert [line.bbox for line in page.lines] == [
            (72.0, 100.0, 300.0, 114.0),
            (72.0, 150.0, 300.0, 164.0),
            (72.0, 200.0, 300.0, 214.0),
        ]
    finally:
        service.close()
        ocr.close()


def test_dense_native_text_with_images_stays_native() -> None:
    native_lines = [
        make_line(0, "Dense native page text.", (10.0, 10.0, 585.0, 300.0), paragraph=0)
    ]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 320.0, 300.0, 500.0)],
    )
    ocr = OcrService(engine_factory=lambda: FailingEngine())
    service = PageService(FakePdf(data), ocr)
    try:
        page = service.get_page_lines("doc", 1)
        assert page.source == "text"
        assert [line.text for line in page.lines] == ["Dense native page text."]
    finally:
        service.close()
        ocr.close()


def test_region_ocr_cache_is_reused_across_page_recomputation() -> None:
    native_lines = [make_line(0, "Native line.", (72.0, 100.0, 200.0, 114.0), paragraph=0)]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 200.0, 300.0, 300.0)],
    )
    pdf = FakePdf(data)
    engine = RecordingEngine([[(_box(0, 0, 500, 25), "Region text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr, cache_size=0)
    try:
        first = service.get_page_lines("doc", 1)
        second = service.get_page_lines("doc", 1)
        assert [line.text for line in first.lines] == ["Native line.", "Region text"]
        assert [line.text for line in second.lines] == ["Native line.", "Region text"]
        assert pdf.extract_calls == 2
        assert pdf.region_renders == [(72.0, 200.0, 300.0, 300.0)]
        assert engine.calls == 1
        assert ("doc", 1, (72.0, 200.0, 300.0, 300.0), 2.5) in service._region_cache
    finally:
        service.close()
        ocr.close()


def test_region_cache_respects_lru_size() -> None:
    native_lines = [make_line(0, "Native line.", (72.0, 100.0, 200.0, 114.0), paragraph=0)]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 200.0, 300.0, 300.0), (72.0, 400.0, 300.0, 500.0)],
    )
    pdf = FakePdf(data)
    engine = RecordingEngine([[(_box(0, 0, 500, 25), "Region text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr, cache_size=0, region_cache_size=1)
    try:
        service.get_page_lines("doc", 1)
        assert len(service._region_cache) == 1
        assert ("doc", 1, (72.0, 400.0, 300.0, 500.0), 2.5) in service._region_cache
        service.get_page_lines("doc", 1)
        assert engine.calls == 4
        assert len(service._region_cache) == 1
    finally:
        service.close()
        ocr.close()


def _quality_report(*, needs_enhancement: bool) -> QualityReport:
    return QualityReport(
        width=100,
        height=100,
        laplacian_variance=0.0,
        tenengrad=0.0,
        estimated_skew_deg=0.0,
        contrast=0.1,
        noise_score=0.0,
        needs_contrast=needs_enhancement,
        needs_enhancement=needs_enhancement,
    )


def test_quality_enhancement_runs_only_when_needed(monkeypatch) -> None:
    data = PageData(
        lines=None,
        width=595.0,
        height=842.0,
        image_regions=[],
    )
    engine = RecordingEngine([[(_box(0, 0, 100, 20), "OCR text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(FakePdf(data), ocr)

    monkeypatch.setattr(
        page_service_module,
        "assess_quality",
        lambda png: _quality_report(needs_enhancement=True),
    )
    calls: list[tuple[bytes, QualityReport]] = []

    def fake_enhance(png: bytes, report: QualityReport) -> bytes:
        calls.append((png, report))
        return b"enhanced-" + png

    monkeypatch.setattr(page_service_module, "enhance_for_ocr", fake_enhance)
    try:
        service.get_page_lines("doc", 1)
        assert engine.images == [b"enhanced-page-png"]
        assert len(calls) == 1
    finally:
        service.close()
        ocr.close()


def test_quality_enhancement_is_skipped_when_not_needed(monkeypatch) -> None:
    data = PageData(lines=None, width=595.0, height=842.0, image_regions=[])
    engine = RecordingEngine([[(_box(0, 0, 100, 20), "OCR text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(FakePdf(data), ocr)
    monkeypatch.setattr(
        page_service_module,
        "assess_quality",
        lambda png: _quality_report(needs_enhancement=False),
    )
    monkeypatch.setattr(
        page_service_module,
        "enhance_for_ocr",
        lambda png, report: pytest.fail("enhancement should not run"),
    )
    try:
        service.get_page_lines("doc", 1)
        assert engine.images == [b"page-png"]
    finally:
        service.close()
        ocr.close()


def test_region_quality_enhancement_path(monkeypatch) -> None:
    native_lines = [make_line(0, "Native line.", (72.0, 100.0, 200.0, 114.0), paragraph=0)]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 200.0, 300.0, 300.0)],
    )
    engine = RecordingEngine([[(_box(0, 0, 500, 25), "Region text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(FakePdf(data), ocr)
    monkeypatch.setattr(
        page_service_module,
        "assess_quality",
        lambda png: _quality_report(needs_enhancement=True),
    )
    monkeypatch.setattr(
        page_service_module,
        "enhance_for_ocr",
        lambda png, report: b"enhanced-" + png,
    )
    try:
        page = service.get_page_lines("doc", 1)
        assert engine.images == [b"enhanced-region-png"]
        assert [line.text for line in page.lines] == ["Native line.", "Region text"]
    finally:
        service.close()
        ocr.close()


def test_empty_page_returns_empty_ocr_result(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page(width=595, height=842)
    doc.save(path)
    doc.close()

    pdf = PdfService()
    engine = RecordingEngine([[]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(pdf, ocr)
    try:
        info = pdf.open(path)
        data = pdf.extract_page_data(info.doc_id, 1)
        assert data.lines is None
        assert data.image_regions == []
        page = service.get_page_lines(info.doc_id, 1)
        assert page.source == "ocr"
        assert page.lines == []
        assert engine.calls == 1
    finally:
        service.close()
        ocr.close()
        pdf.close()


def test_region_cache_cleared_with_page() -> None:
    native_lines = [make_line(0, "Native line.", (72.0, 100.0, 200.0, 114.0), paragraph=0)]
    data = PageData(
        lines=make_text_page(native_lines),
        width=595.0,
        height=842.0,
        image_regions=[(72.0, 200.0, 300.0, 300.0)],
    )
    engine = RecordingEngine([[(_box(0, 0, 500, 25), "Region text", 0.9)]])
    ocr = OcrService(engine_factory=lambda: engine)
    service = PageService(FakePdf(data), ocr)
    try:
        service.get_page_lines("doc", 1)
        service.clear_page("doc", 1)
        assert not service._region_cache
        service.get_page_lines("doc", 1)
        assert engine.calls == 2
    finally:
        service.close()
        ocr.close()
