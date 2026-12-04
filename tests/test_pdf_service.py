import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf as fitz
import pytest

from bettertranslator.models import SourceLine
from bettertranslator.services import pdf_service
from bettertranslator.services.errors import (
    DocumentNotFoundError,
    PageOutOfRangeError,
    UnsupportedDocumentError,
)
from bettertranslator.services.pdf_service import (
    PdfService,
    _detect_columns,
    _join_spans,
    _merge_row_lines,
    _needs_ocr,
    _split_long_line,
)


def _write_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), text, fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()
    return path


def test_join_spans_handles_punctuation_boundaries():
    assert _join_spans([{"text": "Hello"}, {"text": "world"}]) == "Hello world"
    assert _join_spans([{"text": "Hello,"}, {"text": "world"}]) == "Hello, world"
    assert _join_spans([{"text": "("}, {"text": "Hello"}, {"text": ")"}]) == "(Hello)"
    assert _join_spans([{"text": "Hello "}, {"text": "world"}]) == "Hello world"


def test_join_spans_handles_closing_quotes_and_percent():
    assert _join_spans([{"text": '"Hello"'}, {"text": "world"}]) == '"Hello" world'
    assert _join_spans([{"text": "“Hello”"}, {"text": "world"}]) == "“Hello” world"
    assert _join_spans([{"text": "students'"}, {"text": "notes"}]) == "students' notes"
    assert _join_spans([{"text": "50%"}, {"text": "of"}]) == "50% of"
    assert _join_spans([{"text": "25°"}, {"text": "angle"}]) == "25° angle"


def test_split_long_line_respects_limit():
    text = "First sentence. " + "word " * 200
    parts = _split_long_line(text, max_chars=60)
    assert all(len(part) <= 60 for part in parts)
    assert " ".join(parts) == " ".join(text.split())


def test_split_long_line_hard_splits_oversized_token():
    token = "x" * 1200
    parts = _split_long_line(token)
    assert all(len(part) <= 600 for part in parts)
    assert "".join(parts) == token


def test_split_long_line_hard_splits_spaceless_cjk():
    text = "汉" * 800
    parts = _split_long_line(text)
    assert all(len(part) <= 600 for part in parts)
    assert "".join(parts) == text


def test_detect_columns_two_column():
    lines = [
        ((72, 100, 260, 115), "Left one"),
        ((330, 100, 520, 115), "Right one"),
        ((72, 140, 260, 155), "Left two"),
        ((330, 140, 520, 155), "Right two"),
    ]
    columns = _detect_columns(lines, page_width=595)
    assert len(columns) == 2
    assert [text for _, text in columns[0]] == ["Left one", "Left two"]
    assert [text for _, text in columns[1]] == ["Right one", "Right two"]


def test_detect_columns_falls_back_when_a_line_is_unclassified():
    lines = [
        ((72, 50, 523, 65), "Full width title"),
        ((72, 100, 260, 115), "Left one"),
        ((330, 100, 520, 115), "Right one"),
        ((72, 140, 260, 155), "Left two"),
        ((330, 140, 520, 155), "Right two"),
    ]
    assert _detect_columns(lines, page_width=595) == [lines]


def test_needs_ocr_for_short_and_gibberish():
    normal = [
        SourceLine(
            id=0,
            text="Hello world this is a normal lecture page.",
            tokens=["Hello"],
            bbox=(0, 0, 1, 1),
        )
    ]
    assert _needs_ocr(normal) is False
    empty: list[SourceLine] = []
    assert _needs_ocr(empty) is True
    gibberish = [SourceLine(id=0, text="�" * 60, tokens=["x"], bbox=(0, 0, 1, 1))]
    assert _needs_ocr(gibberish) is True


def test_open_and_extract_lines(text_pdf):
    service = PdfService()
    try:
        info = service.open(text_pdf)
        assert info.page_count == 1
        page = service.extract_lines(info.doc_id, 1)
        assert page is not None
        assert page.source == "text"
        assert [line.text for line in page.lines] == [
            "The professor emphasized that attendance matters.",
            "Students should review the lecture notes.",
        ]
        assert page.lines[0].tokens[0] == "The"
        assert page.lines[0].tokens[-1] == "matters."
    finally:
        service.close()


def test_extract_lines_uses_pymupdf_blocks_as_paragraphs(tmp_path):
    path = tmp_path / "paragraphs.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "First paragraph line one.", fontsize=14, fontname="helv")
    page.insert_text((72, 120), "First paragraph line two.", fontsize=14, fontname="helv")
    page.insert_text((72, 200), "Second paragraph starts here.", fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()

    service = PdfService()
    try:
        info = service.open(path)
        page_lines = service.extract_lines(info.doc_id, 1)
        assert page_lines is not None
        assert [line.text for line in page_lines.lines] == [
            "First paragraph line one.",
            "First paragraph line two.",
            "Second paragraph starts here.",
        ]
        assert [line.paragraph for line in page_lines.lines] == [0, 0, 1]
        assert [line.id for line in page_lines.lines] == [0, 1, 2]
    finally:
        service.close()


def test_split_long_line_parts_share_paragraph(tmp_path):
    path = tmp_path / "long-line.pdf"
    doc = fitz.open()
    page = doc.new_page(width=4000, height=200)
    page.insert_text((72, 100), "x" * 700, fontsize=8, fontname="helv")
    doc.save(path)
    doc.close()

    service = PdfService()
    try:
        info = service.open(path)
        page_lines = service.extract_lines(info.doc_id, 1)
        assert page_lines is not None
        assert len(page_lines.lines) == 2
        assert [line.paragraph for line in page_lines.lines] == [0, 0]
        assert [line.id for line in page_lines.lines] == [0, 1]
        assert "".join(line.text for line in page_lines.lines) == "x" * 700
    finally:
        service.close()


def test_scanned_page_needs_ocr(scanned_pdf):
    service = PdfService()
    try:
        info = service.open(scanned_pdf)
        assert service.extract_lines(info.doc_id, 1) is None
    finally:
        service.close()


def test_render_page_png(scanned_pdf):
    service = PdfService()
    try:
        info = service.open(scanned_pdf)
        assert service.render_page_png(info.doc_id, 1).startswith(b"\x89PNG")
    finally:
        service.close()


def _png_dimensions(png: bytes) -> tuple[int, int]:
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def _tiny_png() -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page(width=40, height=40)
        page.insert_text((5, 20), "A", fontsize=12)
        return page.get_pixmap(alpha=False).tobytes("png")
    finally:
        doc.close()


def test_extract_page_data_native_page(text_pdf):
    service = PdfService()
    try:
        info = service.open(text_pdf)
        data = service.extract_page_data(info.doc_id, 1)
        assert data.lines is not None
        assert data.lines.source == "text"
        assert (data.width, data.height) == pytest.approx((595.0, 842.0))
        assert data.image_regions == []
    finally:
        service.close()


def test_extract_page_data_scanned_page_returns_full_page_region(scanned_pdf):
    service = PdfService()
    try:
        info = service.open(scanned_pdf)
        data = service.extract_page_data(info.doc_id, 1)
        assert data.lines is None
        assert len(data.image_regions) == 1
        assert data.image_regions[0] == pytest.approx((0.0, 0.0, 595.0, 842.0))
    finally:
        service.close()


def test_extract_page_data_filters_tiny_image_regions(tmp_path):
    path = tmp_path / "regions.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Sparse native text remains native.", fontsize=14)
    tiny = _tiny_png()
    page.insert_image(fitz.Rect(10, 10, 30, 30), stream=tiny)
    page.insert_image(fitz.Rect(100, 300, 500, 450), stream=tiny)
    doc.save(path)
    doc.close()

    service = PdfService()
    try:
        info = service.open(path)
        data = service.extract_page_data(info.doc_id, 1)
        assert data.lines is not None
        assert data.image_regions == [(100.0, 300.0, 500.0, 450.0)]
    finally:
        service.close()


def test_render_region_png_uses_clip_and_scale(scanned_pdf):
    service = PdfService()
    try:
        info = service.open(scanned_pdf)
        png = service.render_region_png(
            info.doc_id,
            1,
            (100.0, 300.0, 500.0, 450.0),
            scale=2.5,
        )
        assert _png_dimensions(png) == (1000, 375)
    finally:
        service.close()


@pytest.mark.parametrize(
    "bbox",
    [
        (0.0, 0.0, 0.0, 10.0),
        (10.0, 10.0, 5.0, 20.0),
        (float("nan"), 0.0, 10.0, 10.0),
        (700.0, 900.0, 800.0, 1000.0),
    ],
)
def test_render_region_png_rejects_invalid_bbox(scanned_pdf, bbox):
    service = PdfService()
    try:
        info = service.open(scanned_pdf)
        with pytest.raises(ValueError):
            service.render_region_png(info.doc_id, 1, bbox)
    finally:
        service.close()


def test_open_rejects_invalid_documents(tmp_path, encrypted_pdf):
    service = PdfService()
    try:
        non_pdf = tmp_path / "notes.txt"
        non_pdf.write_text("hello", encoding="utf-8")
        with pytest.raises(UnsupportedDocumentError):
            service.open(non_pdf)
        with pytest.raises(DocumentNotFoundError):
            service.open(tmp_path / "missing.pdf")
        corrupt = tmp_path / "bad.pdf"
        corrupt.write_bytes(b"not a pdf")
        with pytest.raises(UnsupportedDocumentError):
            service.open(corrupt)
        with pytest.raises(UnsupportedDocumentError):
            service.open(encrypted_pdf)
    finally:
        service.close()


def test_page_range_and_unknown_doc(text_pdf):
    service = PdfService()
    try:
        info = service.open(text_pdf)
        with pytest.raises(PageOutOfRangeError):
            service.render_page_png(info.doc_id, 2)
        with pytest.raises(DocumentNotFoundError):
            service.extract_lines("missing", 1)
    finally:
        service.close()


def test_fitz_calls_are_serialized_under_concurrency(text_pdf, scanned_pdf):
    service = PdfService()
    try:
        text = service.open(text_pdf)
        scan = service.open(scanned_pdf)

        def work(index: int) -> None:
            if index % 2:
                service.extract_lines(text.doc_id, 1)
            else:
                service.render_page_png(scan.doc_id, 1)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(work, range(20)))
    finally:
        service.close()


def test_two_column_pdf_order(tmp_path):
    path = tmp_path / "two-column.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Left one", fontsize=14, fontname="helv")
    page.insert_text((72, 140), "Left two", fontsize=14, fontname="helv")
    page.insert_text((330, 100), "Right one", fontsize=14, fontname="helv")
    page.insert_text((330, 140), "Right two", fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()

    service = PdfService()
    try:
        info = service.open(path)
        page_lines = service.extract_lines(info.doc_id, 1)
        assert page_lines is not None
        assert [line.text for line in page_lines.lines] == [
            "Left one",
            "Left two",
            "Right one",
            "Right two",
        ]
    finally:
        service.close()


def test_extract_lines_keeps_full_width_title_and_body(tmp_path):
    path = tmp_path / "title-two-column.pdf"
    title = "This Is A Full Width Title That Spans Across Both Columns"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 70), title, fontsize=14, fontname="helv")
    page.insert_text((72, 100), "Left one", fontsize=14, fontname="helv")
    page.insert_text((72, 140), "Left two", fontsize=14, fontname="helv")
    page.insert_text((330, 100), "Right one", fontsize=14, fontname="helv")
    page.insert_text((330, 140), "Right two", fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()

    service = PdfService()
    try:
        info = service.open(path)
        page_lines = service.extract_lines(info.doc_id, 1)
        assert page_lines is not None
        texts = [line.text for line in page_lines.lines]
        assert len(texts) == 5
        assert set(texts) == {title, "Left one", "Left two", "Right one", "Right two"}
    finally:
        service.close()


def test_page_size_returns_point_dimensions(text_pdf):
    service = PdfService()
    try:
        info = service.open(text_pdf)
        assert service.page_size(info.doc_id, 1) == pytest.approx((595.0, 842.0))
    finally:
        service.close()


def test_page_size_runs_on_single_worker_thread(text_pdf):
    service = PdfService()
    original = service._page_size_impl
    names: list[str] = []

    def spy(doc_id: str, page: int) -> tuple[float, float]:
        names.append(threading.current_thread().name)
        return original(doc_id, page)

    service._page_size_impl = spy  # type: ignore[method-assign]
    try:
        info = service.open(text_pdf)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: service.page_size(info.doc_id, 1), range(20)))
        assert names
        assert len(set(names)) == 1
        assert all(name.startswith("pdf-worker") for name in names)
    finally:
        service.close()


def test_doc_id_stable_on_repeated_open(text_pdf):
    service = PdfService()
    try:
        first = service.open(text_pdf)
        second = service.open(text_pdf)
        assert second.doc_id == first.doc_id
        assert first.page_count == second.page_count == 1
    finally:
        service.close()


def test_open_doc_lru_stays_bounded_after_reopen(tmp_path):
    service = PdfService(max_open_docs=2)
    try:
        first = service.open(_write_pdf(tmp_path / "doc-0.pdf", ["Document zero"]))
        first_doc = service._submit(lambda: service._open_docs.get(first.doc_id))
        assert first_doc is not None
        for index in (1, 2):
            service.open(_write_pdf(tmp_path / f"doc-{index}.pdf", [f"Document {index}"]))
        assert first.doc_id not in service._open_docs
        assert service._submit(lambda: first_doc.is_closed) is True
        service.page_size(first.doc_id, 1)
        assert first.doc_id in service._open_docs
        assert len(service._open_docs) <= 2
    finally:
        service.close()


def test_render_cache_is_bounded(tmp_path):
    path = _write_pdf(tmp_path / "three-pages.pdf", ["Page one", "Page two", "Page three"])
    service = PdfService(render_cache_size=2)
    try:
        info = service.open(path)
        assert info.page_count == 3
        for page in (1, 2, 3):
            assert service.render_page_png(info.doc_id, page).startswith(b"\x89PNG")
        assert len(service._render_cache) <= 2
        assert list(service._render_cache) == [
            (info.doc_id, 2, 2.0),
            (info.doc_id, 3, 2.0),
        ]
    finally:
        service.close()


def test_max_open_docs_must_be_positive():
    with pytest.raises(ValueError):
        PdfService(max_open_docs=0)


@pytest.mark.parametrize("size", [0, -1])
def test_render_cache_size_must_be_positive(size):
    with pytest.raises(ValueError, match="render_cache_size 必须为正数"):
        PdfService(render_cache_size=size)


class _FailingPdfDocument:
    needs_pass = False

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.closed = False
        self.is_closed = False

    @property
    def page_count(self) -> int:
        raise self.error

    def close(self) -> None:
        self.closed = True
        self.is_closed = True


def test_open_maps_page_count_runtime_error(monkeypatch, tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"%PDF-1.4")
    doc = _FailingPdfDocument(RuntimeError("boom"))
    monkeypatch.setattr(pdf_service.fitz, "open", lambda _path: doc)
    service = PdfService()
    try:
        with pytest.raises(UnsupportedDocumentError, match="无法读取 PDF：boom") as exc_info:
            service.open(path)
        assert exc_info.value.__cause__ is doc.error
        assert doc.closed is True
    finally:
        service.close()


def test_open_maps_unexpected_page_count_error(monkeypatch, tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"%PDF-1.4")
    error = Exception("unexpected")
    doc = _FailingPdfDocument(error)
    monkeypatch.setattr(pdf_service.fitz, "open", lambda _path: doc)
    service = PdfService()
    try:
        with pytest.raises(UnsupportedDocumentError, match="无法读取 PDF：unexpected") as exc_info:
            service.open(path)
        assert exc_info.value.__cause__ is error
        assert doc.closed is True
    finally:
        service.close()


def test_merge_row_lines_joins_table_cells_on_same_row():
    lines = [
        ((72.0, 100.0, 150.0, 114.0), "Left cell", 0),
        ((170.0, 100.0, 250.0, 114.0), "Right cell", 1),
    ]
    merged = _merge_row_lines(lines, max_gap=30.0)
    assert len(merged) == 1
    assert merged[0][1] == "Left cell Right cell"
    assert merged[0][0] == (72.0, 100.0, 250.0, 114.0)
    assert merged[0][2] == 0


def test_merge_row_lines_keeps_overlapping_split_parts_separate():
    bbox = (72.0, 100.0, 300.0, 114.0)
    merged = _merge_row_lines([(bbox, "first part", 0), (bbox, "second part", 0)])
    assert [item[1] for item in merged] == ["first part", "second part"]
