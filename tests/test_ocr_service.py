import hashlib
from types import SimpleNamespace

import pymupdf as fitz
import pytest

from bettertranslator.services.errors import OcrUnavailableError
from bettertranslator.services.ocr_service import (
    OcrService,
    bundled_ocr_dir,
    group_ocr_boxes,
)


def _box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def test_group_merges_same_row_and_orders_by_x():
    items = [
        (_box(50, 0, 90, 10), "world", 0.9),
        (_box(0, 0, 40, 10), "Hello", 0.9),
        (_box(0, 20, 40, 30), "Next", 0.8),
    ]
    lines, mean_conf = group_ocr_boxes(items)
    assert [line.text for line in lines] == ["Hello world", "Next"]
    assert lines[0].tokens == ["Hello", "world"]
    assert mean_conf == pytest.approx(0.866666, abs=1e-4)


def test_group_merges_table_cells_with_baseline_offset():
    items = [
        (_box(0, 0, 40, 10), "Left", 0.9),
        (_box(100, 6, 140, 16), "Right", 0.9),
    ]
    lines, _ = group_ocr_boxes(items)
    assert [line.text for line in lines] == ["Left Right"]


def test_group_two_columns():
    items = [
        (_box(0, 0, 40, 10), "Left one", 0.9),
        (_box(0, 20, 40, 30), "Left two", 0.9),
        (_box(300, 0, 360, 10), "Right one", 0.9),
        (_box(300, 20, 360, 30), "Right two", 0.9),
    ]
    lines, _ = group_ocr_boxes(items, page_width=595)
    assert [line.text for line in lines] == ["Left one", "Left two", "Right one", "Right two"]


def test_group_scales_boxes_to_points():
    items = [(_box(0, 0, 200, 40), "Hello", 0.9)]
    lines, _ = group_ocr_boxes(items, scale=2.0, page_width=595)
    assert lines[0].bbox == (0.0, 0.0, 100.0, 20.0)


def test_group_empty():
    lines, mean_conf = group_ocr_boxes([])
    assert lines == []
    assert mean_conf is None


def test_group_dedupes_overlapping_same_text_keeping_higher_score():
    items = [
        (_box(0, 0, 100, 10), "Hello", 0.55),
        (_box(2, 1, 102, 11), "hello", 0.91),
    ]
    lines, mean_conf = group_ocr_boxes(items)
    assert [line.text for line in lines] == ["hello"]
    assert mean_conf == pytest.approx(0.91)


def test_group_keeps_repeated_text_in_distant_boxes():
    items = [
        (_box(0, 0, 50, 10), "Note", 0.9),
        (_box(0, 100, 50, 110), "Note", 0.9),
    ]
    lines, _ = group_ocr_boxes(items)
    assert [line.text for line in lines] == ["Note", "Note"]
    assert [line.paragraph for line in lines] == [0, 1]


def test_group_splits_paragraphs_on_vertical_gap():
    items = [
        (_box(0, 0, 120, 10), "First sentence one", 0.9),
        (_box(0, 14, 120, 24), "continues here", 0.9),
        (_box(0, 70, 120, 80), "Second paragraph", 0.9),
    ]
    lines, _ = group_ocr_boxes(items)
    assert [line.text for line in lines] == [
        "First sentence one",
        "continues here",
        "Second paragraph",
    ]
    assert [line.paragraph for line in lines] == [0, 0, 1]


def test_group_splits_paragraph_on_indent():
    items = [
        (_box(0, 0, 120, 10), "Paragraph first line", 0.9),
        (_box(0, 14, 120, 24), "still the same paragraph", 0.9),
        (_box(40, 28, 160, 38), "indented new paragraph", 0.9),
    ]
    lines, _ = group_ocr_boxes(items)
    assert [line.paragraph for line in lines] == [0, 0, 1]


def test_group_strict_fallback_keeps_spanning_box():
    items = [
        (_box(0, 0, 40, 10), "Left one", 0.9),
        (_box(0, 20, 40, 30), "Left two", 0.9),
        (_box(300, 0, 360, 10), "Right one", 0.9),
        (_box(300, 20, 360, 30), "Right two", 0.9),
        (_box(250, 40, 350, 50), "Spanning caption", 0.9),
    ]
    lines, _ = group_ocr_boxes(items, page_width=595)
    assert "Spanning caption" in [line.text for line in lines]


def test_group_two_columns_ids_sequential():
    items = [
        (_box(0, 0, 40, 10), "Left one", 0.9),
        (_box(0, 20, 40, 30), "Left two", 0.9),
        (_box(300, 0, 360, 10), "Right one", 0.9),
        (_box(300, 20, 360, 30), "Right two", 0.9),
    ]
    lines, _ = group_ocr_boxes(items, page_width=595)
    assert [line.id for line in lines] == [0, 1, 2, 3]


def test_group_rejects_nonpositive_scale():
    with pytest.raises(ValueError):
        group_ocr_boxes([(_box(0, 0, 40, 10), "Hello", 0.9)], scale=0)


def test_group_rejects_out_of_range_score():
    with pytest.raises(ValueError):
        group_ocr_boxes([(_box(0, 0, 40, 10), "Hello", 1.5)])


def test_group_rejects_nan_score():
    with pytest.raises(ValueError):
        group_ocr_boxes([(_box(0, 0, 40, 10), "Hello", float("nan"))])


class FakeEngine:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return self.result, None


class FailingEngine:
    def __call__(self, image):
        raise RuntimeError("inference failed")


class BareListEngine:
    def __init__(self, result):
        self.result = result

    def __call__(self, image):
        return self.result


class OutputLikeEngine:
    def __init__(self, result):
        self.result = result

    def __call__(self, image):
        return self.result


def test_recognize_low_quality_threshold():
    engine = FakeEngine([(_box(0, 0, 100, 20), "Hello", 0.5)])
    service = OcrService(engine_factory=lambda: engine)
    try:
        page = service.recognize_png(b"img", page=1, width=595, height=842)
        assert page.source == "ocr"
        assert page.ocr_quality_low is True
    finally:
        service.close()


def test_recognize_good_quality_and_list_result():
    engine = FakeEngine(
        [(_box(0, 0, 50, 20), "Hello", 0.95), (_box(60, 0, 110, 20), "world", 0.93)]
    )
    service = OcrService(engine_factory=lambda: engine)
    try:
        page = service.recognize_png(b"img", page=2, width=595, height=842)
        assert page.ocr_quality_low is False
        assert page.lines[0].text == "Hello world"
    finally:
        service.close()


def test_recognize_empty_result():
    engine = FakeEngine([])
    service = OcrService(engine_factory=lambda: engine)
    try:
        page = service.recognize_png(b"img", page=1, width=595, height=842)
        assert page.lines == []
        assert page.ocr_quality_low is False
    finally:
        service.close()


def test_recognize_offsets_bboxes_and_preserves_line_metadata():
    engine = FakeEngine(
        [
            (_box(0, 0, 100, 20), "Hello", 0.95),
            (_box(0, 40, 100, 60), "world", 0.9),
        ]
    )
    service = OcrService(engine_factory=lambda: engine)
    try:
        page = service.recognize_png(
            b"img",
            page=3,
            width=200,
            height=100,
            scale=2.0,
            offset=(50.0, 75.0),
        )
        assert [line.bbox for line in page.lines] == [
            (50.0, 75.0, 100.0, 85.0),
            (50.0, 95.0, 100.0, 105.0),
        ]
        assert [line.id for line in page.lines] == [0, 1]
        assert [line.text for line in page.lines] == ["Hello", "world"]
        assert [line.paragraph for line in page.lines] == [0, 1]
        assert page.source == "ocr"
        assert page.width == 200
        assert page.height == 100
    finally:
        service.close()


def test_recognize_rejects_non_finite_offset():
    engine = FakeEngine([])
    service = OcrService(engine_factory=lambda: engine)
    try:
        with pytest.raises(ValueError, match="offset"):
            service.recognize_png(
                b"img",
                page=1,
                width=100,
                height=100,
                offset=(float("nan"), 0.0),
            )
        assert engine.calls == 0
    finally:
        service.close()


def test_recognize_bare_list_result():
    engine = BareListEngine([(_box(0, 0, 50, 20), "Hello", 0.95)])
    service = OcrService(engine_factory=lambda: engine)
    try:
        page = service.recognize_png(b"img", page=1, width=595, height=842)
        assert page.ocr_quality_low is False
        assert page.lines[0].text == "Hello"
    finally:
        service.close()


def test_recognize_rapidocr_output_object():
    result = SimpleNamespace(
        boxes=[
            _box(0, 0, 50, 20),
            _box(60, 0, 110, 20),
        ],
        txts=("Hello", "world"),
        scores=(0.95, 0.93),
    )
    service = OcrService(engine_factory=lambda: OutputLikeEngine(result))
    try:
        page = service.recognize_png(b"img", page=1, width=595, height=842)
        assert page.ocr_quality_low is False
        assert [line.text for line in page.lines] == ["Hello world"]
    finally:
        service.close()


def test_recognize_rapidocr_empty_output_object():
    result = SimpleNamespace(boxes=None, txts=None, scores=None)
    service = OcrService(engine_factory=lambda: OutputLikeEngine(result))
    try:
        page = service.recognize_png(b"img", page=1, width=595, height=842)
        assert page.lines == []
        assert page.ocr_quality_low is False
    finally:
        service.close()


def test_recognize_after_close_raises():
    engine = FakeEngine([(_box(0, 0, 100, 20), "Hello", 0.9)])
    service = OcrService(engine_factory=lambda: engine)
    service.close()
    with pytest.raises(OcrUnavailableError):
        service.recognize_png(b"img", page=1, width=595, height=842)
    assert engine.calls == 0


def test_recognize_engine_factory_error():
    def factory():
        raise RuntimeError("model missing")

    service = OcrService(engine_factory=factory)
    try:
        with pytest.raises(OcrUnavailableError, match="model missing"):
            service.recognize_png(b"img", page=1, width=595, height=842)
    finally:
        service.close()


def test_recognize_preserves_ocr_unavailable_error():
    def factory():
        raise OcrUnavailableError("engine missing")

    service = OcrService(engine_factory=factory)
    try:
        with pytest.raises(OcrUnavailableError, match=r"^engine missing$"):
            service.recognize_png(b"img", page=1, width=595, height=842)
    finally:
        service.close()


def test_recognize_inference_error():
    service = OcrService(engine_factory=FailingEngine)
    try:
        with pytest.raises(OcrUnavailableError, match="inference failed"):
            service.recognize_png(b"img", page=1, width=595, height=842)
    finally:
        service.close()


_BUNDLED_OCR_SHA256 = {
    "PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    "ppocrv6_dict.txt": "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
}


def _render_ocr_test_png() -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page(width=900, height=240)
        page.insert_text(
            (40, 80),
            "BetterTranslator OCR integration test 2026",
            fontsize=36,
            fontname="helv",
        )
        page.insert_text(
            (40, 150),
            "The system uses a convolutional neural network.",
            fontsize=28,
            fontname="helv",
        )
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


@pytest.mark.integration
def test_bundled_ppocrv6_recognizes_generated_png():
    data_dir = bundled_ocr_dir()
    for name, expected in _BUNDLED_OCR_SHA256.items():
        path = data_dir / name
        assert path.is_file(), f"缺少内置 OCR 文件：{path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected

    png = _render_ocr_test_png()
    service = OcrService()
    try:
        page = service.recognize_png(png, page=1, width=900, height=240, scale=2.0)
    finally:
        service.close()

    assert page.source == "ocr"
    assert page.ocr_quality_low is False
    text = " ".join(line.text for line in page.lines)
    assert "BetterTranslator" in text
    assert "convolutional neural network" in text
    assert [line.id for line in page.lines] == list(range(len(page.lines)))
    assert all(line.paragraph is not None for line in page.lines)
