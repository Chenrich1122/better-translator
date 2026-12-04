import asyncio
import base64
import dataclasses
import json
import re
import threading
import time

import pymupdf as fitz
import pytest
import uvicorn

from bettertranslator.__main__ import bind_socket, wait_for_server
from bettertranslator.api import create_app
from bettertranslator.models import AppSettings, CompletionResult
from bettertranslator.services.cache import TranslationCache
from bettertranslator.services.errors import LlmAuthError
from bettertranslator.services.ocr_service import OcrService
from bettertranslator.services.page_service import PageService
from bettertranslator.services.pdf_service import PdfService
from tests.conftest import FakeSegmenter

pytestmark = [pytest.mark.e2e, pytest.mark.enable_socket]


def wait_until(predicate, timeout=5.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class FakeEngine:
    def __init__(self):
        self.calls = 0
        self.score = 0.9
        self.empty = False
        self.fail = False

    def __call__(self, image):
        self.calls += 1
        if self.fail:
            raise RuntimeError("engine down")
        if self.empty:
            return ([], None)
        box = [(0, 0), (300, 0), (300, 30), (0, 30)]
        return ([(box, "Scanned lecture content appears here.", self.score)], None)


class SlowPageService(PageService):
    def __init__(self, pdf, ocr, slow_page=1):
        super().__init__(pdf, ocr)
        self.slow_page = slow_page
        self.entered = threading.Event()
        self.release = threading.Event()

    def get_page_lines(self, doc_id, page, force_ocr=False):
        if page == self.slow_page:
            self.entered.set()
            self.release.wait(timeout=10)
        return super().get_page_lines(doc_id, page, force_ocr)


class SlowUploadPdfService(PdfService):
    def __init__(self):
        super().__init__()
        self.block_next = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def open(self, path):
        if self.block_next:
            self.block_next = False
            self.entered.set()
            self.release.wait(timeout=10)
        return super().open(path)


class E2EFakeClient:
    model = "deepseek-chat"
    base_url = "https://fake"

    def __init__(self):
        self.calls = 0
        self.word_delay = 0.0
        self.invalid_until = 0
        self.xss = False
        self.rich_senses = False
        self.sentence_ok = False
        self.auth_fail = False
        self.bad_output_lines = {}
        self.slow_lines = set()
        self.slow_delay = 1.0
        self.word_started = threading.Event()
        self.slow_started = threading.Event()
        self.slow_completed = threading.Event()
        self.payloads = []

    async def complete_json(self, system, user, max_tokens):
        self.calls += 1
        if user.strip().lower().startswith("return"):
            return CompletionResult(content='{"ok": true}')
        payload = json.loads(user)
        self.payloads.append(payload)
        if self.auth_fail:
            raise LlmAuthError()
        line_ids = {line["id"] for line in payload["lines"]}
        bad = [line_id for line_id in line_ids if self.bad_output_lines.get(line_id, 0) > 0]
        if bad:
            for line_id in bad:
                self.bad_output_lines[line_id] -= 1
            return CompletionResult(content="not json", finish_reason="stop")
        if self.invalid_until >= self.calls:
            return CompletionResult(content="not json", finish_reason="stop")
        if line_ids & self.slow_lines:
            self.slow_started.set()
            await asyncio.sleep(self.slow_delay)
            self.slow_completed.set()
        if payload["granularity"] == "word":
            self.word_started.set()
            if self.word_delay:
                await asyncio.sleep(self.word_delay)
        out = []
        for line in payload["lines"]:
            sentence = None
            if self.sentence_ok and payload.get("sentence_translation"):
                sentence = f"{line['text']}（行译）"
            if payload["granularity"] == "word":
                tokens = []
                for index, token in enumerate(line["tokens"]):
                    zh = '<img src=x onerror="window.__xss=1">' if self.xss else f"{token}-义"
                    senses = [{"zh": zh, "conf": 90}]
                    if self.rich_senses:
                        senses.append({"zh": f"{zh}2", "conf": 80})
                    tokens.append(
                        {
                            "i": index,
                            "en": token,
                            "zh": zh,
                            "pos": "n. 名词",
                            "ipa": "kæt" if token.rstrip(".") == "cat" else None,
                            "senses": senses,
                        }
                    )
                out.append({"id": line["id"], "tokens": tokens, "sentence_zh": sentence})
            else:
                phrases = []
                for index, phrase in enumerate(line["phrases"]):
                    zh = '<img src=x onerror="window.__xss=1">' if self.xss else "短语"
                    senses = [{"zh": zh, "conf": 90}]
                    if self.rich_senses:
                        senses.append({"zh": f"{zh}2", "conf": 80})
                    phrases.append(
                        {
                            "i": index,
                            "en": phrase["text"],
                            "zh": zh,
                            "pos": "名词短语",
                            "ipa": "kæt" if "cat" in phrase["text"] else None,
                            "senses": senses,
                        }
                    )
                out.append(
                    {
                        "id": line["id"],
                        "phrases": phrases,
                        "sentence_zh": sentence,
                    }
                )
        return CompletionResult(
            content=json.dumps({"lines": out}, ensure_ascii=False),
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
        )

    async def close(self):
        return


@dataclasses.dataclass
class LiveServer:
    url: str
    fake: E2EFakeClient
    engine: FakeEngine
    settings: dict
    page_service: PageService
    segmenter: FakeSegmenter


@pytest.fixture
def server_factory(tmp_path):
    started = []

    def start(settings=None, engine=None, delay_first_page=False, pdf_service=None, segmenter=None):
        fake = E2EFakeClient()
        engine_obj = engine or FakeEngine()
        pdf = pdf_service or PdfService()
        ocr = OcrService(engine_factory=lambda: engine_obj)
        page_service = SlowPageService(pdf, ocr) if delay_first_page else PageService(pdf, ocr)
        segmenter_obj = FakeSegmenter() if segmenter is None else segmenter
        settings_state = {
            "value": settings if settings is not None else AppSettings(api_key="sk-test")
        }
        app = create_app(
            api_token="test-token",
            pdf_service=pdf,
            ocr_service=ocr,
            page_service=page_service,
            cache=TranslationCache(tmp_path / "cache.db"),
            settings_loader=lambda: settings_state["value"],
            settings_saver=lambda value: settings_state.__setitem__("value", value),
            client_factory=lambda settings: fake,
            phrase_segmenter=segmenter_obj,
        )
        sock = bind_socket()
        port = int(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        assert wait_for_server("127.0.0.1", port, timeout=10)
        started.append((server, thread, page_service, segmenter_obj))
        return LiveServer(
            url=f"http://127.0.0.1:{port}/#token=test-token",
            fake=fake,
            engine=engine_obj,
            settings=settings_state,
            page_service=page_service,
            segmenter=segmenter_obj,
        )

    try:
        yield start
    finally:
        for server, thread, page_service, segmenter_obj in started:
            if isinstance(page_service, SlowPageService):
                page_service.release.set()
            server.should_exit = True
            thread.join(timeout=5)
            segmenter_obj.close()


@pytest.fixture
def browser_page():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(
                "Chromium 未安装或无法启动；请先运行 "
                "`uv run playwright install chromium`。原始错误：" + str(exc)
            )
        page = browser.new_page()
        page.set_default_timeout(8000)
        try:
            yield page
        finally:
            browser.close()


def wait_for_ready(page) -> None:
    page.wait_for_function(
        "() => Boolean(document.documentElement.dataset.theme) && "
        "document.getElementById('workspace').style.getPropertyValue('--split') !== ''"
    )


def paste_and_translate(page, url: str, text: str) -> None:
    page.goto(url)
    wait_for_ready(page)
    page.click("#pasteBtn")
    page.fill("#pasteArea", text)
    page.click("#translatePasteBtn")


def wait_for_glosses(page, timeout=8000) -> None:
    page.wait_for_function(
        "() => document.querySelectorAll('.token').length > 0 && "
        "document.querySelectorAll('.token.pending').length === 0",
        timeout=timeout,
    )


def _fake_translation_events():
    line = {
        "id": 0,
        "tokens": [
            {
                "en": "The",
                "zh": "这",
                "pos": "det. 限定词",
                "ipa": None,
                "senses": [{"zh": "这", "conf": 90}],
            },
            {
                "en": "cat.",
                "zh": "猫",
                "pos": "n. 名词",
                "ipa": "kæt",
                "senses": [{"zh": "猫", "conf": 90}],
            },
        ],
        "sentence_zh": None,
    }
    return [
        ("meta", {"chunk_count": 1, "cached_chunks": 0}),
        ("chunk", {"chunk_id": 0, "lines": [line]}),
        (
            "done",
            {
                "elapsed_ms": 5,
                "cached_chunks": 0,
                "first_chunk_ms": 1,
                "prompt_tokens": 1,
                "completion_tokens": 2,
            },
        ),
    ]


def _sse_body(events, newline="\n"):
    return "".join(
        f"event: {event}{newline}data: {json.dumps(data, ensure_ascii=False)}{newline}{newline}"
        for event, data in events
    )


def _ir_block(
    block_id,
    block_type,
    text,
    *,
    unit_ids=(),
    reading_order=0,
    bbox=(72.0, 100.0, 400.0, 130.0),
    anchor_id=None,
):
    return {
        "block_id": block_id,
        "type": block_type,
        "bbox": list(bbox),
        "reading_order": reading_order,
        "text": text,
        "anchor_id": anchor_id if anchor_id is not None else f"a-{block_id}",
        "source_line_ids": [],
        "unit_ids": list(unit_ids),
    }


def _ir_gloss(en, zh):
    return {
        "en": en,
        "zh": zh,
        "pos": "n. 名词",
        "ipa": None,
        "senses": [{"zh": zh, "conf": 90}],
    }


def _ir_meta(blocks, *, unit_count, width=595.0, height=842.0):
    return {
        "chunk_count": 1,
        "cached_chunks": 0,
        "page": 1,
        "width": width,
        "height": height,
        "source": "native",
        "page_source": "text",
        "unit_count": unit_count,
        "blocks": blocks,
    }


def _ir_done():
    return {
        "elapsed_ms": 5,
        "cached_chunks": 0,
        "first_chunk_ms": 1,
        "prompt_tokens": 10,
        "completion_tokens": 20,
    }


def _install_ir_route(browser_page, handler):
    browser_page.route(
        "**/api/documents/*/pages/*/translate/ir",
        handler,
    )


def _fulfill_ir(route, events):
    route.fulfill(
        status=200,
        headers={"Content-Type": "text/event-stream"},
        body=_sse_body(events),
    )


def _wait_for_page_image(page) -> None:
    page.wait_for_function(
        "() => { const img = document.getElementById('pageImage'); "
        "return img && img.naturalWidth > 0; }"
    )


def test_paste_translation_hover_and_status(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    assert browser_page.locator("#welcome").is_visible()
    browser_page.click("#welcomePasteBtn")
    browser_page.fill("#pasteArea", "The cat.")
    browser_page.click("#translatePasteBtn")
    wait_for_glosses(browser_page)
    assert browser_page.locator(".token-en").all_inner_texts() == ["The cat."]
    assert srv.fake.payloads[0]["granularity"] == "phrase"
    assert srv.fake.payloads[0]["sentence_translation"] is False
    browser_page.locator(".token[data-en='The cat.']").hover()
    card = browser_page.locator("#hoverCard")
    assert card.is_visible()
    assert "语境义" in card.inner_text()
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    status = browser_page.locator("#statusText").inner_text()
    assert "翻译完成" in status
    assert "缓存 0/1" in status
    assert "tokens 10/20" in status


def test_hover_card_details_and_confidence(server_factory, browser_page):
    srv = server_factory()
    srv.fake.rich_senses = True
    paste_and_translate(browser_page, srv.url, "The cat.")
    wait_for_glosses(browser_page)
    browser_page.locator(".token[data-en='The cat.']").hover()
    card = browser_page.locator("#hoverCard")
    assert card.is_visible()
    box = card.bounding_box()
    assert box is not None
    assert round(box["width"]) == 320
    text = card.inner_text()
    assert "cat" in text
    assert "kæt" in text
    assert "名词短语" in text
    assert "语境义" in text
    assert card.locator(".sense-row").count() == 2
    assert card.locator(".sense-dot.strong").count() == 1
    assert card.locator(".sense-row.dim").count() == 1
    viewport = browser_page.viewport_size
    assert box["x"] >= 0 and box["y"] >= 0
    assert box["x"] + box["width"] <= viewport["width"] + 1
    assert box["y"] + box["height"] <= viewport["height"] + 1
    browser_page.evaluate("document.getElementById('rightPane').dispatchEvent(new Event('scroll'))")
    assert not card.is_visible()


def test_exact_computed_visual_values(server_factory, browser_page):
    srv = server_factory()
    srv.fake.sentence_ok = True
    paste_and_translate(browser_page, srv.url, "The cat.")
    wait_for_glosses(browser_page)
    browser_page.locator(".token[data-en='The cat.']").hover()
    styles = browser_page.evaluate(
        """() => {
          const get = (selector) => getComputedStyle(document.querySelector(selector));
          return {
            theme: document.documentElement.dataset.theme,
            bodyBackground: getComputedStyle(document.body).backgroundColor,
            toolbarHeight: getComputedStyle(
              document.getElementById('toolbar')
            ).height,
            statusHeight: getComputedStyle(
              document.getElementById('statusBar')
            ).height,
            rightPadding: getComputedStyle(
              document.getElementById('rightPane')
            ).padding,
            navRadius: getComputedStyle(
              document.getElementById('pageNav')
            ).borderRadius,
            navBorder: getComputedStyle(
              document.getElementById('pageNav')
            ).borderTopWidth,
            navButtonBorder: getComputedStyle(
              document.getElementById('prevPageBtn')
            ).borderTopWidth,
            zoomRadius: getComputedStyle(
              document.querySelector('.zoom-controls')
            ).borderRadius,
            en: get('.token-en').fontSize,
            zh: get('.token-zh').fontSize,
            pos: get('.token-pos').fontSize,
            posDisplay: get('.token-pos').display,
            padding: get('.token').padding,
            radius: get('.token').borderRadius,
            mirrorWidth: document.querySelector('.mirror-line').style.width,
            mirrorLeft: document.querySelector('.mirror-line').style.marginLeft,
            mirrorEnDisplay: getComputedStyle(
              document.querySelector('.mirror-line-en')
            ).display,
            mirrorEnWrap: getComputedStyle(
              document.querySelector('.mirror-line-en')
            ).flexWrap,
            mirrorRows: document.querySelectorAll('.mirror-line').length,
            imageTransition: getComputedStyle(
              document.getElementById('pageImage')
            ).transitionDuration,
            imageRadius: getComputedStyle(
              document.getElementById('pageImage')
            ).borderRadius,
            cardWidth: getComputedStyle(
              document.getElementById('hoverCard')
            ).width,
          };
        }"""
    )
    assert styles["theme"] == "dark"
    assert styles["bodyBackground"] == "rgb(18, 23, 27)"
    assert styles["toolbarHeight"] == "52px"
    assert styles["statusHeight"] == "28px"
    assert styles["rightPadding"] == "28px 40px 56px"
    assert styles["navRadius"] == "8px"
    assert styles["navBorder"] == "1px"
    assert styles["navButtonBorder"] == "0px"
    assert styles["zoomRadius"] == "8px"
    assert styles["en"] == "18px"
    assert styles["zh"] == "12px"
    assert styles["pos"] == "10px"
    assert styles["posDisplay"] == "none"
    assert styles["padding"] == "1px 3px"
    assert styles["radius"] == "3px"
    assert styles["mirrorWidth"] == "100%"
    assert styles["mirrorLeft"] == "0%"
    assert styles["mirrorEnDisplay"] == "flex"
    assert styles["mirrorEnWrap"] == "wrap"
    assert styles["mirrorRows"] == 1
    assert styles["imageTransition"] == "0.15s"
    assert styles["imageRadius"] == "3px"
    assert styles["cardWidth"] == "320px"
    assert browser_page.locator("#sentenceCheckbox").is_checked() is False
    assert browser_page.locator(".mirror-sentence").count() == 0
    browser_page.check("#sentenceCheckbox")
    browser_page.wait_for_selector(".mirror-sentence")
    assert browser_page.locator(".mirror-sentence").first.inner_text() == "The cat.（行译）"
    assert srv.fake.payloads[-1]["sentence_translation"] is True
    sentence_size = browser_page.evaluate(
        "getComputedStyle(document.querySelector('.mirror-sentence')).fontSize"
    )
    assert sentence_size == "12.5px"


def _write_paragraph_pdf(path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "First paragraph line one.", fontsize=14, fontname="helv")
    page.insert_text((72, 120), "First paragraph line two.", fontsize=14, fontname="helv")
    page.insert_text((72, 240), "Second paragraph starts here.", fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()


def _pdf_text_lines(path) -> list[tuple[tuple[float, float, float, float], str]]:
    doc = fitz.open(path)
    try:
        lines = []
        for block in doc[0].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                if text:
                    lines.append((line["bbox"], text))
        lines.sort(key=lambda item: (round(item[0][1], 1), item[0][0]))
        return lines
    finally:
        doc.close()


def _mirror_geometry(line) -> tuple[float, float]:
    return line.evaluate("el => [parseFloat(el.style.marginLeft), parseFloat(el.style.width)]")


def test_paragraph_reflow_and_typography(server_factory, browser_page, tmp_path):
    srv = server_factory()
    pdf = tmp_path / "paragraphs.pdf"
    _write_paragraph_pdf(pdf)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(pdf))
    browser_page.wait_for_selector(
        '[data-block-text="Second paragraph starts here."]', state="attached"
    )
    wait_for_glosses(browser_page)

    first_text = "First paragraph line one. First paragraph line two."
    second_text = "Second paragraph starts here."
    blocks = browser_page.locator(".ir-block")
    assert blocks.count() == 2
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockType)") == [
        "paragraph",
        "paragraph",
    ]
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockText)") == [
        first_text,
        second_text,
    ]
    assert blocks.evaluate_all("els => els.map(el => getComputedStyle(el).position)") == [
        "relative",
        "relative",
    ]
    assert browser_page.locator(".page-mirror").count() == 0
    assert browser_page.locator(".mirror-line").count() == 0
    assert browser_page.locator(".paragraph-block").count() == 0
    assert browser_page.locator(".line-flow").count() == 0
    assert browser_page.locator(".line-tokens").count() == 0
    assert browser_page.locator(".ir-block .block-sentence.hidden").count() == 2

    for index, text in enumerate((first_text, second_text)):
        block = blocks.nth(index)
        assert block.get_attribute("data-block-id").startswith("p1.b")
        assert block.get_attribute("data-anchor-id") == f"p1.b{index}"
        assert block.locator(".ir-block-content").count() == 1
        assert block.locator(".token-zh").count() >= 1
        line_texts = block.locator(".token").evaluate_all(
            "els => Array.from(new Set(els.map(el => el.dataset.lineText)))"
        )
        assert line_texts == [text]

    styles = browser_page.evaluate(
        """() => {
          const block = document.querySelector('.ir-block');
          return {
            en: getComputedStyle(block.querySelector('.token-en')).fontSize,
            zh: getComputedStyle(block.querySelector('.token-zh')).fontSize,
            zhDisplay: getComputedStyle(block.querySelector('.token-zh')).display,
            posDisplay: getComputedStyle(block.querySelector('.token-pos')).display,
            posFont: getComputedStyle(block.querySelector('.token-pos')).fontSize,
          };
        }"""
    )
    assert styles == {
        "en": "18px",
        "zh": "12.5px",
        "zhDisplay": "block",
        "posDisplay": "none",
        "posFont": "10px",
    }
    assert _translated_token_text(browser_page) == (
        "First paragraph line one. First paragraph line two. Second paragraph starts here."
    )

    browser_page.locator(f'.token[data-en="{first_text}"]').click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length > 0"
    )
    assert detail.locator(".word-detail-line").inner_text() == first_text


def _write_two_column_pdf(path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for index, text in enumerate(["Left column first line.", "Left column second line."]):
        page.insert_text((50, 100 + index * 24), text, fontsize=14, fontname="helv")
    for index, text in enumerate(["Right column first line.", "Right column second line."]):
        page.insert_text((330, 100 + index * 24), text, fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()


def test_two_column_page_renders_in_reading_order(server_factory, browser_page, tmp_path):
    srv = server_factory()
    pdf = tmp_path / "two-columns.pdf"
    _write_two_column_pdf(pdf)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(pdf))
    browser_page.wait_for_selector(
        '[data-block-text="Right column second line."]', state="attached"
    )
    wait_for_glosses(browser_page)

    assert browser_page.locator(".page-mirror").count() == 0
    blocks = browser_page.locator(".ir-block")
    assert blocks.count() == 4
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockText)") == [
        "Left column first line.",
        "Left column second line.",
        "Right column first line.",
        "Right column second line.",
    ]
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockType)") == [
        "paragraph",
        "paragraph",
        "paragraph",
        "paragraph",
    ]
    assert _translated_token_text(browser_page) == (
        "Left column first line. Left column second line. "
        "Right column first line. Right column second line."
    )
    for block in blocks.all():
        assert block.locator(".token-zh").first.inner_text() == "短语"


def test_pdf_block_view_renders_types_in_reading_order(server_factory, browser_page, text_pdf):
    srv = server_factory()
    requests = []
    title = _ir_block("b-title", "title", "Document title", unit_ids=["b-title"], reading_order=1)
    heading = _ir_block(
        "b-heading", "heading", "Section heading", unit_ids=["b-heading"], reading_order=2
    )
    paragraph = _ir_block(
        "b-para",
        "paragraph",
        "First part. Second part.",
        unit_ids=["b-para#0", "b-para#1"],
        reading_order=3,
        bbox=(72.0, 180.0, 500.0, 240.0),
    )
    list_item = _ir_block(
        "b-list", "list_item", "First list item", unit_ids=["b-list"], reading_order=4
    )
    table = _ir_block("b-table", "table", "A | B\n1 | 2", reading_order=5)
    formula = _ir_block("b-formula", "formula", "E = mc^2", reading_order=6)
    caption = _ir_block("b-caption", "caption", "Figure 1: Caption text", reading_order=7)
    header = _ir_block("b-header", "header", "Course header", reading_order=0)
    footer = _ir_block("b-footer", "footer", "Page footer", reading_order=8)
    footnote = _ir_block("b-footnote", "footnote", "1 Footnote text", reading_order=9)
    # Deliberately shuffled payload order: the client must use reading_order.
    meta = _ir_meta(
        [formula, paragraph, title, footer, table, header, list_item, footnote, heading, caption],
        unit_count=5,
    )
    block_events = [
        (
            "block",
            {
                "block_id": "b-para",
                "unit_id": "b-para#1",
                "tokens": [_ir_gloss("Second part.", "第二部分")],
                "sentence_zh": None,
            },
        ),
        (
            "block",
            {
                "block_id": "b-title",
                "unit_id": "b-title",
                "tokens": [_ir_gloss("Document title", "文档标题")],
                "sentence_zh": None,
            },
        ),
        (
            "block",
            {
                "block_id": "b-list",
                "unit_id": "b-list",
                "tokens": [_ir_gloss("First list item", "第一项")],
                "sentence_zh": None,
            },
        ),
        (
            "block",
            {
                "block_id": "b-heading",
                "unit_id": "b-heading",
                "tokens": [_ir_gloss("Section heading", "章节标题")],
                "sentence_zh": None,
            },
        ),
        # This unit arrives after its sibling, but must render first.
        (
            "block",
            {
                "block_id": "b-para",
                "unit_id": "b-para#0",
                "tokens": [_ir_gloss("First part.", "第一部分")],
                "sentence_zh": None,
            },
        ),
    ]

    def handler(route):
        requests.append(route.request.post_data_json)
        _fulfill_ir(route, [("meta", meta), *block_events, ("done", _ir_done())])

    _install_ir_route(browser_page, handler)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(text_pdf))
    browser_page.wait_for_selector('[data-block-id="b-para"]', state="attached")
    wait_for_glosses(browser_page)

    assert requests[0]["granularity"] == "phrase"
    assert requests[0]["sentence_translation"] is False
    assert browser_page.locator(".page-mirror").count() == 0
    blocks = browser_page.locator(".ir-block")
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockType)") == [
        "header",
        "title",
        "heading",
        "paragraph",
        "list_item",
        "table",
        "formula",
        "caption",
        "footer",
        "footnote",
    ]
    assert blocks.evaluate_all("els => els.map(el => el.dataset.blockText)") == [
        "Course header",
        "Document title",
        "Section heading",
        "First part. Second part.",
        "First list item",
        "A | B\n1 | 2",
        "E = mc^2",
        "Figure 1: Caption text",
        "Page footer",
        "1 Footnote text",
    ]

    para = browser_page.locator('[data-block-id="b-para"]')
    assert para.locator(".ir-unit").evaluate_all("els => els.map(el => el.dataset.unitId)") == [
        "b-para#0",
        "b-para#1",
    ]
    assert para.locator(".token-en").all_inner_texts() == ["First part.", "Second part."]
    assert browser_page.locator('[data-block-id="b-title"] .token-en').inner_text() == (
        "Document title"
    )
    assert browser_page.locator('[data-block-id="b-list"] .block-bullet').count() == 1
    assert browser_page.locator('[data-block-id="b-table"] .block-original').inner_text() == (
        "A | B\n1 | 2"
    )
    assert browser_page.locator('[data-block-id="b-formula"] .block-original').inner_text() == (
        "E = mc^2"
    )
    assert browser_page.locator('[data-block-id="b-formula"] .token').count() == 0
    assert browser_page.locator('[data-block-id="b-table"] .token').count() == 0
    assert browser_page.locator(".ir-block .block-sentence:not(.hidden)").count() == 0

    sizes = browser_page.evaluate(
        """() => {
          const size = (selector) =>
            getComputedStyle(document.querySelector(selector + ' .token-en')).fontSize;
          const pos = getComputedStyle(
            document.querySelector('.ir-block .token-pos')
          ).display;
          return {
            title: size('.ir-block-title'),
            heading: size('.ir-block-heading'),
            paragraph: size('.ir-block-paragraph'),
            pos,
          };
        }"""
    )
    assert sizes == {"title": "30px", "heading": "21px", "paragraph": "18px", "pos": "none"}


def test_pdf_block_sentence_toggle(server_factory, browser_page, text_pdf):
    srv = server_factory()
    requests = []
    block = _ir_block("b-sentence", "paragraph", "Sentence sample.", unit_ids=["b-sentence"])
    meta = _ir_meta([block], unit_count=1)

    def handler(route):
        payload = route.request.post_data_json
        requests.append(payload)
        sentence = "整块行译" if payload.get("sentence_translation") else None
        _fulfill_ir(
            route,
            [
                ("meta", meta),
                (
                    "block",
                    {
                        "block_id": "b-sentence",
                        "unit_id": "b-sentence",
                        "tokens": [_ir_gloss("Sentence sample.", "句子示例")],
                        "sentence_zh": sentence,
                    },
                ),
                ("done", _ir_done()),
            ],
        )

    _install_ir_route(browser_page, handler)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(text_pdf))
    browser_page.wait_for_selector('[data-block-id="b-sentence"]', state="attached")
    wait_for_glosses(browser_page)
    sentence = browser_page.locator('[data-block-id="b-sentence"] .block-sentence')
    assert sentence.evaluate("el => el.classList.contains('hidden')") is True
    assert requests[0]["sentence_translation"] is False

    browser_page.check("#sentenceCheckbox")
    browser_page.wait_for_selector('[data-block-id="b-sentence"] .block-sentence:not(.hidden)')
    assert sentence.inner_text() == "整块行译"
    assert requests[-1]["sentence_translation"] is True
    assert len(requests) >= 2
    wait_for_glosses(browser_page)


def test_pdf_block_error_and_retry(server_factory, browser_page, text_pdf):
    srv = server_factory()
    requests = []
    block = _ir_block("b-error", "paragraph", "Retry sample.", unit_ids=["b-error"])
    meta = _ir_meta([block], unit_count=1)

    def handler(route):
        requests.append(route.request.post_data_json)
        if len(requests) == 1:
            _fulfill_ir(
                route,
                [
                    ("meta", meta),
                    (
                        "block_error",
                        {
                            "chunk_id": 0,
                            "block_ids": ["b-error"],
                            "unit_ids": ["b-error"],
                            "code": "llm_request",
                            "message": "请求参数被模型服务拒绝",
                            "retryable": True,
                        },
                    ),
                    ("done", _ir_done()),
                ],
            )
            return
        _fulfill_ir(
            route,
            [
                ("meta", meta),
                (
                    "block",
                    {
                        "block_id": "b-error",
                        "unit_id": "b-error",
                        "tokens": [_ir_gloss("Retry sample.", "重试示例")],
                        "sentence_zh": None,
                    },
                ),
                ("done", _ir_done()),
            ],
        )

    _install_ir_route(browser_page, handler)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(text_pdf))
    bar = browser_page.locator('[data-block-id="b-error"] .block-error-bar')
    bar.wait_for(state="visible")
    assert "请求参数被模型服务拒绝" in bar.inner_text()
    assert "block-error" in (
        browser_page.locator('[data-block-id="b-error"]').get_attribute("class") or ""
    )
    retry = browser_page.get_by_role("button", name="重试本块")
    assert retry.count() == 1
    retry.click()
    assert wait_until(lambda: len(requests) == 2, timeout=5)
    wait_for_glosses(browser_page)
    bar.wait_for(state="detached")
    assert requests[-1]["retry_chunk_ids"] == [0]
    assert browser_page.locator('[data-block-id="b-error"] .token-en').inner_text() == (
        "Retry sample."
    )


def test_pdf_block_anchor_highlight_and_word_detail(server_factory, browser_page, text_pdf):
    srv = server_factory()
    block = _ir_block(
        "b-anchor",
        "paragraph",
        "Anchor sample text.",
        unit_ids=["b-anchor"],
        bbox=(100.0, 200.0, 300.0, 260.0),
    )
    meta = _ir_meta([block], unit_count=1)

    def handler(route):
        _fulfill_ir(
            route,
            [
                ("meta", meta),
                (
                    "block",
                    {
                        "block_id": "b-anchor",
                        "unit_id": "b-anchor",
                        "tokens": [_ir_gloss("Anchor sample text.", "锚点示例")],
                        "sentence_zh": None,
                    },
                ),
                ("done", _ir_done()),
            ],
        )

    _install_ir_route(browser_page, handler)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(text_pdf))
    _wait_for_page_image(browser_page)
    browser_page.wait_for_selector('[data-block-id="b-anchor"]', state="attached")
    wait_for_glosses(browser_page)

    browser_page.locator('[data-block-id="b-anchor"]').evaluate("el => el.click()")
    browser_page.wait_for_selector(".pdf-highlight")
    values = browser_page.evaluate(
        """() => {
          const img = document.getElementById('pageImage');
          const overlay = document.querySelector('.pdf-highlight');
          const scale = img.clientWidth / 595;
          const block = document.querySelector('[data-block-id="b-anchor"]');
          return {
            parent: overlay.parentElement.id,
            left: parseFloat(overlay.style.left),
            top: parseFloat(overlay.style.top),
            width: parseFloat(overlay.style.width),
            height: parseFloat(overlay.style.height),
            expectedLeft: img.offsetLeft + 100 * scale,
            expectedTop: img.offsetTop + 200 * scale,
            expectedWidth: 200 * scale,
            expectedHeight: 60 * scale,
            active: block.classList.contains('block-active'),
          };
        }"""
    )
    assert values["parent"] == "pageViewport"
    assert values["left"] == pytest.approx(values["expectedLeft"], abs=1)
    assert values["top"] == pytest.approx(values["expectedTop"], abs=1)
    assert values["width"] == pytest.approx(values["expectedWidth"], abs=1)
    assert values["height"] == pytest.approx(values["expectedHeight"], abs=1)
    assert values["active"] is True, values
    browser_page.wait_for_selector(".pdf-highlight", state="detached", timeout=3500)

    browser_page.locator('.token[data-en="Anchor sample text."]').click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length > 0"
    )
    assert detail.locator(".word-detail-line").inner_text() == "Anchor sample text."


def test_pdf_anchor_highlight_clears_on_layout_change(server_factory, browser_page, text_pdf):
    srv = server_factory()
    block = _ir_block(
        "b-anchor",
        "paragraph",
        "Anchor sample text.",
        unit_ids=["b-anchor"],
        bbox=(100.0, 200.0, 300.0, 260.0),
    )
    meta = _ir_meta([block], unit_count=1)

    def handler(route):
        _fulfill_ir(
            route,
            [
                ("meta", meta),
                (
                    "block",
                    {
                        "block_id": "b-anchor",
                        "unit_id": "b-anchor",
                        "tokens": [_ir_gloss("Anchor sample text.", "锚点示例")],
                        "sentence_zh": None,
                    },
                ),
                ("done", _ir_done()),
            ],
        )

    _install_ir_route(browser_page, handler)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(text_pdf))
    _wait_for_page_image(browser_page)
    browser_page.wait_for_selector('[data-block-id="b-anchor"]', state="attached")
    wait_for_glosses(browser_page)

    block_el = browser_page.locator('[data-block-id="b-anchor"]')

    def split_ratio():
        return browser_page.evaluate(
            "() => document.getElementById('workspace').style.getPropertyValue('--split')"
        )

    def click_block():
        block_el.evaluate("el => el.click()")
        browser_page.wait_for_selector(".pdf-highlight", state="attached")

    def assert_cleared():
        # Prompt cleanup (well under HIGHLIGHT_MS) proves the layout-change
        # handler ran; the 2s auto-dismiss alone must not satisfy this.
        browser_page.wait_for_selector(".pdf-highlight", state="detached", timeout=500)
        browser_page.wait_for_function(
            "() => !document.querySelector('[data-block-id=\"b-anchor\"]')"
            ".classList.contains('block-active')",
            timeout=500,
        )
        assert browser_page.locator(".pdf-highlight").count() == 0

    assert browser_page.locator("#zoomLevel").inner_text() == "100%"
    click_block()
    browser_page.click("#zoomInBtn")
    assert browser_page.locator("#zoomLevel").inner_text() == "125%"
    assert_cleared()

    split_before = split_ratio()
    aria_before = browser_page.get_attribute("#splitter", "aria-valuenow")
    click_block()
    browser_page.locator("#splitter").press("ArrowRight")
    assert split_ratio() != split_before
    assert browser_page.get_attribute("#splitter", "aria-valuenow") != aria_before
    assert_cleared()

    split_before = split_ratio()
    click_block()
    box = browser_page.locator("#splitter").bounding_box()
    assert box is not None
    x = box["x"] + box["width"] / 2
    y = box["y"] + 40
    browser_page.mouse.move(x, y)
    browser_page.mouse.down()
    browser_page.mouse.move(x + 80, y, steps=4)
    browser_page.mouse.up()
    assert split_ratio() != split_before
    assert_cleared()

    width_before = browser_page.evaluate("() => window.innerWidth")
    click_block()
    browser_page.set_viewport_size({"width": 1100, "height": 760})
    browser_page.wait_for_function(
        f"() => window.innerWidth === 1100 && window.innerWidth !== {width_before}",
        timeout=500,
    )
    assert_cleared()

    # The old 2s overlay timers must not resurrect a stale highlight.
    browser_page.wait_for_timeout(2200)
    assert browser_page.locator(".pdf-highlight").count() == 0
    assert "block-active" not in (block_el.get_attribute("class") or "")


def test_slow_first_page_does_not_overwrite_second(server_factory, browser_page, two_page_pdf):
    srv = server_factory(delay_first_page=True)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(two_page_pdf))
    assert srv.page_service.entered.wait(5)
    assert browser_page.locator(".loading-state .spinner").count() == 1
    with browser_page.expect_event(
        "requestfailed", predicate=lambda request: "/pages/1/lines" in request.url
    ):
        browser_page.click("#nextPageBtn")
    browser_page.wait_for_selector(
        '[data-block-text="Second page wins the race."]', state="attached"
    )
    srv.page_service.release.set()
    assert browser_page.locator("#pageIndicator").inner_text() == "2 / 2"
    assert browser_page.locator('[data-block-text="First page race sample text."]').count() == 0
    token_texts = browser_page.evaluate(
        "Array.from(document.querySelectorAll('#translationView .token-en'))"
        ".map((el) => el.textContent).join(' ')"
    )
    assert token_texts == "Second page wins the race."


def test_sentence_toggle_race_aborts_old_stream(server_factory, browser_page):
    srv = server_factory()
    srv.fake.sentence_ok = True
    srv.fake.slow_lines = {0}
    srv.fake.slow_delay = 1.0
    paste_and_translate(browser_page, srv.url, "The cat.")
    assert srv.fake.slow_started.wait(5)
    with browser_page.expect_event(
        "requestfailed", predicate=lambda request: "/api/text/translate" in request.url
    ) as failed:
        browser_page.check("#sentenceCheckbox")
    assert "/api/text/translate" in failed.value.url
    browser_page.wait_for_function(
        "() => { const items = Array.from(document.querySelectorAll('.token-en')); "
        "return items.length === 1 && items[0].textContent === 'The cat.'; }"
    )
    browser_page.wait_for_selector(".mirror-sentence")
    assert browser_page.locator(".mirror-sentence").inner_text() == "The cat.（行译）"
    assert srv.fake.payloads[-1]["granularity"] == "phrase"
    assert srv.fake.payloads[-1]["sentence_translation"] is True
    assert srv.segmenter.segment_calls == 2


def test_no_granularity_controls_and_phrase_default(server_factory, browser_page):
    srv = server_factory(settings=AppSettings(api_key="sk-test", granularity="word"))
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    assert browser_page.locator("#granularityToggle").count() == 0
    browser_page.click("#settingsBtn")
    assert browser_page.locator("#granularitySelect").count() == 0
    assert browser_page.locator("#themeSelect").is_visible()
    browser_page.click("#closeSettingsBtn")
    browser_page.click("#pasteBtn")
    browser_page.fill("#pasteArea", "The cat.")
    browser_page.click("#translatePasteBtn")
    browser_page.wait_for_function(
        "() => { const items = Array.from(document.querySelectorAll('.token-en')); "
        "return items.length === 1 && items[0].textContent === 'The cat.'; }"
    )
    wait_for_glosses(browser_page)
    assert len(srv.fake.payloads) == 1
    assert srv.fake.payloads[0]["granularity"] == "phrase"
    assert srv.fake.payloads[0]["lines"][0]["phrases"][0]["text"] == "The cat."
    assert srv.segmenter.segment_calls == 1
    assert srv.settings["value"].granularity == "word"


def test_model_html_is_rendered_as_text(server_factory, browser_page):
    srv = server_factory()
    srv.fake.xss = True
    paste_and_translate(browser_page, srv.url, "The cat.")
    wait_for_glosses(browser_page)
    assert browser_page.locator("#translationView img").count() == 0
    assert browser_page.evaluate("window.__xss") is None
    assert "<img" in browser_page.locator(".token-zh").first.inner_text()
    browser_page.locator(".token").first.hover()
    assert browser_page.locator("#hoverCard img").count() == 0
    assert browser_page.evaluate("window.__xss") is None


def test_block_error_and_retry(server_factory, browser_page):
    srv = server_factory()
    srv.fake.invalid_until = 2
    paste_and_translate(browser_page, srv.url, "The cat.")
    bar = browser_page.locator(".line-error-bar")
    bar.wait_for(state="visible")
    assert browser_page.get_by_role("button", name="重试本块").count() == 1
    browser_page.get_by_role("button", name="重试本块").click()
    wait_for_glosses(browser_page)
    assert srv.fake.calls >= 3


def test_chunk_retry_does_not_cancel_remaining_chunks(server_factory, browser_page):
    srv = server_factory()
    # 8 rejected calls exhaust validation retries and the bad-output split tree,
    # so chunk 0 reports a retryable chunk_error while chunk 1 is still slow.
    srv.fake.bad_output_lines = {0: 8}
    srv.fake.slow_lines = {8}
    text = "\n".join(f"Line {index} has enough words for chunk testing." for index in range(9))
    paste_and_translate(browser_page, srv.url, text)
    browser_page.locator(".line-error-bar").wait_for(state="visible")
    assert srv.fake.slow_started.wait(5)
    browser_page.get_by_role("button", name="重试本块").click()
    toast = browser_page.locator("#toast")
    assert toast.is_visible()
    assert "本页仍在翻译，完成后将自动重试该块" in toast.inner_text()
    assert srv.fake.slow_completed.wait(5)
    wait_for_glosses(browser_page, timeout=10000)
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('tokens 20/40')"
    )
    status = browser_page.locator("#statusText").inner_text()
    assert "翻译完成" in status
    assert "缓存 0/2" in status
    assert "tokens 20/40" in status
    assert browser_page.locator(".line-error-bar").count() == 0
    assert srv.fake.bad_output_lines == {0: 0}


def test_settings_theme_persists_and_rolls_back(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    assert browser_page.evaluate("document.documentElement.dataset.theme") == "dark"
    browser_page.click("#settingsBtn")
    assert browser_page.locator("#themeSelect").input_value() == "dark"
    browser_page.select_option("#themeSelect", "light")
    browser_page.click("#saveSettingsBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('settingsStatus').textContent.includes('已保存')"
    )
    assert wait_until(lambda: srv.settings["value"].theme == "light")
    browser_page.wait_for_function("() => document.documentElement.dataset.theme === 'light'")
    browser_page.reload()
    wait_for_ready(browser_page)
    browser_page.wait_for_function("() => document.documentElement.dataset.theme === 'light'")
    browser_page.click("#settingsBtn")
    browser_page.select_option("#themeSelect", "dark")
    browser_page.click("#closeSettingsBtn")
    browser_page.wait_for_function("() => document.documentElement.dataset.theme === 'light'")
    browser_page.click("#settingsBtn")
    browser_page.select_option("#themeSelect", "system")
    browser_page.click("#saveSettingsBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('settingsStatus').textContent.includes('已保存')"
    )
    assert wait_until(lambda: srv.settings["value"].theme == "system")
    browser_page.wait_for_function("() => document.documentElement.dataset.theme === 'system'")
    browser_page.reload()
    wait_for_ready(browser_page)
    browser_page.wait_for_function("() => document.documentElement.dataset.theme === 'system'")
    browser_page.click("#settingsBtn")
    browser_page.keyboard.press("Escape")
    browser_page.locator("#settingsModal").wait_for(state="hidden")


def test_settings_key_and_test_connection_do_not_change_defaults(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.click("#settingsBtn")
    browser_page.fill("#apiKeyInput", "sk-new")
    browser_page.select_option("#themeSelect", "dark")
    browser_page.click("#testConnectionBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('settingsStatus').textContent.includes('连接成功')"
    )
    assert srv.settings["value"].api_key == "sk-new"
    assert srv.settings["value"].theme == "dark"
    assert srv.settings["value"].granularity == "word"
    assert srv.fake.calls == 1


def test_no_key_opens_settings_and_retry_after_save(server_factory, browser_page):
    srv = server_factory(settings=AppSettings(api_key=""))
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.wait_for_selector("#settingsModal:not(.hidden)")
    browser_page.click("#closeSettingsBtn")
    browser_page.click("#pasteBtn")
    browser_page.fill("#pasteArea", "The cat.")
    browser_page.click("#translatePasteBtn")
    browser_page.wait_for_selector("#settingsModal:not(.hidden)")
    assert srv.fake.calls == 0
    browser_page.fill("#apiKeyInput", "sk-test")
    browser_page.click("#saveSettingsBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('settingsStatus').textContent.includes('已保存')"
    )
    browser_page.click("#closeSettingsBtn")
    browser_page.get_by_role("button", name="重试本页").click()
    wait_for_glosses(browser_page)
    assert srv.fake.calls >= 1


def test_bad_key_opens_settings_and_recovers(server_factory, browser_page):
    srv = server_factory()
    srv.fake.auth_fail = True
    paste_and_translate(browser_page, srv.url, "The cat.")
    browser_page.wait_for_selector("#settingsModal:not(.hidden)")
    assert browser_page.locator("#toast").is_visible()
    srv.fake.auth_fail = False
    browser_page.fill("#apiKeyInput", "sk-good")
    browser_page.click("#saveSettingsBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('settingsStatus').textContent.includes('已保存')"
    )
    browser_page.click("#closeSettingsBtn")
    browser_page.get_by_role("button", name="重试本页").click()
    wait_for_glosses(browser_page)


def test_ocr_low_quality_banner_and_reocr(server_factory, browser_page, scanned_pdf):
    srv = server_factory()
    srv.engine.score = 0.5
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(scanned_pdf))
    banner = browser_page.locator("#ocrBanner")
    banner.wait_for(state="visible")
    assert "OCR 识别质量较低" in banner.inner_text()
    assert srv.engine.calls == 1
    srv.engine.score = 0.95
    browser_page.click("#reOcrBtn")
    assert wait_until(lambda: srv.engine.calls == 2, timeout=10)
    browser_page.locator("#ocrBanner").wait_for(state="hidden")


def test_ocr_empty_result_prompts_reocr(server_factory, browser_page, scanned_pdf):
    srv = server_factory()
    srv.engine.empty = True
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(scanned_pdf))
    banner = browser_page.locator("#ocrBanner")
    banner.wait_for(state="visible")
    assert "没有可识别的文本" in banner.inner_text()
    assert srv.engine.calls == 1
    browser_page.click("#reOcrBtn")
    assert wait_until(lambda: srv.engine.calls == 2, timeout=10)
    banner.wait_for(state="visible")
    assert "没有可识别的文本" in banner.inner_text()
    assert browser_page.locator("#reOcrBtn").is_visible()
    assert browser_page.locator("#reOcrBtn").is_enabled()


def test_pdf_image_zoom_split_and_drop(server_factory, browser_page, two_page_pdf):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    pdf_b64 = base64.b64encode(two_page_pdf.read_bytes()).decode()
    browser_page.evaluate(
        """(b64) => {
          const bytes = Uint8Array.from(atob(b64), (char) => char.charCodeAt(0));
          const file = new File([bytes], 'drop.pdf', { type: 'application/pdf' });
          const data = new DataTransfer();
          data.items.add(file);
          window.dispatchEvent(
            new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: data })
          );
        }""",
        pdf_b64,
    )
    browser_page.wait_for_selector("#pageNav:not(.hidden)")
    browser_page.wait_for_function(
        "() => { const img = document.getElementById('pageImage'); "
        "return img && img.naturalWidth > 0; }"
    )
    assert browser_page.get_attribute("#pageImage", "src").startswith("blob:")
    browser_page.click("#zoomOutBtn")
    browser_page.click("#zoomOutBtn")
    assert browser_page.locator("#zoomLevel").inner_text() == "50%"
    for _ in range(10):
        browser_page.click("#zoomInBtn")
    assert browser_page.locator("#zoomLevel").inner_text() == "300%"
    box = browser_page.locator("#splitter").bounding_box()
    assert box is not None
    x = box["x"] + box["width"] / 2
    y = box["y"] + 40
    browser_page.mouse.move(x, y)
    browser_page.mouse.down()
    browser_page.mouse.move(x + 120, y, steps=5)
    browser_page.mouse.up()
    assert wait_until(lambda: srv.settings["value"].split_ratio != 0.5, timeout=5)
    saved = srv.settings["value"].split_ratio
    browser_page.reload()
    wait_for_ready(browser_page)
    browser_page.wait_for_function(
        "() => Math.abs(parseFloat(getComputedStyle("
        "document.getElementById('workspace')).getPropertyValue('--split')) - "
        f"{saved * 100}) < 0.5"
    )


def test_stream_eof_without_done_shows_retry(server_factory, browser_page):
    srv = server_factory()
    browser_page.route(
        "**/api/text/translate",
        lambda route: route.fulfill(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            body='event: meta\ndata: {"chunk_count":1,"cached_chunks":0}\n\n',
        ),
    )
    paste_and_translate(browser_page, srv.url, "The cat.")
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('连接提前结束')"
    )
    assert browser_page.get_by_role("button", name="重试本页").count() == 1


def test_malformed_sse_shows_error(server_factory, browser_page):
    srv = server_factory()
    browser_page.route(
        "**/api/text/translate",
        lambda route: route.fulfill(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            body="event: chunk\ndata: not-json\n\n",
        ),
    )
    paste_and_translate(browser_page, srv.url, "The cat.")
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('返回数据格式错误')"
    )


def _translated_token_text(page) -> str:
    return page.evaluate(
        "Array.from(document.querySelectorAll('#translationView .token-en'))"
        ".map((el) => el.textContent).join(' ')"
    )


def test_sse_crlf_framing(server_factory, browser_page):
    srv = server_factory()
    body = _sse_body(_fake_translation_events(), newline="\r\n")
    browser_page.route(
        "**/api/text/translate",
        lambda route: route.fulfill(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            body=body,
        ),
    )
    paste_and_translate(browser_page, srv.url, "The cat.")
    wait_for_glosses(browser_page)
    assert browser_page.locator(".token-en").all_inner_texts() == ["The", "cat."]
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert srv.fake.calls == 0


def test_sse_done_frame_without_trailing_blank_line(server_factory, browser_page):
    srv = server_factory()
    body = _sse_body(_fake_translation_events())[:-1]
    browser_page.route(
        "**/api/text/translate",
        lambda route: route.fulfill(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            body=body,
        ),
    )
    paste_and_translate(browser_page, srv.url, "The cat.")
    wait_for_glosses(browser_page)
    assert browser_page.locator(".token-en").all_inner_texts() == ["The", "cat."]
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert srv.fake.calls == 0


def test_settings_update_event_does_not_revert_local_changes(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    split_before = browser_page.evaluate(
        "getComputedStyle(document.getElementById('workspace')).getPropertyValue('--split')"
    )
    browser_page.evaluate(
        """() => window.dispatchEvent(new CustomEvent('bt:settings-updated', {
          detail: {
            sentence_translation: true,
            split_ratio: 0.7,
            theme: 'light',
          },
        }))"""
    )
    assert browser_page.locator("#sentenceCheckbox").is_checked() is False
    split_after = browser_page.evaluate(
        "getComputedStyle(document.getElementById('workspace')).getPropertyValue('--split')"
    )
    assert split_after == split_before
    assert browser_page.locator("#granularityToggle").count() == 0
    assert browser_page.locator("#granularitySelect").count() == 0


def test_ocr_failure_restores_previous_lines_and_retry(server_factory, browser_page, scanned_pdf):
    srv = server_factory()
    srv.engine.score = 0.5
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    browser_page.set_input_files("#fileInput", str(scanned_pdf))
    browser_page.locator("#ocrBanner").wait_for(state="visible")
    wait_for_glosses(browser_page)
    previous_text = _translated_token_text(browser_page)
    assert previous_text == "Scanned lecture content appears here."
    srv.engine.fail = True
    browser_page.click("#reOcrBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('重新识别失败')"
    )
    assert browser_page.locator(".skeleton-row").count() == 0
    assert browser_page.locator("#ocrBanner").is_visible()
    assert "OCR 识别质量较低" in browser_page.locator("#ocrBanner").inner_text()
    assert browser_page.get_by_role("button", name="重试重新识别").count() == 1
    assert _translated_token_text(browser_page) == previous_text
    srv.engine.fail = False
    srv.engine.score = 0.95
    browser_page.get_by_role("button", name="重试重新识别").click()
    assert wait_until(lambda: srv.engine.calls == 3, timeout=10)
    browser_page.locator("#ocrBanner").wait_for(state="hidden")
    wait_for_glosses(browser_page)


def test_upload_adopts_new_document_despite_page_navigation(
    server_factory, browser_page, two_page_pdf, three_page_pdf
):
    slow_pdf = SlowUploadPdfService()
    srv = server_factory(pdf_service=slow_pdf)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(two_page_pdf))
    browser_page.wait_for_selector(
        '[data-block-text="First page race sample text."]', state="attached"
    )
    wait_for_glosses(browser_page)
    slow_pdf.block_next = True
    try:
        browser_page.set_input_files("#fileInput", str(three_page_pdf))
        assert slow_pdf.entered.wait(5)
        browser_page.click("#nextPageBtn")
        browser_page.wait_for_selector(
            '[data-block-text="Second page wins the race."]', state="attached"
        )
        assert browser_page.locator("#pageIndicator").inner_text() == "2 / 2"
    finally:
        slow_pdf.release.set()
    browser_page.wait_for_function(
        "() => document.getElementById('pageIndicator').textContent === '1 / 3'"
    )
    browser_page.wait_for_selector(
        '[data-block-text="Third upload wins the navigation race."]', state="attached"
    )
    assert browser_page.locator('[data-block-text="Second page wins the race."]').count() == 0
    assert browser_page.locator("#pageNav").is_visible()


def test_lines_load_first_stream_is_phrase(server_factory, browser_page, two_page_pdf):
    srv = server_factory(delay_first_page=True)
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(two_page_pdf))
    assert srv.page_service.entered.wait(5)
    srv.page_service.release.set()
    wait_for_glosses(browser_page)
    assert len(srv.fake.payloads) == 1
    assert srv.fake.payloads[0]["granularity"] == "phrase"
    assert srv.fake.payloads[0]["lines"][0]["phrases"][0]["text"] == (
        "First page race sample text."
    )
    assert srv.segmenter.segment_calls == 1
    assert srv.fake.calls == 1


def test_cached_page_revisit_avoids_repeated_translation(
    server_factory, browser_page, two_page_pdf
):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(two_page_pdf))
    browser_page.wait_for_selector(
        '[data-block-text="First page race sample text."]', state="attached"
    )
    wait_for_glosses(browser_page)
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert srv.fake.calls == 1
    browser_page.click("#nextPageBtn")
    browser_page.wait_for_selector(
        '[data-block-text="Second page wins the race."]', state="attached"
    )
    wait_for_glosses(browser_page)
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert wait_until(lambda: srv.fake.calls == 2, timeout=5)
    browser_page.click("#prevPageBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('pageIndicator').textContent === '1 / 2'"
    )
    browser_page.wait_for_function(
        "() => { const text = document.getElementById('statusText').textContent; "
        "return text.includes('翻译完成') && text.includes('缓存 1/1'); }"
    )
    assert _translated_token_text(browser_page) == "First page race sample text."
    assert srv.fake.calls == 2
    assert len(srv.fake.payloads) == 2


PHRASE_EXAMPLE = "The professor explained the new machine learning model to the students."
PHRASE_OPTIONAL_EXAMPLE = "data visualisation and dashboards"
PUNCT_EXAMPLE = "data visualisation ... and dashboards"


def phrase_settings() -> AppSettings:
    return AppSettings(api_key="sk-test", granularity="phrase")


def test_e2e_uses_fake_segmenter(server_factory):
    srv = server_factory()
    assert isinstance(srv.segmenter, FakeSegmenter)
    assert srv.segmenter.engine == "fallback"


def test_phrase_mode_renders_deterministic_chunks(server_factory, browser_page):
    srv = server_factory(settings=phrase_settings())
    paste_and_translate(browser_page, srv.url, PHRASE_EXAMPLE)
    browser_page.wait_for_function(
        "() => Array.from(document.querySelectorAll('.token-en'))"
        ".map(e => e.textContent).join('|') "
        "=== 'The professor|explained|the new|machine learning model|to|the students.'"
    )
    wait_for_glosses(browser_page)
    payload = srv.fake.payloads[-1]
    assert payload["granularity"] == "phrase"
    assert [phrase["text"] for phrase in payload["lines"][0]["phrases"]] == [
        "The professor",
        "explained",
        "the new",
        "machine learning model",
        "to",
        "the students.",
    ]
    assert payload["lines"][0]["phrases"][3]["text"] == "machine learning model"
    assert browser_page.locator(".token.no-gloss").count() == 1
    assert browser_page.locator(".token.no-gloss .token-en").inner_text() == "to"
    assert browser_page.locator(".token.no-gloss .token-en").is_visible()
    assert browser_page.locator(".token.no-gloss .token-zh").inner_text() == ""


def test_gloss_optional_hides_chinese(server_factory, browser_page):
    srv = server_factory(settings=phrase_settings())
    paste_and_translate(browser_page, srv.url, PHRASE_OPTIONAL_EXAMPLE)
    wait_for_glosses(browser_page)
    browser_page.wait_for_function(
        "() => { const token = document.querySelector('.token.no-gloss'); "
        "if (!token || token.querySelector('.token-en').textContent !== 'and') return false; "
        "const zh = token.querySelector('.token-zh'); "
        "const pos = token.querySelector('.token-pos'); "
        "return zh.textContent === '' && pos.textContent === '' "
        "&& getComputedStyle(zh).display === 'none' "
        "&& getComputedStyle(pos).display === 'none'; }"
    )
    payload = srv.fake.payloads[-1]
    assert [phrase["text"] for phrase in payload["lines"][0]["phrases"]] == [
        "data visualisation",
        "and",
        "dashboards",
    ]
    browser_page.locator(".token.no-gloss").hover()
    card = browser_page.locator("#hoverCard")
    assert card.is_visible()
    assert card.locator(".sense-row").count() == 0
    assert card.locator(".hover-meta").inner_text() == ""


def _word_payloads(srv):
    return [payload for payload in srv.fake.payloads if payload.get("granularity") == "word"]


def test_chunk_click_opens_word_detail_and_caches(server_factory, browser_page):
    srv = server_factory(settings=phrase_settings())
    paste_and_translate(browser_page, srv.url, PHRASE_EXAMPLE)
    wait_for_glosses(browser_page)
    token = browser_page.locator('.token[data-en="the new"]')
    assert token.count() == 1
    token.hover()
    card = browser_page.locator("#hoverCard")
    assert card.is_visible()
    assert "点击查看逐词释义" in card.inner_text()
    token.click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    assert "detail-open" in (token.get_attribute("class") or "")
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length === 2"
    )
    rows = detail.locator(".word-detail-row")
    assert rows.nth(0).locator(".wd-en").inner_text() == "the"
    assert rows.nth(0).locator(".wd-zh").inner_text() == "the-义"
    assert "名词" in rows.nth(0).locator(".wd-pos").inner_text()
    senses = rows.nth(0).locator(".wd-senses").inner_text()
    assert "the-义" in senses
    assert "90" in senses
    assert rows.nth(1).locator(".wd-en").inner_text() == "new"
    payloads = _word_payloads(srv)
    assert len(payloads) == 1
    assert payloads[0]["lines"][0]["text"] == "the new"
    assert payloads[0]["lines"][0]["tokens"] == ["the", "new"]
    assert payloads[0]["sentence_translation"] is False
    browser_page.locator('.token[data-en="explained"]').hover()
    assert not card.is_visible()
    browser_page.click("#wordDetailClose")
    detail.wait_for(state="hidden")
    assert "detail-open" not in (token.get_attribute("class") or "")
    token.click()
    detail.wait_for(state="visible")
    assert "detail-open" in (token.get_attribute("class") or "")
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length === 2"
    )
    assert len(_word_payloads(srv)) == 1


def test_optional_chunk_opens_word_detail(server_factory, browser_page):
    srv = server_factory(settings=phrase_settings())
    paste_and_translate(browser_page, srv.url, PHRASE_OPTIONAL_EXAMPLE)
    wait_for_glosses(browser_page)
    token = browser_page.locator('.token[data-en="and"]')
    assert token.count() == 1
    assert "no-gloss" in (token.get_attribute("class") or "")
    token.click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length === 1"
    )
    assert detail.locator(".wd-en").inner_text() == "and"
    assert detail.locator(".wd-zh").inner_text() == "and-义"
    payloads = _word_payloads(srv)
    assert len(payloads) == 1
    assert payloads[0]["lines"][0]["text"] == "and"


def test_punctuation_only_chunk_shows_no_words_without_request(server_factory, browser_page):
    segmenter = FakeSegmenter(
        {
            PUNCT_EXAMPLE: (
                ("data visualisation", False),
                ("...", False),
                ("and", True),
                ("dashboards", False),
            )
        }
    )
    srv = server_factory(settings=phrase_settings(), segmenter=segmenter)
    paste_and_translate(browser_page, srv.url, PUNCT_EXAMPLE)
    wait_for_glosses(browser_page)
    punct = browser_page.locator('.token[data-en="..."]')
    assert "punct" in (punct.get_attribute("class") or "")
    assert punct.locator(".token-zh").evaluate("el => getComputedStyle(el).display") == "none"
    calls_before = srv.fake.calls
    punct.click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    browser_page.wait_for_function(
        "() => document.getElementById('wordDetail').textContent.includes('没有可查询的单词')"
    )
    assert detail.locator(".word-detail-row").count() == 0
    assert _word_payloads(srv) == []
    assert srv.fake.calls == calls_before


def test_word_detail_error_and_retry(server_factory, browser_page):
    srv = server_factory(settings=phrase_settings())
    paste_and_translate(browser_page, srv.url, PHRASE_EXAMPLE)
    wait_for_glosses(browser_page)
    srv.fake.auth_fail = True
    browser_page.locator('.token[data-en="explained"]').click()
    detail = browser_page.locator("#wordDetail")
    detail.wait_for(state="visible")
    error = detail.locator(".word-detail-status.error")
    error.wait_for(state="visible")
    retry = detail.locator(".word-detail-retry")
    assert retry.is_visible()
    assert detail.locator(".word-detail-row").count() == 0
    srv.fake.auth_fail = False
    retry.click()
    browser_page.wait_for_function(
        "() => document.querySelectorAll('#wordDetail .word-detail-row').length === 1"
    )
    assert detail.locator(".wd-en").inner_text() == "explained"


def test_phrase_cached_page_revisit_avoids_repeated_translation(
    server_factory, browser_page, two_page_pdf
):
    srv = server_factory(settings=phrase_settings())
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    with browser_page.expect_request(re.compile(r"/pages/1/lines")):
        browser_page.set_input_files("#fileInput", str(two_page_pdf))
    browser_page.wait_for_selector(
        '[data-block-text="First page race sample text."]', state="attached"
    )
    wait_for_glosses(browser_page)
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert srv.fake.calls == 1
    assert srv.fake.payloads[0]["granularity"] == "phrase"
    assert srv.fake.payloads[0]["lines"][0]["phrases"]
    browser_page.click("#nextPageBtn")
    browser_page.wait_for_selector(
        '[data-block-text="Second page wins the race."]', state="attached"
    )
    wait_for_glosses(browser_page)
    browser_page.wait_for_function(
        "() => document.getElementById('statusText').textContent.includes('翻译完成')"
    )
    assert wait_until(lambda: srv.fake.calls == 2, timeout=5)
    browser_page.click("#prevPageBtn")
    browser_page.wait_for_function(
        "() => document.getElementById('pageIndicator').textContent === '1 / 2'"
    )
    browser_page.wait_for_function(
        "() => { const text = document.getElementById('statusText').textContent; "
        "return text.includes('翻译完成') && text.includes('缓存 1/1'); }"
    )
    assert _translated_token_text(browser_page) == "First page race sample text."
    assert srv.fake.calls == 2
    assert len(srv.fake.payloads) == 2


def test_mirror_aligns_hanging_indent_in_paragraph(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    values = browser_page.evaluate(
        """() => {
          const token = (en, zh, optional = false) => ({
            en, zh, pos: optional ? '' : 'n.', ipa: null,
            senses: optional ? [] : [{ zh, conf: 90 }],
            gloss_optional: optional, start: 0, end: en.length,
          });
          Interlinear.renderPageLines({
            page: 1, source: 'text', width: 595, height: 842,
            lines: [
              { id: 0, text: '• A coordinate system is',
                tokens: ['•', 'A', 'coordinate', 'system', 'is'],
                bbox: [58, 100, 400, 114], paragraph: 0 },
              { id: 1, text: 'defined by a set',
                tokens: ['defined', 'by', 'a', 'set'],
                bbox: [80, 120, 300, 134], paragraph: 1 },
              { id: 2, text: 'of linearly independent vectors',
                tokens: ['of', 'linearly', 'independent', 'vectors'],
                bbox: [88, 140, 350, 154], paragraph: 1 },
            ],
          });
          Interlinear.applyLineGloss({ id: 0, tokens: [
            token('•', '', true), token('A coordinate system', '一个坐标系'),
            token('is', '', true),
          ]});
          Interlinear.applyLineGloss({ id: 1, tokens: [
            token('defined', '定义'), token('by a set', '由一组'),
          ]});
          Interlinear.applyLineGloss({ id: 2, tokens: [
            token('of', '', true), token('linearly independent vectors', '线性无关向量'),
          ]});
          const lines = Array.from(document.querySelectorAll('.mirror-line'));
          const firstContent = Array.from(lines[0].querySelectorAll('.token'))
            .find((el) => /[A-Za-z]/.test(el.dataset.en));
          const secondContent = lines[1].querySelector('.token');
          return {
            margins: lines.map((el) => parseFloat(el.style.marginLeft)),
            firstLeft: firstContent.getBoundingClientRect().left,
            secondLeft: secondContent.getBoundingClientRect().left,
          };
        }"""
    )
    assert values["margins"][1] == pytest.approx(values["margins"][2], abs=0.1)
    assert values["margins"][1] > values["margins"][0]
    assert values["secondLeft"] == pytest.approx(values["firstLeft"], abs=4)


def test_pdf_loading_spinner_and_block_pending_state(server_factory, browser_page):
    srv = server_factory()
    browser_page.goto(srv.url)
    wait_for_ready(browser_page)
    result = browser_page.evaluate(
        """() => {
          Interlinear.showLoading('测试等待', { spinner: true });
          const spinner = document.querySelector('.loading-state .spinner');
          const loadingText = document.querySelector('.loading-state .loading-text');
          Interlinear.renderIrPage([
            { block_id: 'empty-header', type: 'header', text: '', unit_ids: [],
              reading_order: 0, bbox: [0, 0, 10, 10] },
            { block_id: 'p-pending', type: 'paragraph', text: 'Pending source text.',
              unit_ids: ['p-pending#0'], reading_order: 1, bbox: [0, 20, 200, 40] },
          ], { page: 1, width: 595, height: 842 });
          return {
            spinner: Boolean(spinner),
            loadingText: loadingText && loadingText.textContent,
            blocks: document.querySelectorAll('.ir-block').length,
            pendingText: document.querySelector('.block-pending-text')?.textContent || '',
            pendingTokens: document.querySelectorAll('.token.pending').length,
            unitsHidden: document.querySelector('.block-units')?.classList.contains('hidden'),
          };
        }"""
    )
    assert result["spinner"] is True
    assert result["loadingText"] == "测试等待"
    assert result["blocks"] == 1
    assert result["pendingText"] == "Pending source text."
    assert result["pendingTokens"] == 0
    assert result["unitsHidden"] is True

    browser_page.evaluate(
        """() => {
          Interlinear.applyBlockGloss('p-pending', 'p-pending#0', [{
            en: 'Pending source text.', zh: '待翻译原文',
            pos: '名词短语', ipa: null,
            senses: [{ zh: '待翻译原文', conf: 90 }],
            gloss_optional: false,
          }], null);
        }"""
    )
    assert browser_page.locator(".ir-block .token-en").inner_text() == "Pending source text."
    assert (
        browser_page.locator(".block-pending-text").evaluate("el => getComputedStyle(el).display")
        == "none"
    )
    assert (
        browser_page.locator(".block-units").evaluate("el => getComputedStyle(el).display")
        != "none"
    )
