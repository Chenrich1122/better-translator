import asyncio
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bettertranslator.api import create_app
from bettertranslator.models import AppSettings, CompletionResult, PageLines, SourceLine
from bettertranslator.security import API_TOKEN_HEADER
from bettertranslator.services.cache import TranslationCache
from bettertranslator.services.document_ir import BlockIR, ElementType, PageIR, SourceKind
from bettertranslator.services.errors import LlmAuthError, LlmConnectionError, LlmRequestError
from bettertranslator.services.ocr_service import OcrService
from bettertranslator.services.page_service import PageService
from bettertranslator.services.pdf_service import PdfService
from bettertranslator.services.tokenizer import tokenize_line
from tests.conftest import FakeSegmenter

AUTH = {API_TOKEN_HEADER: "test-token"}


class CountingEngine:
    def __init__(self):
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return (
            [
                (
                    [(0, 0), (300, 0), (300, 30), (0, 30)],
                    "Scanned lecture content appears here.",
                    0.93,
                )
            ],
            None,
        )


def make_completion(user: str, sentence_zh=None) -> CompletionResult:
    payload = json.loads(user)
    out = []
    for line in payload["lines"]:
        if payload["granularity"] == "word":
            tokens = [
                {
                    "i": index,
                    "en": token,
                    "zh": f"{token}-义",
                    "pos": "n. 名词",
                    "ipa": None,
                    "senses": [{"zh": f"{token}-义", "conf": 90}],
                }
                for index, token in enumerate(line["tokens"])
            ]
            out.append({"id": line["id"], "tokens": tokens, "sentence_zh": sentence_zh})
        else:
            out.append(
                {
                    "id": line["id"],
                    "phrases": [
                        {
                            "i": index,
                            "en": phrase["text"],
                            "zh": "短语",
                            "pos": "名词短语",
                            "ipa": None,
                            "senses": [{"zh": "短语", "conf": 90}],
                        }
                        for index, phrase in enumerate(line["phrases"])
                    ],
                    "sentence_zh": sentence_zh,
                }
            )
    return CompletionResult(
        content=json.dumps({"lines": out}, ensure_ascii=False),
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=20,
    )


class ApiFakeClient:
    model = "deepseek-chat"
    base_url = "https://fake"

    def __init__(self):
        self.calls = 0
        self.closed = 0
        self.auth_fail = False
        self.connection_fail = False
        self.payloads = []

    async def complete_json(self, system, user, max_tokens):
        self.calls += 1
        if user.strip().startswith("Return"):
            if self.connection_fail:
                raise LlmConnectionError()
            return CompletionResult(content='{"ok": true}')
        if self.auth_fail:
            raise LlmAuthError()
        self.payloads.append(json.loads(user))
        return make_completion(user)

    async def close(self):
        self.closed += 1


class SelectiveFailClient(ApiFakeClient):
    def __init__(self, fail_line_ids=()):
        super().__init__()
        self.fail_line_ids = set(fail_line_ids)

    async def complete_json(self, system, user, max_tokens):
        self.calls += 1
        payload = json.loads(user)
        if any(line["id"] in self.fail_line_ids for line in payload["lines"]):
            raise LlmRequestError()
        return make_completion(user)


class LongLinePageService:
    def get_page_lines(self, doc_id, page, force_ocr=False) -> PageLines:
        text = "a" * 901
        return PageLines(
            page=page,
            source="text",
            width=0.0,
            height=0.0,
            lines=[
                SourceLine(
                    id=0,
                    text=text,
                    tokens=["a"],
                    bbox=(0.0, 0.0, 0.0, 0.0),
                )
            ],
        )


class NineLinePageService:
    def get_page_lines(self, doc_id, page, force_ocr=False) -> PageLines:
        lines = []
        for index in range(9):
            text = f"Line {index} sample text."
            lines.append(
                SourceLine(
                    id=index,
                    text=text,
                    tokens=tokenize_line(text),
                    bbox=(0.0, 0.0, 0.0, 0.0),
                )
            )
        return PageLines(page=page, source="text", width=0.0, height=0.0, lines=lines)


class StaticIrPageService:
    def __init__(self, page_ir: PageIR) -> None:
        self.page_ir = page_ir
        self.calls = 0

    def get_page_ir(self, doc_id: str, page: int) -> PageIR:
        self.calls += 1
        return self.page_ir


def make_ir_block(
    block_id: str,
    block_type: ElementType,
    text: str,
    *,
    page: int = 1,
    reading_order: int = 0,
    anchor_id: str | None = None,
    source_line_ids: list[int] | None = None,
) -> BlockIR:
    return BlockIR(
        block_id=block_id,
        page=page,
        type=block_type,
        bbox=(10.0, 20.0, 110.0, 40.0),
        reading_order=reading_order,
        source="native",
        raw_text=text,
        text=text,
        anchor_id=anchor_id,
        source_line_ids=[] if source_line_ids is None else source_line_ids,
    )


def make_ir_page(blocks: list[BlockIR], *, page: int = 1, source: SourceKind = "native") -> PageIR:
    return PageIR(
        page=page,
        width=595.0,
        height=842.0,
        source=source,
        blocks=blocks,
        reading_order=[block.block_id for block in blocks],
    )


@contextmanager
def run_ir_app(tmp_path, page_ir, *, fake=None, segmenter=None):
    fake = fake or ApiFakeClient()
    app = create_app(
        api_token="test-token",
        page_service=StaticIrPageService(page_ir),
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key="sk-test"),
        settings_saver=lambda value: None,
        client_factory=lambda settings: fake,
        phrase_segmenter=segmenter or FakeSegmenter(),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, fake


class RecordingPdf:
    def __init__(self):
        self.scales: list[float] = []
        self.closed = False

    def render_page_png(self, doc_id, page, scale=2.0) -> bytes:
        self.scales.append(scale)
        return b"\x89PNG fake"

    def close(self):
        self.closed = True


class RaisingCloser:
    def close(self):
        raise RuntimeError("close failed")


class CountingCloser:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class AsyncCountingCloser:
    def __init__(self):
        self.closed = 0

    async def close(self):
        await asyncio.sleep(0)
        self.closed += 1


class AwaitableCloser:
    def __init__(self):
        self.closed = 0

    def close(self):
        async def _close():
            await asyncio.sleep(0)
            self.closed += 1

        return _close()


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for frame in body.strip().split("\n\n"):
        event = "message"
        data = ""
        for line in frame.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            events.append((event, json.loads(data)))
    return events


@pytest.fixture
def full_client(tmp_path):
    settings_state = {"value": AppSettings(api_key="sk-test")}
    fake = ApiFakeClient()
    engine = CountingEngine()
    pdf = PdfService()
    ocr = OcrService(engine_factory=lambda: engine)
    page_service = PageService(pdf, ocr)
    cache = TranslationCache(tmp_path / "cache.db")
    app = create_app(
        api_token="test-token",
        pdf_service=pdf,
        ocr_service=ocr,
        page_service=page_service,
        cache=cache,
        settings_loader=lambda: settings_state["value"],
        settings_saver=lambda value: settings_state.__setitem__("value", value),
        client_factory=lambda settings: fake,
        phrase_segmenter=FakeSegmenter(),
        max_upload_bytes=10 * 1024 * 1024,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client, app, fake, settings_state, engine


def upload(client, path: Path, headers=AUTH) -> str:
    with path.open("rb") as handle:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("sample.pdf", handle, "application/pdf")},
            headers=headers,
        )
    assert response.status_code == 200, response.text
    return response.json()["doc_id"]


def stream_sse(client, url: str, payload: dict, headers=AUTH):
    with client.stream("POST", url, json=payload, headers=headers) as response:
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    return parse_sse(body)


def test_security_requires_token_and_docs_disabled(full_client):
    client, _, _, _, _ = full_client
    unauthorized = client.get("/api/health")
    assert unauthorized.status_code == 401
    assert unauthorized.json() == {"detail": "未授权请求", "code": "unauthorized"}
    wrong = client.get("/api/health", headers={API_TOKEN_HEADER: "wrong"})
    assert wrong.status_code == 401
    assert wrong.json() == {"detail": "未授权请求", "code": "unauthorized"}
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/api/health", headers=AUTH).json() == {"ok": True}
    root = client.get("/")
    assert root.status_code == 200
    assert "BetterTranslator" in root.text


def test_unexpected_error_handler_returns_internal_json(tmp_path):
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )

    @app.get("/api/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(
        app,
        base_url="http://127.0.0.1",
        raise_server_exceptions=False,
    ) as client:
        response = client.get("/api/boom", headers=AUTH)
    assert response.status_code == 500
    assert response.json() == {"detail": "内部错误，请查看日志", "code": "internal"}
    assert "Content-Security-Policy" in response.headers
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_security_headers_on_unauthorized_and_authorized(full_client):
    client, _, _, _, _ = full_client
    unauthorized = client.get("/api/health")
    assert unauthorized.status_code == 401
    assert "Content-Security-Policy" in unauthorized.headers
    assert unauthorized.headers["X-Content-Type-Options"] == "nosniff"
    authorized = client.get("/api/health", headers=AUTH)
    assert "Content-Security-Policy" in authorized.headers
    assert authorized.headers["X-Content-Type-Options"] == "nosniff"


def test_empty_token_rejected():
    with pytest.raises(ValueError):
        create_app(api_token="")


def test_generated_token_is_non_empty_and_header_name(tmp_path):
    app = create_app(
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    assert API_TOKEN_HEADER == "X-BT-Token"
    assert app.state.temp_dir is None
    with TestClient(app, base_url="http://127.0.0.1") as client:
        token = app.state.api_token
        assert token
        assert client.get("/api/health", headers={API_TOKEN_HEADER: token}).json() == {"ok": True}
        temp_dir = app.state.temp_dir
        assert temp_dir is not None and temp_dir.exists()
    assert not temp_dir.exists()


def test_exact_api_path_requires_token(full_client):
    client, app, _, _, _ = full_client

    @app.get("/api")
    def api_root() -> dict[str, bool]:
        return {"ok": True}

    assert client.get("/api").status_code == 401
    assert client.get("/api", headers=AUTH).json() == {"ok": True}


def test_upload_page_image_and_force_ocr(full_client, text_pdf):
    client, _, _, _, engine = full_client
    doc_id = upload(client, text_pdf)
    lines = client.get(f"/api/documents/{doc_id}/pages/1/lines", headers=AUTH)
    assert lines.status_code == 200
    assert lines.json()["source"] == "text"
    assert engine.calls == 0
    image = client.get(f"/api/documents/{doc_id}/pages/1/image", headers=AUTH)
    assert image.status_code == 200
    assert image.content.startswith(b"\x89PNG")
    forced = client.get(f"/api/documents/{doc_id}/pages/1/lines?force_ocr=true", headers=AUTH)
    assert forced.status_code == 200
    assert forced.json()["source"] == "ocr"
    assert engine.calls == 1


def test_upload_limits_and_magic(tmp_path):
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
        max_upload_bytes=4096,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        bad = client.post(
            "/api/documents/upload",
            files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
            headers=AUTH,
        )
        assert bad.status_code == 400
        assert bad.json()["code"] == "unsupported_document"
        big = client.post(
            "/api/documents/upload",
            files={"file": ("big.pdf", b"%PDF-" + b"x" * 5000, "application/pdf")},
            headers=AUTH,
        )
        assert big.status_code == 413
        assert big.json()["code"] == "upload_too_large"


def test_upload_rejects_non_pdf_filename(full_client):
    client, _, _, _, _ = full_client
    response = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")},
        headers=AUTH,
    )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_document"


def test_upload_rejects_empty_filename(full_client, text_pdf):
    client, _, _, _, _ = full_client
    boundary = "----btboundary"
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename=""\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + text_pdf.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    response = client.post(
        "/api/documents/upload",
        content=body,
        headers={**AUTH, "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported_document"


def test_upload_size_limit_removes_partial_file(tmp_path):
    cap = 3 * 1024 * 1024 // 2  # 1.5 MiB
    body = b"%PDF-" + b"x" * (cap + 32 * 1024 - 5)
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
        max_upload_bytes=cap,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/documents/upload",
            files={"file": ("big.pdf", body, "application/pdf")},
            headers=AUTH,
        )
        assert response.status_code == 413
        assert response.json()["code"] == "upload_too_large"
        assert list(app.state.temp_dir.iterdir()) == []


def test_upload_content_length_guard_rejects_before_parsing(tmp_path):
    cap = 4096
    body = b"%PDF-" + b"x" * (128 * 1024)
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
        max_upload_bytes=cap,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        unauthorized = client.post(
            "/api/documents/upload",
            content=body,
            headers={"Content-Type": "application/pdf"},
        )
        assert unauthorized.status_code == 401
        rejected = client.post(
            "/api/documents/upload",
            content=body,
            headers={**AUTH, "Content-Type": "application/pdf"},
        )
        assert rejected.status_code == 413
        assert rejected.json()["code"] == "upload_too_large"
        assert "Content-Security-Policy" in rejected.headers
        assert rejected.headers["X-Content-Type-Options"] == "nosniff"


def test_page_image_clamps_scale(tmp_path):
    pdf = RecordingPdf()
    engine = CountingEngine()
    ocr = OcrService(engine_factory=lambda: engine)
    app = create_app(
        api_token="test-token",
        pdf_service=pdf,
        ocr_service=ocr,
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        low = client.get("/api/documents/any/pages/1/image?scale=0.1", headers=AUTH)
        high = client.get("/api/documents/any/pages/1/image?scale=10", headers=AUTH)
    assert low.status_code == 200
    assert high.status_code == 200
    assert pdf.scales == [0.5, 4.0]


def test_injected_client_is_closed_on_shutdown(tmp_path):
    fake = ApiFakeClient()
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key="sk-test"),
        settings_saver=lambda value: None,
        client_factory=lambda settings: fake,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/settings/test", headers=AUTH).json() == {"ok": True}
        assert fake.closed == 0
    assert fake.closed == 1


def test_lifespan_closer_failure_is_isolated(tmp_path):
    pdf = CountingCloser()
    ocr = CountingCloser()
    app = create_app(
        api_token="test-token",
        pdf_service=pdf,
        ocr_service=ocr,
        page_service=RaisingCloser(),
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    with TestClient(app, base_url="http://127.0.0.1"):
        temp_dir = app.state.temp_dir
        assert temp_dir.exists()
    assert not temp_dir.exists()
    assert pdf.closed == 1
    assert ocr.closed == 1


def test_async_page_service_closer_is_awaited_on_shutdown(tmp_path):
    page_service = AsyncCountingCloser()
    app = create_app(
        api_token="test-token",
        page_service=page_service,
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    with TestClient(app, base_url="http://127.0.0.1"):
        temp_dir = app.state.temp_dir
        assert temp_dir.exists()
        assert page_service.closed == 0
    assert page_service.closed == 1
    assert not temp_dir.exists()


def test_sync_closer_returning_awaitable_is_awaited_on_shutdown(tmp_path):
    page_service = AwaitableCloser()
    app = create_app(
        api_token="test-token",
        page_service=page_service,
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    with TestClient(app, base_url="http://127.0.0.1"):
        temp_dir = app.state.temp_dir
        assert temp_dir.exists()
        assert page_service.closed == 0
    assert page_service.closed == 1
    assert not temp_dir.exists()


def test_no_key_skips_factory_and_ocr(tmp_path, scanned_pdf):
    calls = []
    engine = CountingEngine()
    pdf = PdfService()
    ocr = OcrService(engine_factory=lambda: engine)
    page_service = PageService(pdf, ocr)
    app = create_app(
        api_token="test-token",
        pdf_service=pdf,
        ocr_service=ocr,
        page_service=page_service,
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key=""),
        settings_saver=lambda value: None,
        client_factory=lambda settings: calls.append(settings),
        max_upload_bytes=10 * 1024 * 1024,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        doc_id = upload(client, scanned_pdf)
        response = client.post(
            f"/api/documents/{doc_id}/pages/1/translate",
            json={"granularity": "word", "sentence_translation": False},
            headers=AUTH,
        )
        assert response.status_code == 400
        assert response.json()["code"] == "api_key_missing"
        assert calls == []
        assert engine.calls == 0


def test_translate_page_sse_strict(full_client, text_pdf):
    client, _, fake, _, _ = full_client
    doc_id = upload(client, text_pdf)
    events = stream_sse(
        client,
        f"/api/documents/{doc_id}/pages/1/translate",
        {"granularity": "word", "sentence_translation": False},
    )
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    meta = events[0][1]
    assert meta["chunk_count"] == 1
    assert meta["page_source"] == "text"
    assert "segmentation_engine" not in meta
    assert "segmentation_version" not in meta
    chunk = next(data for name, data in events if name == "chunk")
    assert len(chunk["lines"]) == 2
    assert chunk["lines"][0]["tokens"][0]["en"] == "The"
    assert fake.calls == 1
    done = events[-1][1]
    assert done["prompt_tokens"] == 10
    assert done["completion_tokens"] == 20


def test_translate_phrase_sse_uses_segmenter(full_client):
    client, _, fake, _, _ = full_client
    payload = {
        "text": "I want to go",
        "granularity": "phrase",
        "sentence_translation": False,
    }
    events = stream_sse(client, "/api/text/translate", payload)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    meta = events[0][1]
    assert meta["segmentation_engine"] == "fallback"
    assert meta["segmentation_version"] == "fake-seg-v1"
    assert meta["cached_chunks"] == 0
    chunk = next(data for name, data in events if name == "chunk")
    tokens = chunk["lines"][0]["tokens"]
    assert [token["en"] for token in tokens] == ["I want to go"]
    assert (tokens[0]["start"], tokens[0]["end"]) == (0, 12)
    assert fake.calls == 1
    assert fake.payloads[0]["lines"][0]["phrases"] == [
        {"i": 0, "text": "I want to go", "start": 0, "end": 12, "token_start": 0, "token_end": 4}
    ]

    cached_events = stream_sse(client, "/api/text/translate", payload)
    assert cached_events[0][1]["cached_chunks"] == 1
    assert fake.calls == 1


def test_route_table_has_no_new_endpoints(full_client):
    _, app, _, _, _ = full_client
    paths = {route.path for route in app.routes}
    assert paths == {
        "/",
        "/api/health",
        "/api/documents/upload",
        "/api/documents/{doc_id}/pages/{page}/image",
        "/api/documents/{doc_id}/pages/{page}/lines",
        "/api/documents/{doc_id}/pages/{page}/ir",
        "/api/documents/{doc_id}/pages/{page}/translate",
        "/api/documents/{doc_id}/pages/{page}/translate/ir",
        "/api/text/lines",
        "/api/text/translate",
        "/api/settings",
        "/api/settings/test",
        "/api/cache/clear",
        "/static",
    }
    assert not any("phrase" in path or "segment" in path for path in paths)


def test_page_lines_schema_unchanged(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    payload = client.get(f"/api/documents/{doc_id}/pages/1/lines", headers=AUTH).json()
    assert set(payload) == {
        "page",
        "source",
        "width",
        "height",
        "ocr_quality_low",
        "extract_ms",
        "from_cache",
        "lines",
    }
    assert set(payload["lines"][0]) == {"id", "text", "tokens", "bbox", "paragraph"}
    assert payload["lines"][0]["paragraph"] == 0
    assert [line["id"] for line in payload["lines"]] == list(range(len(payload["lines"])))


IR_BLOCK_TYPES = {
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
}

PAGE_IR_KEYS = {
    "page",
    "width",
    "height",
    "rotation",
    "source",
    "quality",
    "blocks",
    "regions",
    "reading_order",
    "anchors",
}


def _ir_url(doc_id: str, page: int) -> str:
    return f"/api/documents/{doc_id}/pages/{page}/ir"


def test_page_ir_native_schema(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    lines_payload = client.get(f"/api/documents/{doc_id}/pages/1/lines", headers=AUTH).json()
    response = client.get(_ir_url(doc_id, 1), headers=AUTH)
    assert response.status_code == 200, response.text
    payload = response.json()

    assert set(payload) == PAGE_IR_KEYS
    assert payload["page"] == 1
    assert payload["width"] == lines_payload["width"]
    assert payload["height"] == lines_payload["height"]
    assert payload["source"] == "native"
    assert payload["quality"] is None
    assert payload["regions"] == []

    blocks = payload["blocks"]
    assert blocks
    assert payload["reading_order"] == [block["block_id"] for block in blocks]
    assert payload["anchors"] == {block["anchor_id"]: block["block_id"] for block in blocks}
    assert [block["reading_order"] for block in blocks] == list(range(len(blocks)))
    assert all(block["type"] in IR_BLOCK_TYPES for block in blocks)
    assert all(block["source"] == "native" for block in blocks)
    assert all(block["page"] == 1 for block in blocks)

    source_lines = {line["id"]: line for line in lines_payload["lines"]}
    ir_lines = [line for block in blocks for line in block["lines"]]
    assert len(ir_lines) == len(source_lines)
    assert len({line["line_id"] for line in ir_lines}) == len(ir_lines)
    for line in ir_lines:
        assert line["line_id"].startswith("p1.l")
        assert line["source"] == "native"
        assert len(line["source_line_ids"]) == 1
        source_line = source_lines[line["source_line_ids"][0]]
        assert line["text"] == source_line["text"]
        assert line["raw_text"] == source_line["text"]
        assert line["bbox"] == list(source_line["bbox"])

    for block in blocks:
        line_orders = [line["order"] for line in block["lines"]]
        assert line_orders == sorted(line_orders)
        assert block["raw_text"] == "\n".join(line["raw_text"] for line in block["lines"])
        assert block["source_line_ids"] == [
            source_id for line in block["lines"] for source_id in line["source_line_ids"]
        ]
    assert [line["order"] for line in ir_lines] == list(range(len(ir_lines)))


def test_page_ir_requires_token(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    url = _ir_url(doc_id, 1)

    unauthorized = client.get(url)
    assert unauthorized.status_code == 401
    assert unauthorized.json() == {"detail": "未授权请求", "code": "unauthorized"}
    wrong = client.get(url, headers={API_TOKEN_HEADER: "wrong"})
    assert wrong.status_code == 401
    assert wrong.json() == {"detail": "未授权请求", "code": "unauthorized"}
    assert client.get(url, headers=AUTH).status_code == 200


def test_page_ir_scanned_page_source(full_client, scanned_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, scanned_pdf)
    payload = client.get(_ir_url(doc_id, 1), headers=AUTH).json()

    assert payload["source"] == "ocr"
    assert all(block["source"] == "ocr" for block in payload["blocks"])
    texts = [line["text"] for block in payload["blocks"] for line in block["lines"]]
    assert "Scanned lecture content appears here." in texts


def test_page_ir_out_of_range(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    response = client.get(_ir_url(doc_id, 2), headers=AUTH)
    assert response.status_code == 404
    assert response.json()["code"] == "page_out_of_range"


def test_page_lines_unchanged_by_ir(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    lines_url = f"/api/documents/{doc_id}/pages/1/lines"

    first = client.get(lines_url, headers=AUTH).json()
    assert client.get(_ir_url(doc_id, 1), headers=AUTH).status_code == 200
    second = client.get(lines_url, headers=AUTH).json()

    for payload in (first, second):
        assert set(payload) == {
            "page",
            "source",
            "width",
            "height",
            "ocr_quality_low",
            "extract_ms",
            "from_cache",
            "lines",
        }
        assert set(payload["lines"][0]) == {"id", "text", "tokens", "bbox", "paragraph"}
    first.pop("from_cache")
    second.pop("from_cache")
    assert second == first


def test_translate_auth_error_event(full_client, text_pdf):
    client, _, fake, _, _ = full_client
    fake.auth_fail = True
    doc_id = upload(client, text_pdf)
    events = stream_sse(
        client,
        f"/api/documents/{doc_id}/pages/1/translate",
        {"granularity": "word", "sentence_translation": False},
    )
    assert events[0][0] == "meta"
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "llm_auth"


def test_translate_validation_error_passthrough(tmp_path):
    fake = ApiFakeClient()
    app = create_app(
        api_token="test-token",
        page_service=LongLinePageService(),
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key="sk-test"),
        settings_saver=lambda value: None,
        client_factory=lambda settings: fake,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        events = stream_sse(
            client,
            "/api/documents/whatever/pages/1/translate",
            {"granularity": "word", "sentence_translation": False},
        )
    names = [name for name, _ in events]
    assert names == ["error"]
    assert events[0][1]["code"] == "validation_error"
    assert events[0][1]["retryable"] is False
    assert fake.calls == 0


def test_translate_chunk_error_event(tmp_path):
    fake = SelectiveFailClient(fail_line_ids={8})
    app = create_app(
        api_token="test-token",
        page_service=NineLinePageService(),
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key="sk-test"),
        settings_saver=lambda value: None,
        client_factory=lambda settings: fake,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        events = stream_sse(
            client,
            "/api/documents/whatever/pages/1/translate",
            {"granularity": "word", "sentence_translation": False},
        )
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    chunk_error = next(data for name, data in events if name == "chunk_error")
    assert chunk_error["chunk_id"] == 1
    assert chunk_error["line_ids"] == [8]
    assert chunk_error["code"] == "llm_request"
    assert chunk_error["retryable"] is False


def test_translate_retry_chunk_ids_passthrough(tmp_path):
    fake = ApiFakeClient()
    app = create_app(
        api_token="test-token",
        page_service=NineLinePageService(),
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(api_key="sk-test"),
        settings_saver=lambda value: None,
        client_factory=lambda settings: fake,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        events = stream_sse(
            client,
            "/api/documents/whatever/pages/1/translate",
            {
                "granularity": "word",
                "sentence_translation": False,
                "retry_chunk_ids": [1],
            },
        )
    meta = events[0][1]
    assert meta["retry_chunk_ids"] == [1]
    assert meta["chunk_count"] == 1
    chunks = [data for name, data in events if name == "chunk"]
    assert [chunk["chunk_id"] for chunk in chunks] == [1]
    assert fake.calls == 1


IR_TRANSLATE_BODY = {"granularity": "word", "sentence_translation": False}


def _ir_translate_url(doc_id: str, page: int = 1) -> str:
    return f"/api/documents/{doc_id}/pages/{page}/translate/ir"


def test_ir_translate_requires_token_and_handles_page_errors(full_client, text_pdf):
    client, *_ = full_client
    doc_id = upload(client, text_pdf)
    url = _ir_translate_url(doc_id)

    unauthorized = client.post(url, json=IR_TRANSLATE_BODY)
    assert unauthorized.status_code == 401
    assert unauthorized.json() == {"detail": "未授权请求", "code": "unauthorized"}
    wrong = client.post(url, json=IR_TRANSLATE_BODY, headers={API_TOKEN_HEADER: "wrong"})
    assert wrong.status_code == 401
    assert wrong.json() == {"detail": "未授权请求", "code": "unauthorized"}

    missing = client.post(_ir_translate_url("missing"), json=IR_TRANSLATE_BODY, headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["code"] == "document_not_found"

    events = stream_sse(client, url, IR_TRANSLATE_BODY)
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"


def test_ir_translate_meta_blocks_and_block_events(full_client, text_pdf):
    client, _, fake, _, _ = full_client
    doc_id = upload(client, text_pdf)
    events = stream_sse(client, _ir_translate_url(doc_id), IR_TRANSLATE_BODY)

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "chunk" not in names
    assert "chunk_error" not in names
    assert "block_error" not in names

    meta = events[0][1]
    lines_payload = client.get(f"/api/documents/{doc_id}/pages/1/lines", headers=AUTH).json()
    assert meta["page"] == 1
    assert meta["width"] == lines_payload["width"]
    assert meta["height"] == lines_payload["height"]
    assert meta["source"] == "native"
    assert meta["page_source"] == "text"
    assert meta["segmentation_engine"] == "fallback"
    blocks = meta["blocks"]
    assert blocks
    for block in blocks:
        assert set(block) == {
            "block_id",
            "type",
            "bbox",
            "reading_order",
            "text",
            "anchor_id",
            "source_line_ids",
            "unit_ids",
        }
        assert block["type"] in IR_BLOCK_TYPES
        assert isinstance(block["reading_order"], int)

    block_by_id = {block["block_id"]: block for block in blocks}
    block_events = [data for name, data in events if name == "block"]
    assert len(block_events) == meta["unit_count"]
    unit_ids_by_block: dict[str, list[str]] = {}
    for event in block_events:
        assert set(event) == {"block_id", "unit_id", "tokens", "sentence_zh"}
        assert event["block_id"] in block_by_id
        assert event["unit_id"].startswith(event["block_id"])
        assert event["tokens"]
        assert event["tokens"][0]["en"]
        assert event["tokens"][0]["zh"] == "短语"
        unit_ids_by_block.setdefault(event["block_id"], []).append(event["unit_id"])
    for block in blocks:
        assert block["unit_ids"] == unit_ids_by_block.get(block["block_id"], [])
    assert fake.payloads[0]["sentence_translation"] is False
    assert fake.calls == 1


class SentenceApiFakeClient(ApiFakeClient):
    async def complete_json(self, system, user, max_tokens):
        self.calls += 1
        self.payloads.append(json.loads(user))
        return make_completion(user, sentence_zh="整块行译")


def test_ir_translate_passes_sentence_translation_through(tmp_path):
    blocks = [
        make_ir_block(
            "p1.b0",
            "paragraph",
            "Sentence translation should come back for the whole block.",
            reading_order=0,
            anchor_id="p1.b0",
        )
    ]
    fake = SentenceApiFakeClient()
    with run_ir_app(tmp_path, make_ir_page(blocks), fake=fake) as (client, _):
        events = stream_sse(
            client,
            _ir_translate_url("fake-doc", 1),
            {"granularity": "phrase", "sentence_translation": True},
        )

    assert fake.payloads[0]["sentence_translation"] is True
    block_event = next(data for name, data in events if name == "block")
    assert block_event["sentence_zh"] == "整块行译"
    assert "block_error" not in [name for name, _ in events]


def test_ir_translate_skips_formula_and_empty_blocks(tmp_path):
    long_text = " ".join(["A" * 300 + ".", "B" * 300 + ".", "C" * 300 + "."])
    page_ir = make_ir_page(
        [
            make_ir_block(
                "p2.b0",
                "paragraph",
                long_text,
                page=2,
                reading_order=0,
                anchor_id="p2.b0",
                source_line_ids=[0, 1, 2],
            ),
            make_ir_block(
                "p2.b1",
                "formula",
                "E = mc^2",
                page=2,
                reading_order=1,
                anchor_id="p2.b1",
                source_line_ids=[3],
            ),
            make_ir_block(
                "p2.b2",
                "paragraph",
                "   ",
                page=2,
                reading_order=2,
                anchor_id="p2.b2",
                source_line_ids=[4],
            ),
            make_ir_block(
                "p2.b3",
                "heading",
                "Conclusion",
                page=2,
                reading_order=3,
                anchor_id="p2.b3",
                source_line_ids=[5],
            ),
        ],
        page=2,
        source="ocr",
    )
    with run_ir_app(tmp_path, page_ir) as (client, _):
        events = stream_sse(client, _ir_translate_url("fake-doc", 2), IR_TRANSLATE_BODY)

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "block_error" not in names

    meta = events[0][1]
    assert meta["page"] == 2
    assert meta["source"] == "ocr"
    assert meta["page_source"] == "ocr"
    assert [block["block_id"] for block in meta["blocks"]] == [
        "p2.b0",
        "p2.b1",
        "p2.b2",
        "p2.b3",
    ]
    assert meta["blocks"][0]["unit_ids"] == ["p2.b0#0", "p2.b0#1"]
    assert meta["blocks"][1]["type"] == "formula"
    assert meta["blocks"][1]["text"] == "E = mc^2"
    assert meta["blocks"][1]["unit_ids"] == []
    assert meta["blocks"][2]["text"] == "   "
    assert meta["unit_count"] == 3

    block_events = [data for name, data in events if name == "block"]
    assert sorted(event["unit_id"] for event in block_events) == [
        "p2.b0#0",
        "p2.b0#1",
        "p2.b3",
    ]
    assert sorted(event["block_id"] for event in block_events) == ["p2.b0", "p2.b0", "p2.b3"]
    translated_block_ids = {event["block_id"] for event in block_events}
    assert "p2.b1" not in translated_block_ids
    assert "p2.b2" not in translated_block_ids


def test_ir_translate_maps_chunk_errors_to_blocks(tmp_path):
    blocks = [
        make_ir_block(
            f"p1.b{index}",
            "paragraph",
            f"Line {index} sample text.",
            reading_order=index,
            anchor_id=f"p1.b{index}",
        )
        for index in range(9)
    ]
    fake = SelectiveFailClient(fail_line_ids={8})
    with run_ir_app(tmp_path, make_ir_page(blocks), fake=fake) as (client, fake):
        events = stream_sse(client, _ir_translate_url("fake-doc", 1), IR_TRANSLATE_BODY)

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "chunk_error" not in names
    assert names.count("block_error") == 1

    block_error = next(data for name, data in events if name == "block_error")
    assert block_error == {
        "chunk_id": 1,
        "block_ids": ["p1.b8"],
        "unit_ids": ["p1.b8"],
        "code": "llm_request",
        "message": "请求参数被模型服务拒绝",
        "retryable": False,
    }
    block_ids = [data["block_id"] for name, data in events if name == "block"]
    assert block_ids == [f"p1.b{index}" for index in range(8)]
    assert fake.calls == 2


def test_ir_translate_leaves_old_translate_endpoint_unchanged(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    events = stream_sse(
        client,
        f"/api/documents/{doc_id}/pages/1/translate",
        IR_TRANSLATE_BODY,
    )

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "chunk" in names
    assert "block" not in names
    assert "block_error" not in names

    meta = events[0][1]
    assert "blocks" not in meta
    assert "unit_count" not in meta
    assert "source" not in meta


def test_text_lines_and_translate(full_client):
    client, _, _, _, _ = full_client
    lines = client.post(
        "/api/text/lines",
        json={"text": "The cat.\n\nThe dog."},
        headers=AUTH,
    ).json()
    assert [line["text"] for line in lines["lines"]] == ["The cat.", "The dog."]
    events = stream_sse(
        client,
        "/api/text/translate",
        {
            "text": "The cat.\n\nThe dog.",
            "granularity": "word",
            "sentence_translation": False,
        },
    )
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"


def test_cache_hit_and_clear(full_client, text_pdf):
    client, _, fake, _, _ = full_client
    doc_id = upload(client, text_pdf)
    url = f"/api/documents/{doc_id}/pages/1/translate"
    payload = {"granularity": "word", "sentence_translation": False}
    stream_sse(client, url, payload)
    assert fake.calls == 1
    events = stream_sse(client, url, payload)
    assert events[0][1]["cached_chunks"] == 1
    assert fake.calls == 1
    assert client.post("/api/cache/clear", headers=AUTH).json() == {"ok": True}
    stream_sse(client, url, payload)
    assert fake.calls == 2


def test_scanned_page_ocr_once_across_lines_and_translate(full_client, scanned_pdf):
    client, _, _, _, engine = full_client
    doc_id = upload(client, scanned_pdf)
    lines = client.get(f"/api/documents/{doc_id}/pages/1/lines", headers=AUTH)
    assert lines.json()["source"] == "ocr"
    assert engine.calls == 1
    stream_sse(
        client,
        f"/api/documents/{doc_id}/pages/1/translate",
        {"granularity": "word", "sentence_translation": False},
    )
    assert engine.calls == 1


def test_settings_mask_update_and_test(full_client):
    client, _, fake, state, _ = full_client
    state["value"] = AppSettings(api_key="sk-abc")
    masked = client.get("/api/settings", headers=AUTH).json()
    assert masked["api_key"] == "••••"
    assert masked["api_key_set"] is True
    assert "abc" not in json.dumps(masked)
    updated = client.put(
        "/api/settings",
        json={"granularity": "phrase", "theme": "dark"},
        headers=AUTH,
    ).json()
    assert updated["granularity"] == "phrase"
    assert updated["api_key"] == "••••"
    assert updated["api_key_set"] is True
    assert "abc" not in json.dumps(updated)
    assert state["value"].api_key == "sk-abc"
    assert client.post("/api/settings/test", headers=AUTH).json() == {"ok": True}
    fake.connection_fail = True
    failed = client.post("/api/settings/test", headers=AUTH)
    assert failed.status_code == 502
    assert failed.json()["code"] == "llm_connection"


def test_settings_put_mask_preserves_key(full_client):
    client, _, _, state, _ = full_client
    state["value"] = AppSettings(api_key="sk-secret")
    response = client.put("/api/settings", json={"api_key": "••••"}, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["api_key"] == "••••"
    assert response.json()["api_key_set"] is True
    assert state["value"].api_key == "sk-secret"


def test_validation_error_schema(full_client, text_pdf):
    client, _, _, _, _ = full_client
    doc_id = upload(client, text_pdf)
    response = client.post(
        f"/api/documents/{doc_id}/pages/1/translate",
        json={"granularity": "invalid"},
        headers=AUTH,
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "请求参数无效", "code": "validation_error"}


def test_path_endpoint_removed(full_client):
    client, _, _, _, _ = full_client
    response = client.post("/api/documents", json={"path": "x.pdf"}, headers=AUTH)
    assert response.status_code in {404, 405}


def test_temp_dir_cleaned_on_shutdown(tmp_path, text_pdf):
    app = create_app(
        api_token="test-token",
        cache=TranslationCache(tmp_path / "cache.db"),
        settings_loader=lambda: AppSettings(),
        settings_saver=lambda value: None,
        client_factory=lambda settings: ApiFakeClient(),
    )
    assert app.state.temp_dir is None
    with TestClient(app, base_url="http://127.0.0.1") as client:
        temp_dir = app.state.temp_dir
        upload(client, text_pdf)
        assert temp_dir.exists()
    assert not temp_dir.exists()


def _css_rule(css: str, selector: str) -> str:
    # Require a line-leading selector so ``.token`` does not match
    # ``.page-blocks .token``.
    marker = "\n" + selector + " {"
    assert marker in css, f"missing CSS rule: {selector}"
    start = css.index(marker) + 1
    end = css.index("}", start)
    return css[start:end]


def test_static_shell_elements(full_client):
    client, _, _, _, _ = full_client
    html = client.get("/").text
    for element_id in [
        "toolbar",
        "openPdfBtn",
        "fileInput",
        "pasteBtn",
        "pageNav",
        "prevPageBtn",
        "pageIndicator",
        "nextPageBtn",
        "sentenceToggle",
        "sentenceCheckbox",
        "settingsBtn",
        "workspace",
        "leftPane",
        "welcome",
        "welcomeOpenBtn",
        "welcomePasteBtn",
        "pageViewport",
        "pageImage",
        "pastePanel",
        "pasteArea",
        "translatePasteBtn",
        "splitter",
        "rightPane",
        "ocrBanner",
        "ocrBannerText",
        "reOcrBtn",
        "translationView",
        "emptyState",
        "statusBar",
        "statusText",
        "zoomOutBtn",
        "zoomLevel",
        "zoomInBtn",
        "progressText",
        "hoverCard",
        "wordDetail",
        "wordDetailClose",
        "settingsModal",
        "settingsTitle",
        "apiKeyInput",
        "themeSelect",
        "testConnectionBtn",
        "clearCacheBtn",
        "saveSettingsBtn",
        "closeSettingsBtn",
        "settingsStatus",
        "toast",
    ]:
        assert f'id="{element_id}"' in html
    assert 'id="granularityToggle"' not in html
    assert 'id="granularitySelect"' not in html
    assert "逐短语" in html
    assert "行译" in html
    assert 'role="dialog"' in html
    assert 'aria-modal="true"' in html
    assert 'aria-live="polite"' in html
    assert 'data-theme="dark"' in html
    assert html.count("<svg") == 6
    assert html.count('aria-hidden="true"') == 6
    assert html.count('focusable="false"') == 6
    # Legacy character glyphs were replaced by inline SVG icons.
    legacy_icons = (chr(0x25C0), chr(0x25B6), chr(0x2699), chr(0x2212), chr(0x00D7))
    for legacy_icon in legacy_icons:
        assert legacy_icon not in html
    assert chr(0x25B8) not in html and chr(0x25BE) not in html


def test_static_css_exact_values(full_client):
    client, _, _, _, _ = full_client
    css = client.get("/static/styles.css").text
    assert "--bg-app: #F1F4F6" in css
    assert "--bg-app: #12171B" in css
    assert "--bg-elevated: #20272D" in css
    assert "--border-subtle: #2B363E" in css
    assert "--border-control: #5D6C77" in css
    assert "--accent: #6FA8A8" in css
    assert "--accent-contrast: #0A1112" in css
    capsule = _css_rule(css, ".control-capsule")
    assert "display: inline-flex" in capsule
    assert "background: var(--bg-elevated)" in capsule
    assert "border: 1px solid var(--border-control)" in capsule
    assert "border-radius: 8px" in capsule
    capsule_btn = _css_rule(css, ".control-capsule .btn")
    assert "border: 0" in capsule_btn
    assert "background: transparent" in capsule_btn
    assert "border-radius: 4px" in capsule_btn
    token = _css_rule(css, ".token")
    assert "padding: 2px 5px" in token
    assert "border-radius: 3px" in token
    assert "font-size: 18px" in _css_rule(css, ".token-en")
    assert "font-size: 13px" in _css_rule(css, ".token-zh")
    assert "font-size: 10px" in _css_rule(css, ".token-pos")
    mirror = _css_rule(css, ".page-mirror")
    assert "display: block" in mirror
    assert "width: 100%" in mirror
    assert "display: grid" in _css_rule(css, ".page-mirror.two-column")
    assert "margin-top: 22px" in _css_rule(css, ".mirror-line.paragraph-start")
    mirror_en = _css_rule(css, ".mirror-line-en")
    assert "display: flex" in mirror_en
    assert "flex-wrap: wrap" in mirror_en
    assert "width: 100%" in mirror_en
    assert "font-size: 18px" in _css_rule(css, ".page-mirror .token-en")
    assert "font-size: 12px" in _css_rule(css, ".page-mirror .token-zh")
    assert "display: none" in _css_rule(css, ".page-mirror .token-pos")
    assert "font-size: 12.5px" in _css_rule(css, ".mirror-sentence")
    assert "width: 320px" in _css_rule(css, ".hover-card")
    assert "max-width: 820px" in _css_rule(css, ".translation-view")
    right_pane = _css_rule(css, "#rightPane")
    assert "padding: 28px 40px 56px" in right_pane
    assert "height: 52px" in _css_rule(css, "#toolbar")
    assert "height: 28px" in _css_rule(css, "#statusBar")
    page_image = _css_rule(css, "#pageImage")
    assert "transition: opacity 150ms ease" in page_image
    assert "border-radius: 3px" in page_image
    assert "border: 1px solid var(--border-subtle)" in page_image
    assert "box-shadow: var(--shadow-page)" in page_image
    assert ".toast.error { border-left-color: var(--danger); }" in css
    assert "scrollbar-width: thin" in css
    assert "radial-gradient" not in css
    assert "prefers-reduced-motion" in css
    assert ".token.punct .token-en" in css
    assert ".token.detail-open" in css
    assert ".skeleton-row" in css
    skeleton_token_en = _css_rule(css, ".skeleton-row .token-en")
    assert "min-width: 2.8em" in skeleton_token_en
    assert "background: var(--skeleton)" in skeleton_token_en
    assert "animation: shimmer" in skeleton_token_en
    # PDF block view keeps the reader mirror and adds logical document styles.
    assert "display: flex" in _css_rule(css, ".page-blocks")
    assert "flex-direction: column" in _css_rule(css, ".page-blocks")
    assert "font-size: 30px" in _css_rule(css, ".ir-block-title")
    assert "font-size: 21px" in _css_rule(css, ".ir-block-heading")
    assert "display: flex" in _css_rule(css, ".ir-block-list_item")
    assert "flex: 0 0 1.1em" in _css_rule(css, ".block-bullet")
    assert "border-left: 3px solid var(--accent)" in _css_rule(css, ".ir-block-table")
    assert "background: var(--bg-elevated)" in _css_rule(css, ".ir-block-formula")
    assert "display: none" in _css_rule(css, ".page-blocks .token-pos")
    assert "font-size: 12.5px" in _css_rule(css, ".page-blocks .token-zh")
    assert "display: flex" in _css_rule(css, ".block-units")
    assert "border: 1.5px solid var(--accent)" in _css_rule(css, ".pdf-highlight")
    assert "font-size: 13px" in _css_rule(css, ".block-sentence")
    assert "background: var(--danger-soft)" in _css_rule(css, ".block-error-bar")
    assert ".ir-block-header," in css
    assert ".ir-block-footer {" in css
    assert ".ir-block-footnote {" in css


def test_static_js_served(full_client):
    client, _, _, _, _ = full_client
    for name in ("api.js", "interlinear.js", "settings.js", "app.js"):
        assert client.get(f"/static/{name}").status_code == 200


def test_csp_allows_blob_images(full_client):
    client, _, _, _, _ = full_client
    csp = client.get("/").headers["Content-Security-Policy"]
    assert "img-src 'self' data: blob:" in csp


def test_frontend_hooks(full_client):
    client, _, _, _, _ = full_client
    api_js = client.get("/static/api.js").text
    assert "X-BT-Token" in api_js
    assert "signal" in api_js
    assert "getPageImage" in api_js
    assert "streamIrTranslation" in api_js
    assert "/translate/ir" in api_js
    app_js = client.get("/static/app.js").text
    assert "AbortController" in app_js
    assert "retry_chunk_ids" in app_js
    assert "generation" in app_js
    assert "pendingChunkRetries" in app_js
    assert "createObjectURL" in app_js
    assert "block_error" in app_js
    assert "renderIrPage" in app_js
    interlinear_js = client.get("/static/interlinear.js").text
    assert "textContent" in interlinear_js
    assert "lineText" in interlinear_js
    assert "Array.isArray" in interlinear_js
    for hook in (
        "renderIrPage",
        "applyBlockGloss",
        "markBlockError",
        "highlightBlock",
        "clearBlockView",
    ):
        assert hook in interlinear_js
    settings_js = client.get("/static/settings.js").text
    assert "apiKeyInput" in settings_js
    assert "notify" in settings_js
