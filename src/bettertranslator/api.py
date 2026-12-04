from __future__ import annotations

import asyncio
import inspect
import json
import logging
import shutil
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import apply_update, cache_path, load_settings, save_settings
from .models import (
    AppSettings,
    DocumentInfo,
    PageLines,
    SettingsUpdate,
    SourceLine,
    TextLinesRequest,
    TextTranslateRequest,
    TranslateRequest,
)
from .security import generate_api_token, install_error_handlers, install_security
from .services.cache import TranslationCache
from .services.document_ir import PageIR
from .services.document_translation import synthetic_page_lines, units_from_page_ir
from .services.errors import (
    ApiKeyMissingError,
    InvalidRequestError,
    UnsupportedDocumentError,
    UploadTooLargeError,
)
from .services.llm_client import DeepSeekClient, LlmClient, LlmClientManager
from .services.ocr_service import OcrService
from .services.page_service import PageService
from .services.pdf_service import PdfService, split_long_line
from .services.phrase_segmentation import PhraseSegmenter, get_default_segmenter
from .services.tokenizer import tokenize_line
from .services.translation_service import (
    MAX_CONCURRENCY,
    GlobalLimiter,
    TranslationEvent,
    TranslationService,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
_API_KEY_MASK = "••••"
_UPLOAD_OVERHEAD_BYTES = 64 * 1024


def _default_client_factory(settings: AppSettings) -> LlmClient:
    return DeepSeekClient(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.model,
    )


def _settings_payload(settings: AppSettings) -> dict:
    data = settings.model_dump()
    data["api_key_set"] = bool(settings.api_key)
    data["api_key"] = _API_KEY_MASK if settings.api_key else ""
    return data


def _sse(event: TranslationEvent) -> str:
    return f"event: {event.event}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"


def _text_page_lines(text: str) -> PageLines:
    lines: list[SourceLine] = []
    for raw in text.splitlines():
        normalized = " ".join(raw.split())
        if not normalized:
            continue
        for part in split_long_line(normalized):
            tokens = tokenize_line(part)
            if not tokens:
                continue
            lines.append(
                SourceLine(
                    id=len(lines),
                    text=part,
                    tokens=tokens,
                    bbox=(0.0, 0.0, 0.0, 0.0),
                )
            )
    if not lines:
        raise InvalidRequestError("没有可翻译的文本")
    return PageLines(page=1, source="text", width=0.0, height=0.0, lines=lines)


async def _read_upload(file: UploadFile, target: Path, limit: int) -> None:
    first = await file.read(1024 * 1024)
    if not first.startswith(b"%PDF-"):
        raise UnsupportedDocumentError("文件不是有效的 PDF")
    size = len(first)
    if size > limit:
        raise UploadTooLargeError()
    with target.open("wb") as out:
        out.write(first)
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise UploadTooLargeError()
            out.write(chunk)


def create_app(
    *,
    api_token: str | None = None,
    pdf_service: PdfService | None = None,
    ocr_service: OcrService | None = None,
    page_service: PageService | None = None,
    cache: TranslationCache | None = None,
    settings_loader: Callable[[], AppSettings] = load_settings,
    settings_saver: Callable[[AppSettings], None] = save_settings,
    client_factory: Callable[[AppSettings], LlmClient] | None = None,
    phrase_segmenter: PhraseSegmenter | None = None,
    max_upload_bytes: int = 100 * 1024 * 1024,
) -> FastAPI:
    if api_token == "":
        raise ValueError("api_token 不能为空")
    token = api_token if api_token is not None else generate_api_token()

    @asynccontextmanager
    async def lifespan(lifespan_app: FastAPI) -> AsyncIterator[None]:
        lifespan_app.state.temp_dir = Path(tempfile.mkdtemp(prefix="bettertranslator-"))
        try:
            yield
        finally:
            try:
                manager = getattr(lifespan_app.state, "client_manager", None)
                if manager is not None:
                    try:
                        await manager.close()
                    except Exception:
                        logger.warning("关闭 LLM 客户端失败", exc_info=True)
                for name in ("page_service", "pdf", "ocr"):
                    service = getattr(lifespan_app.state, name, None)
                    closer = getattr(service, "close", None)
                    if closer is None:
                        continue
                    try:
                        if inspect.iscoroutinefunction(closer):
                            await closer()
                        else:
                            result = await asyncio.to_thread(closer)
                            if inspect.isawaitable(result):
                                await result
                    except Exception:
                        logger.warning("关闭 %s 服务失败", name, exc_info=True)
            finally:
                shutil.rmtree(lifespan_app.state.temp_dir, ignore_errors=True)

    app = FastAPI(
        title="BetterTranslator",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.api_token = token
    app.state.pdf = pdf_service or PdfService()
    app.state.ocr = ocr_service or OcrService()
    app.state.page_service = page_service or PageService(app.state.pdf, app.state.ocr)
    app.state.cache = cache or TranslationCache(cache_path())
    app.state.settings_loader = settings_loader
    app.state.settings_saver = settings_saver
    app.state.settings_lock = threading.Lock()
    app.state.client_manager = LlmClientManager(client_factory or _default_client_factory)
    # Process-level lazy singleton: constructing it neither imports spaCy nor
    # starts the background loader. Ownership stays with the launcher/fixture,
    # so lifespan never closes it.
    app.state.phrase_segmenter = (
        phrase_segmenter if phrase_segmenter is not None else get_default_segmenter()
    )
    app.state.limiter = GlobalLimiter(MAX_CONCURRENCY)
    app.state.max_upload_bytes = max_upload_bytes
    app.state.temp_dir = None

    @app.middleware("http")
    async def upload_size_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method == "POST" and request.url.path == "/api/documents/upload":
            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = 0
                if declared > app.state.max_upload_bytes + _UPLOAD_OVERHEAD_BYTES:
                    return JSONResponse(
                        {
                            "detail": UploadTooLargeError.user_message,
                            "code": UploadTooLargeError.code,
                        },
                        status_code=UploadTooLargeError.http_status,
                    )
        return await call_next(request)

    install_security(app, token)
    install_error_handlers(app)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _require_key() -> AppSettings:
        settings = app.state.settings_loader()
        if not settings.api_key:
            raise ApiKeyMissingError()
        return settings

    async def _build_stream(
        request: Request,
        settings: AppSettings,
        page_lines_value: PageLines,
        body: TranslateRequest | TextTranslateRequest,
        *,
        event_transform: Callable[[TranslationEvent], Iterable[TranslationEvent]] | None = None,
    ) -> StreamingResponse:
        client = await app.state.client_manager.get(settings)
        service = TranslationService(
            app.state.cache,
            client,
            app.state.limiter,
            segmenter=app.state.phrase_segmenter,
        )

        async def generator() -> AsyncIterator[str]:
            agen = service.translate_page(
                page_lines_value,
                body.granularity,
                body.sentence_translation,
                body.retry_chunk_ids,
            )
            try:
                async for event in agen:
                    if await request.is_disconnected():
                        break
                    transformed = (
                        event_transform(event) if event_transform is not None else (event,)
                    )
                    for output in transformed:
                        yield _sse(output)
            finally:
                await agen.aclose()

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    async def _build_ir_stream(
        request: Request,
        settings: AppSettings,
        page_ir_value: PageIR,
        body: TranslateRequest,
    ) -> StreamingResponse:
        """Stream block-level translations for one PageIR.

        Units are produced from the IR and adapted to the existing phrase
        pipeline; no prompt or cache behavior is added.  ``chunk`` events are
        translated into ``block`` events keyed by block/unit ID, while
        ``chunk_error`` is mapped to the affected blocks.  Formula and empty
        blocks never become units but stay in the ``meta.blocks`` payload.
        """
        units = units_from_page_ir(page_ir_value)
        page_lines_value = synthetic_page_lines(units, page_ir_value)
        unit_ids_by_block: dict[str, list[str]] = {}
        for unit in units:
            unit_ids_by_block.setdefault(unit.block_id, []).append(unit.unit_id)
        blocks_payload: list[dict[str, object]] = []
        for block in page_ir_value.blocks:
            payload = block.model_dump(
                include={
                    "block_id",
                    "type",
                    "bbox",
                    "reading_order",
                    "text",
                    "anchor_id",
                    "source_line_ids",
                }
            )
            # Unit IDs stay in translation order so the client can reassemble
            # split blocks when concurrent chunk events arrive out of order.
            payload["unit_ids"] = unit_ids_by_block.get(block.block_id, [])
            blocks_payload.append(payload)

        def transform(event: TranslationEvent) -> list[TranslationEvent]:
            if event.event == "meta":
                meta = dict(event.data)
                meta.update(
                    {
                        "page": page_ir_value.page,
                        "width": page_ir_value.width,
                        "height": page_ir_value.height,
                        "source": page_ir_value.source,
                        "blocks": blocks_payload,
                        "unit_count": len(units),
                    }
                )
                return [TranslationEvent("meta", meta)]
            if event.event == "chunk":
                block_events: list[TranslationEvent] = []
                for line in event.data.get("lines", []):
                    index = line.get("id")
                    if not isinstance(index, int) or not 0 <= index < len(units):
                        continue
                    unit = units[index]
                    block_events.append(
                        TranslationEvent(
                            "block",
                            {
                                "block_id": unit.block_id,
                                "unit_id": unit.unit_id,
                                "tokens": line.get("tokens", []),
                                "sentence_zh": line.get("sentence_zh"),
                            },
                        )
                    )
                return block_events
            if event.event == "chunk_error":
                unit_ids: list[str] = []
                block_ids: list[str] = []
                for index in event.data.get("line_ids", []):
                    if not isinstance(index, int) or not 0 <= index < len(units):
                        continue
                    unit = units[index]
                    unit_ids.append(unit.unit_id)
                    if unit.block_id not in block_ids:
                        block_ids.append(unit.block_id)
                return [
                    TranslationEvent(
                        "block_error",
                        {
                            "chunk_id": event.data.get("chunk_id"),
                            "block_ids": block_ids,
                            "unit_ids": unit_ids,
                            "code": event.data.get("code"),
                            "message": event.data.get("message"),
                            "retryable": event.data.get("retryable"),
                        },
                    )
                ]
            return [event]

        # Keep the existing phrase pipeline, but honor the client's 行译 toggle:
        # sentence translations travel back on each ``block`` event.
        phrase_body = body.model_copy(
            update={
                "granularity": "phrase",
                "sentence_translation": body.sentence_translation,
            }
        )
        return await _build_stream(
            request,
            settings,
            page_lines_value,
            phrase_body,
            event_transform=transform,
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/api/documents/upload", response_model=DocumentInfo)
    async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
        filename = file.filename
        if not filename or not filename.lower().endswith(".pdf"):
            raise UnsupportedDocumentError("只支持 PDF 文件")
        target = app.state.temp_dir / f"{uuid.uuid4().hex}.pdf"
        try:
            await _read_upload(file, target, app.state.max_upload_bytes)
            return await asyncio.to_thread(app.state.pdf.open, target)
        except Exception:
            target.unlink(missing_ok=True)
            raise

    @app.get("/api/documents/{doc_id}/pages/{page}/image")
    def page_image(doc_id: str, page: int, scale: float = 2.0) -> Response:
        png = app.state.pdf.render_page_png(doc_id, page, scale=max(0.5, min(scale, 4.0)))
        return Response(content=png, media_type="image/png")

    @app.get(
        "/api/documents/{doc_id}/pages/{page}/lines",
        response_model=PageLines,
    )
    def page_lines(doc_id: str, page: int, force_ocr: bool = False) -> PageLines:
        return app.state.page_service.get_page_lines(doc_id, page, force_ocr)

    @app.get(
        "/api/documents/{doc_id}/pages/{page}/ir",
        response_model=PageIR,
    )
    def page_ir(doc_id: str, page: int) -> PageIR:
        return app.state.page_service.get_page_ir(doc_id, page)

    @app.post("/api/documents/{doc_id}/pages/{page}/translate")
    async def translate_page(
        request: Request,
        doc_id: str,
        page: int,
        body: TranslateRequest,
    ) -> StreamingResponse:
        settings = _require_key()
        page_lines_value = await asyncio.to_thread(
            app.state.page_service.get_page_lines, doc_id, page
        )
        return await _build_stream(request, settings, page_lines_value, body)

    @app.post("/api/documents/{doc_id}/pages/{page}/translate/ir")
    async def translate_page_ir(
        request: Request,
        doc_id: str,
        page: int,
        body: TranslateRequest,
    ) -> StreamingResponse:
        settings = _require_key()
        page_ir_value = await asyncio.to_thread(app.state.page_service.get_page_ir, doc_id, page)
        return await _build_ir_stream(request, settings, page_ir_value, body)

    @app.post("/api/text/lines", response_model=PageLines)
    def text_lines(body: TextLinesRequest) -> PageLines:
        return _text_page_lines(body.text)

    @app.post("/api/text/translate")
    async def text_translate(
        request: Request,
        body: TextTranslateRequest,
    ) -> StreamingResponse:
        settings = _require_key()
        page_lines_value = _text_page_lines(body.text)
        return await _build_stream(request, settings, page_lines_value, body)

    @app.get("/api/settings")
    def get_settings() -> dict:
        return _settings_payload(app.state.settings_loader())

    @app.put("/api/settings")
    def put_settings(body: SettingsUpdate) -> dict:
        update = body
        if body.api_key == _API_KEY_MASK:
            update = body.model_copy(update={"api_key": None})
        with app.state.settings_lock:
            current = app.state.settings_loader()
            updated = apply_update(current, update)
            app.state.settings_saver(updated)
        return _settings_payload(updated)

    @app.post("/api/settings/test")
    async def test_settings() -> dict:
        settings = _require_key()
        client = await app.state.client_manager.get(settings)
        await client.complete_json(
            "Reply with a JSON object only.",
            'Return {"ok": true}',
            max_tokens=16,
        )
        return {"ok": True}

    @app.post("/api/cache/clear")
    def clear_cache() -> dict:
        app.state.cache.clear()
        return {"ok": True}

    return app
