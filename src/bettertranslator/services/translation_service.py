from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import unicodedata
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, replace

from ..models import Granularity, LineGloss, PageLines
from .cache import CACHE_SCHEMA_PHRASE, CACHE_SCHEMA_WORD, TranslationCache
from .errors import (
    BtError,
    LlmAuthError,
    LlmBadOutputError,
    LlmConnectionError,
    LlmRateLimitedError,
    LlmTimeoutError,
    LlmTruncatedError,
    SegmentationIntegrityError,
)
from .llm_client import LlmClient
from .llm_contract import (
    PHRASE_SYSTEM_PROMPT,
    PROMPT_VERSION_PHRASE,
    PROMPT_VERSION_WORD,
    WORD_SYSTEM_PROMPT,
    LineInput,
    build_chunk_context,
    build_user_prompt,
    parse_chunk_response,
)
from .phrase_segmentation import PhraseSegmenter
from .phrase_types import PhraseInput, SegmentationKey, SegmentedLine
from .text_normalization import normalize_text

logger = logging.getLogger(__name__)
MAX_CONCURRENCY = 3
MAX_RATE_LIMIT_DELAY = 30.0


@dataclass
class TranslationEvent:
    event: str
    data: dict


@dataclass(frozen=True)
class ChunkSpec:
    chunk_id: int
    lines: list[LineInput]
    context: str


@dataclass(frozen=True)
class ChunkResult:
    lines: list[LineGloss]
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class _Deadline:
    value: float | None = None


def to_line_inputs(page_lines: PageLines) -> list[LineInput]:
    return [LineInput(id=line.id, text=line.text, tokens=line.tokens) for line in page_lines.lines]


def chunk_lines(
    lines: list[LineInput],
    max_lines: int = 8,
    max_chars: int = 900,
) -> list[list[LineInput]]:
    chunks: list[list[LineInput]] = []
    current: list[LineInput] = []
    current_chars = 0
    for line in lines:
        if len(line.text) > max_chars:
            raise ValueError("单行超过分块上限")
        if current and (len(current) >= max_lines or current_chars + len(line.text) > max_chars):
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(line)
        current_chars += len(line.text)
    if current:
        chunks.append(current)
    return chunks


def build_chunk_specs(lines: list[LineInput]) -> list[ChunkSpec]:
    specs: list[ChunkSpec] = []
    offset = 0
    for chunk_id, chunk in enumerate(chunk_lines(lines)):
        specs.append(
            ChunkSpec(
                chunk_id=chunk_id,
                lines=chunk,
                context=build_chunk_context(lines, offset, offset + len(chunk)),
            )
        )
        offset += len(chunk)
    return specs


def _attach_phrases(
    lines: list[LineInput],
    segmented: Sequence[SegmentedLine],
) -> list[LineInput]:
    if len(segmented) != len(lines):
        raise SegmentationIntegrityError("分割结果行数不一致")
    attached: list[LineInput] = []
    for line, result in zip(lines, segmented, strict=True):
        if result.line_id != line.id or result.text != line.text:
            raise SegmentationIntegrityError("分割结果与输入行不一致")
        phrases: list[PhraseInput] = []
        previous_end = 0
        for index, chunk in enumerate(result.chunks):
            if (
                chunk.start < previous_end
                or chunk.start < 0
                or chunk.end <= chunk.start
                or chunk.end > len(line.text)
            ):
                raise SegmentationIntegrityError("分割偏移重叠或越界")
            if line.text[chunk.start : chunk.end] != chunk.text:
                raise SegmentationIntegrityError("分割文本与偏移不一致")
            if chunk.token_start < 0 or chunk.token_end <= chunk.token_start:
                raise SegmentationIntegrityError("分割词元范围非法")
            phrases.append(
                PhraseInput(
                    i=index,
                    text=chunk.text,
                    start=chunk.start,
                    end=chunk.end,
                    token_start=chunk.token_start,
                    token_end=chunk.token_end,
                    gloss_optional=chunk.gloss_optional,
                )
            )
            previous_end = chunk.end
        if phrases:
            if normalize_text("".join(phrase.text for phrase in phrases)) != normalize_text(
                line.text
            ):
                raise SegmentationIntegrityError("分割拼接与原文不一致")
        elif normalize_text(line.text):
            raise SegmentationIntegrityError("分割结果缺少短语")
        attached.append(replace(line, phrases=tuple(phrases)))
    return attached


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def chunk_cache_key(
    chunk: list[LineInput],
    context: str,
    granularity: Granularity,
    sentence_translation: bool,
    model: str,
    base_url: str,
    *,
    segmentation: SegmentationKey | None = None,
) -> str:
    if granularity == "word":
        payload: dict[str, object] = {
            "cache_schema": CACHE_SCHEMA_WORD,
            "prompt_version": PROMPT_VERSION_WORD,
            "model": model,
            "base_url": base_url,
            "granularity": granularity,
            "sentence_translation": sentence_translation,
            "context": context,
            "lines": [{"text": line.text, "tokens": line.tokens} for line in chunk],
        }
    else:
        if segmentation is None:
            raise ValueError("phrase cache key requires segmentation")
        payload = {
            "cache_schema": CACHE_SCHEMA_PHRASE,
            "prompt_version": PROMPT_VERSION_PHRASE,
            "model": model,
            "base_url": base_url,
            "granularity": granularity,
            "sentence_translation": sentence_translation,
            "context": context,
            "segmentation": {
                "segmentation_version": segmentation.segmentation_version,
                "dictionary_version": segmentation.dictionary_version,
                "scoring_version": segmentation.scoring_version,
                "model_version": segmentation.model_version,
                "engine": segmentation.engine,
            },
            "lines": [
                {
                    "text": _nfc(line.text),
                    "phrases": [
                        {
                            "i": phrase.i,
                            "text": _nfc(phrase.text),
                            "start": phrase.start,
                            "end": phrase.end,
                            "token_start": phrase.token_start,
                            "token_end": phrase.token_end,
                        }
                        for phrase in line.phrases
                    ],
                }
                for line in chunk
            ],
        }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def remap_cached_lines(
    cached: list[LineGloss],
    chunk: list[LineInput],
    granularity: Granularity,
) -> list[LineGloss] | None:
    if len(cached) != len(chunk):
        return None
    result: list[LineGloss] = []
    for gloss, line in zip(cached, chunk, strict=True):
        if granularity == "word":
            if len(gloss.tokens) != len(line.tokens):
                return None
            tokens = [
                token.model_copy(update={"en": line.tokens[index]})
                for index, token in enumerate(gloss.tokens)
            ]
        else:
            if len(gloss.tokens) != len(line.phrases):
                return None
            tokens = []
            for token, phrase in zip(gloss.tokens, line.phrases, strict=True):
                if token.start != phrase.start or token.end != phrase.end:
                    return None
                if normalize_text(token.en) != normalize_text(phrase.text):
                    return None
                # Old cache entries could have an empty gloss for a phrase that
                # was optional under an earlier policy; never show a
                # non-optional content chunk with no Chinese.
                if not phrase.gloss_optional and not token.zh.strip():
                    return None
                tokens.append(
                    token.model_copy(
                        update={
                            "en": phrase.text,
                            "start": phrase.start,
                            "end": phrase.end,
                            "gloss_optional": phrase.gloss_optional,
                        }
                    )
                )
        result.append(gloss.model_copy(update={"id": line.id, "tokens": tokens}))
    return result


class GlobalLimiter:
    def __init__(self, limit: int = MAX_CONCURRENCY) -> None:
        self._limit = limit
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._limit)
            self._semaphores[loop] = semaphore
        return semaphore

    async def __aenter__(self) -> asyncio.Semaphore:
        semaphore = self._semaphore()
        await semaphore.acquire()
        return semaphore

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        self._semaphore().release()


class TranslationService:
    def __init__(
        self,
        cache: TranslationCache,
        client: LlmClient,
        limiter: GlobalLimiter | None = None,
        retry_delays: tuple[float, ...] = (1.0, 3.0),
        rate_limit_delay: float = 5.0,
        max_rate_limit_retries: int = 2,
        validation_retries: int = 1,
        request_timeout: float = 180.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        *,
        segmenter: PhraseSegmenter | None = None,
    ) -> None:
        self._cache = cache
        self._client = client
        self._segmenter = segmenter
        self._limiter = limiter or GlobalLimiter(MAX_CONCURRENCY)
        self._retry_delays = retry_delays
        self._rate_limit_delay = rate_limit_delay
        self._max_rate_limit_retries = max_rate_limit_retries
        self._validation_retries = validation_retries
        self._request_timeout = request_timeout
        self._sleep = sleep

    async def translate_page(
        self,
        page_lines: PageLines,
        granularity: Granularity,
        sentence_translation: bool,
        retry_chunk_ids: list[int] | None = None,
    ) -> AsyncGenerator[TranslationEvent, None]:
        started = time.monotonic()
        inputs = to_line_inputs(page_lines)
        segmentation_key: SegmentationKey | None = None
        if granularity == "phrase":
            segmenter = self._segmenter
            if segmenter is None:
                yield TranslationEvent(
                    "error",
                    {
                        "code": "internal",
                        "message": "短语分割未配置",
                        "retryable": False,
                    },
                )
                return
            try:
                segmented = await asyncio.to_thread(segmenter.segment_lines, inputs)
                inputs = _attach_phrases(inputs, segmented)
            except SegmentationIntegrityError as exc:
                yield TranslationEvent(
                    "error",
                    {
                        "code": "internal",
                        "message": exc.user_message,
                        "retryable": False,
                    },
                )
                return
            except Exception:
                logger.exception("短语分割失败")
                yield TranslationEvent(
                    "error",
                    {
                        "code": "internal",
                        "message": "短语分割失败，请重试",
                        "retryable": False,
                    },
                )
                return
            segmentation_key = SegmentationKey(
                segmentation_version=segmenter.segmentation_version,
                dictionary_version=segmenter.dictionary_version,
                scoring_version=segmenter.scoring_version,
                model_version=segmenter.model_version,
                engine=segmenter.engine,
            )
        try:
            specs = build_chunk_specs(inputs)
        except ValueError:
            yield TranslationEvent(
                "error",
                {
                    "code": "validation_error",
                    "message": "单行超过分块上限，无法翻译",
                    "retryable": False,
                },
            )
            return
        if retry_chunk_ids is not None:
            allowed = set(retry_chunk_ids)
            specs = [spec for spec in specs if spec.chunk_id in allowed]

        cached_events: list[tuple[ChunkSpec, list[LineGloss]]] = []
        pending: list[tuple[ChunkSpec, str]] = []
        for spec in specs:
            key = chunk_cache_key(
                spec.lines,
                spec.context,
                granularity,
                sentence_translation,
                self._client.model,
                self._client.base_url,
                segmentation=segmentation_key,
            )
            cached = self._cache.get(key)
            remapped = (
                remap_cached_lines(cached, spec.lines, granularity) if cached is not None else None
            )
            if remapped is not None:
                cached_events.append((spec, remapped))
            else:
                if cached is not None:
                    logger.warning("缓存与请求不匹配，按 miss 处理")
                pending.append((spec, key))

        usage = _Usage()
        abort = asyncio.Event()
        tasks: dict[asyncio.Task[ChunkResult], tuple[ChunkSpec, str]] = {}
        for spec, key in pending:
            deadline = _Deadline()
            tasks[
                asyncio.create_task(
                    self._translate_with_split(
                        spec,
                        granularity,
                        sentence_translation,
                        abort,
                        usage,
                        deadline,
                    )
                )
            ] = (spec, key)

        first_chunk_ms: int | None = None

        try:
            meta: dict[str, object] = {
                "page": page_lines.page,
                "chunk_count": len(specs),
                "cached_chunks": len(cached_events),
                "page_source": page_lines.source,
                "page_lines_ms": page_lines.extract_ms,
                "lines_from_cache": page_lines.from_cache,
                "retry_chunk_ids": retry_chunk_ids,
            }
            if segmentation_key is not None:
                meta["segmentation_engine"] = segmentation_key.engine
                meta["segmentation_version"] = segmentation_key.segmentation_version
            yield TranslationEvent("meta", meta)

            for spec, lines in cached_events:
                if first_chunk_ms is None:
                    first_chunk_ms = int((time.monotonic() - started) * 1000)
                yield TranslationEvent(
                    "chunk",
                    {
                        "chunk_id": spec.chunk_id,
                        "lines": [line.model_dump() for line in lines],
                    },
                )

            while tasks:
                done, _ = await asyncio.wait(tasks.keys(), return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    spec, key = tasks.pop(task)
                    try:
                        result = task.result()
                    except LlmAuthError as exc:
                        for other in tasks:
                            other.cancel()
                        if tasks:
                            await asyncio.gather(*tasks, return_exceptions=True)
                        yield TranslationEvent(
                            "error",
                            {
                                "code": exc.code,
                                "message": exc.user_message,
                                "retryable": False,
                            },
                        )
                        return
                    except BtError as exc:
                        yield TranslationEvent(
                            "chunk_error",
                            {
                                "chunk_id": spec.chunk_id,
                                "line_ids": [line.id for line in spec.lines],
                                "code": exc.code,
                                "message": exc.user_message,
                                "retryable": exc.retryable,
                            },
                        )
                        continue
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("翻译任务意外失败")
                        for other in tasks:
                            other.cancel()
                        if tasks:
                            await asyncio.gather(*tasks, return_exceptions=True)
                        yield TranslationEvent(
                            "error",
                            {
                                "code": "internal",
                                "message": "翻译失败，请重试",
                                "retryable": True,
                            },
                        )
                        return
                    try:
                        self._cache.put(key, result.lines)
                    except Exception:
                        logger.warning("缓存写入失败", exc_info=True)
                    if first_chunk_ms is None:
                        first_chunk_ms = int((time.monotonic() - started) * 1000)
                    yield TranslationEvent(
                        "chunk",
                        {
                            "chunk_id": spec.chunk_id,
                            "lines": [line.model_dump() for line in result.lines],
                        },
                    )
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        yield TranslationEvent(
            "done",
            {
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "cached_chunks": len(cached_events),
                "first_chunk_ms": first_chunk_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            },
        )

    async def _translate_with_split(
        self,
        spec: ChunkSpec,
        granularity: Granularity,
        sentence_translation: bool,
        abort: asyncio.Event,
        usage: _Usage,
        deadline: _Deadline,
    ) -> ChunkResult:
        try:
            return await self._attempt_chunk(
                spec.lines,
                spec.context,
                granularity,
                sentence_translation,
                abort,
                usage,
                deadline,
            )
        except (LlmBadOutputError, LlmTruncatedError):
            if len(spec.lines) <= 1:
                raise
            middle = len(spec.lines) // 2
            left = await self._translate_with_split(
                ChunkSpec(spec.chunk_id, spec.lines[:middle], spec.context),
                granularity,
                sentence_translation,
                abort,
                usage,
                deadline,
            )
            right = await self._translate_with_split(
                ChunkSpec(spec.chunk_id, spec.lines[middle:], spec.context),
                granularity,
                sentence_translation,
                abort,
                usage,
                deadline,
            )
            return ChunkResult(
                lines=left.lines + right.lines,
                prompt_tokens=left.prompt_tokens + right.prompt_tokens,
                completion_tokens=left.completion_tokens + right.completion_tokens,
            )

    async def _attempt_chunk(
        self,
        chunk: list[LineInput],
        context: str,
        granularity: Granularity,
        sentence_translation: bool,
        abort: asyncio.Event,
        usage: _Usage,
        deadline: _Deadline,
    ) -> ChunkResult:
        network_retries = 0
        rate_retries = 0
        validation_failures = 0
        while True:
            if abort.is_set():
                raise LlmAuthError()
            limit = deadline.value
            if limit is not None and time.monotonic() >= limit:
                raise LlmTimeoutError("翻译超时")
            try:
                async with self._limiter:
                    if abort.is_set():
                        raise LlmAuthError()
                    if deadline.value is None:
                        deadline.value = time.monotonic() + self._request_timeout
                    remaining = deadline.value - time.monotonic()
                    if remaining <= 0:
                        raise LlmTimeoutError("翻译超时")
                    try:
                        async with asyncio.timeout(remaining):
                            system_prompt = (
                                WORD_SYSTEM_PROMPT
                                if granularity == "word"
                                else PHRASE_SYSTEM_PROMPT
                            )
                            result = await self._client.complete_json(
                                system_prompt,
                                build_user_prompt(
                                    chunk, context, granularity, sentence_translation
                                ),
                                max_tokens=4096,
                            )
                    except LlmAuthError:
                        abort.set()
                        raise
                    except TimeoutError as exc:
                        deadline.value = time.monotonic()
                        raise LlmTimeoutError("翻译超时") from exc
                usage.prompt_tokens += result.prompt_tokens
                usage.completion_tokens += result.completion_tokens
                if result.finish_reason == "length":
                    raise LlmTruncatedError()
                lines = parse_chunk_response(
                    result.content, chunk, granularity, sentence_translation
                )
                return ChunkResult(
                    lines=lines,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                )
            except LlmRateLimitedError as exc:
                limit = deadline.value
                if limit is None or time.monotonic() >= limit:
                    raise
                if rate_retries >= self._max_rate_limit_retries:
                    raise
                rate_retries += 1
                delay = exc.retry_after if exc.retry_after is not None else self._rate_limit_delay
                await self._sleep(self._remaining_delay(min(delay, MAX_RATE_LIMIT_DELAY), limit))
            except (LlmTimeoutError, LlmConnectionError):
                limit = deadline.value
                if limit is None or time.monotonic() >= limit:
                    raise
                if network_retries >= len(self._retry_delays):
                    raise
                delay = self._retry_delays[network_retries]
                network_retries += 1
                await self._sleep(self._remaining_delay(delay, limit))
            except (LlmBadOutputError, LlmTruncatedError):
                if validation_failures >= self._validation_retries:
                    raise
                validation_failures += 1

    @staticmethod
    def _remaining_delay(delay: float, deadline: float) -> float:
        return min(delay, max(0.0, deadline - time.monotonic()))
