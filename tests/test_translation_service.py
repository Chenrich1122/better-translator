import asyncio
import json
import time

import pytest

from bettertranslator.models import CompletionResult, LineGloss, TokenGloss
from bettertranslator.services.cache import TranslationCache
from bettertranslator.services.errors import (
    LlmAuthError,
    LlmConnectionError,
    LlmRateLimitedError,
)
from bettertranslator.services.llm_contract import (
    LineInput,
    parse_chunk_response,
)
from bettertranslator.services.phrase_types import PhraseInput, SegmentationKey
from bettertranslator.services.tokenizer import tokenize_line
from bettertranslator.services.translation_service import (
    GlobalLimiter,
    TranslationService,
    _Deadline,
    _Usage,
    chunk_cache_key,
    remap_cached_lines,
)
from tests.conftest import FakeSegmenter, drain, make_page_lines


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


class FakeClient:
    model = "deepseek-chat"
    base_url = "https://fake"

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[str] = []
        self.cancelled = False

    async def complete_json(self, system, user, max_tokens):
        self.calls.append(user)
        return await self.responder(user, len(self.calls))

    async def close(self):
        return


class FailingCache:
    def get(self, key):
        return None

    def put(self, key, lines):
        raise RuntimeError("cache write failed")


async def no_sleep(delay: float) -> None:
    return


async def test_events_order_cache_and_usage(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk", "done"]
    assert events[0].data["chunk_count"] == 1
    assert events[-1].data["prompt_tokens"] == 10
    assert events[-1].data["completion_tokens"] == 20
    assert events[-1].data["first_chunk_ms"] is not None

    second = await drain(service, page)
    assert second[0].data["cached_chunks"] == 1
    assert len(client.calls) == 1
    assert second[-1].data["cached_chunks"] == 1


async def _async(value):
    return value


async def test_cache_remaps_line_ids(tmp_path):
    page_a = make_page_lines(["The cat.", "The dog."])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    cache = TranslationCache(tmp_path / "cache.db")
    service = TranslationService(cache, client, sleep=no_sleep)
    await drain(service, page_a)
    page_b = make_page_lines(["The cat.", "The dog."], start_id=5)
    events = await drain(service, page_b)
    chunk = next(event for event in events if event.event == "chunk")
    assert [line["id"] for line in chunk.data["lines"]] == [5, 6]
    assert len(client.calls) == 1


async def test_validation_retry_then_split(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])

    def responder(user, call):
        if call <= 2:
            return _async(CompletionResult(content="not json", finish_reason="stop"))
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    chunks = [event for event in events if event.event == "chunk"]
    assert len(chunks) == 1
    assert [line["id"] for line in chunks[0].data["lines"]] == [0, 1]
    assert len(client.calls) == 4


async def test_single_line_bad_output_chunk_error(tmp_path):
    page = make_page_lines(["The cat."])

    def responder(user, call):
        return _async(CompletionResult(content="not json", finish_reason="stop"))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk_error", "done"]
    error = events[1].data
    assert error["line_ids"] == [0]
    assert error["retryable"] is True
    assert len(client.calls) == 2
    assert events[-1].data["first_chunk_ms"] is None


async def test_empty_glosses_do_not_abort_page(tmp_path):
    page = make_page_lines(["The cat."])

    def responder(user, call):
        payload = json.loads(user)
        line = payload["lines"][0]
        tokens = [
            {"i": index, "en": token, "zh": "", "pos": "", "senses": []}
            for index, token in enumerate(line["tokens"])
        ]
        return _async(
            CompletionResult(
                content=json.dumps(
                    {"lines": [{"id": line["id"], "tokens": tokens, "sentence_zh": None}]},
                    ensure_ascii=False,
                ),
                finish_reason="stop",
            )
        )

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk", "done"]
    tokens = events[1].data["lines"][0]["tokens"]
    assert [(token["zh"], token["pos"], token["senses"]) for token in tokens] == [
        ("—", "—", []),
        ("—", "—", []),
    ]
    assert len(client.calls) == 1


async def test_auth_error_is_terminal(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(9)])

    def responder(user, call):
        raise LlmAuthError()

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert events[0].event == "meta"
    assert events[-1].event == "error"
    assert events[-1].data["code"] == "llm_auth"
    assert not any(event.event == "done" for event in events)


async def test_auth_error_aborts_queued_requests(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(9)])

    async def responder(user, call):
        raise LlmAuthError()

    client = FakeClient(responder)
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        limiter=GlobalLimiter(1),
        sleep=no_sleep,
    )
    events = await drain(service, page)
    assert len(client.calls) == 1
    assert events[0].event == "meta"
    assert events[-1].event == "error"
    assert events[-1].data["code"] == "llm_auth"
    assert not any(event.event == "done" for event in events)


async def test_rate_limit_retry_after(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        if call == 1:
            raise LlmRateLimitedError(retry_after=0.01)
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=fake_sleep)
    events = await drain(service, page)
    assert sleeps == [0.01]
    assert any(event.event == "chunk" for event in events)


async def test_rate_limit_retry_after_capped_at_30s(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        if call == 1:
            raise LlmRateLimitedError(retry_after=100.0)
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        request_timeout=120.0,
        sleep=fake_sleep,
    )
    events = await drain(service, page)
    assert sleeps == [30.0]
    assert any(event.event == "chunk" for event in events)


async def test_rate_limit_without_retry_after_uses_fallback(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        if call == 1:
            raise LlmRateLimitedError()
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=fake_sleep)
    events = await drain(service, page)
    assert sleeps == [5.0]
    assert any(event.event == "chunk" for event in events)


async def test_rate_limit_exhaustion_yields_chunk_error(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        raise LlmRateLimitedError(retry_after=0.01)

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=fake_sleep)
    events = await drain(service, page)
    assert len(client.calls) == 3
    assert sleeps == [0.01, 0.01]
    error = next(event for event in events if event.event == "chunk_error")
    assert error.data["code"] == "llm_rate_limited"
    assert error.data["retryable"] is True
    assert events[-1].event == "done"


async def test_network_retry_delays(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        if call <= 2:
            raise LlmConnectionError()
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=fake_sleep)
    events = await drain(service, page)
    assert sleeps == [1.0, 3.0]
    assert any(event.event == "chunk" for event in events)


async def test_network_retry_exhaustion_yields_chunk_error(tmp_path):
    page = make_page_lines(["The cat."])
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def responder(user, call):
        raise LlmConnectionError()

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=fake_sleep)
    events = await drain(service, page)
    assert len(client.calls) == 3
    assert sleeps == [1.0, 3.0]
    error = next(event for event in events if event.event == "chunk_error")
    assert error.data["code"] == "llm_connection"
    assert events[-1].event == "done"


async def test_global_concurrency_limit(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(40)])
    active = 0
    max_active = 0

    async def responder(user, call):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return make_completion(user)

    client = FakeClient(responder)
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        sleep=no_sleep,
    )
    events = await drain(service, page)
    assert max_active == 3
    assert len(client.calls) == 5
    assert sum(1 for event in events if event.event == "chunk") == 5


async def test_global_limiter_shared_between_requests(tmp_path):
    page_a = make_page_lines([f"Alpha {index}." for index in range(16)])
    page_b = make_page_lines([f"Beta {index}." for index in range(16)], start_id=100)
    active = 0
    max_active = 0

    async def responder(user, call):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return make_completion(user)

    client = FakeClient(responder)
    limiter = GlobalLimiter(3)
    service_a = TranslationService(
        TranslationCache(tmp_path / "cache-a.db"),
        client,
        limiter=limiter,
        sleep=no_sleep,
    )
    service_b = TranslationService(
        TranslationCache(tmp_path / "cache-b.db"),
        client,
        limiter=limiter,
        sleep=no_sleep,
    )
    results = await asyncio.gather(drain(service_a, page_a), drain(service_b, page_b))
    assert max_active == 3
    assert len(client.calls) == 4
    assert all(any(event.event == "chunk" for event in events) for events in results)


async def test_retry_chunk_ids_filters(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(9)])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page, retry_ids=[1])
    assert events[0].data["chunk_count"] == 1
    chunk = next(event for event in events if event.event == "chunk")
    assert chunk.data["chunk_id"] == 1
    assert len(client.calls) == 1


async def test_cancellation_stops_tasks(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def responder(user, call):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return make_completion(user)

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    baseline = len(asyncio.all_tasks())
    agen = service.translate_page(page, "word", False)
    first = await agen.__anext__()
    assert first.event == "meta"
    await asyncio.wait_for(started.wait(), timeout=1)
    await asyncio.wait_for(agen.aclose(), timeout=1)
    await asyncio.wait_for(cancelled.wait(), timeout=1)
    assert len(asyncio.all_tasks()) == baseline


async def test_request_timeout(tmp_path):
    page = make_page_lines(["The cat."])

    async def responder(user, call):
        await asyncio.sleep(0.1)
        return make_completion(user)

    client = FakeClient(responder)
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        request_timeout=0.02,
        sleep=no_sleep,
    )
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk_error", "done"]
    assert events[1].data["code"] == "llm_timeout"
    assert events[1].data["retryable"] is True
    assert len(client.calls) == 1


async def test_queued_deadline_starts_when_request_starts(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(32)])

    async def responder(user, call):
        await asyncio.sleep(0.2)
        return make_completion(user)

    client = FakeClient(responder)
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        limiter=GlobalLimiter(1),
        request_timeout=0.4,
        sleep=no_sleep,
    )
    events = await drain(service, page)
    assert len(client.calls) == 4
    assert sum(1 for event in events if event.event == "chunk") == 4
    assert not any(event.event in {"chunk_error", "error"} for event in events)


class CountingLimiter(GlobalLimiter):
    def __init__(self) -> None:
        super().__init__(1)
        self.enters = 0

    async def __aenter__(self):
        self.enters += 1
        return await super().__aenter__()


async def test_expired_deadline_fails_fast_before_waiting_for_limiter(tmp_path):
    page = make_page_lines(["The cat."])

    async def responder(user, call):
        raise LlmConnectionError()

    async def overshoot_sleep(delay: float) -> None:
        await asyncio.sleep(delay + 0.1)

    client = FakeClient(responder)
    limiter = CountingLimiter()
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        limiter=limiter,
        retry_delays=(1.0,),
        request_timeout=0.05,
        sleep=overshoot_sleep,
    )
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk_error", "done"]
    assert events[1].data["code"] == "llm_timeout"
    assert limiter.enters == 1
    assert len(client.calls) == 1


async def test_abort_takes_priority_over_expired_deadline(tmp_path):
    abort = asyncio.Event()
    abort.set()
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    limiter = CountingLimiter()
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        limiter=limiter,
        sleep=no_sleep,
    )
    deadline = _Deadline(value=time.monotonic() - 1.0)
    with pytest.raises(LlmAuthError):
        await service._attempt_chunk(
            [LineInput(id=0, text="The cat.", tokens=tokenize_line("The cat."))],
            "The cat.",
            "word",
            False,
            abort,
            _Usage(),
            deadline,
        )
    assert limiter.enters == 0
    assert not client.calls


async def test_unexpected_error_is_terminal(tmp_path):
    page = make_page_lines(["The cat."])

    def responder(user, call):
        raise RuntimeError("boom")

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "error"]
    assert events[-1].data["code"] == "internal"
    assert events[-1].data["retryable"] is True
    assert not any(event.event == "done" for event in events)


async def test_unexpected_error_cancels_pending_chunks(tmp_path):
    page = make_page_lines([f"Sentence {index}." for index in range(9)])
    cancelled = asyncio.Event()

    async def responder(user, call):
        if call == 1:
            raise RuntimeError("boom")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return make_completion(user)

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "error"]
    assert events[-1].data["code"] == "internal"
    assert not any(event.event == "done" for event in events)
    assert len(client.calls) == 2
    await asyncio.wait_for(cancelled.wait(), timeout=1)


async def test_line_exceeding_max_chars_emits_validation_error(tmp_path):
    page = make_page_lines(["x" * 901])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["error"]
    assert events[0].data["code"] == "validation_error"
    assert events[0].data["message"] == "单行超过分块上限，无法翻译"
    assert events[0].data["retryable"] is False
    assert not client.calls


async def test_failing_cache_still_emits_chunk_and_done(tmp_path):
    page = make_page_lines(["The cat."])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(FailingCache(), client, sleep=no_sleep)
    events = await drain(service, page)
    assert [event.event for event in events] == ["meta", "chunk", "done"]
    assert [line["id"] for line in events[1].data["lines"]] == [0]
    assert events[-1].data["prompt_tokens"] == 10


async def test_usage_includes_failed_split_siblings(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])
    truncated = CompletionResult(
        content="", finish_reason="length", prompt_tokens=10, completion_tokens=20
    )
    bad = CompletionResult(
        content="not json", finish_reason="stop", prompt_tokens=10, completion_tokens=20
    )

    def responder(user, call):
        if call <= 2:
            return _async(truncated)
        if call == 3:
            return _async(make_completion(user))
        return _async(bad)

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    assert len(client.calls) == 5
    assert any(event.event == "chunk_error" for event in events)
    assert events[-1].event == "done"
    assert events[-1].data["prompt_tokens"] == 50
    assert events[-1].data["completion_tokens"] == 100


async def test_truncated_output_triggers_split(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])

    def responder(user, call):
        if call <= 2:
            return _async(CompletionResult(content="", finish_reason="length"))
        return _async(make_completion(user))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    events = await drain(service, page)
    chunks = [event for event in events if event.event == "chunk"]
    assert len(chunks) == 1
    assert [line["id"] for line in chunks[0].data["lines"]] == [0, 1]
    assert len(client.calls) == 4


async def test_bad_output_not_cached(tmp_path):
    page = make_page_lines(["The cat."])

    def responder(user, call):
        return _async(CompletionResult(content="not json", finish_reason="stop"))

    client = FakeClient(responder)
    service = TranslationService(TranslationCache(tmp_path / "cache.db"), client, sleep=no_sleep)
    first = await drain(service, page)
    assert [event.event for event in first] == ["meta", "chunk_error", "done"]
    assert first[-1].data["first_chunk_ms"] is None
    second = await drain(service, page)
    assert [event.event for event in second] == ["meta", "chunk_error", "done"]
    assert second[0].data["cached_chunks"] == 0
    assert len(client.calls) == 4


async def test_phrase_mode_translation(tmp_path):
    page = make_page_lines(["The cat.", "The dog."])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        segmenter=FakeSegmenter(),
        sleep=no_sleep,
    )
    events = await drain(service, page, "phrase")
    assert [event.event for event in events] == ["meta", "chunk", "done"]
    lines = events[1].data["lines"]
    assert [line["id"] for line in lines] == [0, 1]
    assert lines[0]["tokens"][0]["en"] == "The cat."
    assert lines[0]["sentence_zh"] is None
    assert len(client.calls) == 1


async def test_phrase_mode_cache_remaps_ids(tmp_path):
    page_a = make_page_lines(["The cat.", "The dog."])
    client = FakeClient(lambda user, call: _async(make_completion(user)))
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        segmenter=FakeSegmenter(),
        sleep=no_sleep,
    )
    await drain(service, page_a, "phrase")
    page_b = make_page_lines(["The cat.", "The dog."], start_id=10)
    events = await drain(service, page_b, "phrase")
    chunk = next(event for event in events if event.event == "chunk")
    assert [line["id"] for line in chunk.data["lines"]] == [10, 11]
    assert len(client.calls) == 1


async def test_phrase_mode_sentence_translation(tmp_path):
    page = make_page_lines(["The cat."])
    client = FakeClient(lambda user, call: _async(make_completion(user, "整句翻译")))
    service = TranslationService(
        TranslationCache(tmp_path / "cache.db"),
        client,
        segmenter=FakeSegmenter(),
        sleep=no_sleep,
    )
    events = await drain(service, page, "phrase", True)
    chunk = next(event for event in events if event.event == "chunk")
    assert chunk.data["lines"][0]["sentence_zh"] == "整句翻译"


def test_chunk_cache_key_dimensions(tmp_path):
    chunk = [LineInput(id=0, text="The cat.", tokens=["The", "cat."])]
    segmentation = SegmentationKey(
        "phrase-v1", "mwe-v1", "score-v1", "en_core_web_sm-3.8.0", "spacy"
    )
    base = chunk_cache_key(chunk, "ctx", "word", False, "deepseek-chat", "https://a")
    assert base == chunk_cache_key(chunk, "ctx", "word", False, "deepseek-chat", "https://a")
    assert base != chunk_cache_key(chunk, "ctx2", "word", False, "deepseek-chat", "https://a")
    phrase = chunk_cache_key(
        chunk,
        "ctx",
        "phrase",
        False,
        "deepseek-chat",
        "https://a",
        segmentation=segmentation,
    )
    assert phrase != base
    assert phrase != chunk_cache_key(
        chunk,
        "ctx",
        "phrase",
        True,
        "deepseek-chat",
        "https://a",
        segmentation=segmentation,
    )
    assert phrase != chunk_cache_key(
        chunk,
        "ctx",
        "phrase",
        False,
        "other",
        "https://a",
        segmentation=segmentation,
    )
    assert phrase != chunk_cache_key(
        chunk,
        "ctx",
        "phrase",
        False,
        "deepseek-chat",
        "https://b",
        segmentation=segmentation,
    )
    assert base != chunk_cache_key(chunk, "ctx", "word", True, "deepseek-chat", "https://a")
    assert base != chunk_cache_key(chunk, "ctx", "word", False, "other", "https://a")
    assert base != chunk_cache_key(chunk, "ctx", "word", False, "deepseek-chat", "https://b")
    with pytest.raises(ValueError):
        chunk_cache_key(chunk, "ctx", "phrase", False, "deepseek-chat", "https://a")


def test_remap_cached_lines_word_mode():
    cached = parse_chunk_response(
        json.dumps(
            {
                "lines": [
                    {
                        "id": 0,
                        "tokens": [
                            {
                                "i": 0,
                                "en": "The",
                                "zh": "The-义",
                                "pos": "n. 名词",
                                "senses": [{"zh": "The-义", "conf": 90}],
                            },
                            {
                                "i": 1,
                                "en": "cat.",
                                "zh": "cat.-义",
                                "pos": "n. 名词",
                                "senses": [{"zh": "cat.-义", "conf": 90}],
                            },
                        ],
                        "sentence_zh": None,
                    }
                ]
            }
        ),
        [LineInput(id=0, text="The cat.", tokens=["The", "cat."])],
        "word",
        False,
    )
    chunk = [LineInput(id=7, text="The cat.", tokens=["The", "cat."])]
    remapped = remap_cached_lines(cached, chunk, "word")
    assert remapped is not None
    assert remapped[0].id == 7
    assert [token.en for token in remapped[0].tokens] == ["The", "cat."]


def test_remap_cached_lines_shape_mismatch():
    cached = parse_chunk_response(
        json.dumps(
            {
                "lines": [
                    {
                        "id": 0,
                        "tokens": [
                            {
                                "i": 0,
                                "en": "The",
                                "zh": "The-义",
                                "pos": "n. 名词",
                                "senses": [{"zh": "The-义", "conf": 90}],
                            },
                            {
                                "i": 1,
                                "en": "cat.",
                                "zh": "cat.-义",
                                "pos": "n. 名词",
                                "senses": [{"zh": "cat.-义", "conf": 90}],
                            },
                        ],
                        "sentence_zh": None,
                    }
                ]
            }
        ),
        [LineInput(id=0, text="The cat.", tokens=["The", "cat."])],
        "word",
        False,
    )
    chunk = [LineInput(id=0, text="The big cat.", tokens=["The", "big", "cat."])]
    assert remap_cached_lines(cached, chunk, "word") is None


def test_remap_cached_lines_phrase_mismatch():
    source = LineInput(
        id=0,
        text="The cat.",
        tokens=["The", "cat."],
        phrases=(PhraseInput(0, "The cat.", 0, 8, 0, 2),),
    )
    cached = parse_chunk_response(
        json.dumps(
            {
                "lines": [
                    {
                        "id": 0,
                        "phrases": [
                            {
                                "i": 0,
                                "en": "The cat.",
                                "zh": "猫",
                                "pos": "名词短语",
                                "ipa": None,
                                "senses": [{"zh": "猫", "conf": 90}],
                            }
                        ],
                        "sentence_zh": None,
                    }
                ]
            }
        ),
        [source],
        "phrase",
        False,
    )
    chunk = [
        LineInput(
            id=0,
            text="The dog.",
            tokens=["The", "dog."],
            phrases=(PhraseInput(0, "The dog.", 0, 8, 0, 2),),
        )
    ]
    assert remap_cached_lines(cached, chunk, "phrase") is None


def test_remap_cached_lines_phrase_accepts_soft_en_mismatch():
    text = "café"
    source = LineInput(
        id=0,
        text=text,
        tokens=[],
        phrases=(PhraseInput(0, text, 0, len(text), 0, 1),),
    )
    cached = parse_chunk_response(
        json.dumps(
            {
                "lines": [
                    {
                        "id": 0,
                        "phrases": [
                            {
                                "i": 0,
                                "en": "café",
                                "zh": "咖啡馆",
                                "pos": "名词",
                                "ipa": None,
                                "senses": [{"zh": "咖啡馆", "conf": 90}],
                            }
                        ],
                        "sentence_zh": None,
                    }
                ]
            }
        ),
        [source],
        "phrase",
        False,
    )
    chunk = [
        LineInput(
            id=5,
            text=text,
            tokens=[],
            phrases=(PhraseInput(0, text, 0, len(text), 0, 1),),
        )
    ]
    remapped = remap_cached_lines(cached, chunk, "phrase")
    assert remapped is not None
    assert remapped[0].id == 5
    assert remapped[0].tokens[0].en == text


def test_remap_cached_lines_phrase_rejects_empty_non_optional_gloss():
    source = LineInput(
        id=0,
        text="A coordinate system",
        tokens=[],
        phrases=(PhraseInput(0, "A coordinate system", 0, 19, 0, 4),),
    )
    cached = [
        LineGloss(
            id=0,
            tokens=[
                TokenGloss(en="A coordinate system", zh="", pos="", senses=[], start=0, end=19)
            ],
        )
    ]
    assert remap_cached_lines(cached, [source], "phrase") is None


def test_remap_cached_lines_phrase_allows_empty_optional_gloss():
    source = LineInput(
        id=0,
        text="and",
        tokens=[],
        phrases=(PhraseInput(0, "and", 0, 3, 0, 1, gloss_optional=True),),
    )
    cached = [
        LineGloss(
            id=0,
            tokens=[TokenGloss(en="and", zh="", pos="", senses=[], start=0, end=3)],
        )
    ]
    remapped = remap_cached_lines(cached, [source], "phrase")
    assert remapped is not None
    assert remapped[0].tokens[0].gloss_optional is True
