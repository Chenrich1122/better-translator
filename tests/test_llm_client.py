import json
import time
from email.utils import formatdate

import httpx
import pytest
from openai import AsyncOpenAI

from bettertranslator.models import AppSettings
from bettertranslator.services.errors import (
    LlmAuthError,
    LlmBadOutputError,
    LlmConnectionError,
    LlmRateLimitedError,
    LlmRequestError,
    LlmTimeoutError,
)
from bettertranslator.services.llm_client import DeepSeekClient, LlmClientManager


def make_client(handler) -> DeepSeekClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    sdk = AsyncOpenAI(
        api_key="test",
        base_url="https://api.test/v1",
        http_client=http_client,
        max_retries=0,
    )
    return DeepSeekClient(
        model="deepseek-chat",
        base_url="https://api.test",
        client=sdk,
    )


def success_response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


async def test_complete_json_returns_content_and_usage():
    client = make_client(lambda request: success_response('{"ok": true}'))
    try:
        result = await client.complete_json("system", "user", max_tokens=128)
        assert result.content == '{"ok": true}'
        assert result.finish_reason == "stop"
        assert result.prompt_tokens == 10
        assert result.completion_tokens == 5
    finally:
        await client.close()


async def test_rate_limit_reads_retry_after():
    client = make_client(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "2"},
            json={"error": {"message": "rate", "type": "rate_limit_error"}},
        )
    )
    try:
        with pytest.raises(LlmRateLimitedError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert error.value.retry_after == 2.0
    finally:
        await client.close()


async def test_auth_error_mapping():
    client = make_client(
        lambda request: httpx.Response(
            401,
            json={"error": {"message": "auth", "type": "authentication_error"}},
        )
    )
    try:
        with pytest.raises(LlmAuthError):
            await client.complete_json("system", "user", max_tokens=128)
    finally:
        await client.close()


async def test_timeout_mapping():
    def handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    client = make_client(handler)
    try:
        with pytest.raises(LlmTimeoutError):
            await client.complete_json("system", "user", max_tokens=128)
    finally:
        await client.close()


class FakeManagedClient:
    def __init__(self, model: str = "deepseek-chat"):
        self.model = model
        self.base_url = "https://fake"
        self.closed = False

    async def complete_json(self, system, user, max_tokens):
        raise NotImplementedError

    async def close(self):
        self.closed = True


def error_response(status: int, message: str = "error") -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"message": message, "type": "api_error"}},
    )


async def test_internal_server_error_maps_to_connection_error():
    client = make_client(lambda request: error_response(503))
    try:
        with pytest.raises(LlmConnectionError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert error.value.retryable is True
        assert error.value.code == "llm_connection"
    finally:
        await client.close()


async def test_payment_required_maps_to_request_error():
    client = make_client(lambda request: error_response(402, "payment required"))
    try:
        with pytest.raises(LlmRequestError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert error.value.retryable is False
        assert error.value.user_message == "模型服务返回错误（402）"
    finally:
        await client.close()


async def test_forbidden_maps_to_auth_error():
    client = make_client(lambda request: error_response(403))
    try:
        with pytest.raises(LlmAuthError):
            await client.complete_json("system", "user", max_tokens=128)
    finally:
        await client.close()


async def test_bad_request_hides_raw_provider_text():
    client = make_client(lambda request: error_response(400, "RAW_PROVIDER_DETAIL_SHOULD_NOT_LEAK"))
    try:
        with pytest.raises(LlmRequestError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert "RAW_PROVIDER_DETAIL_SHOULD_NOT_LEAK" not in error.value.user_message
        assert "400" in error.value.user_message
    finally:
        await client.close()


async def test_rate_limit_reads_http_date_retry_after():
    retry_at = formatdate(time.time() + 10, usegmt=True)
    client = make_client(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": retry_at},
            json={"error": {"message": "rate", "type": "rate_limit_error"}},
        )
    )
    try:
        with pytest.raises(LlmRateLimitedError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert error.value.retry_after is not None
        assert 0 <= error.value.retry_after <= 30
    finally:
        await client.close()


async def test_rate_limit_nan_retry_after_is_none():
    client = make_client(
        lambda request: httpx.Response(
            429,
            headers={"retry-after": "nan"},
            json={"error": {"message": "rate", "type": "rate_limit_error"}},
        )
    )
    try:
        with pytest.raises(LlmRateLimitedError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert error.value.retry_after is None
    finally:
        await client.close()


async def test_empty_choices_raises_bad_output():
    response = httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-chat",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
        },
    )
    client = make_client(lambda request: response)
    try:
        with pytest.raises(LlmBadOutputError) as error:
            await client.complete_json("system", "user", max_tokens=128)
        assert str(error.value) == "模型返回空 choices"
    finally:
        await client.close()


async def test_request_payload_matches_contract():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return success_response('{"ok": true}')

    client = make_client(handler)
    try:
        await client.complete_json("system prompt", "user prompt", max_tokens=128)
    finally:
        await client.close()
    assert captured["model"] == "deepseek-chat"
    assert captured["temperature"] == 0.2
    assert captured["max_tokens"] == 128
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


class FailingCloseClient(FakeManagedClient):
    async def close(self):
        self.closed = True
        raise RuntimeError("close failed")


async def test_manager_survives_close_failure():
    created: list[FakeManagedClient] = []

    def factory(settings: AppSettings) -> FakeManagedClient:
        if created:
            client = FakeManagedClient(settings.model)
        else:
            client = FailingCloseClient(settings.model)
        created.append(client)
        return client

    manager = LlmClientManager(factory)
    settings = AppSettings(api_key="k", model="deepseek-chat")
    first = await manager.get(settings)
    await manager.close()
    assert first.closed is True
    second = await manager.get(settings)
    assert second is not first
    assert len(created) == 2
    await manager.close()
    assert created[-1].closed is True


async def test_manager_reuses_and_closes_on_change():
    created: list[FakeManagedClient] = []

    def factory(settings: AppSettings) -> FakeManagedClient:
        client = FakeManagedClient(settings.model)
        created.append(client)
        return client

    manager = LlmClientManager(factory)
    settings = AppSettings(api_key="k", model="deepseek-chat")
    first = await manager.get(settings)
    second = await manager.get(settings)
    assert first is second
    assert len(created) == 1
    await manager.get(AppSettings(api_key="k", model="other"))
    assert len(created) == 2
    assert created[0].closed is True
    await manager.close()
    assert created[-1].closed is True
