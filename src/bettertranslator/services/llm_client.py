from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from ..models import AppSettings, CompletionResult
from .errors import (
    LlmAuthError,
    LlmBadOutputError,
    LlmConnectionError,
    LlmRateLimitedError,
    LlmRequestError,
    LlmTimeoutError,
)

logger = logging.getLogger(__name__)


class LlmClient(Protocol):
    model: str
    base_url: str

    async def complete_json(self, system: str, user: str, max_tokens: int) -> CompletionResult: ...

    async def close(self) -> None: ...


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, min(seconds, 30.0))


class DeepSeekClient:
    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "deepseek-chat",
        timeout: float = 60.0,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        )

    async def complete_json(self, system: str, user: str, max_tokens: int) -> CompletionResult:
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except AuthenticationError as exc:
            raise LlmAuthError() from exc
        except PermissionDeniedError as exc:
            raise LlmAuthError() from exc
        except RateLimitError as exc:
            raise LlmRateLimitedError(retry_after=_retry_after(exc)) from exc
        except APITimeoutError as exc:
            raise LlmTimeoutError() from exc
        except APIConnectionError as exc:
            raise LlmConnectionError() from exc
        except BadRequestError as exc:
            logger.warning("模型服务拒绝请求：%s", exc)
            raise LlmRequestError(f"请求参数被模型服务拒绝（{exc.status_code}）") from exc
        except InternalServerError as exc:
            raise LlmConnectionError("模型服务暂时不可用，请重试") from exc
        except APIStatusError as exc:
            raise LlmRequestError(f"模型服务返回错误（{exc.status_code}）") from exc
        except APIError as exc:
            raise LlmConnectionError("模型服务暂时不可用，请重试") from exc
        if not response.choices:
            raise LlmBadOutputError("模型返回空 choices")
        choice = response.choices[0]
        usage = response.usage
        return CompletionResult(
            content=choice.message.content or "",
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

    async def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()


class LlmClientManager:
    def __init__(self, factory: Callable[[AppSettings], LlmClient]) -> None:
        self._factory = factory
        self._client: LlmClient | None = None
        self._key: tuple[str, str, str] | None = None
        self._lock = asyncio.Lock()

    async def _close_locked(self) -> None:
        client = self._client
        self._client = None
        self._key = None
        if client is None:
            return
        try:
            await client.close()
        except Exception:
            logger.warning("关闭 LLM 客户端失败", exc_info=True)

    async def get(self, settings: AppSettings) -> LlmClient:
        key = (settings.api_key, settings.base_url, settings.model)
        async with self._lock:
            if self._client is None or self._key != key:
                await self._close_locked()
                self._client = self._factory(settings)
                self._key = key
            return self._client

    async def close(self) -> None:
        async with self._lock:
            await self._close_locked()
