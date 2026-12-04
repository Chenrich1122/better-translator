from __future__ import annotations

import logging
import secrets
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .services.errors import BtError

API_TOKEN_HEADER = "X-BT-Token"
logger = logging.getLogger(__name__)

_CSP = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'"
)


def generate_api_token() -> str:
    return secrets.token_urlsafe(32)


def _apply_security_headers(response: Response) -> None:
    response.headers["Content-Security-Policy"] = _CSP
    response.headers["X-Content-Type-Options"] = "nosniff"


def install_security(app: FastAPI, token: str) -> None:
    if not token:
        raise ValueError("token 不能为空")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    expected_token = token.encode("utf-8")

    @app.middleware("http")
    async def security_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        is_api = path == "/api" or path.startswith("/api/")
        supplied_token = request.headers.get(API_TOKEN_HEADER, "").encode("utf-8")
        if is_api and not secrets.compare_digest(supplied_token, expected_token):
            unauthorized = JSONResponse(
                {"detail": "未授权请求", "code": "unauthorized"},
                status_code=401,
            )
            _apply_security_headers(unauthorized)
            return unauthorized
        response = await call_next(request)
        _apply_security_headers(response)
        return response


def _error_response(exc: BtError) -> JSONResponse:
    return JSONResponse(
        {"detail": exc.user_message, "code": exc.code},
        status_code=exc.http_status,
    )


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(BtError)
    async def bt_error_handler(request: Request, exc: BtError) -> JSONResponse:
        return _error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            {"detail": "请求参数无效", "code": "validation_error"},
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未处理异常：%s %s", request.method, request.url.path)
        response = JSONResponse(
            {"detail": "内部错误，请查看日志", "code": "internal"},
            status_code=500,
        )
        _apply_security_headers(response)
        return response
