from __future__ import annotations


class BtError(Exception):
    code = "internal"
    user_message = "内部错误"
    retryable = False
    http_status = 500

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.user_message)
        if message:
            self.user_message = message


class DocumentNotFoundError(BtError):
    code = "document_not_found"
    user_message = "文档不存在或已被移动"
    http_status = 404


class PageOutOfRangeError(BtError):
    code = "page_out_of_range"
    user_message = "页码超出范围"
    http_status = 404


class UnsupportedDocumentError(BtError):
    code = "unsupported_document"
    user_message = "无法读取该 PDF"
    http_status = 400


class UploadTooLargeError(BtError):
    code = "upload_too_large"
    user_message = "PDF 超过大小上限"
    http_status = 413


class InvalidRequestError(BtError):
    code = "validation_error"
    user_message = "请求内容无效"
    http_status = 400


class OcrUnavailableError(BtError):
    code = "ocr_unavailable"
    user_message = "OCR 引擎不可用"
    http_status = 503


class ApiKeyMissingError(BtError):
    code = "api_key_missing"
    user_message = "请先在设置中填写 DeepSeek API Key"
    http_status = 400


class LlmAuthError(BtError):
    code = "llm_auth"
    user_message = "API Key 无效或无权限，请检查设置"
    retryable = False
    http_status = 502


class LlmRateLimitedError(BtError):
    code = "llm_rate_limited"
    user_message = "请求过于频繁，请稍后重试"
    retryable = True
    http_status = 429

    def __init__(self, message: str | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LlmTimeoutError(BtError):
    code = "llm_timeout"
    user_message = "网络超时，请重试"
    retryable = True
    http_status = 504


class LlmConnectionError(BtError):
    code = "llm_connection"
    user_message = "无法连接 DeepSeek，请检查网络"
    retryable = True
    http_status = 502


class LlmRequestError(BtError):
    code = "llm_request"
    user_message = "请求参数被模型服务拒绝"
    retryable = False
    http_status = 502


class LlmBadOutputError(BtError):
    code = "llm_bad_output"
    user_message = "模型输出格式异常"
    retryable = True
    http_status = 502


class LlmTruncatedError(BtError):
    code = "llm_truncated"
    user_message = "模型输出被截断"
    retryable = True
    http_status = 502


class SegmentationIntegrityError(BtError):
    """Internal invariant violation in phrase segmentation (terminal)."""

    code = "internal"
    user_message = "短语分割结果不一致"
    retryable = False
    http_status = 500
