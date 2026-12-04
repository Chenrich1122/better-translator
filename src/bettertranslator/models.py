from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Granularity = Literal["word", "phrase"]
Theme = Literal["system", "light", "dark"]


class Sense(BaseModel):
    zh: str
    conf: int = Field(ge=0, le=100)


class TokenGloss(BaseModel):
    en: str
    zh: str
    pos: str
    ipa: str | None = None
    senses: list[Sense] = Field(default_factory=list, max_length=5)
    start: int | None = None
    end: int | None = None
    gloss_optional: bool = False


class LineGloss(BaseModel):
    id: int
    tokens: list[TokenGloss]
    sentence_zh: str | None = None


class SourceLine(BaseModel):
    id: int
    text: str
    tokens: list[str]
    bbox: tuple[float, float, float, float]
    paragraph: int | None = None


class PageLines(BaseModel):
    page: int
    source: Literal["text", "ocr", "mixed"]
    width: float
    height: float
    ocr_quality_low: bool = False
    extract_ms: int = 0
    from_cache: bool = False
    lines: list[SourceLine]


class DocumentInfo(BaseModel):
    doc_id: str
    page_count: int


class AppSettings(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    granularity: Granularity = "word"
    sentence_translation: bool = False
    theme: Theme = "dark"
    split_ratio: float = Field(default=0.5, ge=0.2, le=0.8)


class SettingsUpdate(BaseModel):
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    granularity: Granularity | None = None
    sentence_translation: bool | None = None
    theme: Theme | None = None
    split_ratio: float | None = Field(default=None, ge=0.2, le=0.8)


class TranslateRequest(BaseModel):
    granularity: Granularity = "word"
    sentence_translation: bool = False
    retry_chunk_ids: list[int] | None = None


class TextLinesRequest(BaseModel):
    text: str


class TextTranslateRequest(BaseModel):
    text: str
    granularity: Granularity = "word"
    sentence_translation: bool = False
    retry_chunk_ids: list[int] | None = None


class CompletionResult(BaseModel):
    content: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
