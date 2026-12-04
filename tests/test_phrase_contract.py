"""Task 6 phrase contract tests: prompt, parser, cache keys, remap and service."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from bettertranslator.models import LineGloss, Sense, TokenGloss
from bettertranslator.services.cache import TranslationCache
from bettertranslator.services.errors import LlmBadOutputError
from bettertranslator.services.llm_contract import (
    PHRASE_SYSTEM_PROMPT,
    LineInput,
    build_user_prompt,
    parse_chunk_response,
)
from bettertranslator.services.phrase_types import PhraseInput, SegmentationKey
from bettertranslator.services.translation_service import (
    TranslationService,
    chunk_cache_key,
    remap_cached_lines,
)
from tests.conftest import FakeSegmenter, RecordingCache
from tests.test_translation_service import FakeClient, make_completion, make_page_lines


def phrase_line() -> LineInput:
    return LineInput(
        id=0,
        text="I want to go",
        tokens=["I", "want", "to", "go"],
        phrases=(
            PhraseInput(0, "I want to", 0, 9, 0, 3),
            PhraseInput(1, "go", 10, 12, 3, 4),
        ),
    )


def test_phrase_prompt_contains_indexed_phrases_and_i():
    line = phrase_line()
    payload = json.loads(build_user_prompt([line], "ctx", "phrase", False))
    assert payload["lines"][0]["phrases"] == [
        {"i": 0, "text": "I want to", "start": 0, "end": 9, "token_start": 0, "token_end": 3},
        {"i": 1, "text": "go", "start": 10, "end": 12, "token_start": 3, "token_end": 4},
    ]
    assert '"i"' in PHRASE_SYSTEM_PROMPT


def test_phrase_parser_binds_by_index_and_attaches_canonical_text():
    line = phrase_line()
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": "I want to",
                            "zh": "我想",
                            "pos": "短语",
                            "ipa": None,
                            "senses": [{"zh": "我想", "conf": 90}],
                        },
                        {
                            "i": 1,
                            "en": "go",
                            "zh": "去",
                            "pos": "v. 动词",
                            "ipa": None,
                            "senses": [{"zh": "去", "conf": 90}],
                        },
                    ],
                    "sentence_zh": None,
                }
            ]
        }
    )
    result = parse_chunk_response(raw, [line], "phrase", False)
    assert [t.en for t in result[0].tokens] == ["I want to", "go"]
    assert [(t.start, t.end) for t in result[0].tokens] == [(0, 9), (10, 12)]


def valid_phrase_payload():
    return {
        "lines": [
            {
                "id": 0,
                "phrases": [
                    {
                        "i": 0,
                        "en": "I want to",
                        "zh": "我想",
                        "pos": "短语",
                        "ipa": None,
                        "senses": [{"zh": "我想", "conf": 90}],
                    },
                    {
                        "i": 1,
                        "en": "go",
                        "zh": "去",
                        "pos": "v. 动词",
                        "ipa": None,
                        "senses": [{"zh": "去", "conf": 90}],
                    },
                ],
                "sentence_zh": None,
            }
        ]
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["lines"][0]["phrases"].pop(),
        lambda d: d["lines"][0]["phrases"].append(dict(d["lines"][0]["phrases"][0])),
        lambda d: d["lines"][0]["phrases"][0].update({"i": 9}),
    ],
)
def test_phrase_parser_rejects_bad_indexes(mutate):
    line = phrase_line()
    data = valid_phrase_payload()
    mutate(data)
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(json.dumps(data), [line], "phrase", False)


def test_phrase_model_en_is_soft_checked():
    line = phrase_line()
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": "I  want to",
                            "zh": "我想",
                            "pos": "短语",
                            "ipa": None,
                            "senses": [{"zh": "我想", "conf": 90}],
                        },
                        {
                            "i": 1,
                            "en": "go",
                            "zh": "去",
                            "pos": "v. 动词",
                            "ipa": None,
                            "senses": [{"zh": "去", "conf": 90}],
                        },
                    ],
                    "sentence_zh": None,
                }
            ]
        }
    )
    result = parse_chunk_response(raw, [line], "phrase", False)
    assert result[0].tokens[0].en == "I want to"
    assert result[0].tokens[0].start == 0 and result[0].tokens[0].end == 9


def test_optional_phrase_allows_empty_gloss():
    line = LineInput(
        id=0,
        text="large datasets and dashboards",
        tokens=[],
        phrases=(
            PhraseInput(0, "large datasets", 0, 14, 0, 2),
            PhraseInput(1, "and", 15, 18, 2, 3, gloss_optional=True),
            PhraseInput(2, "dashboards", 19, 29, 3, 4),
        ),
    )
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": "large datasets",
                            "zh": "大型数据集",
                            "pos": "名词短语",
                            "ipa": None,
                            "senses": [{"zh": "大型数据集", "conf": 90}],
                        },
                        {"i": 1, "en": "and", "zh": "", "pos": "", "ipa": None, "senses": []},
                        {
                            "i": 2,
                            "en": "dashboards",
                            "zh": "仪表盘",
                            "pos": "名词",
                            "ipa": None,
                            "senses": [{"zh": "仪表盘", "conf": 90}],
                        },
                    ],
                    "sentence_zh": None,
                }
            ]
        }
    )
    result = parse_chunk_response(raw, [line], "phrase", False)
    assert result[0].tokens[1].gloss_optional is True
    assert result[0].tokens[1].zh == ""
    assert result[0].tokens[1].pos == ""
    assert result[0].tokens[1].senses == []


class RaisingSegmenter(FakeSegmenter):
    def segment_lines(self, lines):
        raise RuntimeError("boom")


async def test_segmenter_failure_is_terminal_without_llm_or_cache():
    cache = RecordingCache()

    async def responder(user, call_index):
        return make_completion(user)

    fake = FakeClient(responder)
    service = TranslationService(cache, fake, segmenter=RaisingSegmenter())
    events = [
        event
        async for event in service.translate_page(
            make_page_lines(["The cat.", "The dog."]), "phrase", False
        )
    ]
    assert events[-1].event == "error"
    assert events[-1].data["code"] == "internal"
    assert fake.calls == []
    assert cache.puts == []


async def test_phrase_without_segmenter_is_terminal_internal():
    cache = RecordingCache()

    async def responder(user, call_index):
        return make_completion(user)

    fake = FakeClient(responder)
    service = TranslationService(cache, fake, segmenter=None)
    events = [
        event
        async for event in service.translate_page(
            make_page_lines(["The cat.", "The dog."]), "phrase", False
        )
    ]
    assert events[-1].event == "error"
    assert events[-1].data["code"] == "internal"
    assert fake.calls == []
    assert cache.puts == []


def test_phrase_cache_key_dimensions():
    line = LineInput(
        id=0,
        text="I want to go",
        tokens=[],
        phrases=(PhraseInput(0, "I want to", 0, 9, 0, 3), PhraseInput(1, "go", 10, 12, 3, 4)),
    )
    key = SegmentationKey("phrase-v1", "mwe-v1", "score-v1", "en_core_web_sm-3.8.0", "spacy")

    def make(seg=key, phrases=line.phrases):
        chunk = [LineInput(id=0, text=line.text, tokens=[], phrases=phrases)]
        return chunk_cache_key(
            chunk,
            "ctx",
            "phrase",
            False,
            "deepseek-chat",
            "https://api.deepseek.com",
            segmentation=seg,
        )

    assert make() != make(seg=replace(key, segmentation_version="phrase-v2"))
    assert make() != make(seg=replace(key, dictionary_version="mwe-v2"))
    assert make() != make(seg=replace(key, scoring_version="score-v2"))
    assert make() != make(seg=replace(key, model_version="other"))
    assert make() != make(seg=replace(key, engine="fallback"))
    assert make() != make(
        phrases=(PhraseInput(0, "I want to", 1, 10, 0, 3), PhraseInput(1, "go", 11, 13, 3, 4))
    )


def test_phrase_cache_key_requires_segmentation():
    chunk = [LineInput(id=0, text="The cat.", tokens=[], phrases=())]
    with pytest.raises(ValueError):
        chunk_cache_key(chunk, "ctx", "phrase", False, "deepseek-chat", "https://a")


def legacy_word_key(chunk, context):
    payload = {
        "cache_schema": "cache-v2",
        "prompt_version": "bt-llm-v2",
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "granularity": "word",
        "sentence_translation": False,
        "context": context,
        "lines": [{"text": line.text, "tokens": line.tokens} for line in chunk],
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def test_word_cache_key_is_stable():
    chunk = [LineInput(id=0, text="The cat.", tokens=["The", "cat."])]
    assert chunk_cache_key(
        chunk,
        "ctx",
        "word",
        False,
        "deepseek-chat",
        "https://api.deepseek.com",
    ) == legacy_word_key(chunk, "ctx")


def test_old_v2_key_naturally_misses(tmp_path):
    cache = TranslationCache(tmp_path / "cache.db")
    chunk = [LineInput(id=0, text="The cat.", tokens=["The", "cat."])]
    old = legacy_word_key(chunk, "ctx")
    cache.put(old, [LineGloss(id=0, tokens=[])])
    new = chunk_cache_key(
        chunk,
        "ctx",
        "phrase",
        False,
        "deepseek-chat",
        "https://api.deepseek.com",
        segmentation=SegmentationKey(
            "phrase-v1", "mwe-v1", "score-v1", "en_core_web_sm-3.8.0", "spacy"
        ),
    )
    assert new != old
    assert cache.get(new) is None


def test_remap_phrase_same_text_different_offsets_returns_none():
    line = LineInput(
        id=0,
        text="I want to go",
        tokens=[],
        phrases=(PhraseInput(0, "I want to", 0, 9, 0, 3), PhraseInput(1, "go", 10, 12, 3, 4)),
    )
    cached = [
        LineGloss(
            id=0,
            tokens=[
                TokenGloss(
                    en="I want to",
                    zh="我想",
                    pos="短语",
                    senses=[Sense(zh="我想", conf=90)],
                    start=0,
                    end=9,
                ),
                TokenGloss(
                    en="go",
                    zh="去",
                    pos="v. 动词",
                    senses=[Sense(zh="去", conf=90)],
                    start=10,
                    end=12,
                ),
            ],
        )
    ]
    assert remap_cached_lines(cached, [line], "phrase") is not None
    shifted = replace(
        line,
        phrases=(PhraseInput(0, "I want to", 1, 10, 0, 3), PhraseInput(1, "go", 11, 13, 3, 4)),
    )
    assert remap_cached_lines(cached, [shifted], "phrase") is None
