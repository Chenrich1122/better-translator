import json
import logging

import pytest

from bettertranslator.services.errors import LlmBadOutputError
from bettertranslator.services.llm_contract import (
    LineInput,
    build_chunk_context,
    build_user_prompt,
    parse_chunk_response,
)
from bettertranslator.services.phrase_types import PhraseInput
from bettertranslator.services.tokenizer import tokenize_line


def make_line(line_id: int, text: str) -> LineInput:
    return LineInput(id=line_id, text=text, tokens=tokenize_line(text))


def chunk_for_word() -> list[LineInput]:
    return [make_line(0, "cat")]


def token(i, en, zh=None, conf=90):
    zh = zh or f"{en}-义"
    return {
        "i": i,
        "en": en,
        "zh": zh,
        "pos": "n. 名词",
        "ipa": None,
        "senses": [{"zh": zh, "conf": conf}],
    }


def word_response(line_id: int, tokens: list[dict], sentence_zh=None) -> str:
    return json.dumps(
        {"lines": [{"id": line_id, "tokens": tokens, "sentence_zh": sentence_zh}]},
        ensure_ascii=False,
    )


def phrase_line(text: str, *, optional: bool = False) -> LineInput:
    tokens = tokenize_line(text)
    return LineInput(
        id=0,
        text=text,
        tokens=tokens,
        phrases=(PhraseInput(0, text, 0, len(text), 0, len(tokens), gloss_optional=optional),),
    )


def phrase_response(phrase: dict) -> str:
    return json.dumps(
        {"lines": [{"id": 0, "phrases": [phrase], "sentence_zh": None}]},
        ensure_ascii=False,
    )


def test_build_context_uses_neighbors_and_first_line():
    lines = [make_line(i, f"Sentence {i}.") for i in range(10)]
    context = build_chunk_context(lines, 5, 8)
    assert "Sentence 0." in context
    assert "Sentence 3." in context
    assert "Sentence 7." in context
    assert "Sentence 8." in context


@pytest.mark.parametrize(("start", "end"), [(1, 3), (2, 4)])
def test_build_context_does_not_duplicate_first_line(start, end):
    lines = [make_line(i, f"Sentence {i}.") for i in range(10)]
    context = build_chunk_context(lines, start, end)
    assert context.splitlines().count("Sentence 0.") == 1


def test_build_context_truncates_to_max_chars():
    lines = [make_line(i, f"Sentence {i}.") for i in range(10)]
    full = build_chunk_context(lines, 5, 8)
    context = build_chunk_context(lines, 5, 8, max_chars=12)
    assert context == full[:12]
    assert len(context) == 12


def test_build_user_prompt_modes():
    chunk = [make_line(0, "The cat.")]
    word = json.loads(build_user_prompt(chunk, "ctx", "word", False))
    assert word["lines"][0]["tokens"] == ["The", "cat."]
    phrase = json.loads(build_user_prompt(chunk, "ctx", "phrase", True))
    assert "tokens" not in phrase["lines"][0]
    assert phrase["lines"][0]["phrases"] == []
    assert phrase["sentence_translation"] is True


def test_parse_valid_word_response():
    chunk = [make_line(0, "The cat.")]
    result = parse_chunk_response(
        word_response(0, [token(0, "The"), token(1, "cat.")]),
        chunk,
        "word",
        False,
    )
    assert [t.en for t in result[0].tokens] == ["The", "cat."]
    assert result[0].sentence_zh is None


def test_missing_token_is_filled_with_ellipsis(caplog):
    chunk = [make_line(0, "The cat.")]
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(word_response(0, [token(0, "The")]), chunk, "word", False)
    assert result[0].tokens[1].en == "cat."
    assert result[0].tokens[1].zh == "…"
    assert result[0].tokens[1].pos == "—"
    assert result[0].tokens[1].senses == []
    assert "缺失词元" in caplog.text


def test_extra_token_index_is_ignored(caplog):
    chunk = [make_line(0, "The cat.")]
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(
            word_response(0, [token(0, "The"), token(1, "cat."), token(2, "extra")]),
            chunk,
            "word",
            False,
        )
    assert len(result[0].tokens) == 2
    assert "额外词元" in caplog.text


def test_missing_line_raises():
    chunk = [make_line(0, "The cat.")]
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response('{"lines": []}', chunk, "word", False)


def test_duplicate_line_ids_raise():
    chunk = [make_line(0, "cat")]
    line = {"id": 0, "tokens": [token(0, "cat")], "sentence_zh": None}
    raw = json.dumps({"lines": [line, line]}, ensure_ascii=False)
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk, "word", False)


def test_invalid_json_raises():
    chunk = [make_line(0, "cat")]
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response("not json", chunk, "word", False)


def test_extra_line_is_warned_and_ignored(caplog):
    chunk = [make_line(0, "cat")]
    raw = json.dumps(
        {
            "lines": [
                {"id": 0, "tokens": [token(0, "cat")], "sentence_zh": None},
                {"id": 1, "tokens": [token(0, "dog")], "sentence_zh": None},
            ]
        },
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "word", False)
    assert len(result) == 1
    assert result[0].id == 0
    assert "额外行" in caplog.text


@pytest.mark.parametrize("bad_id", [True, 0.0, 1.9, "0"])
def test_malformed_line_ids_are_not_accepted(bad_id, caplog):
    chunk = [make_line(0, "cat")]
    raw = json.dumps(
        {"lines": [{"id": bad_id, "tokens": [token(0, "cat")], "sentence_zh": None}]},
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING), pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk, "word", False)
    assert "非法行 id" in caplog.text


@pytest.mark.parametrize(
    "senses",
    [
        [{"zh": "猫", "conf": 90}] * 6,
        [{"zh": "猫", "conf": 80}, {"zh": "甲", "conf": 90}],
        [{"zh": "猫", "conf": 101}],
    ],
)
def test_invalid_senses_raise(senses):
    chunk = [make_line(0, "cat")]
    raw = word_response(
        0,
        [{"i": 0, "en": "cat", "zh": "猫", "pos": "n. 名词", "senses": senses}],
    )
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk, "word", False)


def test_first_sense_is_contextual_even_if_zh_differs(caplog):
    chunk = [make_line(0, "cat")]
    raw = word_response(
        0,
        [
            {
                "i": 0,
                "en": "cat",
                "zh": "猫",
                "pos": "n. 名词",
                "senses": [{"zh": "猫咪", "conf": 90}, {"zh": "猫科", "conf": 80}],
            }
        ],
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "word", False)
    assert result[0].tokens[0].zh == "猫咪"
    assert result[0].tokens[0].senses[0].zh == "猫咪"
    assert "首义项与语境义不一致" in caplog.text


def test_word_empty_gloss_fields_use_fallbacks(caplog):
    raw = word_response(0, [{"i": 0, "en": "cat", "zh": "", "pos": "", "senses": []}])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "—"
    assert gloss.pos == "—"
    assert gloss.senses == []
    assert "占位符" in caplog.text


def test_word_missing_gloss_fields_use_fallbacks(caplog):
    raw = word_response(0, [{"i": 0, "en": "cat"}])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert (gloss.zh, gloss.pos, gloss.senses) == ("—", "—", [])
    assert "占位符" in caplog.text


def test_word_null_zh_and_pos_with_senses_use_first_sense(caplog):
    bad = token(0, "cat")
    bad["zh"] = None
    bad["pos"] = None
    raw = word_response(0, [bad])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "cat-义"
    assert gloss.senses[0].zh == "cat-义"
    assert gloss.pos == "—"
    assert "首义项" in caplog.text
    assert "pos" in caplog.text


def test_word_null_zh_and_pos_without_senses_use_placeholders(caplog):
    bad = token(0, "cat")
    bad["zh"] = None
    bad["pos"] = None
    bad["senses"] = []
    raw = word_response(0, [bad])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert (gloss.zh, gloss.pos, gloss.senses) == ("—", "—", [])
    assert "占位符" in caplog.text


def test_word_empty_zh_uses_first_sense(caplog):
    bad = token(0, "cat")
    bad["zh"] = ""
    raw = word_response(0, [bad])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "cat-义"
    assert gloss.senses[0].zh == "cat-义"
    assert "首义项" in caplog.text


def test_word_missing_pos_uses_placeholder(caplog):
    bad = token(0, "cat")
    del bad["pos"]
    raw = word_response(0, [bad])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    assert result[0].tokens[0].pos == "—"
    assert "pos" in caplog.text


@pytest.mark.parametrize("senses", ["missing", None, []])
def test_missing_none_or_empty_senses_returns_empty_list(senses, caplog):
    bad = token(0, "cat")
    if senses == "missing":
        del bad["senses"]
    else:
        bad["senses"] = senses
    raw = word_response(0, [bad])
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "cat-义"
    assert gloss.senses == []
    assert "义项" in caplog.text


def test_non_dict_word_token_raises():
    raw = word_response(0, ["cat"])
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk_for_word(), "word", False)


def test_phrase_empty_zh_uses_first_sense(caplog):
    chunk = [phrase_line("cat")]
    raw = phrase_response(
        {
            "i": 0,
            "en": "cat",
            "zh": "",
            "pos": "名词",
            "ipa": None,
            "senses": [{"zh": "猫", "conf": 90}],
        }
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "猫"
    assert gloss.pos == "名词"
    assert [sense.zh for sense in gloss.senses] == ["猫"]
    assert gloss.gloss_optional is False
    assert "首义项" in caplog.text


def test_phrase_empty_gloss_fields_use_placeholders(caplog):
    chunk = [phrase_line("to")]
    raw = phrase_response({"i": 0, "en": "to", "zh": "", "pos": "", "ipa": None, "senses": []})
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    gloss = result[0].tokens[0]
    assert (gloss.zh, gloss.pos, gloss.senses) == ("—", "—", [])
    assert "占位符" in caplog.text


def test_phrase_missing_gloss_fields_use_placeholders(caplog):
    chunk = [phrase_line("to")]
    raw = phrase_response({"i": 0, "en": "to"})
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    gloss = result[0].tokens[0]
    assert (gloss.zh, gloss.pos, gloss.senses) == ("—", "—", [])
    assert "占位符" in caplog.text


def test_phrase_null_zh_and_pos_with_senses_use_first_sense(caplog):
    chunk = [phrase_line("cat")]
    raw = phrase_response(
        {
            "i": 0,
            "en": "cat",
            "zh": None,
            "pos": None,
            "ipa": None,
            "senses": [{"zh": "猫", "conf": 90}],
        }
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    gloss = result[0].tokens[0]
    assert gloss.zh == "猫"
    assert gloss.pos == "—"
    assert [sense.zh for sense in gloss.senses] == ["猫"]
    assert "首义项" in caplog.text
    assert "pos" in caplog.text


def test_phrase_null_zh_and_pos_without_senses_use_placeholders(caplog):
    chunk = [phrase_line("to")]
    raw = phrase_response({"i": 0, "en": "to", "zh": None, "pos": None, "ipa": None, "senses": []})
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    gloss = result[0].tokens[0]
    assert (gloss.zh, gloss.pos, gloss.senses) == ("—", "—", [])
    assert "占位符" in caplog.text


@pytest.mark.parametrize("field", ["zh", "pos"])
@pytest.mark.parametrize("bad_value", [["猫"], 123, True])
def test_phrase_non_string_text_raises(field, bad_value):
    item = {
        "i": 0,
        "en": "cat",
        "zh": "猫",
        "pos": "名词",
        "senses": [{"zh": "猫", "conf": 90}],
    }
    item[field] = bad_value
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(phrase_response(item), [phrase_line("cat")], "phrase", False)


def test_non_dict_phrase_item_raises():
    raw = json.dumps(
        {"lines": [{"id": 0, "phrases": ["cat"], "sentence_zh": None}]},
        ensure_ascii=False,
    )
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, [phrase_line("cat")], "phrase", False)


@pytest.mark.parametrize("bad_value", [None, ["猫"], 123])
def test_non_string_sense_zh_raises(bad_value):
    bad = token(0, "cat")
    bad["senses"] = [{"zh": bad_value, "conf": 90}]
    raw = word_response(0, [bad])
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk_for_word(), "word", False)


@pytest.mark.parametrize("field", ["zh", "pos"])
@pytest.mark.parametrize("bad_value", [["猫"], 123, True])
def test_non_string_token_text_raises(field, bad_value):
    bad = token(0, "cat")
    bad[field] = bad_value
    raw = word_response(0, [bad])
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk_for_word(), "word", False)


@pytest.mark.parametrize("bad_ipa", [["kæt"], 123, True])
def test_non_string_ipa_raises(bad_ipa):
    bad = token(0, "cat")
    bad["ipa"] = bad_ipa
    raw = word_response(0, [bad])
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk_for_word(), "word", False)


@pytest.mark.parametrize(
    ("ipa", "expected"),
    [(" kæt ", "kæt"), ("", None), ("   ", None)],
)
def test_ipa_is_stripped_and_empty_becomes_none(ipa, expected):
    good = token(0, "cat")
    good["ipa"] = ipa
    raw = word_response(0, [good])
    result = parse_chunk_response(raw, chunk_for_word(), "word", False)
    assert result[0].tokens[0].ipa == expected


@pytest.mark.parametrize("bad_value", [None, ["译文"], 123])
def test_non_string_sentence_zh_raises(bad_value):
    raw = word_response(0, [token(0, "cat")], sentence_zh=bad_value)
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk_for_word(), "word", True)


def test_sentence_translation_rules():
    chunk = [make_line(0, "cat")]
    raw = word_response(0, [token(0, "cat")], sentence_zh=None)
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk, "word", True)
    result = parse_chunk_response(raw, chunk, "word", False)
    assert result[0].sentence_zh is None


def test_phrase_mode_binds_by_index():
    chunk = [
        LineInput(
            id=0,
            text="look forward to",
            tokens=tokenize_line("look forward to"),
            phrases=(PhraseInput(0, "look forward to", 0, 15, 0, 3),),
        )
    ]
    ok = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": "look forward to",
                            "zh": "期待",
                            "pos": "动词短语",
                            "senses": [{"zh": "期待", "conf": 94}],
                        }
                    ],
                    "sentence_zh": None,
                }
            ]
        },
        ensure_ascii=False,
    )
    result = parse_chunk_response(ok, chunk, "phrase", False)
    assert result[0].tokens[0].en == "look forward to"
    assert (result[0].tokens[0].start, result[0].tokens[0].end) == (0, 15)

    bad = json.dumps({"lines": [{"id": 0, "phrases": [], "sentence_zh": None}]})
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(bad, chunk, "phrase", False)


@pytest.mark.parametrize("bad_en", [None, ["cat"], 123])
def test_non_string_phrase_en_is_soft_checked(bad_en, caplog):
    chunk = [
        LineInput(
            id=0,
            text="cat",
            tokens=["cat"],
            phrases=(PhraseInput(0, "cat", 0, 3, 0, 1),),
        )
    ]
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": bad_en,
                            "zh": "翻译",
                            "pos": "短语",
                            "senses": [{"zh": "翻译", "conf": 90}],
                        }
                    ],
                    "sentence_zh": None,
                }
            ]
        },
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    assert result[0].tokens[0].en == "cat"
    assert "短语 en" in caplog.text


def test_phrase_mode_soft_checks_missing_accent(caplog):
    text = "café"
    chunk = [
        LineInput(
            id=0,
            text=text,
            tokens=tokenize_line(text),
            phrases=(PhraseInput(0, text, 0, len(text), 0, 1),),
        )
    ]
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": "caf",
                            "zh": "咖啡馆",
                            "pos": "名词",
                            "senses": [{"zh": "咖啡馆", "conf": 90}],
                        }
                    ],
                    "sentence_zh": None,
                }
            ]
        },
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING):
        result = parse_chunk_response(raw, chunk, "phrase", False)
    assert result[0].tokens[0].en == text
    assert "短语 en" in caplog.text


def test_phrase_mode_accepts_accented_word():
    text = "café"
    chunk = [
        LineInput(
            id=0,
            text=text,
            tokens=tokenize_line(text),
            phrases=(PhraseInput(0, text, 0, len(text), 0, 1),),
        )
    ]
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": text,
                            "zh": "咖啡馆",
                            "pos": "名词",
                            "senses": [{"zh": "咖啡馆", "conf": 90}],
                        }
                    ],
                    "sentence_zh": None,
                }
            ]
        },
        ensure_ascii=False,
    )
    result = parse_chunk_response(raw, chunk, "phrase", False)
    assert result[0].tokens[0].en == text


@pytest.mark.parametrize(
    ("line_text", "phrase_en"),
    [
        ("café", "café"),
        ("café", "café"),
    ],
)
def test_phrase_mode_accepts_equivalent_unicode_normalization(line_text, phrase_en):
    chunk = [
        LineInput(
            id=0,
            text=line_text,
            tokens=tokenize_line(line_text),
            phrases=(PhraseInput(0, line_text, 0, len(line_text), 0, 1),),
        )
    ]
    raw = json.dumps(
        {
            "lines": [
                {
                    "id": 0,
                    "phrases": [
                        {
                            "i": 0,
                            "en": phrase_en,
                            "zh": "咖啡馆",
                            "pos": "名词",
                            "senses": [{"zh": "咖啡馆", "conf": 90}],
                        }
                    ],
                    "sentence_zh": None,
                }
            ]
        },
        ensure_ascii=False,
    )
    result = parse_chunk_response(raw, chunk, "phrase", False)
    assert result[0].tokens[0].en == line_text


def test_empty_phrases_raise():
    chunk = [
        LineInput(
            id=0,
            text="look forward to",
            tokens=tokenize_line("look forward to"),
            phrases=(PhraseInput(0, "look forward to", 0, 15, 0, 3),),
        )
    ]
    raw = json.dumps({"lines": [{"id": 0, "phrases": [], "sentence_zh": None}]})
    with pytest.raises(LlmBadOutputError):
        parse_chunk_response(raw, chunk, "phrase", False)


def test_strip_code_fences():
    chunk = [make_line(0, "cat")]
    body = json.loads(word_response(0, [token(0, "cat")]))
    raw = "```json\n" + json.dumps(body, ensure_ascii=False) + "\n```"
    result = parse_chunk_response(raw, chunk, "word", False)
    assert result[0].tokens[0].zh == "cat-义"
