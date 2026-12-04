from __future__ import annotations

import itertools
import json
import logging
import re
from dataclasses import dataclass

from ..models import Granularity, LineGloss, Sense, TokenGloss
from .errors import LlmBadOutputError
from .phrase_types import PhraseInput
from .text_normalization import normalize_text

logger = logging.getLogger(__name__)

PROMPT_VERSION_WORD = "bt-llm-v2"
PROMPT_VERSION_PHRASE = "bt-llm-v3"
PROMPT_VERSION = PROMPT_VERSION_WORD
MAX_SENSES = 5
FALLBACK_TEXT = "—"

WORD_SYSTEM_PROMPT = (
    "You are BetterTranslator, an English-Chinese interlinear glossing engine for "
    "language learners.\n"
    "You receive a page excerpt and a subset of its lines. Gloss exactly the "
    "requested lines.\n"
    "Return ONLY a JSON object. No markdown fences, no commentary.\n"
    "\n"
    "Rules:\n"
    '1. Return each requested line with the same "id".\n'
    '2. WORD MODE: return exactly one gloss per provided token, in order, with "i" '
    "equal to its index.\n"
    '   Copy the token text into "en" exactly as provided. Never omit or add tokens.\n'
    "3. PHRASE MODE: split the line into meaningful phrases in reading order under "
    '"phrases",\n'
    '   each with "en" containing the original phrase text. The concatenated phrase '
    "text must equal the line.\n"
    '4. "pos" is a short label such as "n. 名词", "v. 动词", "adj. 形容词", "adv. 副词",\n'
    '   "prep. 介词", "det. 限定词", "conj. 连词", "pron. 代词"; in phrase mode use a phrase '
    "type.\n"
    '5. "zh" is the single best Chinese meaning of the token/phrase in this exact '
    "context.\n"
    '6. "senses" contains 1-5 genuinely distinct meanings, sorted by "conf" (0-100 '
    "integer) descending.\n"
    '   The FIRST sense is the contextual meaning and MUST equal "zh". Function words '
    "usually have 1-2 senses.\n"
    '7. "ipa" is the optional IPA transcription of a single English word; use null '
    "when unsure or for phrases.\n"
    '8. When "sentence_translation" is true, set "sentence_zh" to a fluent Chinese '
    "translation of the whole line;\n"
    "   otherwise set it to null.\n"
    "9. Never change token spelling.\n"
    "\n"
    "Word mode shape:\n"
    '{"lines":[{"id":0,"tokens":[{"i":0,"en":"The","zh":"这位","pos":"det. '
    '限定词","ipa":null,\n'
    '"senses":[{"zh":"这位","conf":91}]}],"sentence_zh":null}]}\n'
    "\n"
    "Phrase mode shape:\n"
    '{"lines":[{"id":0,"phrases":[{"en":"look forward '
    'to","zh":"期待","pos":"动词短语","ipa":null,\n'
    '"senses":[{"zh":"期待","conf":94}]}],"sentence_zh":null}]}'
)

# Word Mode keeps the historical prompt byte-identical.
SYSTEM_PROMPT = WORD_SYSTEM_PROMPT

PHRASE_SYSTEM_PROMPT = (
    "You are BetterTranslator, an English-Chinese interlinear glossing engine for "
    "language learners.\n"
    "You receive a page excerpt and a subset of its lines. Each line contains "
    'pre-segmented phrases under "phrases".\n'
    "Gloss exactly the requested lines. Return ONLY a JSON object. No markdown fences, "
    "no commentary.\n"
    "\n"
    "Rules:\n"
    '1. Return each requested line with the same "id".\n'
    '2. PHRASE MODE: return exactly one gloss per provided phrase under "phrases", '
    'with "i" equal to the provided phrase index.\n'
    "   Never merge, split, reorder, add or omit phrases. Copy each phrase text into "
    '"en" exactly as provided.\n'
    "   The backend phrase text and offsets are authoritative; do not adjust them.\n"
    '3. "pos" is a short phrase-type label such as "名词短语", "动词短语", "介词短语".\n'
    '4. "zh" is the single best Chinese meaning of the phrase in this exact context.\n'
    '5. "senses" contains 1-5 genuinely distinct meanings, sorted by "conf" (0-100 '
    "integer) descending.\n"
    '   The FIRST sense is the contextual meaning and MUST equal "zh". Function words '
    "usually have 1-2 senses.\n"
    '6. For a phrase with no independent meaning (for example "and", "of", "to"), you '
    'may return empty "zh", empty "pos" and an empty "senses" list.\n'
    '7. "ipa" is null for phrases.\n'
    '8. When "sentence_translation" is true, set "sentence_zh" to a fluent Chinese '
    "translation of the whole line;\n"
    "   otherwise set it to null.\n"
    "\n"
    "Phrase mode shape:\n"
    '{"lines":[{"id":0,"phrases":[{"i":0,"en":"look forward to","zh":"期待",'
    '"pos":"动词短语","ipa":null,\n'
    '"senses":[{"zh":"期待","conf":94}]}],"sentence_zh":null}]}'
)


@dataclass(frozen=True)
class LineInput:
    id: int
    text: str
    tokens: list[str]
    phrases: tuple[PhraseInput, ...] = ()


def build_chunk_context(
    lines: list[LineInput],
    start: int,
    end: int,
    max_chars: int = 1200,
) -> str:
    window = range(max(0, start - 2), min(len(lines), end + 2))
    pieces: list[str] = []
    if lines and 0 not in window:
        pieces.append(lines[0].text)
    for index in window:
        pieces.append(lines[index].text)
    return "\n".join(pieces)[:max_chars]


def build_user_prompt(
    chunk: list[LineInput],
    context: str,
    granularity: Granularity,
    sentence_translation: bool,
) -> str:
    lines = []
    for line in chunk:
        item: dict[str, object] = {"id": line.id, "text": line.text}
        if granularity == "word":
            item["tokens"] = line.tokens
        else:
            item["phrases"] = [
                {
                    "i": phrase.i,
                    "text": phrase.text,
                    "start": phrase.start,
                    "end": phrase.end,
                    "token_start": phrase.token_start,
                    "token_end": phrase.token_end,
                }
                for phrase in line.phrases
            ]
        lines.append(item)
    payload = {
        "granularity": granularity,
        "sentence_translation": sentence_translation,
        "page_context": context,
        "lines": lines,
    }
    return json.dumps(payload, ensure_ascii=False)


def strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmBadOutputError(f"{field} 必须为非空字符串")
    return value.strip()


def _parse_senses(raw_senses: object, context_zh: str | None) -> tuple[list[Sense], str | None]:
    if raw_senses is None:
        return [], context_zh
    if not isinstance(raw_senses, list):
        raise LlmBadOutputError("义项格式错误")
    if not raw_senses:
        return [], context_zh
    if len(raw_senses) > MAX_SENSES:
        raise LlmBadOutputError("义项超过 5 个")
    senses: list[Sense] = []
    for item in raw_senses:
        if not isinstance(item, dict):
            raise LlmBadOutputError("义项格式错误")
        zh = _require_text(item.get("zh"), "义项 zh")
        conf = item.get("conf")
        if isinstance(conf, bool) or not isinstance(conf, int):
            raise LlmBadOutputError("义项字段缺失或类型错误")
        if conf < 0 or conf > 100:
            raise LlmBadOutputError("义项置信度越界")
        senses.append(Sense(zh=zh, conf=conf))
    for previous, current in itertools.pairwise(senses):
        if previous.conf < current.conf:
            raise LlmBadOutputError("义项未按置信度降序")
    if context_zh is None:
        logger.warning("词元 zh 缺失或为空，使用首义项：%s", senses[0].zh)
        context_zh = senses[0].zh
    elif senses[0].zh != context_zh:
        logger.warning("首义项与语境义不一致：%s vs %s", senses[0].zh, context_zh)
        context_zh = senses[0].zh
    return senses, context_zh


def _optional_token_text(item: dict, key: str, field: str) -> str | None:
    """Return stripped text, or None when missing, null, or empty.

    Non-string, non-None values (list/int/bool) are still structural errors.
    """
    value = item.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise LlmBadOutputError(f"{field} 必须为字符串")
    return value.strip() or None


def _parse_token_gloss(item: object, en: str) -> TokenGloss:
    if not isinstance(item, dict):
        raise LlmBadOutputError("词元格式错误")
    zh = _optional_token_text(item, "zh", "词元 zh")
    pos = _optional_token_text(item, "pos", "词元 pos")
    senses, zh = _parse_senses(item.get("senses"), zh)
    if not senses:
        logger.warning("词元 %r 缺少义项，已置空", en)
    if zh is None:
        zh = FALLBACK_TEXT
        logger.warning("词元 %r 的 zh 缺失或为空，使用占位符 %r", en, FALLBACK_TEXT)
    if pos is None:
        pos = FALLBACK_TEXT
        logger.warning("词元 %r 的 pos 缺失或为空，使用占位符 %r", en, FALLBACK_TEXT)
    ipa_raw = item.get("ipa")
    if ipa_raw is None:
        ipa = None
    elif isinstance(ipa_raw, str):
        ipa = ipa_raw.strip() or None
    else:
        raise LlmBadOutputError("ipa 必须为字符串或 null")
    return TokenGloss(en=en, zh=zh, pos=pos, ipa=ipa, senses=senses)


def _parse_phrase_gloss(item: dict, phrase: PhraseInput) -> TokenGloss:
    raw_en = item.get("en")
    if isinstance(raw_en, str):
        if normalize_text(raw_en) != normalize_text(phrase.text):
            logger.warning("短语 en 与后端不一致：%r vs %r", raw_en, phrase.text)
    else:
        logger.warning("短语 en 缺失或类型错误：%r", raw_en)
    if phrase.gloss_optional:
        return TokenGloss(
            en=phrase.text,
            zh="",
            pos="",
            ipa=None,
            senses=[],
            start=phrase.start,
            end=phrase.end,
            gloss_optional=True,
        )
    token = _parse_token_gloss(item, phrase.text)
    return token.model_copy(
        update={"start": phrase.start, "end": phrase.end, "gloss_optional": False}
    )


def _parse_sentence(item: dict, enabled: bool) -> str | None:
    if not enabled:
        return None
    return _require_text(item.get("sentence_zh"), "行译 sentence_zh")


def parse_chunk_response(
    raw: str,
    chunk: list[LineInput],
    granularity: Granularity,
    sentence_translation: bool,
) -> list[LineGloss]:
    try:
        data = json.loads(strip_fences(raw))
    except json.JSONDecodeError as exc:
        raise LlmBadOutputError("模型输出不是合法 JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("lines"), list):
        raise LlmBadOutputError("返回 JSON 缺少 lines 数组")
    by_id: dict[int, dict] = {}
    for item in data["lines"]:
        if not isinstance(item, dict):
            continue
        line_id = item.get("id")
        if not isinstance(line_id, int) or isinstance(line_id, bool):
            logger.warning("忽略非法行 id：%r", line_id)
            continue
        if line_id in by_id:
            raise LlmBadOutputError(f"重复行 id：{line_id}")
        by_id[line_id] = item
    requested = {line.id for line in chunk}
    extra = set(by_id) - requested
    if extra:
        logger.warning("忽略额外行：%s", sorted(extra))
    results: list[LineGloss] = []
    for line in chunk:
        item = by_id.get(line.id)
        if item is None:
            raise LlmBadOutputError(f"缺少行 {line.id} 的翻译")
        sentence = _parse_sentence(item, sentence_translation)
        if granularity == "word":
            token_items = item.get("tokens")
            if not isinstance(token_items, list):
                raise LlmBadOutputError(f"行 {line.id} 缺少 tokens")
            by_index: dict[int, dict] = {}
            for token in token_items:
                if not isinstance(token, dict):
                    raise LlmBadOutputError(f"行 {line.id} 词元格式错误")
                index = token.get("i")
                if isinstance(index, bool) or not isinstance(index, int):
                    continue
                if index in by_index:
                    raise LlmBadOutputError(f"行 {line.id} 重复词元索引")
                by_index[index] = token
            extra_indexes = set(by_index) - set(range(len(line.tokens)))
            if extra_indexes:
                logger.warning("行 %s 忽略额外词元：%s", line.id, sorted(extra_indexes))
            glosses: list[TokenGloss] = []
            for index, en in enumerate(line.tokens):
                token = by_index.get(index)
                if token is None:
                    logger.warning("行 %s 缺失词元 %s，已填占位", line.id, index)
                    glosses.append(TokenGloss(en=en, zh="…", pos="—", senses=[]))
                else:
                    glosses.append(_parse_token_gloss(token, en))
            results.append(LineGloss(id=line.id, tokens=glosses, sentence_zh=sentence))
        else:
            phrase_items = item.get("phrases")
            if not isinstance(phrase_items, list):
                raise LlmBadOutputError(f"行 {line.id} 缺少短语")
            phrases_by_index: dict[int, dict] = {}
            for phrase_item in phrase_items:
                if not isinstance(phrase_item, dict):
                    raise LlmBadOutputError("短语格式错误")
                index = phrase_item.get("i")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise LlmBadOutputError(f"行 {line.id} 短语索引非法")
                if index in phrases_by_index:
                    raise LlmBadOutputError(f"行 {line.id} 重复短语索引")
                if index < 0 or index >= len(line.phrases):
                    raise LlmBadOutputError(f"行 {line.id} 短语索引越界")
                phrases_by_index[index] = phrase_item
            if set(phrases_by_index) != set(range(len(line.phrases))):
                raise LlmBadOutputError(f"行 {line.id} 短语索引不完整")
            tokens = [
                _parse_phrase_gloss(phrases_by_index[index], phrase)
                for index, phrase in enumerate(line.phrases)
            ]
            results.append(LineGloss(id=line.id, tokens=tokens, sentence_zh=sentence))
    return results
