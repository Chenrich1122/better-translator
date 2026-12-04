"""Block-level translation units derived from the document IR.

Task 8 bridges :class:`~bettertranslator.services.document_ir.PageIR` logical
blocks to the existing phrase translation pipeline.  A translatable block is
turned into one or more :class:`TranslationUnit` values, the units are adapted
into synthetic :class:`~bettertranslator.models.PageLines` (one line per unit)
and the resulting glosses are mapped back to blocks.

The module deliberately adds no prompt, cache or provider behaviour: it only
reshapes data so ``TranslationService.translate_page(..., "phrase", True)`` can
be reused unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from ..models import LineGloss, PageLines, SourceLine, TokenGloss
from .document_ir import BBox, BlockIR, ElementType, PageIR
from .tokenizer import tokenize_line

# A unit stays comfortably below TranslationService.chunk_lines' 900-char
# per-line limit while keeping LLM chunks small and phrase-friendly.
MAX_UNIT_CHARS = 800

TRANSLATABLE_BLOCK_TYPES: frozenset[ElementType] = frozenset(
    {
        "title",
        "heading",
        "paragraph",
        "list_item",
        "caption",
        "table",
        "header",
        "footer",
        "footnote",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
# A sentence boundary is terminal punctuation (plus common closing wrappers)
# followed by whitespace.  The trailing whitespace stays with the sentence so
# slicing never drops it; each piece is stripped afterwards.
_SENTENCE_END_RE = re.compile(r"""[.!?。！？…]+["'”’»)\]】」』]*\s+""")


@dataclass(frozen=True)
class TranslationUnit:
    """One logical block translated as a single phrase-pipeline line."""

    unit_id: str
    block_id: str
    page: int
    kind: ElementType
    text: str
    bbox: BBox
    anchor_id: str | None
    source_line_ids: tuple[int, ...]


@dataclass(frozen=True)
class UnitPartTranslation:
    """The mapped gloss of one unit (one part of its originating block)."""

    unit_id: str
    block_id: str
    unit_index: int
    text: str
    tokens: tuple[TokenGloss, ...]
    sentence_zh: str | None


@dataclass(frozen=True)
class UnitTranslation:
    """A block translation combined from its unit parts, in unit order."""

    block_id: str
    page: int
    kind: ElementType
    anchor_id: str | None
    text: str
    tokens: tuple[TokenGloss, ...]
    sentence_zh: str | None
    parts: tuple[UnitPartTranslation, ...]
    unit_ids: tuple[str, ...]
    source_line_ids: tuple[int, ...]


@dataclass(frozen=True)
class GlossMappingResult:
    """Mapped block translations plus diagnostics for unmapped/rejected input."""

    translations: tuple[UnitTranslation, ...]
    unmapped_unit_ids: tuple[str, ...] = ()
    rejected_gloss_ids: tuple[int, ...] = ()

    @property
    def unmapped_count(self) -> int:
        return len(self.unmapped_unit_ids)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_gloss_ids)


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _sentence_segments(text: str) -> list[str]:
    segments: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        segment = text[start : match.end()].strip()
        if segment:
            segments.append(segment)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        segments.append(tail)
    return segments or [text]


def _split_at_words(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for word in text.split():
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                word[start : start + max_chars] for start in range(0, len(word), max_chars)
            )
            continue
        candidate = f"{current} {word}" if current else word
        if len(candidate) > max_chars:
            chunks.append(current)
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _split_text(text: str, max_chars: int = MAX_UNIT_CHARS) -> list[str]:
    """Split normalized text at sentence boundaries, then word boundaries."""

    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for segment in _sentence_segments(text):
        if len(segment) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_at_words(segment, max_chars))
            continue
        candidate = f"{current} {segment}" if current else segment
        if len(candidate) > max_chars:
            chunks.append(current)
            current = segment
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _blocks_in_reading_order(page_ir: PageIR) -> list[BlockIR]:
    by_id = {block.block_id: block for block in page_ir.blocks}
    ordered: list[BlockIR] = []
    seen: set[str] = set()
    for block_id in page_ir.reading_order:
        block = by_id.get(block_id)
        if block is not None and block_id not in seen:
            ordered.append(block)
            seen.add(block_id)
    # Never drop a block that the IR forgot to list; reading_order remains the
    # primary order and the fallback is stable.
    ordered.extend(
        block
        for block in sorted(page_ir.blocks, key=lambda item: (item.reading_order, item.block_id))
        if block.block_id not in seen
    )
    return ordered


def units_from_page_ir(page_ir: PageIR) -> tuple[TranslationUnit, ...]:
    """Build translation units from translatable, non-empty IR blocks.

    Blocks are visited in ``page_ir.reading_order``.  Formula (and other
    non-text) blocks are preserved in the IR but never translated.  Text is
    normalized to single spaces; units longer than :data:`MAX_UNIT_CHARS` are
    split at sentence boundaries first and word boundaries second, with
    ``block_id#part`` unit IDs and unchanged block/anchor/provenance fields.
    """

    units: list[TranslationUnit] = []
    for block in _blocks_in_reading_order(page_ir):
        if block.type not in TRANSLATABLE_BLOCK_TYPES:
            continue
        text = _normalize_whitespace(block.text)
        if not text:
            continue
        parts = _split_text(text, MAX_UNIT_CHARS)
        source_line_ids = tuple(block.source_line_ids)
        for index, part in enumerate(parts):
            unit_id = block.block_id if len(parts) == 1 else f"{block.block_id}#{index}"
            units.append(
                TranslationUnit(
                    unit_id=unit_id,
                    block_id=block.block_id,
                    page=block.page,
                    kind=block.type,
                    text=part,
                    bbox=block.bbox,
                    anchor_id=block.anchor_id,
                    source_line_ids=source_line_ids,
                )
            )
    return tuple(units)


def synthetic_page_lines(
    units: Sequence[TranslationUnit],
    page_ir: PageIR,
) -> PageLines:
    """Adapt units to the existing ``PageLines`` phrase-pipeline input.

    Each unit becomes one ``SourceLine`` whose integer ID is the unit index, so
    ``LineGloss.id`` can be mapped straight back to ``unit_id``.  Paragraphs
    stay unset because units are already logical; the page source is translated
    from IR ``native`` to the compatibility-layer ``text`` value.
    """

    source: Literal["text", "ocr", "mixed"]
    if page_ir.source == "native":
        source = "text"
    elif page_ir.source == "ocr":
        source = "ocr"
    else:
        source = "mixed"

    lines = [
        SourceLine(
            id=index,
            text=unit.text,
            tokens=tokenize_line(unit.text),
            bbox=unit.bbox,
            paragraph=None,
        )
        for index, unit in enumerate(units)
    ]
    return PageLines(
        page=page_ir.page,
        source=source,
        width=page_ir.width,
        height=page_ir.height,
        lines=lines,
    )


def _rebase_token(token: TokenGloss, base: int) -> TokenGloss:
    if token.start is None or token.end is None:
        return token
    return token.model_copy(update={"start": base + token.start, "end": base + token.end})


def _combine_sentences(parts: Sequence[UnitPartTranslation]) -> str | None:
    sentences = [part.sentence_zh for part in parts if part.sentence_zh]
    return " ".join(sentences) if sentences else None


def map_unit_glosses(
    units: Sequence[TranslationUnit],
    glosses: Iterable[LineGloss],
) -> GlossMappingResult:
    """Bind ``LineGloss.id`` (a unit index) back to blocks.

    Glosses for parts of the same block are combined in unit order.  Duplicate
    and out-of-range gloss IDs are rejected (the first occurrence wins) and
    reported; units without a gloss are reported as unmapped rather than
    silently dropped.  Token offsets are rebased onto the combined block text,
    so one block translation can be rendered as a whole.
    """

    unit_list = tuple(units)
    by_index: dict[int, LineGloss] = {}
    rejected: list[int] = []
    for item in glosses:
        index = item.id
        if index < 0 or index >= len(unit_list) or index in by_index:
            rejected.append(index)
            continue
        by_index[index] = item

    grouped: dict[str, list[tuple[int, TranslationUnit]]] = {}
    for index, unit in enumerate(unit_list):
        grouped.setdefault(unit.block_id, []).append((index, unit))

    translations: list[UnitTranslation] = []
    unmapped: list[str] = []
    for block_units in grouped.values():
        offsets: dict[int, int] = {}
        cursor = 0
        for unit_index, unit in block_units:
            offsets[unit_index] = cursor
            cursor += len(unit.text) + 1

        parts: list[UnitPartTranslation] = []
        tokens: list[TokenGloss] = []
        for unit_index, unit in block_units:
            gloss = by_index.get(unit_index)
            if gloss is None:
                unmapped.append(unit.unit_id)
                continue
            base = offsets[unit_index]
            part_tokens = tuple(_rebase_token(token, base) for token in gloss.tokens)
            parts.append(
                UnitPartTranslation(
                    unit_id=unit.unit_id,
                    block_id=unit.block_id,
                    unit_index=unit_index,
                    text=unit.text,
                    tokens=part_tokens,
                    sentence_zh=gloss.sentence_zh,
                )
            )
            tokens.extend(part_tokens)

        if not parts:
            continue
        first = block_units[0][1]
        translations.append(
            UnitTranslation(
                block_id=first.block_id,
                page=first.page,
                kind=first.kind,
                anchor_id=first.anchor_id,
                text=" ".join(unit.text for _, unit in block_units),
                tokens=tuple(tokens),
                sentence_zh=_combine_sentences(parts),
                parts=tuple(parts),
                unit_ids=tuple(unit.unit_id for _, unit in block_units),
                source_line_ids=first.source_line_ids,
            )
        )

    return GlossMappingResult(
        translations=tuple(translations),
        unmapped_unit_ids=tuple(unmapped),
        rejected_gloss_ids=tuple(rejected),
    )


__all__ = [
    "MAX_UNIT_CHARS",
    "TRANSLATABLE_BLOCK_TYPES",
    "GlossMappingResult",
    "TranslationUnit",
    "UnitPartTranslation",
    "UnitTranslation",
    "map_unit_glosses",
    "synthetic_page_lines",
    "units_from_page_ir",
]
