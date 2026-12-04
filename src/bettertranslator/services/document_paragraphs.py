"""Logical paragraph reconstruction rules over layout block lines.

The layout layer groups physical lines into candidate layout blocks.  This
module refines only ``paragraph`` blocks: lines are joined when they are close,
aligned and continue each other, and split when the vertical gap or the
first-line indent indicates a new paragraph.  Structural block types (title,
heading, list items, tables, figures, captions, formulas, headers, footers and
footnotes) deliberately stay intact so that a later stage cannot merge a title
into body text or a table row into a paragraph.

The functions are generic over any object exposing ``bbox`` and ``text`` so the
module stays independent from the IR model and can be tested in isolation.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from itertools import pairwise
from typing import Final, Protocol

BBox = tuple[float, float, float, float]

PARAGRAPH: Final = "paragraph"

# A gap wider than one line height is treated as a paragraph break.  Line gaps
# inside a paragraph are normally well below this; paragraph gaps are around or
# above one line height.
_MAX_GAP_RATIO = 1.0
# A line starting this much further right than the block's left edge is a
# first-line indent, i.e. the start of a new paragraph.
_MAX_INDENT_RATIO = 0.8
# Never split on sub-pixel / OCR jitter.
_MIN_THRESHOLD = 2.0
# A line whose top is this far above the previous line's bottom is an overlap
# (typically a column-clustering mistake), not a continuation.
_MAX_NEGATIVE_GAP_RATIO = 0.5

# A short right-side line sharing its row with the line on its left (a date,
# a date range, a location ...) is metadata of the same entry, not a column
# jump.  Such a pair stays together even though its boxes overlap vertically.
_SIDE_METADATA_MAX_CHARS = 40
_SIDE_METADATA_MAX_WIDTH_RATIO = 0.25

# Closing brackets/quotes may follow a sentence-final mark (e.g. ``done."``).
_TRAILING_WRAPPERS = "\"'”’」』】）)]}"
_TERMINAL_PUNCTUATION = frozenset(".!?。！？…")
# ASCII hyphen and common Unicode hyphens.  En/em dashes are not line-break
# hyphens and are therefore excluded.
_HYPHENS = frozenset(("-", chr(0x2010), chr(0x2011)))


class ParagraphLine(Protocol):
    """Minimal line interface needed by the reconstruction rules."""

    bbox: BBox
    text: str


def _box_height(box: BBox) -> float:
    return max(0.0, box[3] - box[1])


def _box_width(box: BBox) -> float:
    return max(0.0, box[2] - box[0])


def _line_height(lines: Sequence[ParagraphLine]) -> float:
    heights = [_box_height(line.bbox) for line in lines if _box_height(line.bbox) > 0.0]
    if not heights:
        return 1.0
    return max(1.0, float(statistics.median(heights)))


def _block_left(lines: Sequence[ParagraphLine]) -> float:
    return min(line.bbox[0] for line in lines)


def _strip_wrappers(text: str) -> str:
    stripped = text.rstrip()
    while stripped and stripped[-1] in _TRAILING_WRAPPERS:
        stripped = stripped[:-1].rstrip()
    return stripped


def is_sentence_terminal(text: str) -> bool:
    """Return ``True`` when text ends a sentence (ignoring closing wrappers)."""

    stripped = _strip_wrappers(text)
    return bool(stripped) and stripped[-1] in _TERMINAL_PUNCTUATION


def starts_lowercase(text: str) -> bool:
    """Return ``True`` when the first alphabetic character is lowercase."""

    for character in text.lstrip():
        if character.isalpha():
            return character.islower()
        if character.isdigit():
            return False
    return False


def _same_visual_row(previous: ParagraphLine, current: ParagraphLine) -> bool:
    overlap = min(previous.bbox[3], current.bbox[3]) - max(previous.bbox[1], current.bbox[1])
    if overlap <= 0.0:
        return False
    smaller = min(_box_height(previous.bbox), _box_height(current.bbox))
    return overlap > 0.5 * smaller if smaller > 0.0 else True


def _looks_like_side_metadata(line: ParagraphLine, page_width: float | None) -> bool:
    """Return ``True`` for a date/metadata-shaped right-side line.

    Digits are required: a short right-column prose line without them must
    keep the original split behavior even though it is narrow.
    """

    text = line.text.strip()
    if not any(character.isdigit() for character in text):
        return False
    if len(text) <= _SIDE_METADATA_MAX_CHARS:
        return True
    return (
        page_width is not None
        and page_width > 0.0
        and _box_width(line.bbox) <= _SIDE_METADATA_MAX_WIDTH_RATIO * page_width
    )


def _is_right_metadata_of(
    left: ParagraphLine,
    right: ParagraphLine,
    *,
    line_height: float,
    page_width: float | None,
) -> bool:
    if right.bbox[0] < left.bbox[0]:
        return False
    if not _same_visual_row(left, right):
        return False
    x_gap = right.bbox[0] - left.bbox[2]
    disjoint = right.bbox[0] >= left.bbox[2] - 0.5
    large_gap = x_gap > max(_MIN_THRESHOLD, line_height)
    if not (disjoint or large_gap):
        return False
    return _looks_like_side_metadata(right, page_width)


def _is_side_by_side_metadata(
    previous: ParagraphLine,
    current: ParagraphLine,
    *,
    line_height: float,
    page_width: float | None,
) -> bool:
    """Return ``True`` for ``institution <left>  date <right>`` on one row.

    A right-aligned date shares the visual row of the institution name on its
    left, so its top is *above* the previous line's bottom.  Treating that as
    a column jump would split one resume entry into two blocks.  Only
    date/metadata-shaped right-side lines qualify: right-column prose keeps
    the original split behavior.

    Both orientations are checked because a date whose top is a fraction of a
    point higher than the institution can be ordered first by geometry.
    """

    return _is_right_metadata_of(
        previous,
        current,
        line_height=line_height,
        page_width=page_width,
    ) or _is_right_metadata_of(
        current,
        previous,
        line_height=line_height,
        page_width=page_width,
    )


def _should_split(
    previous: ParagraphLine,
    current: ParagraphLine,
    *,
    block_left: float,
    line_height: float,
    page_width: float | None = None,
) -> bool:
    gap = current.bbox[1] - previous.bbox[3]
    if gap > max(_MIN_THRESHOLD, _MAX_GAP_RATIO * line_height):
        return True
    if _is_side_by_side_metadata(
        previous,
        current,
        line_height=line_height,
        page_width=page_width,
    ):
        return False
    if gap < -max(_MIN_THRESHOLD, _MAX_NEGATIVE_GAP_RATIO * line_height):
        return True

    indent = current.bbox[0] - block_left
    return indent > max(_MIN_THRESHOLD, _MAX_INDENT_RATIO * line_height)


def split_paragraph_lines[LineT: ParagraphLine](
    lines: Sequence[LineT],
    *,
    block_type: str = PARAGRAPH,
    page_width: float | None = None,
) -> list[list[LineT]]:
    """Split a layout block's lines into logical paragraph line groups.

    Only ``paragraph`` blocks are refined.  Every other block type returns a
    single group unchanged, preserving physical line boundaries.  The relative
    order of the input lines is always preserved.

    ``page_width`` enables the narrow-line signal for side-by-side metadata
    (right-aligned dates next to the institution name on their left).
    """

    items = list(lines)
    if not items:
        return []
    if block_type != PARAGRAPH or len(items) < 2:
        return [items]

    height = _line_height(items)
    left = _block_left(items)
    groups: list[list[LineT]] = [[items[0]]]
    for previous, current in pairwise(items):
        if _should_split(
            previous,
            current,
            block_left=left,
            line_height=height,
            page_width=page_width,
        ):
            groups.append([current])
        else:
            groups[-1].append(current)
    return groups


def join_logical_text(lines: Sequence[ParagraphLine]) -> str:
    """Join paragraph lines into one logical string.

    A line ending in a hyphen is dehyphenated when the next line starts with a
    lowercase letter (``docu-`` + ``ment`` -> ``document``); other hyphen
    endings are kept without an intervening space (``COVID-`` + ``19``).
    Otherwise lines are joined with a single space.
    """

    text = ""
    for line in lines:
        part = line.text.strip()
        if not part:
            continue
        if not text:
            text = part
            continue
        if text[-1] in _HYPHENS:
            first = part[0]
            if first.islower():
                text = text[:-1] + part
            elif first.isalnum():
                text = text + part
            else:
                text = text + " " + part
        else:
            text = text + " " + part
    return text


def block_text(lines: Sequence[ParagraphLine], *, block_type: str = PARAGRAPH) -> str:
    """Return the logical text for a block.

    Paragraphs are space-joined (with dehyphenation); structural blocks keep
    their physical line breaks so table rows and list layout remain visible.
    """

    if block_type == PARAGRAPH:
        return join_logical_text(lines)
    return "\n".join(line.text.strip() for line in lines)
