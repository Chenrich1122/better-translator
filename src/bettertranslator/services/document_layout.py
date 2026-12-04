"""Rule-based page layout detection for the PageLines compatibility layer.

The detector has two responsibilities:

* build deterministic paragraph-level line groups from ``PageLines`` metadata
  or from geometry (x-overlap + vertical gap), and
* classify those groups into layout block types using only bounding boxes and
  text (OCR provides no font metadata).

Reading order is delegated to :mod:`bettertranslator.services.reading_order`.
This module is intentionally standalone: it does not touch ``PageService``,
the API or the frontend.
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

from ..models import PageLines, SourceLine

BBox = tuple[float, float, float, float]

LayoutBlockType = Literal[
    "title",
    "heading",
    "paragraph",
    "list_item",
    "table",
    "figure",
    "caption",
    "formula",
    "header",
    "footer",
    "footnote",
    "unknown",
]

LAYOUT_VERSION = "1"

# Page-zone thresholds (fractions of page height, top-left origin).
_HEADER_ZONE = 0.06
_HEADER_ZONE_BOTTOM = 0.12
_FOOTER_ZONE = 0.92
_FOOTNOTE_ZONE = 0.75
_CENTRAL_TOP = 0.08
_CENTRAL_BOTTOM = 0.88

# Inside one metadata bucket, a vertical gap wider than this starts a new
# logical block.  Same visual-row lines (right-aligned dates) have negative or
# zero gaps and therefore stay together.
_MIN_GROUP_GAP = 2.0
_GROUP_GAP_RATIO = 1.0

# A short all-caps line is a section heading (``EDUCATION``, ``INTERN
# EXPERIENCE`` ...); it is split into its own group with breaks on both sides.
_MAX_HEADING_CHARS = 40
_MIN_HEADING_LETTERS = 2
# Common single-word headings.  Other standalone all-caps lines must be
# multi-word, which keeps entry names such as ``NUS`` with their degree.
_SECTION_HEADING_KEYWORDS = frozenset(
    {
        "ACTIVITIES",
        "AWARDS",
        "CERTIFICATIONS",
        "EDUCATION",
        "EMPLOYMENT",
        "EXPERIENCE",
        "HIGHLIGHTS",
        "HONORS",
        "INTERESTS",
        "LANGUAGES",
        "OBJECTIVE",
        "PROFILE",
        "PROJECTS",
        "PUBLICATIONS",
        "REFERENCES",
        "SKILLS",
        "SUMMARY",
        "TECHNICAL",
        "VOLUNTEER",
        "VOLUNTEERING",
    }
)

_BULLET_RE = re.compile(
    r"^(?:"
    r"[•●○◦▪▫◆◇■□‣·∙]\s*"
    r"|[-*]\s+"  # ASCII hyphen stays spaced: "-word" is a continuation.
    r"|[–—−]\s*"  # noqa: RUF001  # en/em dash or minus may touch the text.
    r"|\d{1,3}[.)]\s+"
    r"|[a-zA-Z][.)]\s+"
    r"|\(\d{1,3}\)\s+"
    r"|[ivxlcdmIVXLCDM]{1,5}[.)]\s+"
    r")\S"
)
_CAPTION_RE = re.compile(
    r"^(?:fig(?:ure)?|table|chart|diagram|exhibit|plate|图|表|図)"
    r"\s*\.?\s*(?:\d+|[ivxlcdmIVXLCDM]+)\b",
    re.IGNORECASE,
)
_FOOTNOTE_RE = re.compile(r"^(?:\d{1,3}|[*†‡§¶])\s+\S")
_CELL_SPLIT_RE = re.compile(r"\t+|\s{2,}|\s*\|\s*")
_MATH_CHARS = set("=+-−×÷*/^_∑∫√π∞≈≠≤≥±∂∆∇∈∉⊂⊃∪∩→←↔<>|()[]{}")  # noqa: RUF001


@dataclass(frozen=True, slots=True)
class LayoutBlock:
    """One layout region produced from one or more physical text lines."""

    id: str
    type: LayoutBlockType
    bbox: BBox
    line_ids: tuple[int, ...]
    text: str
    reading_order: int
    confidence: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PageLayout:
    """Deterministic layout result for a single page."""

    page: int
    width: float
    height: float
    blocks: tuple[LayoutBlock, ...]
    order: tuple[str, ...]
    version: str = LAYOUT_VERSION


@dataclass(frozen=True, slots=True)
class _LineItem:
    line: SourceLine
    bbox: BBox


@dataclass(frozen=True, slots=True)
class _LineGroup:
    items: tuple[_LineItem, ...]
    bbox: BBox


@dataclass(frozen=True, slots=True)
class _Candidate:
    group: _LineGroup
    block: LayoutBlock


@dataclass(frozen=True, slots=True)
class _TableSignal:
    rows: int
    reason: str


def _finite(value: float) -> bool:
    return math.isfinite(value)


def _normalize_bbox(raw: tuple[float, float, float, float]) -> BBox:
    x0, y0, x1, y1 = (float(value) for value in raw)
    if not _finite(x0):
        x0 = 0.0
    if not _finite(y0):
        y0 = 0.0
    if not _finite(x1):
        x1 = x0
    if not _finite(y1):
        y1 = y0
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _union_bbox(boxes: list[BBox] | tuple[BBox, ...]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _box_height(box: BBox) -> float:
    return max(0.0, box[3] - box[1])


def _x_overlap(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _x_overlap_ratio(a: BBox, b: BBox) -> float:
    overlap = _x_overlap(a, b)
    if overlap <= 0.0:
        return 0.0
    smaller = min(max(0.0, a[2] - a[0]), max(0.0, b[2] - b[0]))
    if smaller <= 0.0:
        return 1.0
    return overlap / smaller


def _item_key(item: _LineItem) -> tuple[float, float, int, str]:
    return (
        round(item.bbox[1], 3),
        round(item.bbox[0], 3),
        item.line.id,
        item.line.text,
    )


def _group_key(group: _LineGroup) -> tuple[float, float, int, str]:
    first = group.items[0].line
    return (round(group.bbox[1], 3), round(group.bbox[0], 3), first.id, first.text)


def _median_line_height(items: tuple[_LineItem, ...] | list[_LineItem]) -> float:
    heights = [_box_height(item.bbox) for item in items if _box_height(item.bbox) > 0.0]
    if not heights:
        return 1.0
    return max(1.0, float(statistics.median(heights)))


def _group_median_height(group: _LineGroup) -> float:
    heights = [_box_height(item.bbox) for item in group.items if _box_height(item.bbox) > 0.0]
    if not heights:
        return 1.0
    return max(1.0, float(statistics.median(heights)))


def _compatible_height(group: _LineGroup, item: _LineItem) -> bool:
    group_height = _group_median_height(group)
    line_height = _box_height(item.bbox)
    if line_height <= 0.0 or group_height <= 0.0:
        return True
    larger = max(line_height, group_height)
    return abs(line_height - group_height) <= max(2.0, 0.35 * larger)


class _Cluster:
    """Mutable accumulator used only while clustering fallback lines."""

    __slots__ = ("bbox", "items", "last_bbox", "median_height")

    def __init__(self, item: _LineItem) -> None:
        self.items: list[_LineItem] = [item]
        self.bbox = item.bbox
        self.last_bbox = item.bbox
        self.median_height = max(1.0, _box_height(item.bbox))

    def append(self, item: _LineItem) -> None:
        self.items.append(item)
        self.bbox = _union_bbox((self.bbox, item.bbox))
        self.last_bbox = item.bbox
        heights = [_box_height(entry.bbox) for entry in self.items if _box_height(entry.bbox) > 0]
        self.median_height = max(1.0, float(statistics.median(heights))) if heights else 1.0

    def as_group(self) -> _LineGroup:
        return _LineGroup(items=tuple(self.items), bbox=self.bbox)


def _cluster_items(items: list[_LineItem], unit: float) -> list[_LineGroup]:
    if not items:
        return []
    max_gap = max(2.0, 1.6 * unit)
    clusters: list[_Cluster] = []
    for item in items:
        height = max(1.0, _box_height(item.bbox))
        best: tuple[float, int, _Cluster] | None = None
        for index, cluster in enumerate(clusters):
            gap = item.bbox[1] - cluster.last_bbox[3]
            limit = max(max_gap, 1.6 * max(unit, cluster.median_height))
            if gap < -0.5 * min(unit, height) or gap > limit:
                continue
            if not _compatible_height(cluster.as_group(), item):
                continue
            if _x_overlap_ratio(item.bbox, cluster.bbox) < 0.5:
                continue
            score = (max(gap, 0.0), index, cluster)
            if best is None or score[:2] < best[:2]:
                best = score
        if best is None:
            clusters.append(_Cluster(item))
        else:
            best[2].append(item)
    return [cluster.as_group() for cluster in clusters]


def _build_line_groups(lines: list[SourceLine]) -> list[_LineGroup]:
    """Group physical lines into paragraph candidates without losing any line.

    When paragraph metadata is present it is authoritative; lines without it
    are clustered by x-overlap and vertical gap.  Group and line order are
    geometric so that the result does not depend on input order.
    """

    items = [_LineItem(line=line, bbox=_normalize_bbox(line.bbox)) for line in lines]
    if not items:
        return []
    unit = _median_line_height(items)
    ordered = sorted(items, key=_item_key)
    groups: list[_LineGroup] = []

    metadata = [item for item in ordered if item.line.paragraph is not None]
    loose = [item for item in ordered if item.line.paragraph is None]

    if metadata:
        buckets: dict[int, list[_LineItem]] = {}
        for item in metadata:
            assert item.line.paragraph is not None
            buckets.setdefault(item.line.paragraph, []).append(item)
        for paragraph in sorted(
            buckets,
            key=lambda key: (
                round(min(item.bbox[1] for item in buckets[key]), 3),
                round(min(item.bbox[0] for item in buckets[key]), 3),
                key,
            ),
        ):
            bucket = sorted(buckets[paragraph], key=_item_key)
            groups.append(
                _LineGroup(
                    items=tuple(bucket),
                    bbox=_union_bbox([item.bbox for item in bucket]),
                )
            )
    if loose:
        groups.extend(_cluster_items(loose, unit))

    groups.sort(key=_group_key)
    return groups


def _line_group_from_items(items: list[_LineItem]) -> _LineGroup:
    return _LineGroup(
        items=tuple(items),
        bbox=_union_bbox([item.bbox for item in items]),
    )


def _starts_list_item(text: str) -> bool:
    return _BULLET_RE.match(text.lstrip()) is not None


def _share_visual_row(first: _LineItem, second: _LineItem) -> bool:
    """Return ``True`` when both lines occupy the same visual row.

    Right-aligned dates share the row of the institution name on their left.
    Section headings are standalone lines, so this signals a table cell
    instead of a heading.
    """

    overlap = min(first.bbox[3], second.bbox[3]) - max(first.bbox[1], second.bbox[1])
    if overlap <= 0.0:
        return False
    smaller = min(_box_height(first.bbox), _box_height(second.bbox))
    return overlap > 0.5 * smaller if smaller > 0.0 else True


def _is_section_heading(item: _LineItem, items: tuple[_LineItem, ...]) -> bool:
    """Return ``True`` for a short standalone all-caps section heading.

    A heading needs at least two cased uppercase letters (CJK body text has no
    case and is therefore not a heading), no digits, must not start with a list
    marker, must not be a multi-cell table row, and must not share its visual
    row with another line (that would make it a table cell such as ``NYC``).
    Single-word headings must be one of ``_SECTION_HEADING_KEYWORDS``, so a
    standalone ``NUS`` stays with its degree entry while ``EDUCATION`` splits.
    """

    text = item.line.text.strip()
    if not text or len(text) > _MAX_HEADING_CHARS:
        return False
    if _starts_list_item(text):
        return False
    if not text.isupper():
        return False
    if any(character.isdigit() for character in text):
        return False
    if sum(character.isalpha() for character in text) < _MIN_HEADING_LETTERS:
        return False
    cells = [cell for cell in _CELL_SPLIT_RE.split(text) if cell.strip()]
    if len(cells) >= 2:
        return False
    words = re.findall(r"[A-Z]+", text)
    if len(text.split()) < 2 and not any(word in _SECTION_HEADING_KEYWORDS for word in words):
        return False
    return not any(other is not item and _share_visual_row(item, other) for other in items)


def _split_by_vertical_gap(group: _LineGroup, *, page_width: float) -> list[_LineGroup]:
    """Split a paragraph bucket where the vertical gap starts a new entry.

    Lines are ordered top-to-bottom (left-to-right within one row).  A line
    whose top is more than ``max(2.0, median_line_height)`` below the previous
    line's bottom starts a new group; same-row lines and normal paragraph line
    spacing stay together.

    A strong multi-cell table (``multi_cell_rows`` signal) is never gap-split:
    its row gaps can exceed one line height without making it less of a table.
    The weaker x-cluster signal still lets a misdetected resume entry shrink
    first, which is what the table guard needs.
    """

    signal = _table_signature(group, page_width)
    if signal is not None and signal.reason.startswith("multi_cell_rows"):
        return [group]

    items = sorted(group.items, key=_item_key)
    if len(items) < 2:
        return [group] if items else []
    threshold = max(_MIN_GROUP_GAP, _GROUP_GAP_RATIO * _median_line_height(items))
    segments: list[list[_LineItem]] = [[items[0]]]
    previous_bottom = items[0].bbox[3]
    for item in items[1:]:
        if item.bbox[1] - previous_bottom > threshold:
            segments.append([item])
        else:
            segments[-1].append(item)
        previous_bottom = item.bbox[3]
    return [_line_group_from_items(segment) for segment in segments]


def _split_section_headings(group: _LineGroup) -> list[_LineGroup]:
    """Split section-heading lines into standalone groups, breaking both sides."""

    items = group.items
    if not any(_is_section_heading(item, items) for item in items):
        return [group]
    result: list[_LineGroup] = []
    segment: list[_LineItem] = []
    for item in items:
        if _is_section_heading(item, items):
            if segment:
                result.append(_line_group_from_items(segment))
                segment = []
            result.append(_line_group_from_items([item]))
        else:
            segment.append(item)
    if segment:
        result.append(_line_group_from_items(segment))
    return result


def _split_list_item_groups(
    groups: list[_LineGroup],
    *,
    page_width: float,
) -> list[_LineGroup]:
    """Split a group when a later line starts a new list item.

    Paragraph metadata from PyMuPDF, or paragraph assignment in the OCR path,
    can put adjacent list entries into one paragraph.  Inside each group, a
    line after the first whose leading text matches ``_BULLET_RE`` starts a new
    group; continuation lines without a marker stay with their item.  Input
    groups are not mutated, and the resulting groups keep line order and a
    bbox recomputed from their own lines.

    Groups already recognized as tables are left intact: native table rows
    normally share one paragraph, and marker-prefixed first cells must not
    split a table before ``_classify`` evaluates the same signal.
    """

    result: list[_LineGroup] = []
    for group in groups:
        if _table_signature(group, page_width) is not None:
            result.append(group)
            continue
        segment: list[_LineItem] = []
        for item in group.items:
            if segment and _starts_list_item(item.line.text):
                result.append(_line_group_from_items(segment))
                segment = []
            segment.append(item)
        if segment:
            result.append(_line_group_from_items(segment))
    return result


def _split_line_groups(
    groups: list[_LineGroup],
    *,
    page_width: float,
) -> list[_LineGroup]:
    """Reconstruct logical entry blocks inside every paragraph bucket.

    Gap and heading splits run before the table guard so a misdetected table
    (a right-aligned date next to left text) is shrunk first.  The list-marker
    split then sees the smaller groups and keeps genuine table rows intact.
    """

    result: list[_LineGroup] = []
    for group in groups:
        for gap_group in _split_by_vertical_gap(group, page_width=page_width):
            for heading_group in _split_section_headings(gap_group):
                result.extend(_split_list_item_groups([heading_group], page_width=page_width))
    return result


def _make_block(page: int, group: _LineGroup, index: int) -> LayoutBlock:
    line_ids = tuple(item.line.id for item in group.items)
    key = f"{page}\x1f{index}\x1f{','.join(str(line_id) for line_id in line_ids)}\x1f{group.bbox!r}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return LayoutBlock(
        id=f"p{page}.lb{index}.{digest}",
        type="paragraph",
        bbox=group.bbox,
        line_ids=line_ids,
        text="\n".join(item.line.text for item in group.items),
        reading_order=index,
        confidence=0.5,
        reasons=("line_group",),
    )


def _group_text(group: _LineGroup) -> str:
    parts = [" ".join(item.line.text.split()) for item in group.items]
    return " ".join(part for part in parts if part).strip()


def _body_line_height(items: list[_LineItem], page_height: float) -> float:
    central: list[float] = []
    for item in items:
        height = _box_height(item.bbox)
        if height <= 0.0:
            continue
        center = (item.bbox[1] + item.bbox[3]) / 2.0
        if _CENTRAL_TOP * page_height <= center <= _CENTRAL_BOTTOM * page_height:
            central.append(height)
    pool = central or [_box_height(item.bbox) for item in items if _box_height(item.bbox) > 0.0]
    if not pool:
        return 1.0
    return max(1.0, float(statistics.median(pool)))


def _zone_type(
    candidate: _Candidate,
    candidates: list[_Candidate],
    *,
    page_height: float,
    body_height: float,
) -> LayoutBlockType | None:
    """Header/footer/footnote classification, which is purely page-relative."""

    group = candidate.group
    bbox = group.bbox
    text = _group_text(group)
    text_len = len(text)
    line_count = len(group.items)
    ratio = _group_median_height(group) / body_height
    upper = bbox[1]
    lower = bbox[3]

    has_below = any(
        other is not candidate and other.group.bbox[1] >= lower - 0.5 for other in candidates
    )
    has_above = any(
        other is not candidate and other.group.bbox[3] <= upper + 0.5 for other in candidates
    )
    marker = bool(_FOOTNOTE_RE.match(text))

    footer_zone = upper >= _FOOTER_ZONE * page_height
    footnote_zone = upper >= _FOOTNOTE_ZONE * page_height
    header_zone = upper <= _HEADER_ZONE * page_height and lower <= _HEADER_ZONE_BOTTOM * page_height

    if (
        footer_zone
        and has_above
        and text_len <= 60
        and line_count <= 2
        and ratio <= 1.2
        and not marker
    ):
        return "footer"
    if (
        footnote_zone
        and has_above
        and text_len <= 500
        and line_count <= 5
        and (marker or ratio <= 0.9)
    ):
        return "footnote"
    if footer_zone and has_above and text_len <= 100 and line_count <= 3 and ratio <= 1.2:
        return "footer"
    if header_zone and has_below and text_len <= 120 and line_count <= 2 and ratio <= 1.2:
        return "header"
    return None


def _is_sentence_final(text: str) -> bool:
    return text.endswith((".", "。", "．"))  # noqa: RUF001


def _is_centered(bbox: BBox, page_width: float) -> bool:
    center = (bbox[0] + bbox[2]) / 2.0
    return abs(center - page_width / 2.0) <= 0.08 * page_width


def _table_signature(group: _LineGroup, page_width: float) -> _TableSignal | None:
    """Detect a table from multi-cell rows or x-clustered short cells.

    PageLines has no word/cell boxes.  Two deterministic signals remain:
    rows split by tabs, pipes or runs of spaces, and groups whose short lines
    start at several x positions across several y bands (cell-style OCR).
    """

    if len(group.items) < 2:
        return None
    cell_counts: list[int] = []
    cell_lengths: list[int] = []
    for item in group.items:
        raw = item.line.text.strip()
        if not raw:
            continue
        cells = [cell.strip() for cell in _CELL_SPLIT_RE.split(raw) if cell.strip()]
        cell_counts.append(len(cells))
        cell_lengths.extend(len(cell) for cell in cells)
    if len(cell_counts) < 2:
        return None
    multi_cell_rows = sum(1 for count in cell_counts if count >= 2)
    if multi_cell_rows >= 2 and multi_cell_rows >= 0.6 * len(cell_counts):
        typical = float(statistics.median([count for count in cell_counts if count >= 2]))
        average_cell = float(statistics.fmean(cell_lengths)) if cell_lengths else 0.0
        if typical >= 2 and average_cell <= 30.0:
            return _TableSignal(
                rows=multi_cell_rows,
                reason=f"multi_cell_rows={multi_cell_rows}",
            )

    texts = [item.line.text.strip() for item in group.items if item.line.text.strip()]
    if len(texts) < 4:
        return None
    lengths = [len(" ".join(text.split())) for text in texts]
    if statistics.fmean(lengths) > 30.0 or max(lengths) > 50:
        return None
    tolerance = max(4.0, 0.02 * max(page_width, 1.0))
    starts = sorted(item.bbox[0] for item in group.items)
    x_clusters = 1
    for previous, current in pairwise(starts):
        if current - previous >= tolerance:
            x_clusters += 1
    y_bands = len({round(item.bbox[1] / tolerance) for item in group.items})
    if x_clusters < 2 or y_bands < 2:
        return None
    return _TableSignal(rows=y_bands, reason=f"x_clusters={x_clusters}")


def _looks_formula(text: str, ratio: float, line_count: int) -> bool:
    if ratio > 1.3 or line_count > 3:
        return False
    compact = "".join(text.split())
    if not compact or len(compact) > 100:
        return False
    alpha = sum(character.isalpha() for character in compact)
    if alpha / len(compact) > 0.55:
        return False
    math_count = sum(character in _MATH_CHARS for character in compact)
    return "=" in compact or math_count / len(compact) >= 0.25


def _classify(
    candidates: list[_Candidate],
    *,
    page_width: float,
    page_height: float,
    body_height: float,
) -> list[LayoutBlock]:
    zones = [
        _zone_type(
            candidate,
            candidates,
            page_height=page_height,
            body_height=body_height,
        )
        for candidate in candidates
    ]

    blocks: list[LayoutBlock] = []
    first_content_seen = False
    for candidate, zone in zip(candidates, zones, strict=True):
        group = candidate.group
        bbox = group.bbox
        text = _group_text(group)
        text_len = len(text)
        line_count = len(group.items)
        ratio = _group_median_height(group) / body_height
        height_reason = f"line_height_ratio={ratio:.2f}"
        centered = _is_centered(bbox, page_width)

        if zone is not None:
            confidence = 0.8 if zone in ("header", "footer") else 0.72
            reasons: tuple[str, ...] = ("rule_based", height_reason)
            if zone == "header":
                reasons += ("top_zone", "short_text")
            elif zone == "footer":
                reasons += ("bottom_zone", "short_text")
            else:
                reasons += ("bottom_zone", "small_or_marked_text")
            blocks.append(
                replace(
                    candidate.block,
                    type=zone,
                    confidence=confidence,
                    reasons=reasons,
                )
            )
            continue

        is_first_content = not first_content_seen
        first_content_seen = True
        sentence_final = _is_sentence_final(text)
        caption = bool(_CAPTION_RE.match(text))
        table = _table_signature(group, page_width)
        bullet = bool(_BULLET_RE.match(text))

        if (
            is_first_content
            and ratio >= 1.25
            and text_len <= 200
            and line_count <= 3
            and not sentence_final
        ):
            blocks.append(
                replace(
                    candidate.block,
                    type="title",
                    confidence=0.8 if ratio >= 1.5 else 0.7,
                    reasons=("rule_based", "first_content_block", height_reason, "short_text"),
                )
            )
        elif caption and ratio <= 1.2 and text_len <= 200 and line_count <= 3:
            blocks.append(
                replace(
                    candidate.block,
                    type="caption",
                    confidence=0.78,
                    reasons=("rule_based", "caption_label", height_reason),
                )
            )
        elif table is not None:
            blocks.append(
                replace(
                    candidate.block,
                    type="table",
                    confidence=min(0.85, 0.55 + 0.05 * table.rows),
                    reasons=("rule_based", table.reason, height_reason),
                )
            )
        elif _looks_formula(text, ratio, line_count):
            blocks.append(
                replace(
                    candidate.block,
                    type="formula",
                    confidence=0.55,
                    reasons=("rule_based", "math_density", height_reason),
                )
            )
        elif ratio >= 1.12 and text_len <= 120 and line_count <= 2 and not sentence_final:
            blocks.append(
                replace(
                    candidate.block,
                    type="heading",
                    confidence=0.75 if ratio >= 1.25 else 0.62,
                    reasons=("rule_based", "large_short_text", height_reason),
                )
            )
        elif bullet and ratio <= 1.2 and text_len <= 400:
            blocks.append(
                replace(
                    candidate.block,
                    type="list_item",
                    confidence=0.8,
                    reasons=("rule_based", "bullet_prefix", height_reason),
                )
            )
        elif not text:
            blocks.append(
                replace(
                    candidate.block,
                    type="unknown",
                    confidence=0.3,
                    reasons=("rule_based", "empty_text"),
                )
            )
        else:
            paragraph_reasons: tuple[str, ...] = ("rule_based", "default_paragraph")
            if centered:
                paragraph_reasons += ("centered",)
            blocks.append(
                replace(
                    candidate.block,
                    type="paragraph",
                    confidence=0.5,
                    reasons=paragraph_reasons,
                )
            )

    return _mark_figures_adjacent_to_captions(
        blocks,
        candidates,
        page_width=page_width,
        page_height=page_height,
        body_height=body_height,
    )


def _mark_figures_adjacent_to_captions(
    blocks: list[LayoutBlock],
    candidates: list[_Candidate],
    *,
    page_width: float,
    page_height: float,
    body_height: float,
) -> list[LayoutBlock]:
    """Promote a short text label adjacent to a caption to ``figure``.

    Without image blocks in ``PageLines`` a figure has no geometry of its own;
    this conservative adjacency rule is the only available signal.
    """

    by_id = {candidate.block.id: candidate for candidate in candidates}
    max_gap = max(2.5 * body_height, 0.05 * page_height)
    result = list(blocks)
    for index, caption in enumerate(blocks):
        if caption.type != "caption":
            continue
        for neighbour_index in (index - 1, index + 1):
            if neighbour_index < 0 or neighbour_index >= len(blocks):
                continue
            neighbour = blocks[neighbour_index]
            if neighbour.type not in ("paragraph", "unknown"):
                continue
            candidate = by_id.get(neighbour.id)
            if candidate is None:
                continue
            if neighbour_index < index:
                gap = caption.bbox[1] - neighbour.bbox[3]
            else:
                gap = neighbour.bbox[1] - caption.bbox[3]
            if gap < -0.5 or gap > max_gap:
                continue
            if _x_overlap_ratio(neighbour.bbox, caption.bbox) < 0.2:
                continue
            text = _group_text(candidate.group)
            ratio = _group_median_height(candidate.group) / body_height
            if len(text) > 80 or len(candidate.group.items) > 3 or ratio > 1.2:
                continue
            if not _is_centered(neighbour.bbox, page_width) and len(text) > 40:
                continue
            result[neighbour_index] = replace(
                neighbour,
                type="figure",
                confidence=0.45,
                reasons=(*neighbour.reasons, "adjacent_caption", "short_text"),
            )
    return result


def _sanitize_dimension(value: float, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not _finite(number) or number <= 0.0:
        return fallback
    return number


def detect_page_layout(page_lines: PageLines) -> PageLayout:
    """Detect layout blocks and reading order for one ``PageLines`` page.

    All input lines are preserved exactly once across the returned blocks.
    URLs, frontend and service integrations are deliberately untouched.
    """

    from .reading_order import order_blocks

    lines = list(page_lines.lines)
    max_x = max((_normalize_bbox(line.bbox)[2] for line in lines), default=1.0)
    max_y = max((_normalize_bbox(line.bbox)[3] for line in lines), default=1.0)
    page_width = _sanitize_dimension(page_lines.width, max(1.0, max_x))
    page_height = _sanitize_dimension(page_lines.height, max(1.0, max_y))

    groups = _split_line_groups(_build_line_groups(lines), page_width=page_width)
    if not groups:
        return PageLayout(
            page=page_lines.page,
            width=float(page_lines.width),
            height=float(page_lines.height),
            blocks=(),
            order=(),
            version=LAYOUT_VERSION,
        )

    items = [item for group in groups for item in group.items]
    body_height = _body_line_height(items, page_height)
    candidates = [
        _Candidate(group=group, block=_make_block(page_lines.page, group, index))
        for index, group in enumerate(groups)
    ]
    by_id = {candidate.block.id: candidate for candidate in candidates}

    provisional = order_blocks(
        [candidate.block for candidate in candidates],
        page_width,
        page_height,
    )
    ordered_candidates = [by_id[block.id] for block in provisional]
    classified = _classify(
        ordered_candidates,
        page_width=page_width,
        page_height=page_height,
        body_height=body_height,
    )
    ordered = order_blocks(classified, page_width, page_height)

    return PageLayout(
        page=page_lines.page,
        width=float(page_lines.width),
        height=float(page_lines.height),
        blocks=ordered,
        order=tuple(block.id for block in ordered),
        version=LAYOUT_VERSION,
    )
