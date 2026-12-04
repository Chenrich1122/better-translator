"""Deterministic reading-order recovery for rule-based layout blocks.

The base order comes from a recursive XY-Cut over block geometry (vertical
column splits first, then horizontal row splits).  A small constraint graph is
then used to resolve span/column/header/footer relationships and is consumed
with a stable topological sort.  If the graph were ever cyclic, the stable
XY-Cut order is used instead.

This module is standalone and has no dependency on OCR, services or the API.
"""

from __future__ import annotations

import heapq
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .document_layout import LayoutBlock

_Axis = Literal["v", "h", "leaf"]
_SplitAxis = Literal["v", "h"]

_EPSILON = 0.5
_SPECIAL_TYPES = frozenset({"header", "footer", "footnote"})
_BOTTOM_TYPES = frozenset({"footer", "footnote"})


@dataclass(frozen=True, slots=True)
class _Node:
    axis: _Axis
    blocks: tuple[LayoutBlock, ...]
    children: tuple[_Node, ...]


@dataclass(frozen=True, slots=True)
class _Placement:
    path: tuple[int, ...]
    axes: tuple[_Axis, ...]
    rank: int


def _geom_key(block: LayoutBlock) -> tuple[float, float, str]:
    return (round(block.bbox[1], 3), round(block.bbox[0], 3), block.id)


def _box_height(block: LayoutBlock) -> float:
    return max(0.0, block.bbox[3] - block.bbox[1])


def _unit_height(blocks: Sequence[LayoutBlock], page_height: float) -> float:
    estimates: list[float] = []
    for block in blocks:
        height = _box_height(block)
        if height <= 0.0:
            continue
        line_count = max(1, len(block.line_ids))
        estimates.append(height / line_count)
    if not estimates:
        return 1.0
    unit = float(statistics.median(estimates))
    if page_height > 0.0:
        unit = min(unit, 0.05 * page_height)
    return max(1.0, unit)


def _find_split(
    blocks: Sequence[LayoutBlock],
    axis: _SplitAxis,
    threshold: float,
) -> tuple[list[LayoutBlock], list[LayoutBlock]] | None:
    intervals: list[tuple[float, float]] = []
    for block in blocks:
        if axis == "v":
            start, end = block.bbox[0], block.bbox[2]
        else:
            start, end = block.bbox[1], block.bbox[3]
        if end < start:
            start, end = end, start
        intervals.append((start, end))
    if len(intervals) < 2:
        return None
    intervals.sort()

    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + _EPSILON:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])

    gaps: list[tuple[float, float, float]] = []
    for index in range(len(merged) - 1):
        gap_start = merged[index][1]
        gap_end = merged[index + 1][0]
        if gap_end - gap_start >= threshold:
            gaps.append((gap_end - gap_start, gap_start, gap_end))
    if not gaps:
        return None

    # Widest whitespace wins; ties break on the leftmost gap.
    _gap_width, gap_start, gap_end = max(gaps, key=lambda item: (item[0], -item[1]))
    left: list[LayoutBlock] = []
    right: list[LayoutBlock] = []
    for block in blocks:
        if axis == "v":
            start, end = block.bbox[0], block.bbox[2]
        else:
            start, end = block.bbox[1], block.bbox[3]
        if end <= gap_start + _EPSILON:
            left.append(block)
        elif start >= gap_end - _EPSILON:
            right.append(block)
    if not left or not right or len(left) + len(right) != len(blocks):
        return None
    return left, right


def _cut(
    blocks: Sequence[LayoutBlock],
    *,
    page_width: float,
    page_height: float,
    unit: float,
    depth: int,
) -> _Node:
    ordered = tuple(sorted(blocks, key=_geom_key))
    if len(ordered) <= 1:
        return _Node(axis="leaf", blocks=ordered, children=())

    vertical_threshold = max(
        4.0,
        0.02 * page_width,
        min(0.05 * page_width, 0.8 * unit),
    )
    vertical = _find_split(ordered, "v", vertical_threshold)
    if vertical is not None:
        left, right = vertical
        return _Node(
            axis="v",
            blocks=ordered,
            children=(
                _cut(
                    left,
                    page_width=page_width,
                    page_height=page_height,
                    unit=unit,
                    depth=depth + 1,
                ),
                _cut(
                    right,
                    page_width=page_width,
                    page_height=page_height,
                    unit=unit,
                    depth=depth + 1,
                ),
            ),
        )

    horizontal_threshold = max(2.0, 0.005 * page_height, 0.4 * unit)
    horizontal = _find_split(ordered, "h", horizontal_threshold)
    if horizontal is not None:
        top, bottom = horizontal
        return _Node(
            axis="h",
            blocks=ordered,
            children=(
                _cut(
                    top,
                    page_width=page_width,
                    page_height=page_height,
                    unit=unit,
                    depth=depth + 1,
                ),
                _cut(
                    bottom,
                    page_width=page_width,
                    page_height=page_height,
                    unit=unit,
                    depth=depth + 1,
                ),
            ),
        )

    return _Node(axis="leaf", blocks=ordered, children=())


def _build_tree(blocks: Sequence[LayoutBlock], page_width: float, page_height: float) -> _Node:
    ordered = tuple(sorted(blocks, key=_geom_key))
    unit = _unit_height(ordered, page_height)
    return _cut(
        ordered,
        page_width=page_width,
        page_height=page_height,
        unit=unit,
        depth=0,
    )


def _traverse(node: _Node) -> tuple[LayoutBlock, ...]:
    if node.axis == "leaf":
        return node.blocks
    result: list[LayoutBlock] = []
    for child in node.children:
        result.extend(_traverse(child))
    return tuple(result)


def _place(
    node: _Node,
    *,
    path: tuple[int, ...],
    axes: tuple[_Axis, ...],
    counter: list[int],
    placements: dict[str, _Placement],
) -> None:
    if node.axis == "leaf":
        for block in node.blocks:
            placements[block.id] = _Placement(path=path, axes=axes, rank=counter[0])
            counter[0] += 1
        return
    for index, child in enumerate(node.children):
        _place(
            child,
            path=(*path, index),
            axes=(*axes, node.axis),
            counter=counter,
            placements=placements,
        )


def _placements(tree: _Node) -> dict[str, _Placement]:
    result: dict[str, _Placement] = {}
    _place(tree, path=(), axes=(), counter=[0], placements=result)
    return result


def _pair_relation(
    placements: dict[str, _Placement],
    first: LayoutBlock,
    second: LayoutBlock,
) -> tuple[int, Literal["column", "row", "geometry"]]:
    """Return -1 if ``first`` precedes ``second`` in the XY-Cut tree."""

    first_place = placements[first.id]
    second_place = placements[second.id]
    for depth in range(min(len(first_place.path), len(second_place.path))):
        if first_place.path[depth] == second_place.path[depth]:
            continue
        axis = first_place.axes[depth]
        relation = -1 if first_place.path[depth] < second_place.path[depth] else 1
        return relation, ("column" if axis == "v" else "row")
    if first_place.rank == second_place.rank:
        return (-1 if _geom_key(first) <= _geom_key(second) else 1), "geometry"
    return (-1 if first_place.rank < second_place.rank else 1), "geometry"


def _column_assignment(
    blocks: Sequence[LayoutBlock],
    *,
    page_width: float,
    unit: float,
) -> dict[str, int]:
    """Assign narrow blocks to left-to-right column bands.

    Spanning blocks (titles, full-width tables) are intentionally excluded so
    that two body columns are still recognized underneath a spanning title,
    even when an XY-Cut row band happens to group parts of both columns.
    """

    if page_width <= 0.0 or len(blocks) < 2:
        return {}
    spanning_width = 0.6 * page_width
    candidates = [
        block for block in blocks if max(0.0, block.bbox[2] - block.bbox[0]) < spanning_width
    ]
    if len(candidates) < 2:
        return {}

    threshold = max(4.0, 0.02 * page_width, min(0.05 * page_width, 0.8 * unit))
    intervals = sorted((block.bbox[0], block.bbox[2]) for block in candidates)
    segments: list[list[float]] = []
    for start, end in intervals:
        if segments and start - segments[-1][1] < threshold:
            if end > segments[-1][1]:
                segments[-1][1] = end
        else:
            segments.append([start, end])
    if len(segments) < 2:
        return {}

    assignment: dict[str, int] = {}
    for block in candidates:
        for index, (start, end) in enumerate(segments):
            if block.bbox[0] >= start - _EPSILON and block.bbox[2] <= end + _EPSILON:
                assignment[block.id] = index
                break
    if len(set(assignment.values())) < 2:
        return {}
    return assignment


def _topological_order(
    base: tuple[LayoutBlock, ...],
    edges: dict[str, set[str]],
    indegree: dict[str, int],
) -> tuple[LayoutBlock, ...] | None:
    by_id = {block.id: block for block in base}
    rank = {block.id: index for index, block in enumerate(base)}

    ready: list[tuple[int, str]] = [
        (rank[block.id], block.id) for block in base if indegree[block.id] == 0
    ]
    heapq.heapify(ready)
    ordered: list[LayoutBlock] = []
    while ready:
        _rank, block_id = heapq.heappop(ready)
        ordered.append(by_id[block_id])
        for target in sorted(edges[block_id]):
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, (rank[target], target))

    if len(ordered) != len(base):
        return None
    return tuple(ordered)


def order_blocks(
    blocks: Sequence[LayoutBlock],
    width: float,
    height: float,
) -> tuple[LayoutBlock, ...]:
    """Return every block once, in deterministic reading order.

    The XY-Cut tree provides the base order and the column/row relations.
    Explicit constraints then put headers first and footers/footnotes last.
    Column-sibling order takes precedence over raw vertical position, which is
    what prevents the classic ``y``-only interleaving of two-column pages.
    """

    items = tuple(blocks)
    if not items:
        return ()

    tree = _build_tree(items, width, height)
    base = _traverse(tree)
    placements = _placements(tree)
    edges: dict[str, set[str]] = {block.id: set() for block in base}
    indegree: dict[str, int] = {block.id: 0 for block in base}

    def add(first: LayoutBlock, second: LayoutBlock) -> None:
        if first.id == second.id or second.id in edges[first.id]:
            return
        edges[first.id].add(second.id)
        indegree[second.id] += 1

    headers = [block for block in base if block.type == "header"]
    bottom = [block for block in base if block.type in _BOTTOM_TYPES]
    normal = [block for block in base if block.type not in _SPECIAL_TYPES]
    unit = _unit_height(base, height)
    columns = _column_assignment(normal, page_width=width, unit=unit)

    for index, first in enumerate(normal):
        for second in normal[index + 1 :]:
            first_column = columns.get(first.id)
            second_column = columns.get(second.id)
            if (
                first_column is not None
                and second_column is not None
                and first_column != second_column
            ):
                if first_column < second_column:
                    add(first, second)
                else:
                    add(second, first)
                continue
            relation, kind = _pair_relation(placements, first, second)
            if kind == "column":
                if relation < 0:
                    add(first, second)
                else:
                    add(second, first)
            elif first.bbox[3] <= second.bbox[1] + _EPSILON:
                add(first, second)
            elif second.bbox[3] <= first.bbox[1] + _EPSILON:
                add(second, first)
            elif relation < 0:
                add(first, second)
            else:
                add(second, first)

    for header in headers:
        for block in base:
            if block.type != "header":
                add(header, block)

    headers_by_geometry = sorted(headers, key=_geom_key)
    for index, first in enumerate(headers_by_geometry):
        for second in headers_by_geometry[index + 1 :]:
            add(first, second)

    for block in normal:
        for special in bottom:
            add(block, special)

    bottom_by_geometry = sorted(bottom, key=_geom_key)
    for index, first in enumerate(bottom_by_geometry):
        for second in bottom_by_geometry[index + 1 :]:
            add(first, second)

    ordered = _topological_order(base, edges, indegree)
    if ordered is None:
        # Stable fallback: the XY-Cut traversal is already deterministic.
        ordered = base
    return tuple(replace(block, reading_order=index) for index, block in enumerate(ordered))


__all__ = ["order_blocks"]
