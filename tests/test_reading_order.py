from __future__ import annotations

import random
from collections import Counter

import pytest

from bettertranslator.services import reading_order
from bettertranslator.services.document_layout import LayoutBlock, LayoutBlockType
from bettertranslator.services.reading_order import order_blocks

BBox = tuple[float, float, float, float]


def make_block(
    block_id: str,
    bbox: BBox,
    *,
    block_type: LayoutBlockType = "paragraph",
    line_count: int = 2,
) -> LayoutBlock:
    return LayoutBlock(
        id=block_id,
        type=block_type,
        bbox=bbox,
        line_ids=tuple(f"{block_id}-l{index}" for index in range(line_count)),
        text=block_id,
        reading_order=0,
        confidence=0.5,
        reasons=(),
    )


def ids(blocks: tuple[LayoutBlock, ...]) -> list[str]:
    return [block.id for block in blocks]


def column_blocks() -> tuple[LayoutBlock, LayoutBlock, LayoutBlock, LayoutBlock]:
    return (
        make_block("L1", (40, 100, 280, 160)),
        make_block("L2", (40, 300, 280, 360)),
        make_block("R1", (320, 100, 560, 160)),
        make_block("R2", (320, 150, 560, 210)),
    )


def test_two_columns_read_left_column_then_right_column() -> None:
    left_one, left_two, right_one, right_two = column_blocks()

    ordered = order_blocks(
        [right_two, left_two, right_one, left_one],
        600,
        800,
    )

    # "R2" starts above "L2"; y-only sorting would interleave the columns.
    assert ids(ordered) == ["L1", "L2", "R1", "R2"]


def test_spanning_title_precedes_two_columns() -> None:
    title = make_block("T", (100, 20, 500, 60), line_count=1)
    left = make_block("L1", (40, 100, 280, 160))
    right = make_block("R1", (320, 100, 560, 160))

    ordered = order_blocks([right, left, title], 600, 800)

    assert ids(ordered) == ["T", "L1", "R1"]


def test_header_stays_first_when_tree_splits_a_right_side_header() -> None:
    header = make_block("H", (450, 10, 550, 20), block_type="header", line_count=1)
    left_one, left_two, right_one, right_two = column_blocks()
    footer = make_block("F", (40, 780, 200, 790), block_type="footer", line_count=1)

    ordered = order_blocks(
        [right_two, left_two, footer, right_one, left_one, header],
        600,
        800,
    )

    assert ids(ordered) == ["H", "L1", "L2", "R1", "R2", "F"]


def test_footnote_precedes_footer_at_the_bottom() -> None:
    left_one, left_two, _right_one, _right_two = column_blocks()
    footnote = make_block("N", (40, 700, 300, 708), block_type="footnote", line_count=1)
    footer = make_block("F", (40, 780, 200, 790), block_type="footer", line_count=1)

    ordered = order_blocks([footer, footnote, left_two, left_one], 600, 800)

    assert ids(ordered) == ["L1", "L2", "N", "F"]


def test_single_column_follows_top_to_bottom() -> None:
    top = make_block("A", (50, 100, 550, 140))
    middle = make_block("B", (50, 200, 550, 240))
    bottom = make_block("C", (50, 300, 550, 340))

    assert ids(order_blocks([bottom, top, middle], 600, 800)) == ["A", "B", "C"]


def test_every_block_appears_exactly_once_with_sequential_order() -> None:
    blocks = list(column_blocks())
    ordered = order_blocks(blocks, 600, 800)

    assert Counter(ids(ordered)) == Counter(block.id for block in blocks)
    assert [block.reading_order for block in ordered] == [0, 1, 2, 3]
    assert len(ordered) == len(blocks)


def test_ordering_is_deterministic_across_input_permutations() -> None:
    blocks = list(column_blocks())
    permutations = [list(reversed(blocks)), blocks[:], blocks[:]]
    random.Random(7).shuffle(permutations[2])

    results = [ids(order_blocks(permutation, 600, 800)) for permutation in permutations]

    assert results[0] == results[1] == results[2] == ["L1", "L2", "R1", "R2"]
    assert order_blocks(blocks, 600, 800) == order_blocks(blocks, 600, 800)


def test_cycle_fallback_uses_stable_xycut_order(monkeypatch: pytest.MonkeyPatch) -> None:
    def force_cycle(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(reading_order, "_topological_order", force_cycle)

    left_one, left_two, right_one, right_two = column_blocks()
    ordered = order_blocks([right_two, left_two, right_one, left_one], 600, 800)

    assert ids(ordered) == ["L1", "L2", "R1", "R2"]
    assert [block.reading_order for block in ordered] == [0, 1, 2, 3]


def test_empty_input_returns_empty_tuple() -> None:
    assert order_blocks([], 600, 800) == ()
