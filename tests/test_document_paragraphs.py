from __future__ import annotations

import pytest

from bettertranslator.services.document_ir import LineIR
from bettertranslator.services.document_paragraphs import (
    block_text,
    is_sentence_terminal,
    join_logical_text,
    split_paragraph_lines,
    starts_lowercase,
)

BBox = tuple[float, float, float, float]


def make_line(line_id: str, text: str, bbox: BBox, *, order: int = 0) -> LineIR:
    return LineIR(
        line_id=line_id,
        page=1,
        bbox=bbox,
        text=text,
        raw_text=text,
        order=order,
        source="native",
        source_line_ids=[order],
    )


def body_line(line_id: str, text: str, y: float, *, x: float = 50.0) -> LineIR:
    return make_line(line_id, text, (x, y, 550.0, y + 12.0), order=int(line_id[1:]))


def flatten(groups: list[list[LineIR]]) -> list[LineIR]:
    return [line for group in groups for line in group]


def test_close_lines_continue_the_same_paragraph() -> None:
    lines = [
        body_line("l0", "The first line starts a", 100.0),
        body_line("l1", "paragraph and continues here.", 114.0),
    ]

    groups = split_paragraph_lines(lines)

    assert len(groups) == 1
    assert [line.line_id for line in groups[0]] == ["l0", "l1"]


def test_large_vertical_gap_splits_a_paragraph() -> None:
    lines = [
        body_line("l0", "First paragraph.", 100.0),
        body_line("l1", "Second paragraph starts after a gap.", 140.0),
    ]

    groups = split_paragraph_lines(lines)

    assert len(groups) == 2
    assert [[line.line_id for line in group] for group in groups] == [["l0"], ["l1"]]


def test_first_line_indent_splits_a_paragraph() -> None:
    lines = [
        make_line("l0", "Left aligned paragraph line.", (50, 100, 550, 112), order=0),
        make_line("l1", "Indented new paragraph.", (80, 114, 550, 126), order=1),
    ]

    groups = split_paragraph_lines(lines)

    assert len(groups) == 2


def test_indented_first_line_then_aligned_continuation_stays_together() -> None:
    lines = [
        make_line("l0", "Indented opening line.", (68, 100, 550, 112), order=0),
        make_line("l1", "Aligned continuation line.", (50, 114, 550, 126), order=1),
        make_line("l2", "Another aligned continuation.", (50, 128, 550, 140), order=2),
    ]

    groups = split_paragraph_lines(lines)

    assert len(groups) == 1
    assert [line.line_id for line in groups[0]] == ["l0", "l1", "l2"]


def test_side_by_side_right_aligned_date_stays_with_entry() -> None:
    lines = [
        make_line("l0", "National University of Singapore", (36.0, 196.5, 178.8, 207.5), order=0),
        make_line(
            "l1",
            "Aug 2026 – Aug 2027",  # noqa: RUF001
            (484.1, 196.5, 577.2, 207.5),
            order=1,
        ),
        make_line(
            "l2",
            "Master of Technology in Artificial Intelligence System",
            (36.0, 208.0, 261.0, 219.0),
            order=2,
        ),
    ]

    groups = split_paragraph_lines(lines, page_width=611.28)

    assert len(groups) == 1
    assert [line.line_id for line in groups[0]] == ["l0", "l1", "l2"]
    # The date/digit shape alone also protects the pair without a page width.
    assert split_paragraph_lines(lines) == groups


def test_two_column_prose_right_line_still_splits() -> None:
    lines = [
        make_line("l0", "Left column first line of prose.", (50, 100, 280, 112), order=0),
        make_line("l1", "Right column first line of prose.", (320, 100, 550, 112), order=1),
        make_line("l2", "Right column second line of prose.", (320, 114, 550, 126), order=2),
    ]

    groups = split_paragraph_lines(lines, page_width=600.0)

    assert [line.line_id for line in groups[0]] == ["l0"]
    assert all(line.line_id != "l0" for group in groups[1:] for line in group)
    assert groups == split_paragraph_lines(lines)


def test_short_right_prose_without_date_metadata_still_splits() -> None:
    lines = [
        make_line("l0", "Left column first line of prose.", (50, 100, 280, 112), order=0),
        make_line("l1", "Short right prose.", (320, 100, 380, 112), order=1),
    ]

    groups = split_paragraph_lines(lines, page_width=600.0)

    assert [[line.line_id for line in group] for group in groups] == [["l0"], ["l1"]]


def test_side_by_side_date_rule_is_order_independent() -> None:
    institution = make_line(
        "l0", "National University of Singapore", (36.0, 196.5, 178.8, 207.5), order=0
    )
    date = make_line(
        "l1",
        "Aug 2026 – Aug 2027",  # noqa: RUF001
        (484.1, 196.5, 577.2, 207.5),
        order=1,
    )

    in_order = split_paragraph_lines([institution, date], page_width=611.28)
    reversed_pair = split_paragraph_lines([date, institution], page_width=611.28)

    assert len(in_order) == 1
    assert len(reversed_pair) == 1


@pytest.mark.parametrize(
    "block_type",
    [
        "title",
        "heading",
        "list_item",
        "table",
        "figure",
        "caption",
        "formula",
        "header",
        "footer",
        "footnote",
        "unknown",
    ],
)
def test_structural_blocks_are_never_split(block_type: str) -> None:
    lines = [
        make_line("l0", "Structural line one", (50, 100, 550, 112)),
        make_line("l1", "Structural line two", (50, 300, 550, 312)),
    ]

    groups = split_paragraph_lines(lines, block_type=block_type)

    assert groups == [lines]


def test_hyphen_line_ending_is_joined_without_the_hyphen() -> None:
    lines = [
        make_line("l0", "The docu-", (50, 100, 550, 112)),
        make_line("l1", "mentation is ready.", (50, 114, 550, 126)),
    ]

    assert join_logical_text(lines) == "The documentation is ready."


def test_unicode_hyphen_is_dehyphenated_and_numeric_hyphen_is_kept() -> None:
    hyphenated = [
        make_line("l0", "An inter" + chr(0x2010), (50, 100, 550, 112)),
        make_line("l1", "national effort.", (50, 114, 550, 126)),
    ]
    numeric = [
        make_line("l2", "The COVID-", (50, 100, 550, 112)),
        make_line("l3", "19 report.", (50, 114, 550, 126)),
    ]

    assert join_logical_text(hyphenated) == "An international effort."
    assert join_logical_text(numeric) == "The COVID-19 report."


def test_structural_block_text_keeps_line_breaks() -> None:
    lines = [
        make_line("l0", "Name\tAge", (50, 100, 550, 112)),
        make_line("l1", "Alice\t30", (50, 112, 550, 124)),
    ]

    assert block_text(lines, block_type="table") == "Name\tAge\nAlice\t30"
    assert block_text(lines, block_type="paragraph") == "Name\tAge Alice\t30"


def test_line_identity_and_order_are_preserved_across_groups() -> None:
    lines = [
        body_line("l0", "One", 100.0),
        body_line("l1", "Two", 114.0),
        body_line("l2", "Three", 160.0),
        body_line("l3", "Four", 174.0),
    ]

    groups = split_paragraph_lines(lines)

    assert [[line.line_id for line in group] for group in groups] == [
        ["l0", "l1"],
        ["l2", "l3"],
    ]
    assert flatten(groups) == lines
    assert [line.order for line in flatten(groups)] == [0, 1, 2, 3]


def test_empty_input_returns_no_groups() -> None:
    assert split_paragraph_lines([]) == []


def test_sentence_helpers() -> None:
    assert is_sentence_terminal("A complete sentence.")
    assert is_sentence_terminal('He said "stop."')
    assert not is_sentence_terminal("An unfinished clause")
    assert starts_lowercase("continues here")
    assert starts_lowercase('"lowercase after a quote')
    assert not starts_lowercase("Uppercase")
    assert not starts_lowercase("123 numbers")
    assert not starts_lowercase("...")
