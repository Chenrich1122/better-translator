from __future__ import annotations

from collections import Counter
from typing import Literal

from bettertranslator.models import PageLines, SourceLine
from bettertranslator.services.document_layout import (
    LAYOUT_VERSION,
    LayoutBlock,
    PageLayout,
    detect_page_layout,
)

BBox = tuple[float, float, float, float]


def make_line(
    line_id: int,
    text: str,
    bbox: BBox,
    *,
    paragraph: int | None = None,
) -> SourceLine:
    return SourceLine(
        id=line_id,
        text=text,
        tokens=text.split(),
        bbox=bbox,
        paragraph=paragraph,
    )


def make_page(
    lines: list[SourceLine],
    *,
    page: int = 1,
    width: float = 600.0,
    height: float = 800.0,
    source: Literal["text", "ocr", "mixed"] = "text",
) -> PageLines:
    return PageLines(page=page, source=source, width=width, height=height, lines=lines)


def body_lines(start_id: int = 10, paragraph: int = 1) -> list[SourceLine]:
    return [
        make_line(
            start_id,
            "First body paragraph first line.",
            (50, 100, 550, 112),
            paragraph=paragraph,
        ),
        make_line(
            start_id + 1,
            "First body paragraph second line.",
            (50, 114, 550, 126),
            paragraph=paragraph,
        ),
        make_line(
            start_id + 2,
            "Second body paragraph starts here.",
            (50, 170, 550, 182),
            paragraph=paragraph + 1,
        ),
        make_line(
            start_id + 3,
            "Second body paragraph ends here.",
            (50, 184, 550, 196),
            paragraph=paragraph + 1,
        ),
    ]


def texts(layout: PageLayout) -> list[str]:
    return [block.text for block in layout.blocks]


def all_line_ids(layout: PageLayout) -> list[int]:
    return [line_id for block in layout.blocks for line_id in block.line_ids]


def assert_all_lines_once(layout: PageLayout, lines: list[SourceLine]) -> None:
    expected = Counter(line.id for line in lines)
    actual = Counter(all_line_ids(layout))
    assert actual == expected


# Exact line data extracted from ``WEI YI_CV.pdf`` page 1 (PyMuPDF points).
REAL_CV_WIDTH = 611.280029296875
REAL_CV_HEIGHT = 790.5599975585938


def real_cv_education_lines() -> list[SourceLine]:
    return [
        make_line(9, "EDUCATION", (36.0, 184.2, 99.6, 195.3), paragraph=1),
        make_line(10, "National University of Singapore", (36.0, 196.5, 178.8, 207.5), paragraph=1),
        make_line(
            11,
            "Aug 2026 – Aug 2027",  # noqa: RUF001
            (484.1, 196.5, 577.2, 207.5),
            paragraph=1,
        ),
        make_line(
            12,
            "Master of Technology in Artificial Intelligence System",
            (36.0, 208.0, 261.0, 219.0),
            paragraph=1,
        ),
        make_line(13, "• In Progress", (38.5, 219.0, 100.3, 231.1), paragraph=2),
        make_line(14, "National University of Singapore", (36.0, 243.2, 178.8, 254.2), paragraph=2),
        make_line(
            15,
            "Jan 2025 – Jan 2026",  # noqa: RUF001
            (488.5, 243.2, 577.2, 254.2),
            paragraph=2,
        ),
        make_line(
            16,
            "Graduate Diploma in Systems Analysis",
            (36.0, 254.7, 196.3, 265.7),
            paragraph=2,
        ),
        make_line(17, "• GPA: 4.01/5.00", (38.5, 265.8, 118.2, 278.0), paragraph=3),
        make_line(
            18,
            "University of Electronic Science and Technology of China",
            (36.0, 289.9, 284.4, 300.9),
            paragraph=3,
        ),
        make_line(
            19,
            "Sept 2021 – Jun 2025",  # noqa: RUF001
            (484.7, 289.9, 577.2, 300.9),
            paragraph=3,
        ),
        make_line(
            20,
            "Bachelor of Engineering in Computer Science and Technology",
            (36.0, 301.4, 290.4, 312.4),
            paragraph=3,
        ),
    ]


def real_cv_page(lines: list[SourceLine]) -> PageLines:
    return make_page(lines, width=REAL_CV_WIDTH, height=REAL_CV_HEIGHT)


def test_single_column_paragraph_order() -> None:
    lines = body_lines()
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 2
    assert [block.type for block in layout.blocks] == ["paragraph", "paragraph"]
    assert layout.blocks[0].line_ids == (10, 11)
    assert layout.blocks[1].line_ids == (12, 13)
    assert layout.blocks[0].text == (
        "First body paragraph first line.\nFirst body paragraph second line."
    )
    assert [block.reading_order for block in layout.blocks] == [0, 1]
    assert layout.order == tuple(block.id for block in layout.blocks)
    assert layout.version == LAYOUT_VERSION
    assert_all_lines_once(layout, lines)


def test_fallback_clustering_without_paragraph_metadata() -> None:
    lines = [
        make_line(1, "First paragraph line one.", (50, 100, 550, 112)),
        make_line(2, "First paragraph line two.", (50, 116, 550, 128)),
        make_line(3, "Second paragraph starts.", (50, 160, 550, 172)),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 2
    assert layout.blocks[0].line_ids == (1, 2)
    assert layout.blocks[0].text == "First paragraph line one.\nFirst paragraph line two."
    assert layout.blocks[1].line_ids == (3,)
    assert_all_lines_once(layout, lines)


def test_two_column_order_is_column_major() -> None:
    lines = [
        make_line(1, "Left one.", (50, 100, 280, 112), paragraph=0),
        make_line(2, "Left two.", (50, 300, 280, 312), paragraph=1),
        make_line(3, "Right one.", (320, 100, 550, 112), paragraph=2),
        make_line(4, "Right two.", (320, 150, 550, 162), paragraph=3),
    ]
    layout = detect_page_layout(make_page(lines))

    # Left column is read completely before the right column; this is not y-only.
    assert texts(layout) == ["Left one.", "Left two.", "Right one.", "Right two."]
    assert all(block.type == "paragraph" for block in layout.blocks)
    assert_all_lines_once(layout, lines)


def test_spanning_title_splits_horizontally_above_two_columns() -> None:
    lines = [
        make_line(100, "A Spanning Title", (100, 40, 500, 70), paragraph=0),
        make_line(1, "Left one.", (50, 100, 280, 112), paragraph=1),
        make_line(2, "Left two.", (50, 300, 280, 312), paragraph=2),
        make_line(3, "Right one.", (320, 100, 550, 112), paragraph=3),
        make_line(4, "Right two.", (320, 150, 550, 162), paragraph=4),
    ]
    layout = detect_page_layout(make_page(lines))

    assert layout.blocks[0].type == "title"
    assert layout.blocks[0].text == "A Spanning Title"
    assert texts(layout) == [
        "A Spanning Title",
        "Left one.",
        "Left two.",
        "Right one.",
        "Right two.",
    ]
    assert_all_lines_once(layout, lines)


def test_header_and_footer_are_separated_from_body() -> None:
    lines = [
        make_line(1, "Journal of Tests", (50, 15, 300, 25), paragraph=0),
        *body_lines(),
        make_line(99, "Page 1", (50, 790, 200, 800), paragraph=3),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == [
        "header",
        "paragraph",
        "paragraph",
        "footer",
    ]
    assert layout.blocks[0].reading_order == 0
    assert layout.blocks[-1].reading_order == len(layout.blocks) - 1
    assert "top_zone" in layout.blocks[0].reasons
    assert "bottom_zone" in layout.blocks[-1].reasons
    assert_all_lines_once(layout, lines)


def test_footnote_is_bottom_small_text_and_precedes_footer() -> None:
    lines = [
        *body_lines(),
        make_line(20, "1 See the appendix for details.", (50, 700, 300, 708), paragraph=3),
        make_line(21, "12", (50, 790, 80, 798), paragraph=4),
    ]
    layout = detect_page_layout(make_page(lines))

    types = [block.type for block in layout.blocks]
    assert types == ["paragraph", "paragraph", "footnote", "footer"]
    assert layout.blocks[-2].text == "1 See the appendix for details."
    assert layout.blocks[-1].text == "12"
    assert_all_lines_once(layout, lines)


def test_list_items_use_bullet_and_number_prefix() -> None:
    lines = [
        make_line(1, "• First item", (50, 100, 300, 112), paragraph=0),
        make_line(2, "2. Second item", (50, 120, 300, 132), paragraph=1),
        make_line(3, "Body text follows here.", (50, 160, 500, 172), paragraph=2),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item", "paragraph"]
    assert "bullet_prefix" in layout.blocks[0].reasons
    assert "bullet_prefix" in layout.blocks[1].reasons
    assert_all_lines_once(layout, lines)


def test_real_cv_education_entries_are_split_into_blocks() -> None:
    lines = real_cv_education_lines()
    layout = detect_page_layout(real_cv_page(lines))

    assert [block.line_ids for block in layout.blocks] == [
        (9,),
        (10, 11, 12),
        (13,),
        (14, 15, 16),
        (17,),
        (18, 19, 20),
    ]
    assert [block.text for block in layout.blocks] == [
        "EDUCATION",
        "National University of Singapore\nAug 2026 – Aug 2027\n"  # noqa: RUF001
        "Master of Technology in Artificial Intelligence System",
        "• In Progress",
        "National University of Singapore\nJan 2025 – Jan 2026\n"  # noqa: RUF001
        "Graduate Diploma in Systems Analysis",
        "• GPA: 4.01/5.00",
        "University of Electronic Science and Technology of China\n"
        "Sept 2021 – Jun 2025\n"  # noqa: RUF001
        "Bachelor of Engineering in Computer Science and Technology",
    ]
    assert [block.bbox for block in layout.blocks][:2] == [
        (36.0, 184.2, 99.6, 195.3),
        (36.0, 196.5, 577.2, 219.0),
    ]
    assert [block.type for block in layout.blocks][1] == "paragraph"
    assert [block.type for block in layout.blocks][2] == "list_item"
    assert [block.type for block in layout.blocks][4] == "list_item"
    assert_all_lines_once(layout, lines)
    assert layout == detect_page_layout(real_cv_page(list(reversed(lines))))


def test_real_cv_same_row_right_aligned_date_stays_with_left_text() -> None:
    lines = [
        make_line(14, "National University of Singapore", (36.0, 243.2, 178.8, 254.2), paragraph=2),
        make_line(
            15,
            "Jan 2025 – Jan 2026",  # noqa: RUF001
            (488.5, 243.2, 577.2, 254.2),
            paragraph=2,
        ),
        make_line(
            16,
            "Graduate Diploma in Systems Analysis",
            (36.0, 254.7, 196.3, 265.7),
            paragraph=2,
        ),
    ]
    layout = detect_page_layout(real_cv_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].line_ids == (14, 15, 16)
    assert layout.blocks[0].bbox == (36.0, 243.2, 577.2, 265.7)
    assert layout.blocks[0].text == (
        "National University of Singapore\nJan 2025 – Jan 2026\n"  # noqa: RUF001
        "Graduate Diploma in Systems Analysis"
    )
    assert_all_lines_once(layout, lines)


def test_real_cv_section_heading_is_split_from_following_gpa_bullet() -> None:
    lines = [
        make_line(21, "• GPA: 3.13/4.00", (38.5, 312.5, 118.2, 324.6), paragraph=4),
        make_line(22, "TECHNICAL HIGHLIGHTS", (36.0, 336.7, 167.2, 347.7), paragraph=4),
    ]
    layout = detect_page_layout(real_cv_page(lines))

    assert [block.line_ids for block in layout.blocks] == [(21,), (22,)]
    assert [block.text for block in layout.blocks] == [
        "• GPA: 3.13/4.00",
        "TECHNICAL HIGHLIGHTS",
    ]
    assert_all_lines_once(layout, lines)


def test_all_caps_single_word_institution_is_not_a_heading() -> None:
    lines = [
        make_line(1, "NUS", (36.0, 196.5, 63.0, 207.5), paragraph=1),
        make_line(
            2,
            "Master of Technology in Artificial Intelligence System",
            (36.0, 208.0, 261.0, 219.0),
            paragraph=1,
        ),
        make_line(
            3,
            "Aug 2026 – Aug 2027",  # noqa: RUF001
            (484.1, 208.0, 577.2, 219.0),
            paragraph=1,
        ),
    ]
    layout = detect_page_layout(real_cv_page(lines))

    assert [block.line_ids for block in layout.blocks] == [(1, 2, 3)]
    assert_all_lines_once(layout, lines)


def test_cjk_body_lines_are_not_section_headings() -> None:
    lines = [
        make_line(1, "这是第一行正文。", (36, 100, 550, 112), paragraph=0),
        make_line(2, "这是第二行正文。", (36, 114, 550, 126), paragraph=0),
        make_line(3, "这是第三行正文。", (36, 128, 550, 140), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert_all_lines_once(layout, lines)


def test_cjk_body_lines_without_metadata_are_not_split() -> None:
    lines = [
        make_line(1, "这是第一行正文。", (36, 100, 550, 112)),
        make_line(2, "这是第二行正文。", (36, 114, 550, 126)),
        make_line(3, "这是第三行正文。", (36, 128, 550, 140)),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert_all_lines_once(layout, lines)


def test_no_space_unicode_dash_markers_start_new_groups() -> None:
    for marker in ("−", "—"):  # noqa: RUF001
        lines = [
            make_line(1, "• In Progress National University", (50, 100, 400, 112), paragraph=0),
            make_line(
                2,
                f"{marker}Jan 2026 Graduate Diploma",
                (50, 114, 400, 126),
                paragraph=0,
            ),
        ]
        layout = detect_page_layout(make_page(lines))

        assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
        assert_all_lines_once(layout, lines)


def test_real_cv_intern_heading_and_entry_header_are_split_from_bullets() -> None:
    lines = [
        make_line(
            32,
            "• DevOps & Deployment: Experienced with Docker containerization, "
            "GitHub Actions CI/CD pipelines, and Azure cloud",
            (38.5, 454.8, 536.0, 467.0),
            paragraph=5,
        ),
        make_line(33, "deployment", (52.6, 467.5, 102.2, 478.5), paragraph=5),
        make_line(34, "INTERN EXPERIENCE", (36.0, 490.5, 145.4, 501.5), paragraph=5),
        make_line(35, "Software Test Developer Intern", (36.0, 502.8, 173.2, 513.8), paragraph=5),
        make_line(36, "Mar 2026 - Jun 2026", (486.3, 502.8, 577.2, 513.8), paragraph=5),
        make_line(37, "Tencent (China)", (36.0, 514.2, 103.8, 525.2), paragraph=5),
    ]
    layout = detect_page_layout(real_cv_page(lines))

    assert [block.line_ids for block in layout.blocks] == [
        (32, 33),
        (34,),
        (35, 36, 37),
    ]
    assert [block.text for block in layout.blocks] == [
        "• DevOps & Deployment: Experienced with Docker containerization, "
        "GitHub Actions CI/CD pipelines, and Azure cloud\ndeployment",
        "INTERN EXPERIENCE",
        "Software Test Developer Intern\nMar 2026 - Jun 2026\nTencent (China)",
    ]
    assert layout.blocks[0].type == "list_item"
    assert layout.blocks[2].type == "paragraph"
    assert_all_lines_once(layout, lines)


def test_real_cv_profile_paragraph_is_not_split_by_line_spacing() -> None:
    lines = [
        make_line(
            3,
            "Bachelor's degree in Computer Science and Engineering, Graduate Diploma "
            "in Systems Analysis, and currently pursuing a Master of",
            (36.0, 103.7, 570.7, 114.7),
            paragraph=1,
        ),
        make_line(
            4,
            "Technology in Artificial Intelligence System at the National University "
            "of Singapore. Experienced in LLM evaluation engineering,",
            (36.0, 115.2, 562.3, 126.3),
            paragraph=1,
        ),
        make_line(
            5,
            "production-grade web application development, and software quality "
            "assurance. Familiar with the complete software development",
            (36.0, 126.7, 559.4, 137.8),
            paragraph=1,
        ),
        make_line(
            6,
            "lifecycle, including requirements analysis, system design, implementation, "
            "testing, deployment, and maintenance. Possesses a solid",
            (36.0, 138.1, 563.5, 149.2),
            paragraph=1,
        ),
        make_line(
            7,
            "software engineering foundation with hands-on experience in building "
            "modular evaluation platforms while maintaining high standards",
            (36.0, 149.7, 575.8, 160.7),
            paragraph=1,
        ),
        make_line(
            8,
            "of code quality, system reliability, and engineering best practices.",
            (36.0, 161.2, 301.1, 172.2),
            paragraph=1,
        ),
    ]
    layout = detect_page_layout(real_cv_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].line_ids == (3, 4, 5, 6, 7, 8)
    assert layout.blocks[0].bbox == (36.0, 103.7, 575.8, 172.2)
    assert_all_lines_once(layout, lines)


def test_list_items_sharing_a_paragraph_are_split() -> None:
    lines = [
        make_line(
            1,
            "• In Progress National University of Singapore Jan 2025",
            (50, 100, 550, 112),
            paragraph=0,
        ),
        make_line(
            2,
            "– Jan 2026 Graduate Diploma in Systems Analysis",  # noqa: RUF001
            (50, 114, 550, 126),
            paragraph=0,
        ),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert [block.bbox for block in layout.blocks] == [
        (50, 100, 550, 112),
        (50, 114, 550, 126),
    ]
    assert [block.reading_order for block in layout.blocks] == [0, 1]
    assert_all_lines_once(layout, lines)
    assert layout == detect_page_layout(make_page(list(reversed(lines))))


def test_bullet_lines_without_paragraph_metadata_are_split() -> None:
    lines = [
        make_line(1, "• First bullet", (50, 100, 300, 112)),
        make_line(2, "• Second bullet", (50, 118, 300, 130)),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_body_line_followed_by_bullet_in_same_paragraph_is_split() -> None:
    lines = [
        make_line(1, "A short body sentence.", (50, 100, 550, 112), paragraph=0),
        make_line(2, "• A bullet after it", (50, 120, 300, 132), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["paragraph", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_wrapped_list_item_continuation_is_not_split() -> None:
    lines = [
        make_line(1, "• A list item that wraps onto", (50, 100, 500, 112), paragraph=0),
        make_line(2, "a second line without a marker.", (50, 114, 400, 126), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item"]
    assert layout.blocks[0].line_ids == (1, 2)
    assert layout.blocks[0].bbox == (50, 100, 500, 126)
    assert layout.blocks[0].text == (
        "• A list item that wraps onto\na second line without a marker."
    )
    assert_all_lines_once(layout, lines)


def test_unicode_minus_marker_starts_a_new_group() -> None:
    lines = [
        make_line(1, "• In Progress National University", (50, 100, 400, 112), paragraph=0),
        make_line(
            2,
            "− Jan 2026 Graduate Diploma",  # noqa: RUF001
            (50, 114, 400, 126),
            paragraph=0,
        ),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_en_dash_without_space_starts_a_new_group() -> None:
    lines = [
        make_line(1, "• In Progress National University", (50, 100, 400, 112), paragraph=0),
        make_line(
            2,
            "–Jan 2026 Graduate Diploma",  # noqa: RUF001
            (50, 114, 400, 126),
            paragraph=0,
        ),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_ascii_hyphen_without_space_does_not_start_a_new_group() -> None:
    lines = [
        make_line(1, "• A list item whose continuation", (50, 100, 500, 112), paragraph=0),
        make_line(2, "-word resumes here.", (50, 114, 400, 126), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item"]
    assert layout.blocks[0].line_ids == (1, 2)
    assert_all_lines_once(layout, lines)


def test_indented_list_marker_starts_a_new_group() -> None:
    lines = [
        make_line(1, "  • First indented item", (60, 100, 300, 112), paragraph=0),
        make_line(
            2,
            "    – Second indented item",  # noqa: RUF001
            (70, 114, 300, 126),
            paragraph=0,
        ),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_numbered_list_entries_in_same_paragraph_are_split() -> None:
    lines = [
        make_line(1, "1. First numbered item", (50, 100, 400, 112), paragraph=0),
        make_line(2, "2. Second numbered item", (50, 114, 400, 126), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_en_dash_list_entries_in_same_paragraph_are_split() -> None:
    lines = [
        make_line(
            1,
            "– January 2025 to present",  # noqa: RUF001
            (50, 100, 400, 112),
            paragraph=0,
        ),
        make_line(
            2,
            "– January 2026 to present",  # noqa: RUF001
            (50, 114, 400, 126),
            paragraph=0,
        ),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["list_item", "list_item"]
    assert [block.line_ids for block in layout.blocks] == [(1,), (2,)]
    assert_all_lines_once(layout, lines)


def test_marker_prefixed_table_rows_sharing_a_paragraph_are_not_split() -> None:
    lines = [
        make_line(1, "Name    Age    City", (50, 100, 500, 112), paragraph=0),
        make_line(2, "1. Alice    30    NYC", (50, 112, 500, 124), paragraph=0),
        make_line(3, "2. Bob      25    LA", (50, 124, 500, 136), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].type == "table"
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert layout.blocks[0].bbox == (50, 100, 500, 136)
    assert layout.blocks[0].text == (
        "Name    Age    City\n1. Alice    30    NYC\n2. Bob      25    LA"
    )
    assert_all_lines_once(layout, lines)


def test_table_heuristic_uses_multi_cell_rows() -> None:
    lines = [
        make_line(1, "Name    Age    City", (50, 100, 500, 112), paragraph=0),
        make_line(2, "Alice   30     NYC", (50, 112, 500, 124), paragraph=0),
        make_line(3, "Bob     25     LA", (50, 124, 500, 136), paragraph=0),
        make_line(4, "After table text.", (50, 180, 500, 192), paragraph=1),
    ]
    layout = detect_page_layout(make_page(lines))

    assert layout.blocks[0].type == "table"
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert "multi_cell_rows=3" in layout.blocks[0].reasons
    assert layout.blocks[1].type == "paragraph"
    assert_all_lines_once(layout, lines)


def test_all_caps_table_header_rows_stay_in_the_table() -> None:
    lines = [
        make_line(1, "NAME    AGE    CITY", (50, 100, 500, 112), paragraph=0),
        make_line(2, "ALICE   30     NYC", (50, 112, 500, 124), paragraph=0),
        make_line(3, "BOB     25     LA", (50, 124, 500, 136), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].type == "table"
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert_all_lines_once(layout, lines)


def test_strong_table_with_wide_row_gaps_stays_one_table() -> None:
    lines = [
        make_line(1, "Name    Age    City", (50, 100, 500, 112), paragraph=0),
        make_line(2, "Alice   30     NYC", (50, 130, 500, 142), paragraph=0),
        make_line(3, "Bob     25     LA", (50, 160, 500, 172), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].type == "table"
    assert layout.blocks[0].line_ids == (1, 2, 3)
    assert "multi_cell_rows=3" in layout.blocks[0].reasons
    assert_all_lines_once(layout, lines)


def test_table_heuristic_uses_x_clusters_of_short_cells() -> None:
    lines = [
        make_line(1, "Name", (50, 100, 110, 112), paragraph=0),
        make_line(2, "Age", (150, 100, 190, 112), paragraph=0),
        make_line(3, "City", (230, 100, 280, 112), paragraph=0),
        make_line(4, "Alice", (50, 112, 100, 124), paragraph=0),
        make_line(5, "30", (150, 112, 180, 124), paragraph=0),
        make_line(6, "NYC", (230, 112, 280, 124), paragraph=0),
    ]
    layout = detect_page_layout(make_page(lines))

    assert len(layout.blocks) == 1
    assert layout.blocks[0].type == "table"
    assert "x_clusters=3" in layout.blocks[0].reasons
    assert_all_lines_once(layout, lines)


def test_caption_and_adjacent_figure_are_classified() -> None:
    lines = [
        make_line(1, "DIAGRAM", (270, 390, 330, 402), paragraph=0),
        make_line(2, "Figure 1: Pipeline overview", (150, 420, 450, 432), paragraph=1),
        make_line(3, "Body text after the caption goes here.", (50, 480, 550, 492), paragraph=2),
    ]
    layout = detect_page_layout(make_page(lines))

    assert [block.type for block in layout.blocks] == ["figure", "caption", "paragraph"]
    assert "caption_label" in layout.blocks[1].reasons
    assert "adjacent_caption" in layout.blocks[0].reasons
    assert_all_lines_once(layout, lines)


def test_title_and_heading_use_relative_line_height() -> None:
    lines = [
        make_line(1, "Document Understanding", (100, 40, 500, 64), paragraph=0),
        make_line(2, "First body line starts the text.", (50, 100, 550, 112), paragraph=1),
        make_line(3, "First body line continues here.", (50, 114, 550, 126), paragraph=1),
        make_line(4, "Methods", (50, 250, 250, 265), paragraph=2),
        make_line(5, "Second body paragraph starts.", (50, 300, 550, 312), paragraph=3),
        make_line(6, "Second body paragraph ends.", (50, 314, 550, 326), paragraph=3),
    ]
    layout = detect_page_layout(make_page(lines))

    types_by_text = {block.text: block.type for block in layout.blocks}
    assert types_by_text["Document Understanding"] == "title"
    assert types_by_text["Methods"] == "heading"
    assert layout.blocks[0].type == "title"
    assert layout.blocks[2].type == "heading"
    assert_all_lines_once(layout, lines)


def test_detection_is_deterministic_and_input_order_independent() -> None:
    lines = [
        make_line(100, "A Spanning Title", (100, 40, 500, 70), paragraph=0),
        make_line(1, "Left one.", (50, 100, 280, 112), paragraph=1),
        make_line(2, "Left two.", (50, 300, 280, 312), paragraph=2),
        make_line(3, "Right one.", (320, 100, 550, 112), paragraph=3),
        make_line(4, "Right two.", (320, 150, 550, 162), paragraph=4),
    ]
    page = make_page(lines)

    first = detect_page_layout(page)
    second = detect_page_layout(page)
    reversed_layout = detect_page_layout(make_page(list(reversed(lines))))

    assert first == second
    assert first == reversed_layout
    assert first.order == reversed_layout.order


def test_no_line_is_lost_or_duplicated_on_a_mixed_page() -> None:
    lines = [
        make_line(1, "Grouped line one.", (50, 100, 550, 112), paragraph=5),
        make_line(2, "Grouped line two.", (50, 114, 550, 126), paragraph=5),
        make_line(3, "Loose line without metadata.", (50, 160, 550, 172)),
        make_line(4, "Another grouped line.", (50, 220, 550, 232), paragraph=6),
    ]
    layout = detect_page_layout(make_page(lines))

    assert_all_lines_once(layout, lines)
    assert len(layout.blocks) == 3
    assert [block.reading_order for block in layout.blocks] == [0, 1, 2]


def test_empty_page_returns_empty_layout() -> None:
    layout = detect_page_layout(make_page([]))

    assert layout.blocks == ()
    assert layout.order == ()
    assert layout.page == 1
    assert layout.width == 600.0
    assert layout.height == 800.0
    assert layout.version == LAYOUT_VERSION


def test_blocks_are_frozen_and_carry_confidence_and_reasons() -> None:
    layout = detect_page_layout(make_page(body_lines()))
    block = layout.blocks[0]

    assert isinstance(block, LayoutBlock)
    assert 0.0 <= block.confidence <= 1.0
    assert block.reasons
    assert block.line_ids
    try:
        block.text = "changed"  # type: ignore[misc]
    except AttributeError:
        pass
    else:  # pragma: no cover - only reached on a regression
        raise AssertionError("LayoutBlock must be frozen")
