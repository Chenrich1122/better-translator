import pytest

from bettertranslator.services.tokenizer import tokenize_line


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The professor emphasized that attendance matters.",
            ["The", "professor", "emphasized", "that", "attendance", "matters."],
        ),
        (
            'He said, "Don\'t stop!"',
            ["He", "said,", "\"Don't", 'stop!"'],
        ),
        (
            "Use e.g. this well-known example.",
            ["Use", "e.g.", "this", "well-known", "example."],
        ),
        (
            "The term 语境 means context.",
            ["The", "term", "语境", "means", "context."],
        ),
        (
            "Note: 这是全角标点！",
            ["Note:", "这是全角标点！"],
        ),
        ("3.14 is pi; 50% is half.", ["3.14", "is", "pi;", "50%", "is", "half."]),
        ("café naïve", ["café", "naïve"]),
        ("Ph.D. student", ["Ph.D.", "student"]),
        ("foo_bar abc123", ["foo_bar", "abc123"]),
        ("Name: ______", ["Name:", "______"]),
        ("Don’t stop.", ["Don’t", "stop."]),
        ("“quoted”", ["“quoted”"]),
        ("abc3.14", ["abc", "3.14"]),
        ("价格3.14元", ["价格", "3.14", "元"]),
        ("增长3.14%", ["增长", "3.14%"]),
        ("Python3.12", ["Python", "3.12"]),
        ("abc50%", ["abc", "50%"]),
        ("   ", []),
        ("...", []),
    ],
)
def test_tokenize_line(text, expected):
    assert tokenize_line(text) == expected
