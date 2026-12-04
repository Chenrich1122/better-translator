"""Canonical phrase-segmentation tokenizer and phrase type contract tests.

The display tokenizer used by Word Mode (``services.tokenizer``) is a separate
code path; this suite only asserts that it stays unchanged.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from bettertranslator.services.phrase_types import (
    CoreSegmentation,
    LineAnalysis,
    PhraseChunk,
    PhraseInput,
    SegmentationKey,
    SegmentedLine,
    SegToken,
)
from bettertranslator.services.segmentation_tokenizer import tokenize_segmentation


def _assert_ordered_spans(text: str, tokens: tuple[SegToken, ...]) -> None:
    previous_end = 0
    for token in tokens:
        assert token.start >= previous_end
        assert token.end > token.start
        assert text[token.start : token.end] == token.text
        previous_end = token.end
    covered = {index for token in tokens for index in range(token.start, token.end)}
    assert covered == {index for index, char in enumerate(text) if not char.isspace()}


def test_contiguous_spans_and_offsets():
    text = "I want to take care of my family."
    tokens = tokenize_segmentation(text)
    _assert_ordered_spans(text, tokens)
    for token in tokens:
        assert text[token.start : token.end] == token.text
    assert [t.text for t in tokens] == [
        "I",
        "want",
        "to",
        "take",
        "care",
        "of",
        "my",
        "family",
        ".",
    ]
    assert [(t.start, t.end) for t in tokens] == [
        (0, 1),
        (2, 6),
        (7, 9),
        (10, 14),
        (15, 19),
        (20, 22),
        (23, 25),
        (26, 32),
        (32, 33),
    ]
    assert [t.is_punct for t in tokens] == [False] * 8 + [True]


def test_astral_codepoint_offsets():
    text = "😀 cat"
    tokens = tokenize_segmentation(text)
    assert [(t.text, t.start, t.end) for t in tokens] == [("😀", 0, 1), ("cat", 2, 5)]
    assert len("😀") == 1
    assert len("😀".encode("utf-16-le")) // 2 == 2  # JS UTF-16 differs
    assert tokens[0].is_punct is False


def test_tokenless_and_punctuation_only():
    assert tokenize_segmentation("") == ()
    assert tokenize_segmentation("   ") == ()
    assert tokenize_segmentation("\t\r\n ") == ()
    punctuation = tokenize_segmentation("...")
    assert [t.text for t in punctuation] == [".", ".", "."]
    assert [(t.start, t.end) for t in punctuation] == [(0, 1), (1, 2), (2, 3)]
    assert all(t.is_punct for t in punctuation)


def test_spaced_punctuation_quotes_and_offsets():
    text = 'He said, "Hi!"'
    tokens = tokenize_segmentation(text)
    _assert_ordered_spans(text, tokens)
    assert [t.text for t in tokens] == ["He", "said", ",", '"', "Hi", "!", '"']
    assert [(t.start, t.end) for t in tokens] == [
        (0, 2),
        (3, 7),
        (7, 8),
        (9, 10),
        (10, 12),
        (12, 13),
        (13, 14),
    ]
    assert [t.is_punct for t in tokens] == [
        False,
        False,
        True,
        True,
        False,
        True,
        True,
    ]


def test_contractions_curly_apostrophe_and_offsets():
    text = "Don't stop; it’s fine."
    tokens = tokenize_segmentation(text)
    _assert_ordered_spans(text, tokens)
    assert [t.text for t in tokens] == ["Don't", "stop", ";", "it’s", "fine", "."]
    assert [(t.start, t.end) for t in tokens] == [
        (0, 5),
        (6, 10),
        (10, 11),
        (12, 16),
        (17, 21),
        (21, 22),
    ]


def test_percent_hyphen_cjk_and_offsets():
    text = "价格3.14元，50% off — well-known"
    tokens = tokenize_segmentation(text)
    _assert_ordered_spans(text, tokens)
    assert [t.text for t in tokens] == [
        "价格",
        "3.14",
        "元",
        "，",
        "50%",
        "off",
        "—",
        "well",
        "-",
        "known",
    ]
    assert [(t.start, t.end) for t in tokens] == [
        (0, 2),
        (2, 6),
        (6, 7),
        (7, 8),
        (8, 11),
        (12, 15),
        (16, 17),
        (18, 22),
        (22, 23),
        (23, 28),
    ]
    assert tokens[3].is_punct is True
    assert tokens[6].is_punct is True
    assert tokens[8].is_punct is True
    assert tokens[8].pos == "NOUN"  # fallback keeps non-word tokens at the default
    assert tokens[8].tag == "X"


def test_emoji_only_tokens_are_not_punctuation():
    tokens = tokenize_segmentation("😀😀")
    assert [(t.text, t.start, t.end) for t in tokens] == [("😀", 0, 1), ("😀", 1, 2)]
    assert all(t.is_punct is False for t in tokens)


def test_zwj_family_emoji_split_per_code_point():
    text = "👨‍👩‍👧‍👦"
    tokens = tokenize_segmentation(text)
    assert [t.text for t in tokens] == list(text)
    assert [(t.start, t.end) for t in tokens] == [(index, index + 1) for index in range(7)]
    _assert_ordered_spans(text, tokens)
    assert all(t.is_punct is False for t in tokens)


def test_connector_punctuation_is_not_dropped():
    text = "foo_bar"
    tokens = tokenize_segmentation(text)
    assert [t.text for t in tokens] == ["foo", "_", "bar"]
    assert [(t.start, t.end) for t in tokens] == [(0, 3), (3, 4), (4, 7)]
    _assert_ordered_spans(text, tokens)
    connector = tokens[1]
    assert connector.is_punct is True
    assert connector.lemma == "_"
    assert (connector.pos, connector.tag) == ("NOUN", "X")
    single = tokenize_segmentation("_")
    assert [t.text for t in single] == ["_"]
    assert [(t.start, t.end) for t in single] == [(0, 1)]


def test_function_word_pos_and_structural_defaults():
    tokens = tokenize_segmentation("I want to take care of it")
    assert [t.text for t in tokens] == ["I", "want", "to", "take", "care", "of", "it"]
    assert [t.pos for t in tokens] == [
        "PRON",
        "NOUN",
        "ADP",
        "NOUN",
        "NOUN",
        "ADP",
        "PRON",
    ]
    assert tokens[0].lemma == "i"
    assert tokens[2].lemma == "to"
    assert all(t.dep is None for t in tokens)
    assert all(t.head is None for t in tokens)
    assert all(t.is_punct is False for t in tokens)


def test_irregular_lemmas():
    text = "took taken went gone was were been did done had has is are am uses used"
    tokens = tokenize_segmentation(text)
    assert [t.text for t in tokens] == [
        "took",
        "taken",
        "went",
        "gone",
        "was",
        "were",
        "been",
        "did",
        "done",
        "had",
        "has",
        "is",
        "are",
        "am",
        "uses",
        "used",
    ]
    assert [t.lemma for t in tokens] == [
        "take",
        "take",
        "go",
        "go",
        "be",
        "be",
        "be",
        "do",
        "do",
        "have",
        "have",
        "be",
        "be",
        "be",
        "use",
        "use",
    ]


def test_suffix_morphology_pos():
    text = "quickly running played famous hopeful active national happy friend"
    tokens = tokenize_segmentation(text)
    assert [t.text for t in tokens] == [
        "quickly",
        "running",
        "played",
        "famous",
        "hopeful",
        "active",
        "national",
        "happy",
        "friend",
    ]
    assert [t.pos for t in tokens] == [
        "ADV",
        "VERB",
        "VERB",
        "ADJ",
        "ADJ",
        "ADJ",
        "ADJ",
        "ADJ",
        "NOUN",
    ]
    assert tokens[-1].tag == "X"


def test_non_word_tokens_use_default_x_noun():
    text = "took 3.14 % zzz"
    tokens = tokenize_segmentation(text)
    _assert_ordered_spans(text, tokens)
    assert [t.text for t in tokens] == ["took", "3.14", "%", "zzz"]
    assert tokens[0].lemma == "take"
    assert [t.pos for t in tokens] == ["NOUN", "NOUN", "NOUN", "NOUN"]
    assert [t.tag for t in tokens] == ["X", "X", "X", "X"]
    assert [t.is_punct for t in tokens] == [False, False, True, False]


def test_display_tokenizer_unchanged():
    from bettertranslator.services.tokenizer import tokenize_line

    assert tokenize_line('He said, "Don\'t stop!"') == [
        "He",
        "said,",
        "\"Don't",
        'stop!"',
    ]


def test_phrase_types_contract_and_frozen():
    token = SegToken(
        text="go",
        start=10,
        end=12,
        lemma="go",
        pos="VERB",
        tag="VB",
        dep=None,
        head=None,
        is_punct=False,
    )
    chunk = PhraseChunk(text="I want to", start=0, end=9, token_start=0, token_end=3)
    assert chunk.mwe_level is None
    phrase = PhraseInput(i=0, text="I want to", start=0, end=9, token_start=0, token_end=3)
    key = SegmentationKey(
        segmentation_version="phrase-v1",
        dictionary_version="mwe-v1",
        scoring_version="score-v1",
        model_version="en_core_web_sm-3.8.0",
        engine="spacy",
    )
    analysis = LineAnalysis(tokens=(token,), engine="fallback", model_version="fallback")
    assert analysis.tokens == (token,)
    assert (phrase.i, phrase.start, phrase.end) == (0, 0, 9)
    assert key.engine == "spacy"

    core = CoreSegmentation(
        text="I want to go",
        tokens=(token,),
        chunks=(chunk,),
        hard_mwe_spans=(),
        engine="fallback",
        segmentation_version="phrase-v1",
        dictionary_version="mwe-v1",
        scoring_version="score-v1",
        model_version="fallback",
    )
    line = SegmentedLine(
        line_id=7,
        text=core.text,
        tokens=core.tokens,
        chunks=core.chunks,
        hard_mwe_spans=core.hard_mwe_spans,
        engine=core.engine,
        segmentation_version=core.segmentation_version,
        dictionary_version=core.dictionary_version,
        scoring_version=core.scoring_version,
        model_version=core.model_version,
    )
    assert line.line_id == 7
    assert line.chunks == (chunk,)

    with pytest.raises(FrozenInstanceError):
        token.text = "went"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        line.line_id = 8  # type: ignore[misc]
