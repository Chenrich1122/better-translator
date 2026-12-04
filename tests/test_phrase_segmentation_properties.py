"""Property-based invariants for phrase segmentation (Task 5)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from bettertranslator.services.phrase_analyzer import FallbackAnalyzer, LineAnalysis
from bettertranslator.services.phrase_scoring import (
    FUNCTION_OPTIONAL_WORDS,
    is_hard_break_token,
)
from bettertranslator.services.phrase_segmentation import PhraseSegmenter
from bettertranslator.services.phrase_types import SegToken
from bettertranslator.services.segmentation_tokenizer import tokenize_segmentation

_VERB_SURFACES = {
    "build": ("VERB", "VB"),
    "work": ("VERB", "VB"),
    "uses": ("VERB", "VBZ"),
    "explained": ("VERB", "VBD"),
    "can": ("AUX", "MD"),
    "weren't": ("AUX", "VBD"),
}


class SpacyLikeAnalyzer:
    """Deterministic stand-in for the spaCy engine in property tests."""

    def analyze(self, text: str) -> LineAnalysis:
        tokens: list[SegToken] = []
        for token in tokenize_segmentation(text):
            pos, tag = _VERB_SURFACES.get(token.text.casefold(), (token.pos, token.tag))
            tokens.append(replace(token, pos=pos, tag=tag))
        return LineAnalysis(tokens=tuple(tokens), engine="spacy", model_version="fake-model-v1")


@pytest.fixture(scope="module")
def fallback_segmenter():
    segmenter = PhraseSegmenter(analyzer=FallbackAnalyzer())
    yield segmenter
    segmenter.close()


@pytest.fixture(scope="module")
def spacy_like_segmenter():
    segmenter = PhraseSegmenter(analyzer=SpacyLikeAnalyzer())
    yield segmenter
    segmenter.close()


def validate_segmentation(text: str, result) -> bool:
    tokens = result.tokens
    chunks = result.chunks
    for token in tokens:
        assert text[token.start : token.end] == token.text
    has_alnum = any(any(char.isalnum() for char in token.text) for token in tokens)
    if not has_alnum:
        assert chunks == ()
        return True
    assert chunks, "non-empty text must be covered by chunks"
    cursor = 0
    previous_end = -1
    for chunk in chunks:
        assert 0 <= chunk.start < chunk.end <= len(text)
        assert text[chunk.start : chunk.end] == chunk.text
        assert chunk.token_start == cursor
        assert chunk.token_end > chunk.token_start
        assert chunk.start == tokens[chunk.token_start].start
        assert chunk.end == tokens[chunk.token_end - 1].end
        assert chunk.start >= previous_end
        previous_end = chunk.end
        cursor = chunk.token_end
    assert cursor == len(tokens)
    for hard_start, hard_end in result.hard_mwe_spans:
        for chunk in chunks:
            assert not (hard_start < chunk.start < hard_end)
            assert not (hard_start < chunk.end < hard_end)
    return True


def boundary_offsets(text: str, chunks) -> set[int]:
    del text
    return {chunk.start for chunk in chunks[1:]}


def assert_valid(text: str, result) -> None:
    assert validate_segmentation(text, result)
    for chunk in result.chunks:
        assert text[chunk.start : chunk.end] == chunk.text
        chunk_tokens = result.tokens[chunk.token_start : chunk.token_end]
        hard = [token for token in chunk_tokens if is_hard_break_token(token)]
        if hard:
            # Sentence punctuation is always its own single-token chunk.
            assert len(chunk_tokens) == 1, (text, chunk.text)
            assert chunk.gloss_optional
        content = [token for token in chunk_tokens if not token.is_punct]
        if not content:
            assert chunk.gloss_optional, (text, chunk.text)
        elif len(content) == 1:
            token = content[0]
            if token.text.casefold() in FUNCTION_OPTIONAL_WORDS or token.pos == "AUX":
                assert chunk.gloss_optional, (text, chunk.text)


@settings(max_examples=50, deadline=None)
@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200))
@example("")
@example("   \t\n")
@example("😀 cat")
@example("你好，世界")
@example('Dr. Smith said, "Don\'t stop!"')
@example("Version 3.5% of users")
@example("and or of to that")
@example("a-" * 100)
@example("The students.")
@example("Allow me to read the data.")
@example("The system is important .")
@example("Support day-to-day operations.")
@example("The total was 1,240.50.")
def test_segmentation_invariants_fallback(fallback_segmenter, text):
    result = fallback_segmenter.segment_line(text)
    assert_valid(text, result)
    assert fallback_segmenter.segment_line(text) == result


@settings(max_examples=50, deadline=None)
@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200))
@example("The system uses a convolutional neural network")
@example("They weren't ready for the exam")
@example("machine learning and data pipelines")
@example("The system is important.")
@example("Allow me to read.")
@example("day-to-day operations.")
def test_segmentation_invariants_spacy_like(spacy_like_segmenter, text):
    result = spacy_like_segmenter.segment_line(text)
    assert_valid(text, result)
    assert spacy_like_segmenter.segment_line(text) == result


@settings(max_examples=20, deadline=None)
@given(
    st.sampled_from(
        [
            "I want to go",
            "She took care of it.",
            "He is interested in learning",
            "I look forward to seeing you",
        ]
    )
)
def test_hard_mwe_not_split_by_fallback(fallback_segmenter, text):
    result = fallback_segmenter.segment_line(text)
    assert all(
        not any(start < boundary < end for start, end in result.hard_mwe_spans)
        for boundary in boundary_offsets(text, result.chunks)
    )


@settings(max_examples=20, deadline=None)
@given(
    st.sampled_from(
        [
            "She took care of it.",
            "I look forward to seeing you",
            "They worked from home",
        ]
    )
)
def test_cache_clear_is_deterministic(fallback_segmenter, text):
    first = fallback_segmenter.segment_line(text)
    fallback_segmenter.clear_caches()
    second = fallback_segmenter.segment_line(text)
    assert first == second


def test_forced_safe_fallback_invariants(monkeypatch):
    from bettertranslator.services import phrase_segmentation as module

    monkeypatch.setattr(module, "_candidate_allowed", lambda *args, **kwargs: False)
    segmenter = PhraseSegmenter(analyzer=FallbackAnalyzer())
    for text in ("She took care of it.", "plain words only", "😀 cat", "..."):
        result = segmenter.segment_line(text)
        assert_valid(text, result)
    segmenter.close()
