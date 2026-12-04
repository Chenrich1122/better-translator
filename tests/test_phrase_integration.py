"""Real-model integration tests for the spaCy analyzer.

These are marked ``integration`` and excluded by the default ``addopts``.
Run them explicitly with ``uv run pytest -m integration -v``.  The model is a
project dependency, so a missing model must fail (never skip) this path.
"""

from __future__ import annotations

import pytest

from bettertranslator.services.phrase_analyzer import (
    MODEL_VERSION,
    SpaCyAnalyzer,
    build_spacy_analyzer,
)
from bettertranslator.services.phrase_mwe import MweMatcher
from bettertranslator.services.phrase_segmentation import PhraseSegmenter

pytestmark = pytest.mark.integration


def test_real_spacy_parses_required_examples():
    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    analyzer = SpaCyAnalyzer(loader=lambda: nlp)
    text = "I look forward to seeing you again"
    analysis = analyzer.analyze(text)
    assert analysis.engine == "spacy"
    assert analysis.model_version == MODEL_VERSION
    assert analysis.tokens[1].lemma == "look"
    assert analysis.tokens[3].pos == "ADP"
    assert analysis.tokens[3].dep in {"prep", "aux"}
    for token in analysis.tokens:
        assert text[token.start : token.end] == token.text
        assert token.dep is not None
        assert token.head is not None


def test_build_spacy_analyzer_loads_real_model():
    analyzer = build_spacy_analyzer()()
    analysis = analyzer.analyze("She took care of it.")
    assert analysis.engine == "spacy"
    assert analysis.model_version == MODEL_VERSION
    assert [t.text for t in analysis.tokens] == ["She", "took", "care", "of", "it", "."]
    assert analysis.tokens[1].lemma == "take"
    for token in analysis.tokens:
        assert "She took care of it."[token.start : token.end] == token.text


def test_real_spacy_copula_predicate_collocations():
    """Task 3's strict ``ADJ/acomp/AUX-head`` copula branch on real parses.

    Both anchors parse as ``ADJ/acomp`` with an ``AUX`` head, so no fallback
    widening of ``_copula_context`` is needed or allowed.
    """

    import spacy

    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    analyzer = SpaCyAnalyzer(loader=lambda: nlp)
    matcher = MweMatcher()
    cases = [
        ("He is interested in learning", "interested-in"),
        ("They weren't ready for the exam", "ready-for"),
    ]
    for text, entry_id in cases:
        analysis = analyzer.analyze(text)
        match = next(
            item
            for item in matcher.match(analysis.tokens)
            if item.entry_id == entry_id and item.contiguous
        )
        assert match.level == "strong"

    segmenter = PhraseSegmenter(analyzer=analyzer, matcher=matcher)
    interested = segmenter.segment_line("He is interested in learning")
    assert any(chunk.text.endswith("interested in") for chunk in interested.chunks)
    ready = segmenter.segment_line("They weren't ready for the exam")
    assert any(chunk.text.endswith("ready for") for chunk in ready.chunks)
    for text, entry_id, result in (
        ("He is interested in learning", "interested-in", interested),
        ("They weren't ready for the exam", "ready-for", ready),
    ):
        analysis = analyzer.analyze(text)
        match = next(
            item
            for item in matcher.match(analysis.tokens)
            if item.entry_id == entry_id and item.contiguous
        )
        boundaries = {chunk.token_start for chunk in result.chunks[1:]}
        assert all(not (match.start < boundary < match.end) for boundary in boundaries)
    segmenter.close()
