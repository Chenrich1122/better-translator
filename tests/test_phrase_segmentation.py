"""Rule-level tests for scored DP phrase segmentation and its lifecycle."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import replace

import pytest

from bettertranslator.services.errors import SegmentationIntegrityError
from bettertranslator.services.llm_contract import LineInput
from bettertranslator.services.phrase_analyzer import FallbackAnalyzer, LineAnalysis
from bettertranslator.services.phrase_mwe import MweMatcher
from bettertranslator.services.phrase_scoring import (
    DEFAULT_WEIGHTS,
    HARD_BREAK_PUNCTUATION,
    SCORING_HASH,
    SCORING_VERSION,
    ScoringConfig,
    candidate_allowed,
    is_hard_break_token,
)
from bettertranslator.services.phrase_segmentation import (
    PhraseSegmenter,
    get_default_segmenter,
)
from bettertranslator.services.phrase_types import SegToken
from bettertranslator.services.segmentation_tokenizer import tokenize_segmentation

# Deterministic POS/tag overrides used by the fake analyzer.  The fallback
# tokenizer provides spans/lemmas; these overrides make the rule tests
# independent from the fallback's intentionally crude morphology.
_POS_OVERRIDES: dict[str, tuple[str, str]] = {
    "build": ("VERB", "VB"),
    "work": ("VERB", "VB"),
    "want": ("VERB", "VBP"),
    "go": ("VERB", "VB"),
    "look": ("VERB", "VBP"),
    "explained": ("VERB", "VBD"),
    "uses": ("VERB", "VBZ"),
    "improves": ("VERB", "VBZ"),
    "reduced": ("VERB", "VBD"),
    "took": ("VERB", "VBD"),
    "allow": ("VERB", "VB"),
    "read": ("VERB", "VB"),
    "can": ("AUX", "MD"),
    "weren't": ("AUX", "VBD"),
    "is": ("AUX", "VBZ"),
    "important": ("ADJ", "JJ"),
    "new": ("ADJ", "JJ"),
    "ready": ("ADJ", "JJ"),
    "interested": ("ADJ", "JJ"),
    "remote": ("ADJ", "JJ"),
    "final": ("ADJ", "JJ"),
    "machine": ("NOUN", "NN"),
    "learning": ("NOUN", "NN"),
    "professor": ("NOUN", "NN"),
    "students": ("NOUN", "NNS"),
    "data": ("NOUN", "NNS"),
    "team": ("NOUN", "NN"),
    "visualisation": ("NOUN", "NN"),
    "dashboards": ("NOUN", "NNS"),
    "algorithm": ("NOUN", "NN"),
    "accuracy": ("NOUN", "NN"),
    "model": ("NOUN", "NN"),
    "exam": ("NOUN", "NN"),
    "system": ("NOUN", "NN"),
    "network": ("NOUN", "NN"),
    "classifier": ("NOUN", "NN"),
    "result": ("NOUN", "NN"),
    "results": ("NOUN", "NNS"),
    "care": ("NOUN", "NN"),
    "features": ("NOUN", "NNS"),
    "pressure": ("NOUN", "NN"),
    "drug": ("NOUN", "NN"),
    "trials": ("NOUN", "NNS"),
    "patients": ("NOUN", "NNS"),
}


class FakeAnalyzer:
    """Tokenizer plus explicit POS overrides and strict copula dependencies."""

    def __init__(self, engine: str = "spacy") -> None:
        self.engine = engine

    def analyze(self, text: str) -> LineAnalysis:
        tokens: list[SegToken] = []
        for token in tokenize_segmentation(text):
            pos, tag = _POS_OVERRIDES.get(token.text.casefold(), (token.pos, token.tag))
            tokens.append(replace(token, pos=pos, tag=tag))
        enriched: list[SegToken] = []
        for index, token in enumerate(tokens):
            if token.pos == "ADJ" and index > 0 and tokens[index - 1].pos == "AUX":
                token = replace(token, dep="acomp", head=index - 1)
            enriched.append(token)
        predicate = next(
            (index for index, token in enumerate(enriched) if token.pos in {"VERB", "AUX"}),
            None,
        )
        if predicate is not None:
            subject = next(
                (
                    index
                    for index, token in enumerate(enriched[:predicate])
                    if token.pos in {"NOUN", "PROPN", "PRON"}
                ),
                None,
            )
            if subject is not None:
                enriched[subject] = replace(enriched[subject], dep="nsubj", head=predicate)
        return LineAnalysis(tokens=tuple(enriched), engine="spacy", model_version="fake-model-v1")


@pytest.fixture()
def fake_analyzer() -> FakeAnalyzer:
    return FakeAnalyzer()


@pytest.fixture()
def matcher() -> MweMatcher:
    return MweMatcher()


@pytest.fixture()
def scoring() -> ScoringConfig:
    return ScoringConfig()


def chunk_texts(segmenter: PhraseSegmenter, text: str) -> list[str]:
    return [chunk.text for chunk in segmenter.segment_line(text).chunks]


def brute_force_boundaries(
    text: str,
    analysis: LineAnalysis,
    matcher: MweMatcher,
    scoring: ScoringConfig,
) -> list[int]:
    tokens = analysis.tokens
    n = len(tokens)
    memo: dict[int, tuple[int, int, tuple[int, ...]]] = {}

    def solve(i: int) -> tuple[int, int, tuple[int, ...]]:
        if i == n:
            return (0, 0, ())
        if i in memo:
            return memo[i]
        options: list[tuple[int, int, tuple[int, ...]]] = []
        for j in range(i + 1, min(n, i + scoring.max_tokens) + 1):
            if not candidate_allowed(i, j, tokens, matcher):
                continue
            score, count, bounds = solve(j)
            new_bounds = bounds if i == 0 else (i, *bounds)
            options.append(
                (
                    scoring.score(i, j, tokens, matcher) + score,
                    count + 1,
                    new_bounds,
                )
            )
        best = max(options, key=lambda item: (item[0], -item[1], tuple(-b for b in item[2])))
        memo[i] = best
        return best

    return list(solve(0)[2])


# ---------------------------------------------------------------------------
# Brief-locked rule tests
# ---------------------------------------------------------------------------


def test_preposition_and_predicate_collocations(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    chunks = chunk_texts(
        segmenter, "The professor explained the new machine learning model to the students"
    )
    assert chunks[-2:] == ["to", "the students"]
    chunks = chunk_texts(segmenter, "The students weren't ready for the final exam")
    assert chunks[1] == "weren't ready for"
    chunks = chunk_texts(segmenter, "Remote workers can work from home")
    assert "can" in chunks
    assert "work from home" in chunks
    segmenter.close()


def test_technical_terms_are_not_split(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    chunks = chunk_texts(segmenter, "The system uses a convolutional neural network")
    assert chunks[-1] == "a convolutional neural network"
    chunks = chunk_texts(segmenter, "Work closely with the data team")
    assert chunks[:2] == ["Work closely with", "the data team"]
    segmenter.close()


def test_sentence_punctuation_is_a_separate_optional_chunk(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line("The students.")
    assert [chunk.text for chunk in result.chunks] == ["The students", "."]
    assert result.chunks[-1].gloss_optional is True
    assert validate_segmentation("The students.", result)
    for chunk in result.chunks:
        tokens = result.tokens[chunk.token_start : chunk.token_end]
        if len(tokens) > 1:
            assert not any(is_hard_break_token(token) for token in tokens)
    segmenter.close()


def test_hyphenated_technical_term_stays_whole(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    text = "Support day-to-day operations."
    result = segmenter.segment_line(text)
    chunks = [chunk.text for chunk in result.chunks]
    assert "day-to-day operations" in chunks
    assert chunks[-1] == "."
    assert validate_segmentation(text, result)
    segmenter.close()


def test_verb_object_to_groups(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    text = "Allow me to read the data."
    chunks = chunk_texts(segmenter, text)
    assert chunks[0] == "Allow me to"
    assert "read" in chunks
    assert validate_segmentation(text, segmenter.segment_line(text))
    segmenter.close()


def test_copula_complement_and_subject_are_translated(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    text = "The system is important ."
    result = segmenter.segment_line(text)
    assert [(chunk.text, chunk.gloss_optional) for chunk in result.chunks] == [
        ("The system", False),
        ("is important", False),
        (".", True),
    ]
    assert validate_segmentation(text, result)
    segmenter.close()


def test_single_modal_chunk_is_optional_but_subject_is_translated(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line("Remote workers can work from home")
    chunks = [chunk.text for chunk in result.chunks]
    assert "can" in chunks
    assert result.chunks[chunks.index("can")].gloss_optional is True
    assert result.chunks[0].text == "Remote workers"
    assert result.chunks[0].gloss_optional is False
    segmenter.close()


def test_function_word_chunks_are_gloss_optional(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line("Build data visualisation and dashboards")
    assert [(chunk.text, chunk.gloss_optional) for chunk in result.chunks] == [
        ("Build", False),
        ("data visualisation", False),
        ("and", True),
        ("dashboards", False),
    ]
    segmenter.close()


def test_tiebreak_prefers_fewer_chunks_then_earlier_boundaries(fake_analyzer, matcher):
    zero_weights = {name: 0 for name in DEFAULT_WEIGHTS}
    zero = ScoringConfig(weights=zero_weights, max_tokens=3)
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=zero)
    assert chunk_texts(segmenter, "a b c d") == ["a", "b c d"]
    segmenter.close()


def test_readiness_timeout_locks_fallback():
    class SlowLoader:
        def __call__(self):
            time.sleep(0.5)
            return FallbackAnalyzer()

    segmenter = PhraseSegmenter(analyzer_loader=SlowLoader(), readiness_timeout=0.01)
    segmenter.start_background()
    assert segmenter.wait_ready(0.01) is False
    assert segmenter.engine == "fallback"
    segmenter.close()


def test_start_background_returns_immediately():
    segmenter = PhraseSegmenter(analyzer_loader=lambda: FallbackAnalyzer(), readiness_timeout=0.01)
    started = time.monotonic()
    segmenter.start_background()
    assert time.monotonic() - started < 0.1
    segmenter.close()


def test_determinism_and_bruteforce(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    text = "The students weren't ready for the final exam"
    first = segmenter.segment_line(text)
    segmenter.clear_caches()
    second = segmenter.segment_line(text)
    assert first.chunks == second.chunks
    assert [chunk.token_start for chunk in first.chunks[1:]] == brute_force_boundaries(
        text, fake_analyzer.analyze(text), matcher, scoring
    )
    segmenter.close()


# ---------------------------------------------------------------------------
# Scoring, candidate legality and configuration
# ---------------------------------------------------------------------------


def test_default_weights_and_scoring_metadata():
    assert set(DEFAULT_WEIGHTS) == {
        "mwe_exact_hard",
        "mwe_exact_strong",
        "mwe_exact_soft",
        "technical_term",
        "modifier_chunk",
        "head_chunk",
        "predicate_verb",
        "modal_aux",
        "copula_predicate_collocation",
        "verb_adj_prep_collocation",
        "verb_object_to",
        "copula_complement",
        "coordinator_separate",
        "function_word_optional",
        "relative_that",
        "subject_predicate_merge_penalty",
        "split_technical_penalty",
        "split_collocation_penalty",
        "overlong_penalty",
    }
    assert all(isinstance(value, int) for value in DEFAULT_WEIGHTS.values())
    config = ScoringConfig()
    assert config.version == SCORING_VERSION == "score-v3"
    assert config.weight("verb_object_to") == 60
    assert config.weight("copula_complement") == 45
    assert len(config.content_hash) == len(SCORING_HASH) == 64
    assert config.content_hash == SCORING_HASH
    assert config.max_tokens == 10


def test_scoring_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        ScoringConfig(max_tokens=0)
    with pytest.raises(ValueError):
        ScoringConfig(weights={"not_a_weight": 1})
    with pytest.raises(ValueError):
        ScoringConfig(weights={"mwe_exact_hard": "100"})  # type: ignore[dict-item]


def test_candidate_allowed_enforces_hard_isolation(matcher):
    tokens = tokenize_segmentation("She took care of it")
    assert not candidate_allowed(0, 3, tokens, matcher)  # ends inside hard span
    assert not candidate_allowed(2, 4, tokens, matcher)  # starts inside hard span
    assert not candidate_allowed(0, 5, tokens, matcher)  # starts before isolate_before
    assert not candidate_allowed(1, 5, tokens, matcher)  # ends after isolate_after
    assert candidate_allowed(1, 4, tokens, matcher)


def test_hard_punctuation_is_only_a_single_token_chunk(matcher):
    tokens = tokenize_segmentation("dashboards .")
    assert not candidate_allowed(0, 2, tokens, matcher)
    assert candidate_allowed(0, 1, tokens, matcher)
    assert candidate_allowed(1, 2, tokens, matcher)
    students = tokenize_segmentation("students.")
    assert [token.text for token in students] == ["students", "."]
    assert not candidate_allowed(0, 2, students, matcher)
    assert candidate_allowed(0, 1, students, matcher)
    assert candidate_allowed(1, 2, students, matcher)
    # A period inside a number token is not a hard-break token.
    assert candidate_allowed(0, 1, tokenize_segmentation("1,240"), matcher)


def test_word_internal_connectors_stay_legal_inside_terms(matcher):
    for text in ("day-to-day operations", "CI/CD pipeline", "R&D team", "user_id field"):
        tokens = tokenize_segmentation(text)
        assert candidate_allowed(0, len(tokens), tokens, matcher), text
    hyphenated = tokenize_segmentation("day-to-day")
    assert not any(is_hard_break_token(token) for token in hyphenated)
    assert frozenset(".,;:!?…。，；：！？") == HARD_BREAK_PUNCTUATION


def test_safe_fallback_preserves_invariants(monkeypatch, fake_analyzer, matcher, scoring):
    from bettertranslator.services import phrase_segmentation as module

    monkeypatch.setattr(module, "_candidate_allowed", lambda *args, **kwargs: False)
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line("She took care of it.")
    assert [chunk.text for chunk in result.chunks] == ["She", "took care of", "it", "."]
    assert result.chunks[-1].gloss_optional is True
    assert validate_segmentation("She took care of it.", result)
    plain = segmenter.segment_line("plain words here")
    assert [chunk.text for chunk in plain.chunks] == ["plain words here"]
    assert validate_segmentation("plain words here", plain)
    segmenter.close()


# ---------------------------------------------------------------------------
# Rules: modifiers, function words, `to`, relative `that`, punctuation
# ---------------------------------------------------------------------------


def test_modifier_block_is_separate_from_technical_head(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    chunks = chunk_texts(
        segmenter, "The professor explained the new machine learning model to the students"
    )
    assert "the new" in chunks
    assert "machine learning model" in chunks
    assert chunks.index("the new") < chunks.index("machine learning model")
    segmenter.close()


def test_modifier_block_is_separate_from_generic_head(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    chunks = chunk_texts(segmenter, "The new algorithm improves the accuracy of the model")
    assert chunks[:3] == ["The new", "algorithm", "improves"]
    segmenter.close()


def test_fallback_engine_rules_predicates_modifiers_and_optional_words():
    segmenter = PhraseSegmenter(analyzer=FallbackAnalyzer())
    chunks = chunk_texts(
        segmenter, "The new algorithm improves the accuracy of the model significantly"
    )
    assert "The new" in chunks
    assert "algorithm" in chunks
    assert "improves" in chunks
    assert "the accuracy of" in chunks
    assert "significantly" in chunks
    assert not any("algorithm improves" in chunk for chunk in chunks)
    assert not any(chunk.startswith("The new algorithm") for chunk in chunks)

    chunks = chunk_texts(segmenter, "The system uses a convolutional neural network")
    assert "uses" in chunks
    assert "a convolutional neural network" in chunks
    assert not any("system uses" in chunk for chunk in chunks)

    result = segmenter.segment_line("Work closely with large datasets to build data visualisation")
    chunks = [chunk.text for chunk in result.chunks]
    assert "Work closely with" in chunks
    assert "large" in chunks
    assert "datasets" in chunks
    assert "build" in chunks
    assert "data visualisation" in chunks
    assert "to" in chunks
    assert result.chunks[chunks.index("to")].gloss_optional is True
    assert not any("build data visualisation" in chunk for chunk in chunks)

    result = segmenter.segment_line("Build data visualisation and dashboards")
    chunks = [chunk.text for chunk in result.chunks]
    assert chunks == ["Build", "data visualisation", "and", "dashboards"]
    assert result.chunks[chunks.index("and")].gloss_optional is True
    segmenter.close()


def test_subject_pronoun_and_clause_final_adverb(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    pronoun = segmenter.segment_line("I look forward to seeing you")
    assert pronoun.chunks[0].text == "I"
    assert pronoun.chunks[0].gloss_optional is False
    adverb = chunk_texts(segmenter, "The model improves significantly")
    assert adverb[-1] == "significantly"
    segmenter.close()


def test_function_words_are_individual_and_optional(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line("and or of to that")
    assert [chunk.text for chunk in result.chunks] == ["and", "or", "of", "to", "that"]
    assert all(chunk.gloss_optional for chunk in result.chunks)
    segmenter.close()


def test_infinitive_to_and_collocation(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    result = segmenter.segment_line(
        "The system uses a convolutional neural network to extract features"
    )
    chunks = [chunk.text for chunk in result.chunks]
    assert "to" in chunks
    assert "extract features" in chunks
    assert result.chunks[chunks.index("to")].gloss_optional is True
    segmenter.close()


def test_empty_and_punctuation_only_have_no_chunks(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    assert segmenter.segment_line("").chunks == ()
    assert segmenter.segment_line("   ").chunks == ()
    assert segmenter.segment_line("...").chunks == ()
    assert segmenter.segment_line("😀").chunks == ()
    segmenter.close()


def test_segmentation_integrity_error_contract():
    error = SegmentationIntegrityError()
    assert error.code == "internal"
    assert error.http_status == 500
    assert error.retryable is False


# ---------------------------------------------------------------------------
# Caching and line ids
# ---------------------------------------------------------------------------


class CountingAnalyzer:
    def __init__(self) -> None:
        self.analyzer = FakeAnalyzer()
        self.calls = 0

    def analyze(self, text: str) -> LineAnalysis:
        self.calls += 1
        return self.analyzer.analyze(text)


def test_cache_excludes_line_id_and_clear_caches(matcher, scoring):
    counting = CountingAnalyzer()
    segmenter = PhraseSegmenter(analyzer=counting, matcher=matcher, scoring=scoring)
    first = segmenter.segment_line("The students weren't ready for the final exam", line_id=1)
    second = segmenter.segment_line("The students weren't ready for the final exam", line_id=2)
    assert counting.calls == 1
    assert first.chunks == second.chunks
    assert (first.line_id, second.line_id) == (1, 2)
    segmenter.clear_caches()
    third = segmenter.segment_line("The students weren't ready for the final exam", line_id=3)
    assert counting.calls == 2
    assert third.chunks == first.chunks
    segmenter.close()


def test_segment_lines_returns_one_result_per_input(matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=FakeAnalyzer(), matcher=matcher, scoring=scoring)
    lines = [
        LineInput(id=3, text="Work closely with the data team", tokens=[]),
        LineInput(id=7, text="Build data visualisation and dashboards", tokens=[]),
    ]
    results = segmenter.segment_lines(lines)
    assert [result.line_id for result in results] == [3, 7]
    assert [chunk.text for chunk in results[0].chunks][:2] == [
        "Work closely with",
        "the data team",
    ]
    segmenter.close()


class CountingLoader:
    def __init__(self) -> None:
        self.calls = 0
        self.analyzer = FakeAnalyzer()

    def __call__(self):
        self.calls += 1
        return self.analyzer


class RecordingAnalyzer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def analyze(self, text: str) -> LineAnalysis:
        self.calls.append((text, threading.current_thread().name))
        return LineAnalysis(
            tokens=tokenize_segmentation(text),
            engine="fallback",
            model_version="recording-v1",
        )


def test_background_loader_is_called_once_and_warms_the_model(matcher, scoring):
    loader = CountingLoader()
    segmenter = PhraseSegmenter(
        analyzer_loader=loader, matcher=matcher, scoring=scoring, readiness_timeout=2.0
    )
    segmenter.start_background()
    segmenter.start_background()
    assert segmenter.wait_ready(2.0) is True
    assert loader.calls == 1
    segmenter.segment_lines(
        [
            LineInput(id=0, text="The cat.", tokens=[]),
            LineInput(id=1, text="The cat.", tokens=[]),
        ]
    )
    assert loader.calls == 1
    segmenter.close()


def test_background_loader_warms_model_on_its_own_thread(matcher, scoring):
    recorder = RecordingAnalyzer()
    segmenter = PhraseSegmenter(
        analyzer_loader=lambda: recorder,
        matcher=matcher,
        scoring=scoring,
        readiness_timeout=2.0,
    )
    segmenter.start_background()
    assert segmenter.wait_ready(2.0) is True
    assert recorder.calls
    warm_text, thread_name = recorder.calls[0]
    assert warm_text == ""
    assert thread_name.startswith("phrase-segmenter")
    assert segmenter.engine == "fallback"
    assert segmenter.model_version == "recording-v1"
    segmenter.close()


def test_loader_failure_locks_fallback_and_segments(matcher, scoring):
    def broken_loader():
        raise RuntimeError("model missing")

    segmenter = PhraseSegmenter(
        analyzer_loader=broken_loader, matcher=matcher, scoring=scoring, readiness_timeout=2.0
    )
    segmenter.start_background()
    assert segmenter.wait_ready(2.0) is True
    assert segmenter.engine == "fallback"
    result = segmenter.segment_line("She took care of it.")
    assert result.engine == "fallback"
    assert validate_segmentation("She took care of it.", result)
    segmenter.close()


def test_warmup_failure_locks_fallback(matcher, scoring):
    class BrokenAnalyzer:
        def analyze(self, text: str) -> LineAnalysis:
            raise RuntimeError("warm-up failed")

    segmenter = PhraseSegmenter(
        analyzer_loader=lambda: BrokenAnalyzer(),
        matcher=matcher,
        scoring=scoring,
        readiness_timeout=2.0,
    )
    segmenter.start_background()
    assert segmenter.wait_ready(2.0) is True
    assert segmenter.engine == "fallback"
    assert validate_segmentation(
        "She took care of it.", segmenter.segment_line("She took care of it.")
    )
    segmenter.close()


def test_late_loader_success_does_not_switch_engine(matcher, scoring):
    release = threading.Event()
    entered = threading.Event()
    warmed_up = threading.Event()

    class LateAnalyzer:
        def analyze(self, text: str) -> LineAnalysis:
            warmed_up.set()
            return LineAnalysis(tokens=(), engine="spacy", model_version="late-v1")

    def slow_loader():
        entered.set()
        release.wait(2.0)
        return LateAnalyzer()

    segmenter = PhraseSegmenter(
        analyzer_loader=slow_loader,
        matcher=matcher,
        scoring=scoring,
        readiness_timeout=0.01,
    )
    segmenter.start_background()
    assert entered.wait(1.0) is True
    assert segmenter.wait_ready(0.01) is False
    assert segmenter.engine == "fallback"
    release.set()
    assert warmed_up.wait(1.0) is True
    assert segmenter.engine == "fallback"
    assert segmenter.model_version == "fallback-v1"
    segmenter.close()


def test_get_default_segmenter_is_a_lazy_singleton():
    first = get_default_segmenter()
    second = get_default_segmenter()
    assert first is second
    # Construction must not start the loader or import/load spaCy.
    assert first.engine == "fallback"


def test_get_default_segmenter_creation_does_not_import_spacy():
    code = (
        "import sys; "
        "from bettertranslator.services.phrase_segmentation import get_default_segmenter; "
        "segmenter = get_default_segmenter(); "
        "assert segmenter.engine == 'fallback'; "
        "assert 'spacy' not in sys.modules; "
        "segmenter.close()"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# ---------------------------------------------------------------------------
# Test-side validation helpers (also used by the property suite)
# ---------------------------------------------------------------------------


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


def test_validation_helper_covers_text(fake_analyzer, matcher, scoring):
    segmenter = PhraseSegmenter(analyzer=fake_analyzer, matcher=matcher, scoring=scoring)
    text = "The professor explained the new machine learning model to the students"
    result = segmenter.segment_line(text)
    assert validate_segmentation(text, result)
    for hard_start, hard_end in result.hard_mwe_spans:
        assert not any(
            hard_start < offset < hard_end for offset in boundary_offsets(text, result.chunks)
        )
    segmenter.close()


def test_noun_subject_is_translated_by_fallback_engine():
    segmenter = PhraseSegmenter(analyzer=FallbackAnalyzer())
    result = segmenter.segment_line("A coordinate system")
    assert [chunk.text for chunk in result.chunks] == ["A", "coordinate", "system"]
    assert all(chunk.gloss_optional is False for chunk in result.chunks)
    segmenter.close()
