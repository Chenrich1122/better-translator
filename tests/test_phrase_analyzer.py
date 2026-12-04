"""Task 4 analyzer tests using fake spaCy objects (no real model)."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from bettertranslator import __main__ as launcher
from bettertranslator.services.phrase_analyzer import (
    FALLBACK_MODEL_VERSION,
    MODEL_VERSION,
    SEGMENTATION_VERSION,
    Analyzer,
    FallbackAnalyzer,
    SpaCyAnalyzer,
    build_spacy_analyzer,
)

TEXT = "I want to go"


class FakeToken:
    def __init__(self, text, idx, lemma, pos, tag, dep, head, is_punct=False):
        self.text = text
        self.idx = idx
        self.lemma_ = lemma
        self.pos_ = pos
        self.tag_ = tag
        self.dep_ = dep
        self.head = SimpleNamespace(i=head)
        self.is_punct = is_punct


class FakeDoc(list):
    pass


def make_doc() -> FakeDoc:
    return FakeDoc(
        [
            FakeToken("I", 0, "I", "PRON", "PRP", "nsubj", 1),
            FakeToken("want", 2, "want", "VERB", "VBP", "ROOT", 1),
            FakeToken("to", 7, "to", "PART", "TO", "aux", 3),
            FakeToken("go", 10, "go", "VERB", "VB", "xcomp", 1),
        ]
    )


def test_spacy_analyzer_maps_tokens_and_heads():
    doc = make_doc()
    analyzer = SpaCyAnalyzer(loader=lambda: lambda text: doc)
    analysis = analyzer.analyze(TEXT)
    assert [t.text for t in analysis.tokens] == ["I", "want", "to", "go"]
    assert analysis.tokens[2].pos == "PART"
    assert analysis.tokens[2].head == 3
    assert analysis.engine == "spacy"
    assert analysis.model_version == MODEL_VERSION
    for token in analysis.tokens:
        assert TEXT[token.start : token.end] == token.text
        assert token.dep is not None and token.head is not None


def test_fallback_is_deterministic_and_punctuation_separate():
    analyzer = FallbackAnalyzer()
    first = analyzer.analyze("She took care of it.")
    second = analyzer.analyze("She took care of it.")
    assert first == second
    assert [t.text for t in first.tokens] == ["She", "took", "care", "of", "it", "."]
    for token in first.tokens:
        assert "She took care of it."[token.start : token.end] == token.text


def test_fallback_metadata_and_lemma():
    analysis = FallbackAnalyzer().analyze("She took care of it.")
    assert analysis.engine == "fallback"
    assert analysis.model_version == FALLBACK_MODEL_VERSION
    assert analysis.tokens[1].lemma == "take"
    assert all(token.dep is None and token.head is None for token in analysis.tokens)


def test_fallback_refines_context_free_pos_and_lemma():
    analysis = FallbackAnalyzer().analyze(
        "The system uses large datasets to build data visualisation"
    )
    by_text = {token.text: token for token in analysis.tokens}
    assert (by_text["uses"].lemma, by_text["uses"].pos, by_text["uses"].tag) == (
        "use",
        "VERB",
        "VBZ",
    )
    assert (by_text["build"].pos, by_text["build"].tag) == ("VERB", "VB")
    assert (by_text["large"].pos, by_text["large"].tag) == ("ADJ", "JJ")

    analysis = FallbackAnalyzer().analyze("The new algorithm improves the accuracy of the model")
    by_text = {token.text: token for token in analysis.tokens}
    assert (by_text["improves"].lemma, by_text["improves"].pos) == ("improve", "VERB")
    assert by_text["improves"].tag == "VBZ"
    assert by_text["new"].pos == "ADJ"
    assert by_text["accuracy"].pos == "NOUN"


def test_version_constants():
    assert SEGMENTATION_VERSION == "phrase-v2"
    assert MODEL_VERSION == "en_core_web_sm-3.8.0"
    assert FALLBACK_MODEL_VERSION == "fallback-v1"


def test_analyzers_satisfy_protocol():
    assert isinstance(FallbackAnalyzer(), Analyzer)
    assert isinstance(SpaCyAnalyzer(loader=lambda: lambda text: FakeDoc()), Analyzer)


def test_spacy_analyzer_loads_model_once():
    calls: list[int] = []

    def load():
        calls.append(1)
        return lambda text: make_doc()

    analyzer = SpaCyAnalyzer(loader=load)
    assert calls == []
    analyzer.analyze(TEXT)
    analyzer.analyze(TEXT)
    assert calls == [1]


def test_empty_text_yields_no_tokens():
    assert FallbackAnalyzer().analyze("").tokens == ()
    analyzer = SpaCyAnalyzer(loader=lambda: lambda text: FakeDoc())
    assert analyzer.analyze("").tokens == ()


def test_build_spacy_analyzer_imports_at_call_and_loads_lazily(monkeypatch):
    calls: list[tuple[str, list[str]]] = []

    def fake_load(name, disable):
        calls.append((name, disable))
        return lambda text: make_doc()

    fake_spacy = SimpleNamespace(load=fake_load)
    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

    factory = build_spacy_analyzer()
    assert calls == []
    analyzer = factory()
    assert isinstance(analyzer, SpaCyAnalyzer)
    assert calls == []
    analysis = analyzer.analyze(TEXT)
    assert calls == [("en_core_web_sm", ["ner"])]
    assert [t.text for t in analysis.tokens] == ["I", "want", "to", "go"]


def test_importing_phrase_analyzer_does_not_import_spacy():
    code = (
        "import sys; "
        "import bettertranslator.services.phrase_analyzer; "
        "assert 'spacy' not in sys.modules, 'phrase analyzer imported spaCy eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_word_only_create_app_does_not_import_spacy(tmp_path):
    code = (
        "import os, sys; "
        f"os.environ['BETTERTRANSLATOR_CONFIG_DIR'] = r'{tmp_path}/config'; "
        "import bettertranslator.api as api; "
        "from bettertranslator.services.cache import TranslationCache; "
        f"api.create_app(api_token='t', cache=TranslationCache(r'{tmp_path}/c.db')); "
        "assert 'spacy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_required_modules_exclude_spacy_and_model():
    assert "spacy" not in launcher.REQUIRED_MODULES
    assert "en_core_web_sm" not in launcher.REQUIRED_MODULES


def test_missing_phrase_model_is_a_nonfatal_warning(monkeypatch):
    def find_spec(name):
        return None if name == "en_core_web_sm" else object()

    monkeypatch.setattr(launcher, "_find_spec", find_spec)
    assert launcher.preflight() == []
    warnings = launcher.preflight_warnings()
    assert len(warnings) == 1
    assert "en_core_web_sm" in warnings[0]


def test_no_phrase_model_warning_when_model_is_present(monkeypatch):
    monkeypatch.setattr(launcher, "_find_spec", lambda name: object())
    assert launcher.preflight_warnings() == []
