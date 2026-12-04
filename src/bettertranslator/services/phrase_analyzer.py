"""Lazy spaCy analyzer and deterministic fallback for phrase segmentation.

The module has no top-level spaCy import: importing it (for example while the
app boots in Word Mode) must not import spaCy.  ``build_spacy_analyzer()``
returns a factory that imports spaCy and constructs a :class:`SpaCyAnalyzer`
only when the factory itself is called -- Task 5 runs that factory on its
single background loader thread.  The spaCy model is loaded when the
analyzer's ``loader`` is first invoked by :meth:`SpaCyAnalyzer.analyze`.

The fallback analyzer is deterministic and shares the canonical tokenizer with
the rest of the phrase pipeline.  It reports ``engine="fallback"`` and
``model_version=FALLBACK_MODEL_VERSION``; it must never claim the spaCy model
version.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

from .phrase_types import LineAnalysis, SegToken
from .segmentation_tokenizer import tokenize_segmentation

__all__ = [
    "FALLBACK_MODEL_VERSION",
    "MODEL_VERSION",
    "SEGMENTATION_VERSION",
    "SPACY_MODEL_NAME",
    "Analyzer",
    "FallbackAnalyzer",
    "SpaCyAnalyzer",
    "build_spacy_analyzer",
]

SEGMENTATION_VERSION = "phrase-v2"
MODEL_VERSION = "en_core_web_sm-3.8.0"
FALLBACK_MODEL_VERSION = "fallback-v1"
SPACY_MODEL_NAME = "en_core_web_sm"

# Context-free tokenization cannot distinguish noun/verb/adjective uses of the
# same surface (``uses``/``improves``/``build`` are defaulted to NOUN, while
# ``accuracy`` matches the ``-y`` adjective heuristic).  The fallback analyzer
# refines those POS/tag/lemma values with compact closed-class lexicons and
# morphology.  This stays deterministic and never runs for the spaCy engine.
_FALLBACK_VERB_LEMMAS = frozenset(
    {
        "achieve",
        "add",
        "address",
        "affect",
        "align",
        "allow",
        "analyse",
        "analyze",
        "annotate",
        "apply",
        "assist",
        "automate",
        "build",
        "calculate",
        "cause",
        "classify",
        "clean",
        "cluster",
        "collaborate",
        "collect",
        "communicate",
        "compare",
        "compute",
        "configure",
        "consider",
        "consist",
        "contribute",
        "control",
        "coordinate",
        "create",
        "decrease",
        "define",
        "delete",
        "deliver",
        "deploy",
        "describe",
        "design",
        "detect",
        "determine",
        "develop",
        "discuss",
        "drive",
        "edit",
        "enable",
        "ensure",
        "estimate",
        "evaluate",
        "exist",
        "explain",
        "extract",
        "facilitate",
        "filter",
        "find",
        "follow",
        "generate",
        "go",
        "handle",
        "help",
        "identify",
        "implement",
        "improve",
        "include",
        "increase",
        "inform",
        "insist",
        "install",
        "integrate",
        "invest",
        "join",
        "keep",
        "label",
        "lead",
        "learn",
        "load",
        "look",
        "maintain",
        "make",
        "manage",
        "map",
        "mean",
        "measure",
        "meet",
        "merge",
        "migrate",
        "monitor",
        "need",
        "offer",
        "optimise",
        "optimize",
        "organise",
        "organize",
        "own",
        "oversee",
        "participate",
        "pay",
        "perform",
        "persist",
        "plan",
        "predict",
        "present",
        "prioritise",
        "prioritize",
        "process",
        "produce",
        "provide",
        "publish",
        "query",
        "receive",
        "recommend",
        "reduce",
        "refer",
        "relate",
        "rely",
        "remain",
        "remove",
        "represent",
        "require",
        "resist",
        "resolve",
        "respond",
        "result",
        "review",
        "run",
        "scale",
        "see",
        "segment",
        "select",
        "share",
        "show",
        "solve",
        "sort",
        "start",
        "store",
        "study",
        "suggest",
        "summarise",
        "summarize",
        "support",
        "take",
        "teach",
        "tell",
        "test",
        "think",
        "train",
        "transform",
        "translate",
        "tune",
        "understand",
        "update",
        "upgrade",
        "become",
        "begin",
        "break",
        "bring",
        "buy",
        "catch",
        "choose",
        "come",
        "cut",
        "draw",
        "drink",
        "eat",
        "fall",
        "feel",
        "fight",
        "forget",
        "get",
        "give",
        "grow",
        "hear",
        "hold",
        "know",
        "leave",
        "let",
        "lose",
        "put",
        "read",
        "rise",
        "say",
        "seek",
        "sell",
        "send",
        "set",
        "sit",
        "sleep",
        "speak",
        "spend",
        "stand",
        "use",
        "validate",
        "verify",
        "visualise",
        "visualize",
        "want",
        "work",
        "write",
    }
)
_FALLBACK_ADJECTIVES = frozenset(
    {
        "actionable",
        "advanced",
        "available",
        "basic",
        "better",
        "big",
        "clear",
        "clinical",
        "common",
        "complex",
        "convolutional",
        "critical",
        "current",
        "daily",
        "deep",
        "detailed",
        "different",
        "digital",
        "direct",
        "distinct",
        "diverse",
        "dynamic",
        "early",
        "easy",
        "effective",
        "efficient",
        "external",
        "final",
        "functional",
        "global",
        "good",
        "hard",
        "high",
        "important",
        "interested",
        "internal",
        "key",
        "large",
        "late",
        "legal",
        "local",
        "long",
        "low",
        "main",
        "major",
        "medical",
        "mental",
        "minor",
        "mobile",
        "modern",
        "national",
        "natural",
        "necessary",
        "neural",
        "new",
        "next",
        "normal",
        "online",
        "original",
        "personal",
        "physical",
        "possible",
        "potential",
        "previous",
        "professional",
        "public",
        "rapid",
        "real",
        "recent",
        "reliable",
        "relevant",
        "remote",
        "responsible",
        "robust",
        "scalable",
        "scientific",
        "secure",
        "short",
        "significant",
        "simple",
        "small",
        "social",
        "sound",
        "special",
        "specific",
        "stable",
        "standard",
        "strategic",
        "strong",
        "successful",
        "suitable",
        "technical",
        "useful",
        "valid",
        "variable",
        "various",
        "weak",
        "whole",
        "wide",
    }
)
_FALLBACK_NOUN_SUFFIXES = (
    "acy",
    "ance",
    "ancy",
    "dom",
    "egy",
    "ence",
    "ency",
    "ety",
    "hood",
    "ism",
    "ist",
    "ity",
    "ment",
    "ness",
    "ography",
    "ology",
    "ory",
    "ship",
    "sion",
    "tion",
)
_FALLBACK_FUNCTION_POS = frozenset({"DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART"})


def _fallback_verb_base(token: SegToken) -> str | None:
    lower = token.text.casefold()
    lemma = token.lemma.casefold()
    candidates = [lemma, lower]
    if lower.endswith("ies") and len(lower) > 3:
        candidates.append(lower[:-3] + "y")
    if lower.endswith("es") and len(lower) > 2:
        candidates.append(lower[:-2])
    if lower.endswith("s") and not lower.endswith("ss"):
        candidates.append(lower[:-1])
    if lower.endswith("ied") and len(lower) > 3:
        candidates.append(lower[:-3] + "y")
    if lower.endswith("ed") and len(lower) > 2:
        candidates.extend((lower[:-1], lower[:-2]))
    if lower.endswith("ing") and len(lower) > 3:
        candidates.extend((lower[:-3], lower[:-3] + "e"))
    for candidate in candidates:
        if candidate in _FALLBACK_VERB_LEMMAS:
            return candidate
    return None


def _fallback_verb_tag(lower: str) -> str:
    if lower.endswith("ing"):
        return "VBG"
    if lower.endswith("ed"):
        return "VBD"
    if lower.endswith("s") and not lower.endswith("ss"):
        return "VBZ"
    return "VB"


def _refine_fallback_token(token: SegToken) -> SegToken:
    if token.is_punct or token.pos in _FALLBACK_FUNCTION_POS:
        return token
    lower = token.text.casefold()
    verb_base = _fallback_verb_base(token)
    if verb_base is not None:
        return replace(token, lemma=verb_base, pos="VERB", tag=_fallback_verb_tag(lower))
    if lower in _FALLBACK_ADJECTIVES:
        return replace(token, pos="ADJ", tag="JJ")
    if lower.endswith(_FALLBACK_NOUN_SUFFIXES):
        return replace(token, pos="NOUN", tag="NN")
    return token


def _refine_fallback_tokens(tokens: tuple[SegToken, ...]) -> tuple[SegToken, ...]:
    return tuple(_refine_fallback_token(token) for token in tokens)


@runtime_checkable
class Analyzer(Protocol):
    """Turns raw line text into canonical tokens plus engine metadata."""

    def analyze(self, text: str) -> LineAnalysis: ...


class SpaCyAnalyzer:
    """Analyzer backed by a spaCy ``nlp`` callable loaded on first use."""

    def __init__(self, loader: Callable[[], Callable[[str], Any]]) -> None:
        self._loader = loader
        self._nlp: Callable[[str], Any] | None = None
        self._load_lock = threading.Lock()

    def _get_nlp(self) -> Callable[[str], Any]:
        nlp = self._nlp
        if nlp is None:
            with self._load_lock:
                if self._nlp is None:
                    self._nlp = self._loader()
                nlp = self._nlp
        return nlp

    def analyze(self, text: str) -> LineAnalysis:
        doc = self._get_nlp()(text)
        tokens = tuple(
            SegToken(
                text=token.text,
                start=token.idx,
                end=token.idx + len(token.text),
                lemma=token.lemma_,
                pos=token.pos_,
                tag=token.tag_,
                dep=token.dep_,
                head=token.head.i,
                is_punct=bool(token.is_punct),
            )
            for token in doc
        )
        return LineAnalysis(tokens=tokens, engine="spacy", model_version=MODEL_VERSION)


class FallbackAnalyzer:
    """Deterministic analyzer used when spaCy or its model is unavailable."""

    def analyze(self, text: str) -> LineAnalysis:
        return LineAnalysis(
            tokens=_refine_fallback_tokens(tokenize_segmentation(text)),
            engine="fallback",
            model_version=FALLBACK_MODEL_VERSION,
        )


def build_spacy_analyzer() -> Callable[[], Analyzer]:
    """Return the background ``analyzer_loader`` used by Task 5.

    Calling the returned factory is what imports spaCy and constructs the
    analyzer; the model itself is loaded lazily by the analyzer's loader.
    """

    def _factory() -> Analyzer:
        import spacy

        return SpaCyAnalyzer(loader=lambda: spacy.load(SPACY_MODEL_NAME, disable=["ner"]))

    return _factory
