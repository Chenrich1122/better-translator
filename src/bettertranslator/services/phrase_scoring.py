"""Integer-weight scoring and candidate legality for phrase segmentation.

The scoring model implements the user-calibrated rules in plan §2.4:

* deterministic, integer-only feature weights loaded from the packaged
  ``data/phrase_scoring.json`` resource (version + SHA-256 content hash);
* candidate-local features (MWE containment, technical terms, modifier/head
  blocks, predicate/modal separation, copula and verb/adjective+preposition
  collocations, verb+object+``to`` and copula+complement grouping,
  coordinators, relative ``that``) plus penalties for subject+predicate
  merges, split terms/collocations and overlong blocks;
* boundary legality (:func:`candidate_allowed`) — Hard MWE boundaries may not
  be cut, dictionary isolation flags must hold for every contained match, and
  sentence punctuation is a hard boundary that may only form a single-token
  chunk.  Word-internal connectors (hyphen, slash, apostrophe, ampersand,
  underscore) stay legal inside multi-token chunks.

Feature weights are deliberately integer so DP ties are reproducible.  The
feature scope is local to ``[i, j)``; no feature depends on set iteration
order.  :meth:`ScoringConfig.score` and :func:`candidate_allowed` are exposed
for the brute-force reference implementation in the tests.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Any

from .phrase_mwe import MweEntry, MweMatch, MweMatcher
from .phrase_types import MweLevel, SegToken

__all__ = [
    "DEFAULT_SCORING_CONFIG",
    "DEFAULT_WEIGHTS",
    "HARD_BREAK_PUNCTUATION",
    "SCORING_HASH",
    "SCORING_VERSION",
    "ScoringConfig",
    "candidate_allowed",
    "is_hard_break_token",
    "load_scoring_config",
]

_RESOURCE = ("data", "phrase_scoring.json")
_PAYLOAD_KEYS = frozenset({"version", "max_tokens", "weights"})
_WEIGHT_NAMES = frozenset(
    {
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
)

#: Surfaces that are displayed but may omit Chinese (user decision 2026-12-03).
FUNCTION_OPTIONAL_WORDS = frozenset({"and", "or", "of", "to", "that"})

#: Sentence punctuation that is always its own chunk (user decision 2026-12-03).
#: Word-internal connectors (hyphen, slash, apostrophe, ampersand, underscore)
#: are deliberately absent so technical terms such as ``day-to-day`` or
#: ``CI/CD`` stay whole.
HARD_BREAK_PUNCTUATION = frozenset(".,;:!?…。，；：！？")

_COORDINATOR_WORDS = frozenset({"and", "or"})
_SUBJECT_POS = frozenset({"PRON", "NOUN", "PROPN"})
_NOMINAL_POS = frozenset({"NOUN", "PROPN"})
#: Predicative complements that follow a be-form.  Past participles (VERB)
#: are passive auxiliaries, not complements, and stay separate.
_COMPLEMENT_POS = frozenset({"NOUN", "PROPN", "PRON", "ADJ", "ADV", "NUM"})
_LEVEL_RANK: Mapping[MweLevel, int] = {"hard": 0, "strong": 1, "soft": 2}
_FINITE_VERB_TAGS = frozenset({"VB", "VBZ", "VBD", "VBP"})
_MODIFIER_POS = frozenset({"DET", "ADJ", "ADV", "NUM", "PART"})
_OVERLONG_THRESHOLD = 5
# Contractions are one canonical token in the fallback tokenizer but split
# into ``were`` + ``n't`` by spaCy, so surface forms complement the lemma.
_BE_SURFACES = frozenset(
    {
        "be",
        "am",
        "is",
        "are",
        "was",
        "were",
        "been",
        "being",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "ain't",
        "i'm",
        "you're",
        "he's",
        "she's",
        "it's",
        "we're",
        "they're",
        "that's",
        "there's",
        "'s",
        "'re",
    }
)


class ScoringConfigError(ValueError):
    """Raised when the scoring resource or a custom weight set is invalid."""


def _read_payload() -> dict[str, Any]:
    resource = resources.files("bettertranslator").joinpath(*_RESOURCE)
    try:
        with resource.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ScoringConfigError(f"cannot read phrase scoring resource: {exc}") from exc
    if not isinstance(payload, dict):
        raise ScoringConfigError("scoring resource must be a JSON object")
    return payload


def _parse_payload(payload: Mapping[str, Any]) -> tuple[str, int, dict[str, int]]:
    if set(payload) != _PAYLOAD_KEYS:
        raise ScoringConfigError("scoring resource must contain version, max_tokens, weights")
    version = payload["version"]
    if not isinstance(version, str) or not version:
        raise ScoringConfigError("scoring version must be a non-empty string")
    max_tokens = payload["max_tokens"]
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ScoringConfigError("scoring max_tokens must be a positive integer")
    raw_weights = payload["weights"]
    if not isinstance(raw_weights, dict) or set(raw_weights) != _WEIGHT_NAMES:
        raise ScoringConfigError("scoring weights must contain exactly the documented names")
    weights: dict[str, int] = {}
    for name, value in raw_weights.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ScoringConfigError(f"weight {name!r} must be an integer")
        weights[name] = value
    return version, max_tokens, weights


def _content_hash(version: str, max_tokens: int, weights: Mapping[str, int]) -> str:
    payload = {"version": version, "max_tokens": max_tokens, "weights": dict(weights)}
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_PAYLOAD = _read_payload()
SCORING_VERSION, DEFAULT_MAX_TOKENS, _DEFAULT_WEIGHT_VALUES = _parse_payload(_PAYLOAD)
DEFAULT_WEIGHTS: Mapping[str, int] = MappingProxyType(dict(_DEFAULT_WEIGHT_VALUES))
SCORING_HASH = _content_hash(SCORING_VERSION, DEFAULT_MAX_TOKENS, DEFAULT_WEIGHTS)


@dataclass(frozen=True)
class ScoringConfig:
    """Validated integer weights plus length limits for candidate scoring."""

    weights: Mapping[str, int] = field(default_factory=lambda: DEFAULT_WEIGHTS)
    max_tokens: int = DEFAULT_MAX_TOKENS
    version: str = SCORING_VERSION

    def __post_init__(self) -> None:
        raw = dict(self.weights)
        for name, value in raw.items():
            if name not in _WEIGHT_NAMES:
                raise ScoringConfigError(f"unknown scoring weight: {name!r}")
            if isinstance(value, bool) or not isinstance(value, int):
                raise ScoringConfigError(f"weight {name!r} must be an integer")
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ScoringConfigError("max_tokens must be a positive integer")
        if not isinstance(self.version, str) or not self.version:
            raise ScoringConfigError("scoring version must be a non-empty string")
        object.__setattr__(self, "weights", MappingProxyType(raw))

    @property
    def content_hash(self) -> str:
        """SHA-256 of the canonical version/limit/weight payload."""

        return _content_hash(self.version, self.max_tokens, self.weights)

    def weight(self, name: str) -> int:
        """Return ``name``'s weight, treating omitted custom weights as zero."""

        return self.weights.get(name, 0)

    def score(
        self,
        i: int,
        j: int,
        tokens: Sequence[SegToken],
        matcher: MweMatcher,
    ) -> int:
        """Score candidate ``tokens[i:j]`` using a fresh matcher snapshot."""

        matches = _contiguous_matches(tokens, matcher)
        return self.score_with_matches(i, j, tokens, matches, _entries_by_id(matcher))

    def score_with_matches(
        self,
        i: int,
        j: int,
        tokens: Sequence[SegToken],
        matches: Sequence[MweMatch],
        entries: Mapping[str, MweEntry],
    ) -> int:
        """Score one candidate from a precomputed contiguous match snapshot."""

        n = len(tokens)
        if not 0 <= i < j <= n:
            raise ValueError(f"invalid candidate span ({i}, {j}) for {n} tokens")
        score = 0
        if (
            j - i >= 3
            and tokens[i].pos == "VERB"
            and tokens[i + 1].pos == "PRON"
            and tokens[i + 2].text.casefold() == "to"
        ):
            score += self.weight("verb_object_to")
        if j - i >= 2 and _is_be_form(tokens[i]) and tokens[i + 1].pos in _COMPLEMENT_POS:
            score += self.weight("copula_complement")
        contained: list[MweMatch] = []
        protected_starts: set[int] = set()
        for match in matches:
            if i <= match.start and match.end <= j:
                contained.append(match)
                if i < match.start < j:
                    protected_starts.add(match.start)
                continue
            if match.start < j and match.end > i:
                entry = entries.get(match.entry_id)
                technical = entry is not None and entry.category == "technical"
                penalty = "split_technical_penalty" if technical else "split_collocation_penalty"
                score -= self.weight(penalty)

        best_level: MweLevel | None = None
        for match in contained:
            if best_level is None or _LEVEL_RANK[match.level] < _LEVEL_RANK[best_level]:
                best_level = match.level
        if best_level is not None:
            score += self.weight(f"mwe_exact_{best_level}")

        technical_matches = [
            match
            for match in contained
            if (entry := entries.get(match.entry_id)) is not None and entry.category == "technical"
        ]
        if technical_matches:
            score += self.weight("technical_term")
        if any(
            match.start == i and match.end < j and tokens[match.end].pos in _NOMINAL_POS
            for match in technical_matches
        ):
            score += self.weight("head_chunk")

        copula_counted = False
        prep_collocation_counted = False
        for match in contained:
            entry = entries.get(match.entry_id)
            if entry is None or entry.category == "technical":
                continue
            if (
                entry.context == "copula"
                and not copula_counted
                and _copula_inside(tokens, i, match.start)
            ):
                score += self.weight("copula_predicate_collocation")
                copula_counted = True
            if entry.context == "copula":
                continue
            if (
                entry.category in {"collocation", "predicate_collocation"}
                and any(token.pos in {"VERB", "ADJ"} for token in tokens[match.start : match.end])
                and not prep_collocation_counted
            ):
                score += self.weight("verb_adj_prep_collocation")
                prep_collocation_counted = True

        for index in range(i, j - 1):
            if index + 1 in protected_starts:
                continue
            left, right = tokens[index], tokens[index + 1]
            if left.is_punct or right.is_punct:
                continue
            score += self._attachment_weight(left, right)

        content = [token for token in tokens[i:j] if not token.is_punct]
        if (
            content
            and all(token.pos in _MODIFIER_POS for token in content)
            and any(token.pos in {"ADJ", "ADV"} for token in content)
            and content[-1].pos in {"ADJ", "ADV"}
            and not _follows_copula(tokens, i)
        ):
            # A modifier block immediately after a be-form is the copula
            # complement: it is rewarded as part of ``copula_complement``
            # instead of as an independent modifier block.
            score += self.weight("modifier_chunk")

        if len(content) == 1:
            token = content[0]
            surface = token.text.casefold()
            if token.pos == "VERB":
                score += self.weight("predicate_verb")
            elif token.pos == "AUX":
                score += self.weight("modal_aux")
            if surface in _COORDINATOR_WORDS:
                score += self.weight("coordinator_separate")
            if surface in FUNCTION_OPTIONAL_WORDS:
                score += self.weight("function_word_optional")
            if surface == "that":
                score += self.weight("relative_that")

        if _has_subject_predicate_merge(content):
            score -= self.weight("subject_predicate_merge_penalty")
        if len(tokens[i:j]) > _OVERLONG_THRESHOLD:
            score -= self.weight("overlong_penalty") * (len(tokens[i:j]) - _OVERLONG_THRESHOLD)
        return score

    def _attachment_weight(self, left: SegToken, right: SegToken) -> int:
        left_pos, right_pos = left.pos, right.pos
        if _is_determiner(left):
            if right_pos == "ADJ":
                return self.weight("modifier_chunk")
            if right_pos in _NOMINAL_POS or right_pos == "NUM":
                return self.weight("head_chunk")
            return 0
        if left_pos == "ADJ":
            # Attributive ADJ + noun stays split (modifier chunk vs head);
            # technical compounds are kept whole by MWE features instead.
            if right_pos == "ADJ":
                return self.weight("modifier_chunk")
            return 0
        if left_pos == "NUM" and right_pos in _NOMINAL_POS:
            return self.weight("head_chunk")
        if left_pos in _NOMINAL_POS and right_pos in _NOMINAL_POS:
            return self.weight("head_chunk")
        return 0


def _is_determiner(token: SegToken) -> bool:
    return token.pos == "DET" or token.tag in {"DT", "PDT", "PRP$"}


def _is_be_form(token: SegToken) -> bool:
    """Return whether ``token`` is a be-form (copula or auxiliary)."""

    return token.lemma.casefold() == "be" or token.text.casefold() in _BE_SURFACES


def _follows_copula(tokens: Sequence[SegToken], start: int) -> bool:
    """Return whether candidate start sits immediately after a be-form."""

    return start > 0 and _is_be_form(tokens[start - 1])


def is_hard_break_token(token: SegToken) -> bool:
    """Return whether ``token`` is sentence punctuation that must stand alone.

    Punctuation tokens are checked for any hard-break character so tokens such
    as spaCy's ``"..."`` remain hard boundaries even when they are not a single
    character.  Non-punctuation tokens (notably ``1,240``/``87.5%``) are never
    hard breaks.
    """

    return token.is_punct and any(char in HARD_BREAK_PUNCTUATION for char in token.text)


def _copula_inside(tokens: Sequence[SegToken], start: int, anchor: int) -> bool:
    """Return whether a be-form sits between candidate start and the anchor."""

    return any(_is_be_form(token) for token in tokens[start:anchor])


def _is_predicate_anchor(token: SegToken) -> bool:
    if token.pos == "AUX":
        return True
    return token.pos == "VERB" and token.tag in _FINITE_VERB_TAGS


def _has_subject_predicate_merge(tokens: Sequence[SegToken]) -> bool:
    for index, token in enumerate(tokens):
        if not _is_predicate_anchor(token):
            continue
        for previous in range(index):
            if tokens[previous].pos not in _SUBJECT_POS:
                continue
            if any(item.is_punct for item in tokens[previous + 1 : index]):
                continue
            return True
    return False


def _contiguous_matches(tokens: Sequence[SegToken], matcher: MweMatcher) -> tuple[MweMatch, ...]:
    return tuple(match for match in matcher.match(tokens) if match.contiguous)


def _entries_by_id(matcher: MweMatcher) -> dict[str, MweEntry]:
    dictionary = getattr(matcher, "dictionary", None)
    if dictionary is None:
        return {}
    return {entry.id: entry for entry in dictionary.entries}


def candidate_allowed(
    i: int,
    j: int,
    tokens: Sequence[SegToken],
    matcher: MweMatcher,
) -> bool:
    """Return whether ``tokens[i:j]`` is a legal chunk candidate.

    Hard MWE spans may never be cut.  Every fully contained dictionary match
    must also respect its ``isolate_before``/``isolate_after`` flags, so e.g.
    ``a convolutional neural network`` can contain the technical term while
    ``weren't ready for the exam`` cannot swallow the object after ``for``.
    Sentence punctuation is a hard boundary: a multi-token candidate may not
    contain a hard-break token, so ``students .`` always splits.  Word-internal
    connectors (hyphen, slash, apostrophe, ampersand, underscore) remain legal
    inside a candidate.
    Strong/soft partial overlaps stay legal here; :meth:`ScoringConfig.score`
    penalises them.
    """

    matches = _contiguous_matches(tokens, matcher)
    return _candidate_allowed(i, j, tokens, matches, _entries_by_id(matcher))


def _candidate_allowed(
    i: int,
    j: int,
    tokens: Sequence[SegToken],
    matches: Sequence[MweMatch],
    entries: Mapping[str, MweEntry],
) -> bool:
    n = len(tokens)
    if not 0 <= i < j <= n:
        return False
    if j - i > 1 and any(is_hard_break_token(token) for token in tokens[i:j]):
        return False
    for match in matches:
        cuts_start = match.start < i < match.end
        cuts_end = match.start < j < match.end
        if cuts_start or cuts_end:
            if match.level == "hard":
                return False
            continue
        if i <= match.start and match.end <= j:
            entry = entries.get(match.entry_id)
            if entry is None:
                continue
            if entry.isolate_before and i != match.start:
                return False
            if entry.isolate_after and j != match.end:
                return False
    return True


@lru_cache(maxsize=1)
def load_scoring_config() -> ScoringConfig:
    """Load and validate the packaged scoring configuration once per process."""

    return ScoringConfig(
        weights=_DEFAULT_WEIGHT_VALUES,
        max_tokens=DEFAULT_MAX_TOKENS,
        version=SCORING_VERSION,
    )


DEFAULT_SCORING_CONFIG = load_scoring_config()
