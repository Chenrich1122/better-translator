"""MWE dictionary, deterministic matcher and validation for phrase segmentation.

The dictionary is a versioned, hash-checked JSON resource (``mwe-v3``).  Every
entry lists surface tokens and their lemmas; matching runs over the canonical
:class:`~bettertranslator.services.phrase_types.SegToken` sequence, where
punctuation is always a separate token.  An entry matches when every token
matches either its surface form or its lemma, so inflected forms covered by the
tokenizer's lemma table (e.g. ``took`` -> ``take``) are recognised.

Overlap resolution is a total order::

    (level_rank hard > strong > soft, -span_length, start, entry_id)

Greedy acceptance in that order keeps the highest-priority non-overlapping set.
For contiguous matches, :attr:`MweMatch.text` is the observed token surface:
adjacent token texts are concatenated directly when their raw spans touch
(``previous.end == next.start``, e.g. hyphenated terms) and joined with a
single space otherwise.  The ``start``/``end`` offsets remain authoritative for
source slicing, so text normalises whitespace but never invents or drops
tokens.  Non-contiguous phrasal verbs (``take the trash out``) are recorded as
an association with ``contiguous=False``; they never fabricate a stitched span
or text.  Predicate collocations use an anchor-token context: ``copula``
requires a preceding be-form (allowing adverbs in between) or spaCy ``acomp``
with an ``AUX`` head; ``habitual`` rejects ``used`` unless spaCy marks it as a
finite ``VERB``/``VBD`` without an ``auxpass`` child, or, when no head is
available, rejects passive ``used`` (VBN/auxpass or a preceding be-form).

No spaCy import lives in this module: ``dep``/``head`` are read from
:class:`SegToken` when an analyzer provides them, otherwise a deterministic
surface/function-word approximation is used.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Literal, cast

from .phrase_types import MweLevel, SegToken

__all__ = [
    "MWE_DICTIONARY_HASH",
    "MWE_DICTIONARY_VERSION",
    "MWE_MAX_TOKENS",
    "MweCategory",
    "MweContext",
    "MweDictionary",
    "MweDictionaryError",
    "MweEntry",
    "MweMatch",
    "MweMatcher",
    "compute_dictionary_hash",
    "load_mwe_dictionary",
    "validate_entries",
]

MweCategory = Literal["technical", "collocation", "predicate_collocation"]
MweContext = Literal["copula", "habitual"]

MWE_LEVELS: tuple[MweLevel, ...] = ("hard", "strong", "soft")
MWE_CATEGORIES: tuple[MweCategory, ...] = (
    "technical",
    "collocation",
    "predicate_collocation",
)
MWE_CONTEXTS: tuple[MweContext, ...] = ("copula", "habitual")
MWE_LEVEL_RANK: Mapping[MweLevel, int] = {"hard": 0, "strong": 1, "soft": 2}

#: Upper bound for one dictionary span.  The DP in Task 4/5 expands its own
#: ``max_tokens`` to this value when a Hard entry would not fit otherwise.
MWE_MAX_TOKENS = 10

_DICTIONARY_PACKAGE = "bettertranslator"
_DICTIONARY_RESOURCE = ("data", "phrase_mwe.json")
_DICTIONARY_KEYS = frozenset({"version", "hash", "entries"})
_ENTRY_KEYS = frozenset(
    {
        "id",
        "surface",
        "lemmas",
        "level",
        "category",
        "isolate_before",
        "isolate_after",
        "allow_subject",
        "allow_object",
        "allow_trailing_punct",
        "context",
        "separable",
    }
)

# Fallback context approximation: be-forms and the adverbs/negators that may
# sit between a copula and its predicative adjective.  Fallback POS is coarse
# (``very`` is tagged ADJ), so surface membership is checked as well.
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
_COPULA_MODIFIERS = frozenset(
    {
        "actually",
        "already",
        "also",
        "always",
        "absolutely",
        "certainly",
        "completely",
        "definitely",
        "especially",
        "even",
        "ever",
        "extremely",
        "fairly",
        "generally",
        "hardly",
        "just",
        "least",
        "less",
        "more",
        "most",
        "much",
        "never",
        "not",
        "often",
        "only",
        "particularly",
        "pretty",
        "quite",
        "rarely",
        "rather",
        "really",
        "so",
        "sometimes",
        "somewhat",
        "still",
        "too",
        "totally",
        "usually",
        "very",
        "well",
    }
)

_SEPARABLE_MAX_GAP = 4
_ASSOCIATION_JOINER = " ... "


class MweDictionaryError(ValueError):
    """Raised when the MWE dictionary is malformed or its content hash differs."""


@dataclass(frozen=True)
class MweEntry:
    """One dictionary entry; ``surface`` and ``lemmas`` have equal length."""

    id: str
    surface: tuple[str, ...]
    lemmas: tuple[str, ...]
    level: MweLevel
    category: MweCategory
    isolate_before: bool = False
    isolate_after: bool = False
    allow_subject: bool = False
    allow_object: bool = False
    allow_trailing_punct: bool = True
    context: MweContext | None = None
    separable: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical JSON shape used by the content hash."""
        return {
            "id": self.id,
            "surface": list(self.surface),
            "lemmas": list(self.lemmas),
            "level": self.level,
            "category": self.category,
            "isolate_before": self.isolate_before,
            "isolate_after": self.isolate_after,
            "allow_subject": self.allow_subject,
            "allow_object": self.allow_object,
            "allow_trailing_punct": self.allow_trailing_punct,
            "context": self.context,
            "separable": self.separable,
        }


@dataclass(frozen=True)
class MweMatch:
    """A match over token indices (``end`` exclusive).

    For contiguous matches, ``text`` is the observed token surface: adjacent
    token texts are concatenated when their raw spans touch and joined with a
    single space otherwise.  ``start``/``end`` remain the authority for slicing
    the source text.

    ``contiguous`` is ``False`` for a separable phrasal-verb association.  Such
    an association exists for scoring only; ``text`` uses ``" ... "`` and is
    never the raw stitched span.
    """

    entry_id: str
    start: int
    end: int
    level: MweLevel
    contiguous: bool
    text: str


@dataclass(frozen=True)
class MweDictionary:
    """Validated dictionary content and its declared version/hash."""

    version: str
    hash: str
    entries: tuple[MweEntry, ...]

    @property
    def max_token_span(self) -> int:
        return max(len(entry.surface) for entry in self.entries)


def validate_entries(entries: Sequence[MweEntry], *, max_tokens: int = MWE_MAX_TOKENS) -> None:
    """Validate dictionary entries, raising :class:`MweDictionaryError`."""
    if max_tokens <= 0:
        raise MweDictionaryError("max_tokens must be positive")
    seen_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, MweEntry):
            raise MweDictionaryError(f"entry must be MweEntry, got {type(entry).__name__}")
        if not isinstance(entry.id, str) or not entry.id or entry.id != entry.id.strip():
            raise MweDictionaryError("entry id must be non-empty and trimmed")
        if entry.id in seen_ids:
            raise MweDictionaryError(f"duplicate entry id: {entry.id}")
        seen_ids.add(entry.id)
        if entry.level not in MWE_LEVELS:
            raise MweDictionaryError(f"{entry.id}: invalid level {entry.level!r}")
        if entry.category not in MWE_CATEGORIES:
            raise MweDictionaryError(f"{entry.id}: invalid category {entry.category!r}")
        if entry.context is not None and entry.context not in MWE_CONTEXTS:
            raise MweDictionaryError(f"{entry.id}: invalid context {entry.context!r}")
        for field_name in (
            "isolate_before",
            "isolate_after",
            "allow_subject",
            "allow_object",
            "allow_trailing_punct",
            "separable",
        ):
            if not isinstance(getattr(entry, field_name), bool):
                raise MweDictionaryError(f"{entry.id}: {field_name} must be a boolean")
        if len(entry.surface) != len(entry.lemmas):
            raise MweDictionaryError(f"{entry.id}: surface and lemmas must have equal length")
        if not entry.surface:
            raise MweDictionaryError(f"{entry.id}: surface must not be empty")
        if len(entry.surface) > max_tokens:
            raise MweDictionaryError(
                f"{entry.id}: {len(entry.surface)} tokens exceeds max_tokens {max_tokens}"
            )
        for token in (*entry.surface, *entry.lemmas):
            if (
                not isinstance(token, str)
                or not token
                or token != token.strip()
                or any(ch.isspace() for ch in token)
            ):
                raise MweDictionaryError(
                    f"{entry.id}: dictionary tokens must be non-empty and whitespace-free"
                )
        if entry.separable and len(entry.surface) != 2:
            raise MweDictionaryError(f"{entry.id}: separable entries must have exactly two tokens")


def compute_dictionary_hash(entries: Sequence[MweEntry], *, version: str) -> str:
    """Return the SHA-256 of the canonical ``{version, entries}`` payload."""
    payload = {"version": version, "entries": [entry.to_dict() for entry in entries]}
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_dictionary_payload() -> dict[str, Any]:
    resource = resources.files(_DICTIONARY_PACKAGE).joinpath(*_DICTIONARY_RESOURCE)
    try:
        with resource.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise MweDictionaryError(f"cannot read MWE dictionary resource: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != _DICTIONARY_KEYS:
        raise MweDictionaryError("MWE dictionary must contain version, hash, entries")
    return payload


def _require_str_tuple(raw: Mapping[str, Any], key: str, entry_id: str) -> tuple[str, ...]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise MweDictionaryError(f"{entry_id}: {key} must be a list of strings")
    return tuple(value)


def _require_bool(raw: Mapping[str, Any], key: str, entry_id: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise MweDictionaryError(f"{entry_id}: {key} must be a boolean")
    return value


def _parse_entry(raw: Any) -> MweEntry:
    if not isinstance(raw, dict) or set(raw) != _ENTRY_KEYS:
        raise MweDictionaryError("entry must have exactly the documented keys")
    entry_id = raw.get("id")
    if not isinstance(entry_id, str):
        raise MweDictionaryError("entry id must be a string")
    level = raw.get("level")
    if not isinstance(level, str) or level not in MWE_LEVELS:
        raise MweDictionaryError(f"{entry_id}: invalid level {level!r}")
    category = raw.get("category")
    if not isinstance(category, str) or category not in MWE_CATEGORIES:
        raise MweDictionaryError(f"{entry_id}: invalid category {category!r}")
    context_raw = raw.get("context")
    if context_raw is None:
        context: MweContext | None = None
    elif isinstance(context_raw, str) and context_raw in MWE_CONTEXTS:
        context = cast(MweContext, context_raw)
    else:
        raise MweDictionaryError(f"{entry_id}: invalid context {context_raw!r}")
    return MweEntry(
        id=entry_id,
        surface=_require_str_tuple(raw, "surface", entry_id),
        lemmas=_require_str_tuple(raw, "lemmas", entry_id),
        level=cast(MweLevel, level),
        category=cast(MweCategory, category),
        isolate_before=_require_bool(raw, "isolate_before", entry_id),
        isolate_after=_require_bool(raw, "isolate_after", entry_id),
        allow_subject=_require_bool(raw, "allow_subject", entry_id),
        allow_object=_require_bool(raw, "allow_object", entry_id),
        allow_trailing_punct=_require_bool(raw, "allow_trailing_punct", entry_id),
        context=context,
        separable=_require_bool(raw, "separable", entry_id),
    )


@lru_cache(maxsize=1)
def load_mwe_dictionary() -> MweDictionary:
    """Load, validate and hash-check the packaged ``mwe-v3`` dictionary."""
    payload = _read_dictionary_payload()
    version = payload["version"]
    stored_hash = payload["hash"]
    raw_entries = payload["entries"]
    if not isinstance(version, str) or not version:
        raise MweDictionaryError("dictionary version must be a non-empty string")
    if not isinstance(stored_hash, str):
        raise MweDictionaryError("dictionary hash must be a string")
    if not isinstance(raw_entries, list):
        raise MweDictionaryError("dictionary entries must be a list")
    entries = tuple(_parse_entry(raw) for raw in raw_entries)
    validate_entries(entries)
    computed = compute_dictionary_hash(entries, version=version)
    if computed != stored_hash:
        raise MweDictionaryError(
            f"dictionary content hash mismatch: computed {computed}, declared {stored_hash}"
        )
    return MweDictionary(version=version, hash=stored_hash, entries=entries)


_DICTIONARY = load_mwe_dictionary()
MWE_DICTIONARY_VERSION: str = _DICTIONARY.version
MWE_DICTIONARY_HASH: str = _DICTIONARY.hash


@dataclass(frozen=True)
class _Candidate:
    entry: MweEntry
    start: int
    end: int
    text: str


def _token_matches(token: SegToken, surface: str, lemma: str) -> bool:
    return token.text.casefold() == surface.casefold() or token.lemma.casefold() == lemma.casefold()


def _surface_is_punct(surface: str) -> bool:
    return len(surface) == 1 and unicodedata.category(surface).startswith("P")


def _copula_context(tokens: Sequence[SegToken], index: int) -> bool:
    token = tokens[index]
    if token.head is not None and 0 <= token.head < len(tokens):
        head = tokens[token.head]
        return token.pos == "ADJ" and token.dep == "acomp" and head.pos == "AUX"
    # Fallback approximation: scan back over up to three adverbs/negators until
    # a be-form (copula) or a blocker (another verb, punctuation) is found.
    skipped = 0
    cursor = index - 1
    while cursor >= 0:
        candidate = tokens[cursor]
        if candidate.is_punct:
            return False
        text = candidate.text.casefold()
        if candidate.lemma.casefold() == "be" or text in _BE_SURFACES:
            return True
        if candidate.pos in {"ADV", "PART"} or text in _COPULA_MODIFIERS:
            skipped += 1
            if skipped > 3:
                return False
            cursor -= 1
            continue
        return False
    return False


def _habitual_context(tokens: Sequence[SegToken], index: int) -> bool:
    token = tokens[index]
    if token.tag == "VBN" or token.pos == "AUX" or token.dep == "auxpass":
        return False
    if token.head is not None:
        # Strict branch: spaCy must mark the anchor as a finite lexical verb
        # before the auxpass-child check can accept "used to".
        if token.pos != "VERB" or token.tag != "VBD":
            return False
        return not any(other.dep == "auxpass" and other.head == index for other in tokens)
    # Fallback approximation: a preceding be-form/auxiliary marks passive
    # ("is used to"), while a subject pronoun/noun keeps "used to" habitual.
    skipped = 0
    cursor = index - 1
    while cursor >= 0:
        candidate = tokens[cursor]
        if candidate.is_punct:
            break
        text = candidate.text.casefold()
        if candidate.lemma.casefold() == "be" or text in _BE_SURFACES:
            return False
        if candidate.pos == "AUX":
            return False
        if candidate.pos in {"ADV", "PART"} or text in _COPULA_MODIFIERS:
            skipped += 1
            if skipped > 3:
                break
            cursor -= 1
            continue
        break
    return True


class MweMatcher:
    """Deterministic dictionary matcher over canonical segmentation tokens."""

    def __init__(self, dictionary: MweDictionary | None = None) -> None:
        self.dictionary = dictionary if dictionary is not None else load_mwe_dictionary()
        validate_entries(self.dictionary.entries)
        first_index: dict[str, list[MweEntry]] = {}
        for entry in self.dictionary.entries:
            keys = (entry.surface[0].casefold(), entry.lemmas[0].casefold())
            for key in dict.fromkeys(keys):
                first_index.setdefault(key, []).append(entry)
        self._first_index: Mapping[str, tuple[MweEntry, ...]] = {
            key: tuple(value) for key, value in first_index.items()
        }

    def match(self, tokens: Sequence[SegToken]) -> tuple[MweMatch, ...]:
        """Return non-overlapping contiguous matches plus phrasal associations."""
        if not tokens:
            return ()
        candidates: list[_Candidate] = []
        for start, token in enumerate(tokens):
            for entry in self._entries_for(token):
                if not self._context_ok(entry, tokens, start):
                    continue
                candidate = self._contiguous_candidate(tokens, start, entry)
                if candidate is not None:
                    candidates.append(candidate)
        accepted = self._resolve_overlaps(candidates)
        accepted_keys = {(candidate.entry.id, candidate.start) for candidate in accepted}
        associations: list[_Candidate] = []
        for start, token in enumerate(tokens):
            for entry in self._entries_for(token):
                if not entry.separable or (entry.id, start) in accepted_keys:
                    continue
                if not self._context_ok(entry, tokens, start):
                    continue
                association = self._association_candidate(tokens, start, entry)
                if association is not None:
                    associations.append(association)
        matches = [_to_match(candidate, contiguous=True) for candidate in accepted]
        matches.extend(_to_match(candidate, contiguous=False) for candidate in associations)
        matches.sort(key=lambda match: (match.start, match.end, match.entry_id))
        return tuple(matches)

    def _entries_for(self, token: SegToken) -> tuple[MweEntry, ...]:
        text_key = token.text.casefold()
        lemma_key = token.lemma.casefold()
        if text_key == lemma_key:
            return self._first_index.get(text_key, ())
        unique: dict[str, MweEntry] = {}
        for key in (text_key, lemma_key):
            for entry in self._first_index.get(key, ()):
                unique.setdefault(entry.id, entry)
        return tuple(unique.values())

    def _context_ok(self, entry: MweEntry, tokens: Sequence[SegToken], start: int) -> bool:
        if entry.context is None:
            return True
        if entry.context == "copula":
            return _copula_context(tokens, start)
        return _habitual_context(tokens, start)

    def _contiguous_candidate(
        self, tokens: Sequence[SegToken], start: int, entry: MweEntry
    ) -> _Candidate | None:
        end = start + len(entry.surface)
        if end > len(tokens):
            return None
        for offset, (surface, lemma) in enumerate(zip(entry.surface, entry.lemmas, strict=True)):
            token = tokens[start + offset]
            if token.is_punct and not _surface_is_punct(surface):
                return None
            if not _token_matches(token, surface, lemma):
                return None
        text = _observed_text(tokens[start:end])
        return _Candidate(entry=entry, start=start, end=end, text=text)

    def _association_candidate(
        self, tokens: Sequence[SegToken], start: int, entry: MweEntry
    ) -> _Candidate | None:
        if len(entry.surface) != 2:
            return None
        first = tokens[start]
        if not _token_matches(first, entry.surface[0], entry.lemmas[0]):
            return None
        limit = min(len(tokens), start + 2 + _SEPARABLE_MAX_GAP)
        end_token_index: int | None = None
        for index in range(start + 2, limit):
            token = tokens[index]
            if token.is_punct:
                break
            if _token_matches(token, entry.surface[1], entry.lemmas[1]):
                end_token_index = index
                break
        if end_token_index is None:
            return None
        gap = tokens[start + 1 : end_token_index]
        if not gap or any(token.is_punct for token in gap):
            return None
        text = f"{first.text}{_ASSOCIATION_JOINER}{tokens[end_token_index].text}"
        return _Candidate(entry=entry, start=start, end=end_token_index + 1, text=text)

    @staticmethod
    def _resolve_overlaps(candidates: Sequence[_Candidate]) -> list[_Candidate]:
        ordered = sorted(
            candidates,
            key=lambda candidate: (
                MWE_LEVEL_RANK[candidate.entry.level],
                -(candidate.end - candidate.start),
                candidate.start,
                candidate.entry.id,
            ),
        )
        accepted: list[_Candidate] = []
        occupied: list[tuple[int, int]] = []
        for candidate in ordered:
            if all(candidate.end <= start or candidate.start >= end for start, end in occupied):
                accepted.append(candidate)
                occupied.append((candidate.start, candidate.end))
        return accepted


def _observed_text(tokens: Sequence[SegToken]) -> str:
    """Join token texts, omitting the separator where raw spans touch."""
    pieces: list[str] = []
    previous: SegToken | None = None
    for token in tokens:
        if previous is not None and previous.end != token.start:
            pieces.append(" ")
        pieces.append(token.text)
        previous = token
    return "".join(pieces)


def _to_match(candidate: _Candidate, *, contiguous: bool) -> MweMatch:
    return MweMatch(
        entry_id=candidate.entry.id,
        start=candidate.start,
        end=candidate.end,
        level=candidate.entry.level,
        contiguous=contiguous,
        text=candidate.text,
    )
