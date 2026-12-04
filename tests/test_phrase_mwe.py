"""Tests for the phrase MWE dictionary, matcher and dictionary validation."""

from __future__ import annotations

import re
from collections.abc import Callable
from importlib import resources

import pytest

from bettertranslator.services import phrase_mwe
from bettertranslator.services.phrase_mwe import (
    MWE_DICTIONARY_HASH,
    MWE_DICTIONARY_VERSION,
    MWE_MAX_TOKENS,
    MweDictionaryError,
    MweEntry,
    MweMatcher,
    compute_dictionary_hash,
    load_mwe_dictionary,
    validate_entries,
)
from bettertranslator.services.phrase_types import SegToken
from bettertranslator.services.segmentation_tokenizer import tokenize_segmentation


@pytest.fixture(scope="module")
def matcher() -> MweMatcher:
    return MweMatcher()


@pytest.fixture()
def make_tokens() -> Callable[[str], tuple]:
    def _make(text: str):
        return tokenize_segmentation(text)

    return _make


# ---------------------------------------------------------------------------
# Brief tests: matching behaviour
# ---------------------------------------------------------------------------


def test_inflected_hard_mwe_with_sentence_punctuation(matcher, make_tokens):
    tokens = make_tokens("She took care of it.")
    matches = matcher.match(tokens)
    assert [(m.start, m.end, m.level) for m in matches] == [(1, 4, "hard")]


def test_overlap_total_order(matcher, make_tokens):
    # look forward to (hard) vs forward to (soft) at same start region
    matches = matcher.match(make_tokens("I look forward to seeing you"))
    assert (matches[0].start, matches[0].end, matches[0].level) == (1, 4, "hard")


def test_noncontiguous_phrasal_verb_has_no_spurious_span(matcher, make_tokens):
    matches = matcher.match(make_tokens("take the trash out"))
    assert not any(m.text == "take the trash out" for m in matches)
    assert all(m.text != "take out" for m in matches)


def test_used_to_vs_passive(matcher, make_tokens):
    habitual = matcher.match(make_tokens("I used to live here"))
    passive = matcher.match(make_tokens("It is used to make tea"))
    assert any(m.entry_id == "used-to" for m in habitual)
    assert not any(m.entry_id == "used-to" for m in passive)


def test_copula_context_allows_intervening_adverbs(matcher, make_tokens):
    # anchor-token/dep context, not adjacency
    assert any(
        m.entry_id == "interested-in"
        for m in matcher.match(make_tokens("He is very interested in learning"))
    )
    assert any(
        m.entry_id == "good-at" for m in matcher.match(make_tokens("She is really good at math"))
    )


def test_technical_terms_and_collocations(matcher, make_tokens):
    assert any(
        m.entry_id == "machine-learning"
        for m in matcher.match(make_tokens("machine learning models"))
    )
    assert any(
        m.entry_id == "convolutional-neural-network"
        for m in matcher.match(make_tokens("a convolutional neural network"))
    )
    assert any(
        m.entry_id == "work-from-home" for m in matcher.match(make_tokens("can work from home"))
    )
    assert any(
        m.entry_id == "ready-for" for m in matcher.match(make_tokens("weren't ready for the exam"))
    )
    assert any(
        m.entry_id == "accuracy-of" for m in matcher.match(make_tokens("the accuracy of the model"))
    )
    assert any(
        m.entry_id == "work-closely-with"
        for m in matcher.match(make_tokens("Work closely with large datasets"))
    )


def test_predicate_only_not_be_entry(matcher, make_tokens):
    matches = matcher.match(make_tokens("He is interested in learning"))
    ids = [m.entry_id for m in matches]
    assert "interested-in" in ids
    assert all(m.start != 1 for m in matches if m.entry_id == "interested-in")


# ---------------------------------------------------------------------------
# Additional matcher behaviour
# ---------------------------------------------------------------------------


def test_inflected_collocations_use_lemma(matcher, make_tokens):
    paid = matcher.match(make_tokens("They paid attention to the lecture"))
    assert [(m.start, m.end) for m in paid if m.entry_id == "pay-attention-to"] == [(1, 4)]

    looking = matcher.match(make_tokens("She is looking forward to the weekend"))
    assert [(m.start, m.end) for m in looking if m.entry_id == "look-forward-to"] == [(2, 5)]


def test_would_like_to_and_in_spite_of(matcher, make_tokens):
    would_like = matcher.match(make_tokens("I would like to go"))
    assert [(m.start, m.end) for m in would_like if m.entry_id == "would-like-to"] == [(1, 4)]

    spite = matcher.match(make_tokens("We went out in spite of the rain"))
    assert [(m.start, m.end) for m in spite if m.entry_id == "in-spite-of"] == [(3, 6)]


def test_copula_context_is_required_for_predicate_collocations(matcher, make_tokens):
    assert not any(m.entry_id == "good-at" for m in matcher.match(make_tokens("good at math")))
    assert not any(
        m.entry_id == "interested-in" for m in matcher.match(make_tokens("interested in learning"))
    )


def test_passive_be_forms_block_used_to(matcher, make_tokens):
    for text in (
        "It was used to make tea",
        "It has been used to make tea",
        "They were used to make tea",
    ):
        assert not any(m.entry_id == "used-to" for m in matcher.match(make_tokens(text))), text


def test_separable_phrasal_verb_returns_association_without_span(matcher, make_tokens):
    matches = matcher.match(make_tokens("take the trash out"))
    associations = [m for m in matches if m.entry_id == "take-out"]
    assert len(associations) == 1
    association = associations[0]
    assert association.contiguous is False
    assert (association.start, association.end) == (0, 4)
    assert association.text == "take ... out"


def test_separable_association_requires_no_punctuation_in_gap(matcher, make_tokens):
    matches = matcher.match(make_tokens("take it, out"))
    assert not any(m.entry_id == "take-out" for m in matches)


def test_contiguous_separable_verb_is_a_normal_match(matcher, make_tokens):
    matches = matcher.match(make_tokens("take out the trash"))
    contiguous = [m for m in matches if m.entry_id == "take-out" and m.contiguous is True]
    assert [(m.start, m.end) for m in contiguous] == [(0, 2)]
    assert not any(m.entry_id == "take-out" and m.contiguous is False for m in matches)


def test_case_insensitive_and_hyphenated_technical_terms(matcher, make_tokens):
    assert any(
        m.entry_id == "machine-learning"
        for m in matcher.match(make_tokens("Machine learning matters"))
    )
    day_to_day = [
        m
        for m in matcher.match(make_tokens("Day-to-day operations improve"))
        if m.entry_id == "day-to-day-operations"
    ]
    assert [(m.start, m.end) for m in day_to_day] == [(0, 6)]
    # Raw spans touch across the hyphens, so the observed surface has no spaces.
    assert day_to_day[0].text == "Day-to-day operations"
    assert any(
        m.entry_id == "data-pipelines"
        for m in matcher.match(make_tokens("data pipelines and dashboards"))
    )


def test_contiguous_match_text_is_observed_surface(matcher, make_tokens):
    matches = matcher.match(make_tokens("She took care of it."))
    assert matches[0].contiguous is True
    assert matches[0].text == "took care of"


def test_punctuation_breaks_contiguous_match(matcher, make_tokens):
    matches = matcher.match(make_tokens("look forward , to seeing you"))
    assert not any(m.entry_id == "look-forward-to" for m in matches)
    assert not any(m.entry_id == "forward-to" for m in matches)


def test_sentence_final_period_does_not_hide_match(matcher, make_tokens):
    matches = [
        m for m in matcher.match(make_tokens("the accuracy of.")) if m.entry_id == "accuracy-of"
    ]
    assert [(m.start, m.end) for m in matches] == [(1, 3)]
    assert matches[0].contiguous is True


# ---------------------------------------------------------------------------
# Synthetic dependency analysis (no spaCy import): strict context branches
# ---------------------------------------------------------------------------


def _analysis_tokens(
    specs: list[tuple[str, str, str, str, str | None, int | None]],
) -> tuple[SegToken, ...]:
    """Build SegTokens with explicit POS/tag/dep/head; offsets are single-spaced."""
    tokens: list[SegToken] = []
    cursor = 0
    for text, lemma, pos, tag, dep, head in specs:
        tokens.append(
            SegToken(
                text=text,
                start=cursor,
                end=cursor + len(text),
                lemma=lemma,
                pos=pos,
                tag=tag,
                dep=dep,
                head=head,
                is_punct=False,
            )
        )
        cursor += len(text) + 1
    return tuple(tokens)


def _used_to_tokens(*, pos: str, tag: str, dep: str | None) -> tuple[SegToken, ...]:
    # "I used to live here" with explicit dependency analysis on "used".
    return _analysis_tokens(
        [
            ("I", "i", "PRON", "PRP", "nsubj", 1),
            ("used", "use", pos, tag, dep, 1),
            ("to", "to", "PART", "TO", "aux", 1),
            ("live", "live", "VERB", "VB", "xcomp", 1),
            ("here", "here", "ADV", "RB", "advmod", 3),
        ]
    )


def test_habitual_strict_head_accepts_verb_vbd(matcher):
    tokens = _used_to_tokens(pos="VERB", tag="VBD", dep="ROOT")
    matches = [m for m in matcher.match(tokens) if m.entry_id == "used-to"]
    assert [(m.start, m.end) for m in matches] == [(1, 3)]


@pytest.mark.parametrize(
    ("pos", "tag", "dep"),
    [
        ("VERB", "VBN", "auxpass"),
        ("AUX", "VBD", "auxpass"),
        ("ADJ", "JJ", "acomp"),
    ],
)
def test_habitual_strict_head_rejects_non_verb_or_passive(matcher, pos, tag, dep):
    tokens = _used_to_tokens(pos=pos, tag=tag, dep=dep)
    assert not any(m.entry_id == "used-to" for m in matcher.match(tokens))


def _copula_tokens(head_pos: str) -> tuple[SegToken, ...]:
    head_text, head_lemma = ("is", "be") if head_pos == "AUX" else ("seems", "seem")
    return _analysis_tokens(
        [
            (head_text, head_lemma, head_pos, "VBZ", "ROOT", 0),
            ("interested", "interested", "ADJ", "VBN", "acomp", 0),
            ("in", "in", "ADP", "IN", "prep", 1),
        ]
    )


def test_copula_strict_head_accepts_adj_acomp_with_aux_head(matcher):
    matches = [m for m in matcher.match(_copula_tokens("AUX")) if m.entry_id == "interested-in"]
    assert [(m.start, m.end) for m in matches] == [(1, 3)]


def test_copula_strict_head_rejects_non_aux_head(matcher):
    matches = matcher.match(_copula_tokens("VERB"))
    assert not any(m.entry_id == "interested-in" for m in matches)


def test_empty_and_punctuation_only_tokens_match_nothing(matcher, make_tokens):
    assert matcher.match(()) == ()
    assert matcher.match(make_tokens("... ! ?")) == ()


def test_matcher_is_deterministic(matcher, make_tokens):
    tokens = make_tokens("The students weren't ready for the final exam.")
    assert matcher.match(tokens) == matcher.match(tokens)


# ---------------------------------------------------------------------------
# Dictionary schema / content hash
# ---------------------------------------------------------------------------


def test_dictionary_resource_is_packaged():
    resource = resources.files("bettertranslator").joinpath("data", "phrase_mwe.json")
    assert resource.is_file()


def test_dictionary_version_and_content_hash():
    assert MWE_DICTIONARY_VERSION == "mwe-v3"
    assert re.fullmatch(r"[0-9a-f]{64}", MWE_DICTIONARY_HASH)
    dictionary = load_mwe_dictionary()
    assert dictionary.version == MWE_DICTIONARY_VERSION
    assert dictionary.hash == MWE_DICTIONARY_HASH
    assert (
        compute_dictionary_hash(dictionary.entries, version=dictionary.version)
        == MWE_DICTIONARY_HASH
    )


def test_dictionary_rejects_tampered_content_hash(monkeypatch):
    payload = phrase_mwe._read_dictionary_payload()
    payload["hash"] = "0" * 64
    monkeypatch.setattr(phrase_mwe, "_read_dictionary_payload", lambda: payload)
    load_mwe_dictionary.cache_clear()
    try:
        with pytest.raises(MweDictionaryError, match="hash mismatch"):
            load_mwe_dictionary()
    finally:
        load_mwe_dictionary.cache_clear()


def test_dictionary_size_and_schema():
    dictionary = load_mwe_dictionary()
    entries = dictionary.entries
    assert 150 <= len(entries) <= 250
    ids = [entry.id for entry in entries]
    assert len(ids) == len(set(ids))
    for entry in entries:
        assert entry.level in {"hard", "strong", "soft"}
        assert entry.category in {"technical", "collocation", "predicate_collocation"}
        assert entry.context in {None, "copula", "habitual"}
        assert len(entry.surface) == len(entry.lemmas)
        assert len(entry.surface) >= 2
        assert all(token and not token.isspace() for token in entry.surface)
        assert all(token and not token.isspace() for token in entry.lemmas)
        assert entry.allow_subject is False
        assert len(entry.surface) <= MWE_MAX_TOKENS
        if entry.separable:
            assert len(entry.surface) == 2


def test_dictionary_required_entries():
    ids = {entry.id for entry in load_mwe_dictionary().entries}
    required = {
        "take-care-of",
        "look-forward-to",
        "interested-in",
        "good-at",
        "would-like-to",
        "used-to",
        "in-spite-of",
        "because-of",
        "according-to",
        "due-to",
        "prior-to",
        "in-order-to",
        "take-part-in",
        "pay-attention-to",
        "make-up-for",
        "as-soon-as",
        "no-longer",
        "machine-learning",
        "convolutional-neural-network",
        "work-from-home",
        "ready-for",
        "accuracy-of",
        "work-closely-with",
        "blood-pressure",
        "data-pipelines",
        "data-visualisation",
        "final-exam",
        "remote-workers",
        "day-to-day-operations",
        "extract-features",
    }
    assert required <= ids


def test_hard_entries_fit_dp_token_limit():
    assert MWE_MAX_TOKENS == 10
    hard = [entry for entry in load_mwe_dictionary().entries if entry.level == "hard"]
    assert hard
    assert all(len(entry.surface) <= MWE_MAX_TOKENS for entry in hard)


# ---------------------------------------------------------------------------
# Dictionary validation
# ---------------------------------------------------------------------------


def _entry(**overrides) -> MweEntry:
    values: dict = {
        "id": "test-entry",
        "surface": ("take", "care", "of"),
        "lemmas": ("take", "care", "of"),
        "level": "hard",
        "category": "collocation",
        "isolate_before": True,
        "isolate_after": True,
        "allow_subject": False,
        "allow_object": False,
        "allow_trailing_punct": True,
        "context": None,
        "separable": False,
    }
    values.update(overrides)
    return MweEntry(**values)


def test_validate_entries_accepts_valid_entry():
    validate_entries([_entry()])


def test_validate_entries_rejects_duplicate_ids():
    with pytest.raises(MweDictionaryError, match="duplicate"):
        validate_entries([_entry(), _entry()])


@pytest.mark.parametrize(
    "overrides",
    [
        {"surface": ("take", "care"), "lemmas": ("take", "care", "of")},
        {"surface": ()},
        {"surface": ("take", "", "of"), "lemmas": ("take", "", "of")},
        {"surface": ("take ", "care", "of"), "lemmas": ("take ", "care", "of")},
        {"id": ""},
        {"level": "medium"},
        {"category": "function"},
        {"context": "subjunctive"},
        {"separable": True},
        {
            "surface": tuple(f"w{i}" for i in range(MWE_MAX_TOKENS + 1)),
            "lemmas": tuple(f"w{i}" for i in range(MWE_MAX_TOKENS + 1)),
        },
    ],
)
def test_validate_entries_rejects_invalid_entry(overrides):
    with pytest.raises(MweDictionaryError):
        validate_entries([_entry(**overrides)])
