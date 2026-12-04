import pytest

from tests.phrase_metrics import (
    boundary_f1,
    exact_match,
    isolated_function_word_ratio,
    length_distribution,
    mwe_preserved,
)


def test_boundary_f1_perfect_partial_and_empty():
    text = "I want to take care of"
    whole = [text]
    assert boundary_f1(text, whole, [whole]) == 1.0
    assert boundary_f1(text, ["I want to", "take care of"], [["I want to", "take care of"]]) == 1.0
    assert boundary_f1(text, ["I want to", "take care of"], [whole]) == 0.0
    assert boundary_f1(
        text, ["I want to", "take", "care of"], [["I want to", "take care of"]]
    ) == pytest.approx(2 / 3)


def test_exact_match_multiple_references_no_normalization():
    refs = [["I want", "to take care of"], ["I want to", "take care of"]]
    assert exact_match(["I want to", "take care of"], refs)
    assert not exact_match(["I want to", "take  care of"], refs)  # exact: no NFC/space folding
    assert not exact_match(["I want", "to take care"], refs)


def test_mwe_preserved_uses_gold_character_spans():
    text = "I want to take care of my family"
    gold = [("take care of", text.index("take"), text.index("take") + len("take care of"), "hard")]
    assert mwe_preserved(text, ["I want to", "take care of", "my family"], gold)
    assert not mwe_preserved(text, ["I want to", "take", "care of my family"], gold)


def test_isolated_function_word_ratio_excludes_mandated_subject():
    chunks = ["I", "look forward to", "seeing you", "again"]
    assert isolated_function_word_ratio(chunks) == 0.0  # I exempt, again not function word
    assert isolated_function_word_ratio(["to", "school"]) == 0.5


def test_isolated_function_word_ratio_exercises_mandated_subject_branch():
    custom = frozenset({"i", "she"})
    assert isolated_function_word_ratio(["I"], function_words=custom) == 0.0
    assert isolated_function_word_ratio(["I", "she"], function_words=custom) == 0.5


def test_empty_inputs_follow_documented_conventions():
    assert boundary_f1("hello", [], [[]]) == 1.0  # empty/empty
    assert boundary_f1("hello world", [], [["hello", "world"]]) == 0.0  # one empty side
    assert boundary_f1("hello world", ["hello", "world"], [[]]) == 0.0  # one empty side
    assert isolated_function_word_ratio([]) == 0.0


def test_length_distribution_buckets_and_denominator():
    dist = length_distribution(["I", "take care of", "my younger brother", "after school"])
    assert dist == {"0": 0, "1": 1, "2_5": 3, "6_plus": 0, "total": 4}
    zero_word = length_distribution(["!", "I", "take care of"])
    assert zero_word == {"0": 1, "1": 1, "2_5": 1, "6_plus": 0, "total": 3}
