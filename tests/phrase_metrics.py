"""Test-side metric definitions for phrase segmentation evaluation.

This module is deliberately independent of production segmentation code: the
metric definitions and the frozen function-word list must not drift with the
implementation under test.  Golden ``accepted`` chunks are exact substrings of
``text`` (no NFC or whitespace folding); any mismatch is a data error and raises
``ValueError``.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

__all__ = [
    "FUNCTION_WORDS",
    "MANDATED_ISOLATED",
    "FixedWindowSegmenter",
    "GoldSpan",
    "GoldenCase",
    "boundary_f1",
    "corpus_sha256",
    "exact_match",
    "isolated_function_word_ratio",
    "length_distribution",
    "load_cases",
    "mwe_preserved",
    "tokenize_for_segmentation",
    "word_count",
]

WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+(?:[.,]\d+)*%?")

# Frozen test-side function-word inventory: DET, ADP, CCONJ, SCONJ, AUX, PART.
# Subject pronouns (I/you/he/she/it/we/they) are intentionally absent; isolating
# a mandatory subject before a Hard MWE is required by the spec, not penalised.
FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # determiners
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "some",
        "any",
        "no",
        "every",
        "each",
        "either",
        "neither",
        "both",
        "all",
        "few",
        "many",
        "much",
        "more",
        "most",
        "several",
        "such",
        "another",
        "other",
        "what",
        "which",
        "whose",
        "whatever",
        "whichever",
        # adpositions
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "about",
        "as",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "among",
        "against",
        "along",
        "across",
        "behind",
        "beyond",
        "under",
        "over",
        "up",
        "down",
        "out",
        "off",
        "toward",
        "towards",
        "upon",
        "without",
        "within",
        "via",
        "per",
        "than",
        "like",
        "near",
        "since",
        "until",
        "despite",
        "except",
        "inside",
        "outside",
        "onto",
        "throughout",
        "underneath",
        "versus",
        "amid",
        "amongst",
        "besides",
        "concerning",
        "regarding",
        "round",
        "past",
        "opposite",
        "plus",
        "minus",
        "save",
        "bar",
        "worth",
        "unlike",
        # coordinating conjunctions
        "and",
        "or",
        "but",
        "nor",
        "yet",
        "so",
        # subordinating conjunctions
        "if",
        "because",
        "although",
        "though",
        "while",
        "when",
        "where",
        "whereas",
        "whether",
        "unless",
        "once",
        "whenever",
        "wherever",
        "lest",
        "provided",
        "supposing",
        "considering",
        "given",
        # auxiliaries and modals
        "be",
        "am",
        "is",
        "are",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "ought",
        "need",
        "dare",
        "ain't",
        "aren't",
        "can't",
        "couldn't",
        "didn't",
        "doesn't",
        "don't",
        "hadn't",
        "hasn't",
        "haven't",
        "isn't",
        "mightn't",
        "mustn't",
        "needn't",
        "shan't",
        "shouldn't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        # particles
        "not",
    }
)

# Subject pronouns allowed to stand alone only where the spec mandates it
# (e.g. "I | look forward to").  They are absent from FUNCTION_WORDS anyway.
MANDATED_ISOLATED: frozenset[str] = frozenset({"i"})

_EDGE_PUNCTUATION = string.punctuation + "“”‘’«»，。！？；：、（）【】《》"


class GoldSpan(NamedTuple):
    """Independent gold character span for a multiword expression."""

    text: str
    start: int
    end: int
    level: str


@dataclass(frozen=True)
class GoldenCase:
    """One candidate/golden segmentation case loaded from JSONL."""

    id: str
    text: str
    accepted: list[list[str]]
    hard_mwes: list[GoldSpan]
    primary_tag: str
    tags: list[str]
    split: str
    annotation_status: str
    mandatory: bool
    reviewed_at: str | None


def _chunk_offsets(text: str, chunks: Sequence[str]) -> list[tuple[int, int]]:
    """Locate chunks sequentially in ``text`` and return their character spans.

    Each chunk must be an exact substring at or after the end of the previous
    chunk.  No NFC/whitespace normalisation is performed; failure is a data bug.
    """
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for chunk in chunks:
        if not chunk:
            raise ValueError("empty chunk in segmentation")
        start = text.find(chunk, cursor)
        if start < 0:
            raise ValueError(
                f"chunk {chunk!r} not found in order at or after offset {cursor} in {text!r}"
            )
        end = start + len(chunk)
        offsets.append((start, end))
        cursor = end
    return offsets


def _boundary_offsets(text: str, chunks: Sequence[str]) -> set[int]:
    """Character offsets of chunk starts, excluding 0 and len(text)."""
    return {
        start for start, _end in _chunk_offsets(text, chunks) if start != 0 and start != len(text)
    }


def boundary_f1(
    text: str,
    predicted: Sequence[str],
    references: Sequence[Sequence[str]],
) -> float:
    """Boundary F1 against the best matching reference segmentation.

    The boundary set is the set of chunk-start character offsets, excluding 0
    and ``len(text)``.  Empty/empty scores 1.0; exactly one empty side scores
    0.0 for that reference.  The maximum over references is returned.
    """
    predicted_boundaries = _boundary_offsets(text, predicted)
    best = 0.0
    for reference in references:
        reference_boundaries = _boundary_offsets(text, reference)
        if not predicted_boundaries and not reference_boundaries:
            score = 1.0
        elif not predicted_boundaries or not reference_boundaries:
            score = 0.0
        else:
            common = len(predicted_boundaries & reference_boundaries)
            precision = common / len(predicted_boundaries)
            recall = common / len(reference_boundaries)
            score = (
                0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
            )
        best = max(best, score)
    return best


def exact_match(predicted: Sequence[str], references: Sequence[Sequence[str]]) -> bool:
    """True when the predicted chunk string sequence exactly equals a reference."""
    predicted_sequence = list(predicted)
    return any(predicted_sequence == list(reference) for reference in references)


def mwe_preserved(
    text: str,
    predicted: Sequence[str],
    gold_spans: Sequence[GoldSpan] | Sequence[tuple[str, int, int, str]],
) -> bool:
    """True when no predicted chunk boundary falls strictly inside any gold MWE."""
    boundaries = _boundary_offsets(text, predicted)
    for span in gold_spans:
        mwe_text, start, end, _level = span
        if not 0 <= start <= end <= len(text):
            raise ValueError(f"invalid gold span ({start}, {end}) for text length {len(text)}")
        if text[start:end] != mwe_text:
            raise ValueError(
                f"gold span text {mwe_text!r} does not match text[{start}:{end}] "
                f"({text[start:end]!r})"
            )
        if any(start < boundary < end for boundary in boundaries):
            return False
    return True


def _normalise_function_word(chunk: str) -> str:
    core = chunk.strip().strip(_EDGE_PUNCTUATION)
    return core.lower().replace("’", "'")


def isolated_function_word_ratio(
    chunks: Sequence[str],
    function_words: Collection[str] = FUNCTION_WORDS,
) -> float:
    """Share of chunks that are a lone function word (mandated subjects exempt).

    ``function_words`` defaults to the frozen test-side table; tests may pass a
    custom set to exercise the ``MANDATED_ISOLATED`` exemption branch.
    """
    if not chunks:
        return 0.0
    isolated = 0
    for chunk in chunks:
        core = _normalise_function_word(chunk)
        if core in MANDATED_ISOLATED:
            continue
        if core in function_words:
            isolated += 1
    return isolated / len(chunks)


def word_count(chunk: str) -> int:
    """Test-side word count using the frozen metric regex."""
    return len(WORD_RE.findall(chunk))


def length_distribution(chunks: Sequence[str]) -> dict[str, int]:
    """Bucket chunks by word count: 0 / 1 / 2-5 / 6+ plus the total denominator.

    The denominator is all chunks, including zero-word chunks (punctuation- or
    emoji-only).  Every chunk contributes to exactly one bucket.
    """
    distribution = {"0": 0, "1": 0, "2_5": 0, "6_plus": 0, "total": 0}
    for chunk in chunks:
        count = word_count(chunk)
        if count >= 6:
            distribution["6_plus"] += 1
        elif count >= 2:
            distribution["2_5"] += 1
        elif count == 1:
            distribution["1"] += 1
        else:
            distribution["0"] += 1
        distribution["total"] += 1
    return distribution


def corpus_sha256(path: str | Path) -> str:
    """Return the SHA-256 of the corpus file bytes (approved-hash gate)."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases(path: str | Path) -> list[GoldenCase]:
    """Load candidate/golden cases from a JSONL file."""
    source = Path(path)
    cases: list[GoldenCase] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
            cases.append(
                GoldenCase(
                    id=payload["id"],
                    text=payload["text"],
                    accepted=[list(sequence) for sequence in payload["accepted"]],
                    hard_mwes=[
                        GoldSpan(
                            text=item["text"],
                            start=item["start"],
                            end=item["end"],
                            level=item["level"],
                        )
                        for item in payload["hard_mwes"]
                    ],
                    primary_tag=payload["primary_tag"],
                    tags=list(payload["tags"]),
                    split=payload["split"],
                    annotation_status=payload["annotation_status"],
                    mandatory=payload["mandatory"],
                    reviewed_at=payload["reviewed_at"],
                )
            )
    return cases


# Deliberately simple test-side tokenizer in the same family as the canonical
# segmentation tokenizer: punctuation is independent, contractions/hyphenated
# words/numbers stay together.  This is only used by the weak FixedWindow
# baseline, never as a quality target.
_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)*%?"
    r"|[^\W\d_]+(?:['’-][^\W\d_]+)*"
    r"|[^\w\s]|_"
)


def tokenize_for_segmentation(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, token_text)`` spans for the baseline tokenizer."""
    return [(match.start(), match.end(), match.group()) for match in _TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class FixedWindowSegmenter:
    """Deliberately weak sanity-floor baseline: fixed-size token windows.

    This is not a quality target and must not be used to set pass thresholds;
    it exists to prove the metric/corpus pipeline catches an obviously poor
    segmentation.
    """

    window: int = 4

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be at least 1")

    def segment(self, text: str) -> list[str]:
        tokens = tokenize_for_segmentation(text)
        chunks: list[str] = []
        for index in range(0, len(tokens), self.window):
            window = tokens[index : index + self.window]
            start = window[0][0]
            end = window[-1][1]
            chunks.append(text[start:end])
        return chunks
