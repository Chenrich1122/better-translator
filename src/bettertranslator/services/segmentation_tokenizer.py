r"""Canonical tokenizer for phrase segmentation (fallback engine).

This tokenizer is intentionally independent from the display tokenizer in
``bettertranslator.services.tokenizer`` (Word Mode).  Phrase chunks align with
these tokens (or with spaCy ``Doc`` tokens when the spaCy engine is active),
never with display tokens.

Offsets are Python code-point indices into the raw source string, so
``text[token.start:token.end] == token.text`` always holds.  JavaScript
consumers must convert code-point offsets to UTF-16 indices (an astral emoji
such as ``"😀"`` is one code point but two UTF-16 code units).

The fallback is deterministic: ``dep`` and ``head`` are always ``None``;
``pos``/``tag`` come from a frozen function-word table plus simple suffix
morphology.  Whitespace is skipped; every punctuation or connector character is
its own token.  Every non-whitespace code point is covered by exactly one
token: code points the main pattern does not match (notably ``"_"``, the
connector punctuation that is ``\w`` but neither a letter nor
``[^\w\s]``) are emitted as exact-span tokens as well.  Emoji/symbols are
single tokens but are not ``is_punct``; a ZWJ sequence is split per code point,
so consumers must not assume one token per grapheme.

``tag`` values are engine-specific and approximate.  Fallback tags such as
``PART``/``AUX`` are not spaCy/PTB-compatible, so callers must not compare
fallback tags with spaCy tags.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType

from .phrase_types import SegToken

__all__ = ["IRREGULAR_LEMMAS", "SEGMENT_RE", "tokenize_segmentation"]

# Numbers/percentages, letter words with optional apostrophes (Unicode letters;
# CJK included), or a single non-space punctuation/symbol character.
SEGMENT_RE = re.compile(
    r"\d+(?:[.,]\d+)*%?|[^\W\d_]+(?:['’][^\W\d_]+)*|[^\w\s]",
    re.UNICODE,
)

# Frozen function-word inventory.  Values are coarse spaCy-style POS tags used
# by the fallback analyzer; ``dep``/``head`` remain unknown.  Later groups win
# on ambiguous surface forms (e.g. "that" is DET, "as" is ADP, "this" is DET).
FUNCTION_WORD_POS: Mapping[str, str] = MappingProxyType(
    {
        word: pos
        for words, pos in (
            (frozenset({"not"}), "PART"),
            (
                frozenset(
                    {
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
                        "done",
                        "doing",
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
                        "i'm",
                        "i've",
                        "i'll",
                        "i'd",
                        "you're",
                        "you've",
                        "you'll",
                        "you'd",
                        "he's",
                        "he'd",
                        "she's",
                        "she'd",
                        "it's",
                        "we're",
                        "we've",
                        "we'll",
                        "we'd",
                        "they're",
                        "they've",
                        "they'll",
                        "they'd",
                        "that's",
                        "there's",
                        "what's",
                        "let's",
                    }
                ),
                "AUX",
            ),
            (
                frozenset(
                    {
                        "i",
                        "you",
                        "he",
                        "she",
                        "it",
                        "we",
                        "they",
                        "me",
                        "him",
                        "us",
                        "them",
                        "who",
                        "whom",
                        "someone",
                        "somebody",
                        "something",
                        "anyone",
                        "anybody",
                        "anything",
                        "everyone",
                        "everybody",
                        "everything",
                        "nobody",
                        "nothing",
                        "none",
                        "myself",
                        "yourself",
                        "himself",
                        "herself",
                        "itself",
                        "ourselves",
                        "yourselves",
                        "themselves",
                        "mine",
                        "yours",
                        "ours",
                        "theirs",
                    }
                ),
                "PRON",
            ),
            (
                frozenset(
                    {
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
                        "that",
                        "as",
                        "so",
                    }
                ),
                "SCONJ",
            ),
            (frozenset({"and", "or", "but", "nor", "yet", "so"}), "CCONJ"),
            (
                frozenset(
                    {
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
                    }
                ),
                "ADP",
            ),
            (
                frozenset(
                    {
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
                    }
                ),
                "DET",
            ),
        )
        for word in words
    }
)

_FUNCTION_TAG: Mapping[str, str] = MappingProxyType(
    {
        "DET": "DT",
        "ADP": "IN",
        "PRON": "PRP",
        "AUX": "VB",
        "CCONJ": "CC",
        "SCONJ": "IN",
        "PART": "PART",
    }
)

# Common irregular forms plus the inflections needed to match Hard MWEs by
# lemma (e.g. "takes care of", "looks forward to", "paid attention to",
# "used to").  Everything else is lowercased without stemming.
IRREGULAR_LEMMAS: Mapping[str, str] = MappingProxyType(
    {
        # be / have / do
        "am": "be",
        "is": "be",
        "are": "be",
        "was": "be",
        "were": "be",
        "been": "be",
        "being": "be",
        "has": "have",
        "had": "have",
        "having": "have",
        "does": "do",
        "did": "do",
        "done": "do",
        "doing": "do",
        # go / take / come / see / get
        "went": "go",
        "gone": "go",
        "goes": "go",
        "going": "go",
        "took": "take",
        "taken": "take",
        "takes": "take",
        "taking": "take",
        "came": "come",
        "comes": "come",
        "coming": "come",
        "saw": "see",
        "seen": "see",
        "sees": "see",
        "seeing": "see",
        "got": "get",
        "gotten": "get",
        "gets": "get",
        "getting": "get",
        # make / know / think / say / find / give / tell
        "made": "make",
        "makes": "make",
        "making": "make",
        "knew": "know",
        "known": "know",
        "knows": "know",
        "knowing": "know",
        "thought": "think",
        "thinks": "think",
        "thinking": "think",
        "said": "say",
        "says": "say",
        "saying": "say",
        "found": "find",
        "finds": "find",
        "finding": "find",
        "gave": "give",
        "given": "give",
        "gives": "give",
        "giving": "give",
        "told": "tell",
        "tells": "tell",
        "telling": "tell",
        # become / leave / feel / bring / begin / keep / hold / write
        "became": "become",
        "becomes": "become",
        "becoming": "become",
        "left": "leave",
        "leaves": "leave",
        "leaving": "leave",
        "felt": "feel",
        "feels": "feel",
        "feeling": "feel",
        "brought": "bring",
        "brings": "bring",
        "bringing": "bring",
        "began": "begin",
        "begun": "begin",
        "begins": "begin",
        "beginning": "begin",
        "kept": "keep",
        "keeps": "keep",
        "keeping": "keep",
        "held": "hold",
        "holds": "hold",
        "holding": "hold",
        "wrote": "write",
        "written": "write",
        "writes": "write",
        "writing": "write",
        # stand / hear / mean / meet / run / pay / sit / speak
        "stood": "stand",
        "stands": "stand",
        "standing": "stand",
        "heard": "hear",
        "hears": "hear",
        "hearing": "hear",
        "meant": "mean",
        "means": "mean",
        "meaning": "mean",
        "met": "meet",
        "meets": "meet",
        "meeting": "meet",
        "ran": "run",
        "runs": "run",
        "running": "run",
        "paid": "pay",
        "pays": "pay",
        "paying": "pay",
        "sat": "sit",
        "sits": "sit",
        "sitting": "sit",
        "spoke": "speak",
        "spoken": "speak",
        "speaks": "speak",
        "speaking": "speak",
        # lie / lead / grow / lose / fall / send / build / understand
        "lay": "lie",
        "lain": "lie",
        "lies": "lie",
        "lying": "lie",
        "led": "lead",
        "leads": "lead",
        "leading": "lead",
        "grew": "grow",
        "grown": "grow",
        "grows": "grow",
        "growing": "grow",
        "lost": "lose",
        "loses": "lose",
        "losing": "lose",
        "fell": "fall",
        "fallen": "fall",
        "falls": "fall",
        "falling": "fall",
        "sent": "send",
        "sends": "send",
        "sending": "send",
        "built": "build",
        "builds": "build",
        "building": "build",
        "understood": "understand",
        "understands": "understand",
        "understanding": "understand",
        # draw / break / spend / rise / drive / buy / wear / choose
        "drew": "draw",
        "drawn": "draw",
        "draws": "draw",
        "drawing": "draw",
        "broke": "break",
        "broken": "break",
        "breaks": "break",
        "breaking": "break",
        "spent": "spend",
        "spends": "spend",
        "spending": "spend",
        "rose": "rise",
        "risen": "rise",
        "rises": "rise",
        "rising": "rise",
        "drove": "drive",
        "driven": "drive",
        "drives": "drive",
        "driving": "drive",
        "bought": "buy",
        "buys": "buy",
        "buying": "buy",
        "wore": "wear",
        "worn": "wear",
        "wears": "wear",
        "wearing": "wear",
        "chose": "choose",
        "chosen": "choose",
        "chooses": "choose",
        "choosing": "choose",
        # eat / drink / sleep / teach / catch / fight / seek / sell / win
        "ate": "eat",
        "eaten": "eat",
        "eats": "eat",
        "eating": "eat",
        "drank": "drink",
        "drunk": "drink",
        "drinks": "drink",
        "drinking": "drink",
        "slept": "sleep",
        "sleeps": "sleep",
        "sleeping": "sleep",
        "taught": "teach",
        "teaches": "teach",
        "teaching": "teach",
        "caught": "catch",
        "catches": "catch",
        "catching": "catch",
        "fought": "fight",
        "fights": "fight",
        "fighting": "fight",
        "sought": "seek",
        "seeks": "seek",
        "seeking": "seek",
        "sold": "sell",
        "sells": "sell",
        "selling": "sell",
        "won": "win",
        "wins": "win",
        "winning": "win",
        # use / look (Hard MWE inflections) / invariant verbs
        "uses": "use",
        "used": "use",
        "using": "use",
        "looks": "look",
        "looked": "look",
        "looking": "look",
        "put": "put",
        "puts": "put",
        "putting": "put",
        "cut": "cut",
        "cuts": "cut",
        "cutting": "cut",
        "set": "set",
        "sets": "set",
        "setting": "set",
        "let": "let",
        "lets": "let",
        "letting": "let",
        "forgot": "forget",
        "forgotten": "forget",
        "forgets": "forget",
        "forgetting": "forget",
    }
)


def _classify(lower: str, *, is_punct: bool) -> tuple[str, str]:
    """Return ``(pos, tag)`` for a fallback token; ``lower`` is the surface."""
    if is_punct:
        # Fallback keeps the brief's default for non-word tokens; consumers use
        # ``is_punct`` rather than the POS to identify punctuation.
        return "NOUN", "X"
    function_pos = FUNCTION_WORD_POS.get(lower)
    if function_pos is not None:
        return function_pos, _FUNCTION_TAG[function_pos]
    if lower.endswith("ly") and len(lower) > 2:
        return "ADV", "RB"
    if lower.endswith("ing") and len(lower) > 3:
        return "VERB", "VBG"
    if lower.endswith("ed") and len(lower) > 2:
        return "VERB", "VBD"
    if len(lower) > 2 and lower.endswith(("ous", "ful", "ive", "al", "y")):
        return "ADJ", "JJ"
    return "NOUN", "X"


def _make_token(surface: str, start: int, end: int) -> SegToken:
    lower = surface.lower()
    is_punct = len(surface) == 1 and unicodedata.category(surface).startswith("P")
    pos, tag = _classify(lower, is_punct=is_punct)
    return SegToken(
        text=surface,
        start=start,
        end=end,
        lemma=IRREGULAR_LEMMAS.get(lower, lower),
        pos=pos,
        tag=tag,
        dep=None,
        head=None,
        is_punct=is_punct,
    )


def _gap_tokens(text: str, start: int, end: int) -> list[SegToken]:
    """Emit exact-span tokens for non-whitespace code points the regex skips."""
    return [
        _make_token(text[index], index, index + 1)
        for index in range(start, end)
        if not text[index].isspace()
    ]


def tokenize_segmentation(text: str) -> tuple[SegToken, ...]:
    """Tokenize ``text`` into canonical contiguous :class:`SegToken` spans."""
    tokens: list[SegToken] = []
    cursor = 0
    for match in SEGMENT_RE.finditer(text):
        start, end = match.span()
        tokens.extend(_gap_tokens(text, cursor, start))
        tokens.append(_make_token(match.group(0), start, end))
        cursor = end
    tokens.extend(_gap_tokens(text, cursor, len(text)))
    return tuple(tokens)
