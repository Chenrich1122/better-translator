"""Deterministic phrase segmentation: candidates, DP, rules and lifecycle.

The segmenter consumes canonical :class:`SegToken` analyses from either the
spaCy analyzer or the deterministic fallback, protects Hard/technical MWE
spans, scores candidate spans with integer weights and selects a segmentation
with dynamic programming.  Ties are resolved by (score, fewer chunks, earlier
boundaries), matching the brute-force reference used by the tests.

Lifecycle: one background loader thread warms the analyzer (including forcing
the spaCy model load) and locks the engine to ``spacy`` on success or
``fallback`` on failure/timeout.  The engine never changes afterwards.
Analysis and chunk caches are keyed by the exact raw text plus versions and
engine; ``line_id`` is attached only when a ``SegmentedLine`` is returned.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from .errors import SegmentationIntegrityError
from .llm_contract import LineInput
from .phrase_analyzer import (
    FALLBACK_MODEL_VERSION,
    SEGMENTATION_VERSION,
    Analyzer,
    FallbackAnalyzer,
    build_spacy_analyzer,
)
from .phrase_mwe import MWE_DICTIONARY_VERSION, MweEntry, MweMatch, MweMatcher
from .phrase_scoring import (
    FUNCTION_OPTIONAL_WORDS,
    ScoringConfig,
    _candidate_allowed,
    _contiguous_matches,
    _entries_by_id,
    is_hard_break_token,
    load_scoring_config,
)
from .phrase_types import (
    CoreSegmentation,
    EngineName,
    LineAnalysis,
    MweLevel,
    PhraseChunk,
    SegmentedLine,
    SegToken,
)

__all__ = ["PhraseSegmenter", "get_default_segmenter"]

_LEVEL_RANK: dict[MweLevel, int] = {"hard": 0, "strong": 1, "soft": 2}


class _LruCache[K, V]:
    """Small thread-safe LRU cache with an explicit size bound."""

    def __init__(self, maxsize: int) -> None:
        if maxsize < 1:
            raise ValueError("cache_size must be positive")
        self._maxsize = maxsize
        self._data: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        with self._lock:
            try:
                value = self._data.pop(key)
            except KeyError:
                return None
            self._data[key] = value
            return value

    def put(self, key: K, value: V) -> None:
        with self._lock:
            self._data.pop(key, None)
            self._data[key] = value
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _tie_key(item: tuple[int, int, tuple[int, ...]]) -> tuple[int, int, tuple[int, ...]]:
    """DP tie-break: score, then fewer chunks, then earlier boundaries."""

    score, count, bounds = item
    return (score, -count, tuple(-boundary for boundary in bounds))


def _has_alnum(tokens: Sequence[SegToken]) -> bool:
    return any(any(char.isalnum() for char in token.text) for token in tokens)


class PhraseSegmenter:
    """Scores and segments lines with a locked spaCy-or-fallback engine."""

    def __init__(
        self,
        analyzer: Analyzer | None = None,
        analyzer_loader: Callable[[], Analyzer] | None = None,
        matcher: MweMatcher | None = None,
        scoring: ScoringConfig | None = None,
        *,
        cache_size: int = 1024,
        readiness_timeout: float = 30.0,
    ) -> None:
        if cache_size < 1:
            raise ValueError("cache_size must be positive")
        if readiness_timeout < 0:
            raise ValueError("readiness_timeout must not be negative")
        self._analyzer = analyzer
        self._loader = None if analyzer is not None else analyzer_loader
        if analyzer is None and analyzer_loader is None:
            self._loader = build_spacy_analyzer()
        self._matcher = matcher if matcher is not None else MweMatcher()
        self._scoring = scoring if scoring is not None else load_scoring_config()
        self._readiness_timeout = readiness_timeout
        self._cache_size = cache_size
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phrase-segmenter")
        self._state_lock = threading.Lock()
        self._analyze_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._started = analyzer is not None
        self._closed = False
        self._engine: EngineName = (
            "spacy"
            if analyzer is not None and not isinstance(analyzer, FallbackAnalyzer)
            else "fallback"
        )
        self._model_version = FALLBACK_MODEL_VERSION
        self._engine_locked = False
        self._analysis_cache: _LruCache[tuple[str, EngineName], LineAnalysis] = _LruCache(
            cache_size
        )
        self._chunk_cache: _LruCache[tuple[str, str, str, str, str, str], CoreSegmentation] = (
            _LruCache(cache_size)
        )
        if analyzer is not None:
            self._ready_event.set()

    # ------------------------------------------------------------------
    # Public lifecycle and versions
    # ------------------------------------------------------------------

    @property
    def engine(self) -> EngineName:
        return self._engine

    @property
    def segmentation_version(self) -> str:
        return SEGMENTATION_VERSION

    @property
    def dictionary_version(self) -> str:
        return MWE_DICTIONARY_VERSION

    @property
    def scoring_version(self) -> str:
        return self._scoring.version

    @property
    def model_version(self) -> str:
        return self._model_version

    def start_background(self) -> None:
        """Start the single loader worker without blocking the caller."""

        self._ensure_started()

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Wait once for engine readiness, locking fallback on timeout."""

        self._ensure_started()
        wait = self._readiness_timeout if timeout is None else max(0.0, timeout)
        if self._ready_event.wait(wait):
            return True
        if self._ready_event.is_set():
            return True
        self._lock_fallback()
        return False

    def clear_caches(self) -> None:
        self._analysis_cache.clear()
        self._chunk_cache.clear()

    def close(self) -> None:
        """Release the loader worker; idempotent and safe before readiness."""

        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        if not self._ready_event.is_set():
            self._lock_fallback()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Segmentation API
    # ------------------------------------------------------------------

    def segment_line(self, text: str, line_id: int = 0) -> SegmentedLine:
        """Segment one raw line; the chunk cache never stores ``line_id``."""

        self._ensure_ready()
        analysis = self._analyze(text)
        key = (
            text,
            analysis.engine,
            analysis.model_version,
            SEGMENTATION_VERSION,
            MWE_DICTIONARY_VERSION,
            self._scoring.version,
        )
        core = self._chunk_cache.get(key)
        if core is None:
            core = self._build_core(text, analysis)
            self._chunk_cache.put(key, core)
        return SegmentedLine(
            line_id=line_id,
            text=core.text,
            tokens=core.tokens,
            chunks=core.chunks,
            hard_mwe_spans=core.hard_mwe_spans,
            engine=core.engine,
            segmentation_version=core.segmentation_version,
            dictionary_version=core.dictionary_version,
            scoring_version=core.scoring_version,
            model_version=core.model_version,
        )

    def segment_lines(self, lines: Sequence[LineInput]) -> list[SegmentedLine]:
        """Segment a page in order, waiting for readiness at most once."""

        self._ensure_ready()
        return [self.segment_line(line.text, line.id) for line in lines]

    # ------------------------------------------------------------------
    # Startup, readiness and engine locking
    # ------------------------------------------------------------------

    def _ensure_started(self) -> None:
        with self._state_lock:
            should_start = not self._started and not self._closed
            if should_start:
                self._started = True
        if should_start:
            self._executor.submit(self._background_load)

    def _ensure_ready(self) -> None:
        if self._ready_event.is_set():
            return
        self._ensure_started()
        self.wait_ready(None)

    def _background_load(self) -> None:
        loader = self._loader
        if loader is None:
            return
        try:
            analyzer = loader()
            # Task 4's factory is lazy: force the model load/warm-up here, on
            # the background thread, before advertising readiness.
            warm_up = analyzer.analyze("")
        except Exception:  # noqa: BLE001 - any load failure locks fallback
            self._lock_fallback()
            return
        with self._state_lock:
            if self._closed or self._engine_locked or self._ready_event.is_set():
                return
            self._analyzer = analyzer
            self._engine = warm_up.engine
            self._model_version = warm_up.model_version
            self._engine_locked = True
            self._ready_event.set()

    def _lock_fallback(self) -> None:
        with self._state_lock:
            if self._engine_locked:
                return
            self._analyzer = FallbackAnalyzer()
            self._engine = "fallback"
            self._model_version = FALLBACK_MODEL_VERSION
            self._engine_locked = True
            self._ready_event.set()

    # ------------------------------------------------------------------
    # Analysis cache
    # ------------------------------------------------------------------

    def _analyze(self, text: str) -> LineAnalysis:
        requested_engine = self._engine
        cached = self._analysis_cache.get((text, requested_engine))
        if cached is not None:
            return cached
        with self._analyze_lock:
            cached = self._analysis_cache.get((text, requested_engine))
            if cached is not None:
                return cached
            analyzer = self._analyzer
            if analyzer is None:
                self._lock_fallback()
                analyzer = self._analyzer
            if analyzer is None:  # pragma: no cover - defensive
                raise SegmentationIntegrityError("no analyzer available")
            analysis = analyzer.analyze(text)
            if not self._engine_locked:
                self._engine = analysis.engine
                self._model_version = analysis.model_version
                self._engine_locked = True
            self._analysis_cache.put((text, analysis.engine), analysis)
            return analysis

    # ------------------------------------------------------------------
    # Core segmentation
    # ------------------------------------------------------------------

    def _build_core(self, text: str, analysis: LineAnalysis) -> CoreSegmentation:
        tokens = analysis.tokens
        if not tokens or not _has_alnum(tokens):
            return CoreSegmentation(
                text=text,
                tokens=tokens,
                chunks=(),
                hard_mwe_spans=(),
                engine=analysis.engine,
                segmentation_version=SEGMENTATION_VERSION,
                dictionary_version=MWE_DICTIONARY_VERSION,
                scoring_version=self._scoring.version,
                model_version=analysis.model_version,
            )
        matches = _contiguous_matches(tokens, self._matcher)
        entries = _entries_by_id(self._matcher)
        hard_matches = [match for match in matches if match.level == "hard"]
        hard_spans = tuple(
            (tokens[match.start].start, tokens[match.end - 1].end) for match in hard_matches
        )
        starts = self._dp_starts(tokens, matches, entries)
        if starts is None:
            chunks = self._safe_chunks(text, tokens, matches)
        else:
            chunks = self._chunks_from_starts(text, tokens, starts, matches)
        chunks = _mark_optional(chunks, tokens, matches)
        try:
            _validate_core(tokens, chunks, hard_matches, entries)
        except SegmentationIntegrityError:
            chunks = _mark_optional(self._safe_chunks(text, tokens, matches), tokens, matches)
            _validate_core(tokens, chunks, hard_matches, entries)
        return CoreSegmentation(
            text=text,
            tokens=tokens,
            chunks=chunks,
            hard_mwe_spans=hard_spans,
            engine=analysis.engine,
            segmentation_version=SEGMENTATION_VERSION,
            dictionary_version=MWE_DICTIONARY_VERSION,
            scoring_version=self._scoring.version,
            model_version=analysis.model_version,
        )

    def _dp_starts(
        self,
        tokens: Sequence[SegToken],
        matches: Sequence[MweMatch],
        entries: dict[str, MweEntry],
    ) -> tuple[int, ...] | None:
        """Return internal chunk starts, or ``None`` when no path exists."""

        n = len(tokens)
        limit = self._scoring.max_tokens
        longest_hard = max(
            (match.end - match.start for match in matches if match.level == "hard"),
            default=0,
        )
        limit = max(limit, longest_hard)
        best: list[tuple[int, int, tuple[int, ...]] | None] = [None] * (n + 1)
        best[n] = (0, 0, ())
        for i in range(n - 1, -1, -1):
            options: list[tuple[int, int, tuple[int, ...]]] = []
            for j in range(i + 1, min(n, i + limit) + 1):
                if not _candidate_allowed(i, j, tokens, matches, entries):
                    continue
                suffix = best[j]
                if suffix is None:
                    continue
                candidate_score = self._scoring.score_with_matches(i, j, tokens, matches, entries)
                bounds = suffix[2] if i == 0 else (i,) + suffix[2]
                options.append((candidate_score + suffix[0], suffix[1] + 1, bounds))
            if options:
                best[i] = max(options, key=_tie_key)
        if best[0] is None:
            return None
        return best[0][2]

    def _chunks_from_starts(
        self,
        text: str,
        tokens: Sequence[SegToken],
        starts: Sequence[int],
        matches: Sequence[MweMatch],
    ) -> tuple[PhraseChunk, ...]:
        boundaries = (0, *starts, len(tokens))
        return tuple(
            _make_chunk(text, tokens, boundaries[index], boundaries[index + 1], matches)
            for index in range(len(boundaries) - 1)
        )

    def _safe_chunks(
        self,
        text: str,
        tokens: Sequence[SegToken],
        matches: Sequence[MweMatch],
    ) -> tuple[PhraseChunk, ...]:
        """Fail-safe segmentation: Hard spans whole, hard punctuation alone.

        Gaps between Hard spans are grouped, but every sentence-punctuation
        token is still emitted as its own single-token chunk so the
        punctuation boundary policy holds even without a valid DP path.
        """

        n = len(tokens)
        hard = sorted((match.start, match.end) for match in matches if match.level == "hard")
        boundaries: list[tuple[int, int]] = []
        cursor = 0
        for start, end in hard:
            if start < cursor:
                continue
            boundaries.extend(_split_hard_punctuation(tokens, cursor, start))
            boundaries.append((start, end))
            cursor = end
        boundaries.extend(_split_hard_punctuation(tokens, cursor, n))
        return tuple(_make_chunk(text, tokens, start, end, matches) for start, end in boundaries)


def _make_chunk(
    text: str,
    tokens: Sequence[SegToken],
    start: int,
    end: int,
    matches: Sequence[MweMatch],
) -> PhraseChunk:
    chunk_start = tokens[start].start
    chunk_end = tokens[end - 1].end
    level: MweLevel | None = None
    for match in matches:
        if (
            start <= match.start
            and match.end <= end
            and (level is None or _LEVEL_RANK[match.level] < _LEVEL_RANK[level])
        ):
            level = match.level
    return PhraseChunk(
        text=text[chunk_start:chunk_end],
        start=chunk_start,
        end=chunk_end,
        token_start=start,
        token_end=end,
        mwe_level=level,
        gloss_optional=False,
    )


def _split_hard_punctuation(
    tokens: Sequence[SegToken],
    start: int,
    end: int,
) -> list[tuple[int, int]]:
    """Split ``tokens[start:end]`` so every hard-break token stands alone."""

    spans: list[tuple[int, int]] = []
    piece_start = start
    for index in range(start, end):
        if not is_hard_break_token(tokens[index]):
            continue
        if piece_start < index:
            spans.append((piece_start, index))
        spans.append((index, index + 1))
        piece_start = index + 1
    if piece_start < end:
        spans.append((piece_start, end))
    return spans


def _mark_optional(
    chunks: Sequence[PhraseChunk],
    tokens: Sequence[SegToken],
    matches: Sequence[MweMatch],
) -> tuple[PhraseChunk, ...]:
    """Apply the current ``gloss_optional`` policy to every chunk.

    Punctuation-only chunks, standalone non-MWE function words
    (``and``/``or``/``of``/``to``/``that``) and single AUX/modal chunks may
    omit Chinese/pos/senses (user decision: auxiliaries stay English-only).
    Subjects are normal content and must be translated (2026-12-04 fix).
    """

    exact_mwe_spans = {(match.start, match.end) for match in matches}
    marked: list[PhraseChunk] = []
    for chunk in chunks:
        content = [
            token for token in tokens[chunk.token_start : chunk.token_end] if not token.is_punct
        ]
        optional = not content
        if len(content) == 1:
            token = content[0]
            span = (chunk.token_start, chunk.token_end)
            if token.text.casefold() in FUNCTION_OPTIONAL_WORDS and span not in exact_mwe_spans:
                optional = True
            if token.pos == "AUX":
                optional = True
        marked.append(replace(chunk, gloss_optional=optional))
    return tuple(marked)


def _validate_core(
    tokens: Sequence[SegToken],
    chunks: Sequence[PhraseChunk],
    hard_matches: Sequence[MweMatch],
    entries: dict[str, MweEntry],
) -> None:
    n = len(tokens)
    if not chunks:
        if n:
            raise SegmentationIntegrityError("non-empty tokens without chunks")
        return
    cursor = 0
    previous_end = -1
    for chunk in chunks:
        if chunk.token_start != cursor or chunk.token_end <= chunk.token_start:
            raise SegmentationIntegrityError("chunk coverage is not contiguous")
        if chunk.start != tokens[chunk.token_start].start:
            raise SegmentationIntegrityError("chunk start offset mismatch")
        if chunk.end != tokens[chunk.token_end - 1].end:
            raise SegmentationIntegrityError("chunk end offset mismatch")
        if chunk.end <= chunk.start or chunk.start < previous_end:
            raise SegmentationIntegrityError("chunk offsets overlap")
        chunk_tokens = tokens[chunk.token_start : chunk.token_end]
        if len(chunk_tokens) > 1 and any(is_hard_break_token(token) for token in chunk_tokens):
            raise SegmentationIntegrityError("hard-break punctuation inside a multi-token chunk")
        previous_end = chunk.end
        cursor = chunk.token_end
    if cursor != n:
        raise SegmentationIntegrityError("chunks do not cover all tokens")
    for match in hard_matches:
        if any(match.start < chunk.token_start < match.end for chunk in chunks):
            raise SegmentationIntegrityError("Hard MWE is split by a chunk boundary")
        if any(match.start < chunk.token_end < match.end for chunk in chunks):
            raise SegmentationIntegrityError("Hard MWE is split by a chunk boundary")
        containing = [
            chunk
            for chunk in chunks
            if chunk.token_start <= match.start and match.end <= chunk.token_end
        ]
        if not containing:
            raise SegmentationIntegrityError("Hard MWE is not covered by one chunk")
        entry = entries.get(match.entry_id)
        if entry is None:
            continue
        chunk = containing[0]
        if entry.isolate_before and chunk.token_start != match.start:
            raise SegmentationIntegrityError("Hard MWE isolation-before violated")
        if entry.isolate_after and chunk.token_end != match.end:
            raise SegmentationIntegrityError("Hard MWE isolation-after violated")


_DEFAULT_SEGMENTER: PhraseSegmenter | None = None
_DEFAULT_SEGMENTER_LOCK = threading.Lock()


def get_default_segmenter() -> PhraseSegmenter:
    """Return the process-level lazy segmenter (Task 6 consumer, Task 10 owner)."""

    global _DEFAULT_SEGMENTER
    if _DEFAULT_SEGMENTER is None:
        with _DEFAULT_SEGMENTER_LOCK:
            if _DEFAULT_SEGMENTER is None:
                _DEFAULT_SEGMENTER = PhraseSegmenter(analyzer_loader=build_spacy_analyzer())
    return _DEFAULT_SEGMENTER
