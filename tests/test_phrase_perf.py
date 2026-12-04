"""Task 9 phrase performance sanity checks and event-loop responsiveness.

The ``perf``-marked tests use generous sanity limits so environment variance
does not turn the opt-in benchmark suite into a flaky gate.  The strict
targets (20-30 word hot p95 <= 100 ms, cache-hit p95 <= 5 ms) are recorded and
measured by ``scripts/phrase_bench.py`` and the verification document.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time

import pytest

from bettertranslator.services.phrase_segmentation import PhraseSegmenter
from bettertranslator.services.translation_service import TranslationService
from tests.conftest import FakeSegmenter, RecordingCache, drain, make_page_lines
from tests.test_translation_service import FakeClient, make_completion


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty sample")
    rank = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[rank]


@pytest.mark.perf
def test_warm_analysis_p95_sanity(segmenter: PhraseSegmenter) -> None:
    texts = [f"Line {i} wants to take care of the family after school" for i in range(200)]
    for text in texts[:10]:
        segmenter.segment_line(text)  # warm-up
    segmenter.clear_caches()
    samples = []
    for text in texts:
        start = time.perf_counter()
        segmenter.segment_line(text)
        samples.append((time.perf_counter() - start) * 1000)
    assert percentile(samples, 95) < 500  # generous sanity; strict target in bench


@pytest.mark.perf
def test_cache_hit_p95_sanity(segmenter: PhraseSegmenter) -> None:
    text = "I want to take care of my family"
    segmenter.segment_line(text)
    samples = []
    for _ in range(200):
        start = time.perf_counter()
        segmenter.segment_line(text)
        samples.append((time.perf_counter() - start) * 1000)
    assert percentile(samples, 95) < 20


async def test_translation_segmentation_runs_off_event_loop() -> None:
    class BlockingSegmenter(FakeSegmenter):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def segment_lines(self, lines):
            self.entered.set()
            self.release.wait(timeout=10)
            return super().segment_lines(lines)

    blocking_segmenter = BlockingSegmenter()

    async def responder(user, call_index):
        return make_completion(user)

    service = TranslationService(
        RecordingCache(), FakeClient(responder), segmenter=blocking_segmenter
    )
    task = asyncio.create_task(drain(service, make_page_lines(["The cat.", "The dog."]), "phrase"))
    # Wait for the worker thread to enter segmentation without wall-clock assertions.
    while not blocking_segmenter.entered.is_set():
        await asyncio.sleep(0.01)
    assert not task.done()
    # The event loop must still run another task while segmentation is blocked.
    tick = asyncio.Event()
    asyncio.get_running_loop().call_soon(tick.set)
    await asyncio.wait_for(tick.wait(), timeout=1.0)
    blocking_segmenter.release.set()
    await task


@pytest.mark.perf
def test_page_level_segmentation_budget(segmenter: PhraseSegmenter) -> None:
    texts = [f"Line {i} has enough words to translate in phrase mode." for i in range(25)]
    start = time.perf_counter()
    for text in texts:
        segmenter.segment_line(text)
    assert (time.perf_counter() - start) * 1000 < 3000
