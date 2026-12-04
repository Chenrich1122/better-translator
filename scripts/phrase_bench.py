#!/usr/bin/env python
"""Phrase-segmentation benchmark for Task 9.

Measures cold start (subprocess import + model load), hot analysis latency on
distinct 20-30 word texts, cache-hit latency, a 25-line page, three-way
concurrent callers sharing one segmenter, and process RSS.  Output is a single
JSON object on stdout so results can be archived with the verification doc.

Usage:
    uv run python scripts/phrase_bench.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

COLD_TIMEOUT_S = 300
HOT_SAMPLE_COUNT = 120
HOT_WARMUP = 10
CACHE_SAMPLE_COUNT = 300
PAGE_LINE_COUNT = 25
CONCURRENCY_THREADS = 3
CONCURRENCY_CALLS_PER_THREAD = 8

HOT_TEMPLATES = (
    "The research team reviewed the new clinical data after the morning meeting "
    "and updated the shared report with the latest findings.",
    "Engineers measured the pressure inside the reactor while the control system "
    "recorded every change in temperature and flow.",
    "The product manager explained the roadmap to the engineering team before "
    "the quarterly planning session started on Monday.",
    "Doctors compared the trial results with the earlier study and recommended "
    "a smaller dose for older patients in the clinic.",
)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty sample")
    rank = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[rank]


def summarise(samples: list[float]) -> dict[str, float | int]:
    return {
        "sample_count": len(samples),
        "min_ms": round(min(samples), 3),
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
        "p99_ms": round(percentile(samples, 99), 3),
        "max_ms": round(max(samples), 3),
        "mean_ms": round(statistics.fmean(samples), 3),
    }


def hot_texts(count: int = HOT_SAMPLE_COUNT) -> list[str]:
    return [f"Case {index}. {HOT_TEMPLATES[index % len(HOT_TEMPLATES)]}" for index in range(count)]


def page_texts() -> list[str]:
    return [
        f"Page line {index}. {HOT_TEMPLATES[index % len(HOT_TEMPLATES)]}"
        for index in range(PAGE_LINE_COUNT)
    ]


def concurrency_texts(thread_index: int) -> list[str]:
    return [
        f"Thread {thread_index} item {index}. {HOT_TEMPLATES[index % len(HOT_TEMPLATES)]}"
        for index in range(CONCURRENCY_CALLS_PER_THREAD)
    ]


def word_counts(texts: list[str]) -> tuple[int, int]:
    counts = [len(text.split()) for text in texts]
    return min(counts), max(counts)


def rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def _cold_child() -> int:
    """Subprocess entry point: import the pipeline, load the engine, report."""

    started = time.perf_counter()
    from bettertranslator.services.phrase_analyzer import build_spacy_analyzer
    from bettertranslator.services.phrase_segmentation import PhraseSegmenter

    imported = time.perf_counter()
    segmenter = PhraseSegmenter(analyzer_loader=build_spacy_analyzer(), readiness_timeout=60.0)
    ready = segmenter.wait_ready(60.0)
    loaded = time.perf_counter()
    payload = {
        "ready": ready,
        "engine": segmenter.engine,
        "model_version": segmenter.model_version,
        "import_ms": round((imported - started) * 1000, 3),
        "load_ms": round((loaded - imported) * 1000, 3),
        "process_total_ms": round((loaded - started) * 1000, 3),
        "rss_mb": rss_mb(),
    }
    segmenter.close()
    json.dump(payload, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


def measure_cold_start() -> dict[str, object]:
    command = [sys.executable, str(SCRIPT_PATH), "--cold-child"]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=COLD_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"cold_start_ms": None, "error": f"cold child timed out after {COLD_TIMEOUT_S}s"}
    wall_ms = round((time.perf_counter() - started) * 1000, 1)
    result: dict[str, object] = {
        "cold_start_ms": wall_ms,
        "returncode": completed.returncode,
    }
    stdout = completed.stdout.strip()
    if stdout:
        try:
            payload = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError:
            result["error"] = "cold child did not emit JSON"
            result["stdout_tail"] = stdout[-500:]
        else:
            result.update(payload)
    else:
        result["error"] = "cold child emitted no output"
    if completed.returncode != 0:
        result.setdefault("error", "cold child failed")
        result["stderr_tail"] = completed.stderr[-1000:]
    return result


def bench_hot(segmenter) -> dict[str, object]:
    texts = hot_texts()
    for text in texts[:HOT_WARMUP]:
        segmenter.segment_line(text)
    segmenter.clear_caches()
    samples = []
    for text in texts:
        start = time.perf_counter()
        segmenter.segment_line(text)
        samples.append((time.perf_counter() - start) * 1000)
    summary = summarise(samples)
    low, high = word_counts(texts)
    summary.update({"warmup_samples": HOT_WARMUP, "word_count_min": low, "word_count_max": high})
    return summary


def bench_cache_hit(segmenter) -> dict[str, object]:
    text = hot_texts(1)[0]
    segmenter.segment_line(text)
    samples = []
    for _ in range(CACHE_SAMPLE_COUNT):
        start = time.perf_counter()
        segmenter.segment_line(text)
        samples.append((time.perf_counter() - start) * 1000)
    summary = summarise(samples)
    summary["warmup_samples"] = 1
    return summary


def bench_page(segmenter) -> dict[str, object]:
    from bettertranslator.services.llm_contract import LineInput

    texts = page_texts()
    lines = [LineInput(id=index, text=text, tokens=[]) for index, text in enumerate(texts)]
    segmenter.clear_caches()
    start = time.perf_counter()
    segmenter.segment_lines(lines)
    total_ms = (time.perf_counter() - start) * 1000
    low, high = word_counts(texts)
    return {
        "line_count": len(texts),
        "total_ms": round(total_ms, 3),
        "per_line_ms": round(total_ms / len(texts), 3),
        "word_count_min": low,
        "word_count_max": high,
    }


def bench_concurrency(segmenter) -> dict[str, object]:
    segmenter.clear_caches()
    barrier = threading.Barrier(CONCURRENCY_THREADS)

    def run(index: int) -> float:
        texts = concurrency_texts(index)
        barrier.wait(timeout=30)
        start = time.perf_counter()
        for text in texts:
            segmenter.segment_line(text)
        return (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    with ThreadPoolExecutor(
        max_workers=CONCURRENCY_THREADS, thread_name_prefix="phrase-bench"
    ) as pool:
        futures = [pool.submit(run, index) for index in range(CONCURRENCY_THREADS)]
        thread_ms = [round(future.result(), 3) for future in futures]
    wall_ms = (time.perf_counter() - start) * 1000
    total_calls = CONCURRENCY_THREADS * CONCURRENCY_CALLS_PER_THREAD
    return {
        "threads": CONCURRENCY_THREADS,
        "calls_per_thread": CONCURRENCY_CALLS_PER_THREAD,
        "total_calls": total_calls,
        "wall_ms": round(wall_ms, 3),
        "thread_ms": thread_ms,
        "calls_per_second": round(total_calls / (wall_ms / 1000), 3) if wall_ms else None,
    }


def environment(segmenter) -> dict[str, object]:
    from importlib import metadata

    def version(package: str) -> str | None:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "cpu_count": os.cpu_count(),
        "spacy": version("spacy"),
        "spacy_model_package": version("en-core-web-sm"),
        "engine": segmenter.engine,
        "model_version": segmenter.model_version,
        "segmentation_version": segmenter.segmentation_version,
        "dictionary_version": segmenter.dictionary_version,
        "scoring_version": segmenter.scoring_version,
        "psutil": version("psutil"),
    }


def run_benchmark() -> dict[str, object]:
    from bettertranslator.services.phrase_analyzer import build_spacy_analyzer
    from bettertranslator.services.phrase_segmentation import PhraseSegmenter

    rss_before = rss_mb()
    cold_start = measure_cold_start()

    segmenter = PhraseSegmenter(analyzer_loader=build_spacy_analyzer(), readiness_timeout=60.0)
    ready = segmenter.wait_ready(60.0)
    rss_loaded = rss_mb()
    try:
        report_environment = environment(segmenter)
        hot = bench_hot(segmenter)
        cache_hit = bench_cache_hit(segmenter)
        page = bench_page(segmenter)
        concurrency = bench_concurrency(segmenter)
        rss_after = rss_mb()
    finally:
        segmenter.close()

    hot_p95 = hot["p95_ms"]
    cache_p95 = cache_hit["p95_ms"]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": report_environment,
        "engine": {
            "ready": ready,
            "engine": segmenter.engine,
            "model_version": segmenter.model_version,
        },
        "cold_start": cold_start,
        "hot_analysis": hot,
        "cache_hit": cache_hit,
        "page_level": page,
        "concurrency": concurrency,
        "memory": {
            "rss_before_mb": rss_before,
            "rss_after_load_mb": rss_loaded,
            "rss_after_bench_mb": rss_after,
            "rss_delta_mb": (
                round(rss_after - rss_before, 2)
                if rss_after is not None and rss_before is not None
                else None
            ),
        },
        "targets": {
            "hot_analysis_p95_ms_max": 100.0,
            "cache_hit_p95_ms_max": 5.0,
            "hot_analysis_pass": bool(hot_p95 is not None and hot_p95 <= 100.0),
            "cache_hit_pass": bool(cache_p95 is not None and cache_p95 <= 5.0),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phrase segmentation benchmark")
    parser.add_argument("--cold-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cold_child:
        return _cold_child()
    report = run_benchmark()
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
