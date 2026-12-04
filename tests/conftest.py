from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pymupdf as fitz
import pytest

from bettertranslator.models import PageLines, SourceLine
from bettertranslator.services.llm_contract import LineInput
from bettertranslator.services.phrase_analyzer import FallbackAnalyzer
from bettertranslator.services.phrase_segmentation import PhraseSegmenter
from bettertranslator.services.phrase_types import PhraseChunk, SegmentedLine
from bettertranslator.services.tokenizer import tokenize_line

# Rule-shaped chunkings for the texts used by the phrase E2E and launcher
# self-test.  Function-word chunks (``and``/``to``/...) are optional glosses.
_FAKE_CHUNKINGS: Mapping[str, tuple[tuple[str, bool], ...]] = {
    "The professor explained the new machine learning model to the students.": (
        ("The professor", False),
        ("explained", False),
        ("the new", False),
        ("machine learning model", False),
        ("to", True),
        ("the students.", False),
    ),
    "data visualisation and dashboards": (
        ("data visualisation", False),
        ("and", True),
        ("dashboards", False),
    ),
    "The system uses a convolutional neural network to extract features": (
        ("The system", False),
        ("uses", False),
        ("a convolutional neural network", False),
        ("to", True),
        ("extract features", False),
    ),
}


class FakeSegmenter:
    """Deterministic rule-shaped segmenter: no spaCy, no background work.

    Known test sentences use the fixed chunkings above; every other non-empty
    line stays one chunk so word/phrase behavior is easy to distinguish.
    Task 10 reuses this fake for the self-test phrase probe.
    """

    engine = "fallback"
    segmentation_version = "fake-seg-v1"
    dictionary_version = "fake-mwe-v1"
    scoring_version = "fake-score-v1"
    model_version = "fake-model-v1"

    def __init__(
        self,
        chunkings: Mapping[str, tuple[tuple[str, bool], ...]] | None = None,
    ) -> None:
        self._chunkings = dict(_FAKE_CHUNKINGS if chunkings is None else chunkings)
        self.closed = False
        self.segment_calls = 0

    def segment_lines(self, lines: list[LineInput]) -> list[SegmentedLine]:
        self.segment_calls += 1
        return [self._segment_line(line) for line in lines]

    def _segment_line(self, line: LineInput) -> SegmentedLine:
        pieces = self._chunkings.get(line.text)
        if not line.text:
            chunks: tuple[PhraseChunk, ...] = ()
        elif pieces is None:
            chunks = (
                PhraseChunk(
                    text=line.text,
                    start=0,
                    end=len(line.text),
                    token_start=0,
                    token_end=max(1, len(line.tokens)),
                ),
            )
        else:
            chunks = self._build_chunks(line.text, pieces)
        return SegmentedLine(
            line_id=line.id,
            text=line.text,
            tokens=(),
            chunks=chunks,
            hard_mwe_spans=(),
            engine="fallback",
            segmentation_version=self.segmentation_version,
            dictionary_version=self.dictionary_version,
            scoring_version=self.scoring_version,
            model_version=self.model_version,
        )

    @staticmethod
    def _build_chunks(text: str, pieces: tuple[tuple[str, bool], ...]) -> tuple[PhraseChunk, ...]:
        chunks: list[PhraseChunk] = []
        cursor = 0
        token_cursor = 0
        for chunk_text, optional in pieces:
            start = text.find(chunk_text, cursor)
            if start < 0:
                raise AssertionError(f"fake chunking does not match {text!r}: {chunk_text!r}")
            end = start + len(chunk_text)
            token_count = max(1, len(chunk_text.split()))
            chunks.append(
                PhraseChunk(
                    text=chunk_text,
                    start=start,
                    end=end,
                    token_start=token_cursor,
                    token_end=token_cursor + token_count,
                    gloss_optional=optional,
                )
            )
            cursor = end
            token_cursor += token_count
        return tuple(chunks)

    def start_background(self) -> None:
        return

    def wait_ready(self, timeout: float | None = None) -> bool:
        return True

    def clear_caches(self) -> None:
        return

    def close(self) -> None:
        self.closed = True


class BrokenSegmenter(FakeSegmenter):
    """Returns empty chunkings so integrity validation must fail."""

    def segment_lines(self, lines: list[LineInput]) -> list[SegmentedLine]:
        self.segment_calls += 1
        return [
            SegmentedLine(
                line_id=line.id,
                text=line.text,
                tokens=(),
                chunks=(),
                hard_mwe_spans=(),
                engine="fallback",
                segmentation_version=self.segmentation_version,
                dictionary_version=self.dictionary_version,
                scoring_version=self.scoring_version,
                model_version=self.model_version,
            )
            for line in lines
        ]


class RecordingCache:
    """Cache stub that records writes and always misses."""

    def __init__(self) -> None:
        self.puts = []

    def get(self, key):
        return None

    def put(self, key, lines):
        self.puts.append(key)


def make_page_lines(texts, start_id=0):
    lines = [
        SourceLine(
            id=start_id + index,
            text=text,
            tokens=tokenize_line(text),
            bbox=(0.0, 0.0, 0.0, 0.0),
        )
        for index, text in enumerate(texts)
    ]
    return PageLines(page=1, source="text", width=612, height=792, lines=lines)


async def drain(service, page_lines, granularity="word", sentence=False, retry_ids=None):
    return [
        event
        async for event in service.translate_page(page_lines, granularity, sentence, retry_ids)
    ]


@pytest.fixture(scope="module")
def segmenter() -> PhraseSegmenter:
    """Module-scoped fallback-engine segmenter for rule/perf checks."""

    phrase_segmenter = PhraseSegmenter(analyzer=FallbackAnalyzer())
    yield phrase_segmenter
    phrase_segmenter.close()


@pytest.fixture(autouse=True)
def isolated_config_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("BETTERTRANSLATOR_CONFIG_DIR", str(tmp_path / "config"))


@pytest.fixture
def text_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "sample-text.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (72, 100),
        "The professor emphasized that attendance matters.",
        fontsize=14,
        fontname="helv",
    )
    page.insert_text(
        (72, 140),
        "Students should review the lecture notes.",
        fontsize=14,
        fontname="helv",
    )
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    source = fitz.open()
    page = source.new_page(width=595, height=842)
    page.insert_text(
        (72, 100),
        "Scanned lecture content appears here.",
        fontsize=16,
        fontname="helv",
    )
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    png = pix.tobytes("png")
    source.close()

    path = tmp_path / "sample-scan.pdf"
    doc = fitz.open()
    target = doc.new_page(width=595, height=842)
    target.insert_image(target.rect, stream=png)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "two-page.pdf"
    doc = fitz.open()
    first = doc.new_page(width=595, height=842)
    first.insert_text((72, 100), "First page race sample text.", fontsize=14, fontname="helv")
    second = doc.new_page(width=595, height=842)
    second.insert_text((72, 100), "Second page wins the race.", fontsize=14, fontname="helv")
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def three_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "three-page.pdf"
    doc = fitz.open()
    first = doc.new_page(width=595, height=842)
    first.insert_text(
        (72, 100), "Third upload wins the navigation race.", fontsize=14, fontname="helv"
    )
    doc.new_page(width=595, height=842)
    doc.new_page(width=595, height=842)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def encrypted_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "encrypted.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret")
    doc.save(
        path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    doc.close()
    return path
