"""Thin CLI for the Document Understanding v2 evaluation harness.

The evaluation logic lives in
``bettertranslator.services.document_eval``; this script only parses paths,
loads the corpus/optional real samples and writes the two reports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bettertranslator.services.document_eval import (
    evaluate,
    load_corpus,
    load_samples,
    render_json,
    render_markdown,
    validate_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "tests" / "data" / "document_eval" / "corpus.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "verification" / "document-understanding-v2.md"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "verification" / "document-understanding-v2.json"


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the deterministic document-understanding evaluation baseline.",
    )
    parser.add_argument("--corpus", type=Path, default=None, help="语料清单路径")
    parser.add_argument("--out-md", type=Path, default=None, help="Markdown 报告路径")
    parser.add_argument("--out-json", type=Path, default=None, help="JSON 报告路径")
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="跳过需要 OCR 的 scanned/mixed 用例并标记",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="真实标注样本目录（<stem>.pdf + <stem>.expected.json）",
    )
    args = parser.parse_args(argv)

    corpus_path = args.corpus or DEFAULT_CORPUS
    corpus = load_corpus(corpus_path)
    validate_corpus(corpus)

    sample_cases = []
    skipped_samples: list[tuple[str, str]] = []
    if args.samples is not None:
        sample_cases, skipped_samples = load_samples(args.samples)

    result = evaluate(
        corpus,
        corpus_label=_display_path(corpus_path),
        sample_cases=sample_cases,
        skipped_samples=skipped_samples,
        no_ocr=args.no_ocr,
    )

    out_md = args.out_md or DEFAULT_OUT_MD
    out_json = args.out_json or DEFAULT_OUT_JSON
    _write_text(out_json, render_json(result))
    _write_text(out_md, render_markdown(result))

    summary = result.summary
    print(
        f"评测完成：{summary.evaluated_cases} 个用例已评估，{len(summary.skipped_cases)} 个跳过。"
    )
    coverage = summary.metrics.get("text_coverage")
    if coverage is not None:
        print(
            f"text_coverage mean={coverage['mean']:.4f} min={coverage['min']:.4f}；"
            f"cer mean={summary.metrics['cer']['mean']:.4f}"
        )
    print(f"JSON: {_display_path(out_json)}")
    print(f"MD:   {_display_path(out_md)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
