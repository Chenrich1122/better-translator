import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "dist" / "BetterTranslator" / "BetterTranslator.exe"

pytestmark = [pytest.mark.packaging, pytest.mark.enable_socket]


@pytest.mark.timeout(240)
def test_packaged_self_test_and_data(tmp_path):
    # This is a release gate; a missing exe must fail, never skip.
    assert EXE.exists(), "未构建打包产物：先运行 pyinstaller 命令"
    report = tmp_path / "report.json"
    env = os.environ.copy()
    env["BETTERTRANSLATOR_CONFIG_DIR"] = str(tmp_path / "config")
    result = subprocess.run(
        [str(EXE), "--self-test", "--report", str(report)],
        env=env,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["version"] == "0.1.0"
    assert data["checks"]["server_started"] is True
    assert data["checks"]["health"] is True
    assert data["checks"]["static"] is True
    assert data["checks"]["phrase_segmentation"] is True
    assert data["segmentation_engine"] in {"spacy", "fallback"}

    internal = EXE.parent / "_internal"
    assert (internal / "bettertranslator" / "static" / "index.html").exists()
    ocr_dir = internal / "bettertranslator" / "data" / "ocr"
    for name in (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ppocrv6_dict.txt",
    ):
        assert (ocr_dir / name).is_file(), f"打包产物缺少 OCR 模型：{name}"
    assert (internal / "rapidocr" / "config.yaml").is_file(), "打包产物缺少 rapidocr 配置"
    assert (internal / "rapidocr" / "default_models.yaml").is_file()
    assert (internal / "bettertranslator" / "data" / "phrase_mwe.json").exists()
    assert (internal / "bettertranslator" / "data" / "phrase_scoring.json").exists()
    assert list(internal.rglob("en_core_web_sm*/meta.json")), "打包产物缺少 spaCy 模型"
    assert list(internal.rglob("blis*")), "打包产物缺少 blis 动态库"
