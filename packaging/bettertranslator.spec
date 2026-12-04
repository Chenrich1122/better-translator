# -*- mode: python ; coding: utf-8 -*-
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))

datas = [
    (
        os.path.join(ROOT, "src", "bettertranslator", "static"),
        "bettertranslator/static",
    ),
    (
        os.path.join(ROOT, "src", "bettertranslator", "data", "ocr"),
        "bettertranslator/data/ocr",
    ),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

for package in ("webview", "pythonnet", "clr_loader"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# RapidOCR 3.x loads its YAML routing config at import time and the ONNX
# inference backend dynamically. The PP-OCRv6 weights themselves are bundled
# under bettertranslator/data/ocr, so only the YAML files are collected here.
datas += collect_data_files("rapidocr", includes=["*.yaml"])
binaries += collect_dynamic_libs("onnxruntime")
hiddenimports += [
    "rapidocr.main",
    "rapidocr.inference_engine.onnxruntime",
]

# Phrase segmentation (M5 increment): spaCy/thinc/model data and metadata,
# blis dynamic libraries, and the packaged MWE/scoring JSON.
for package in ("spacy", "thinc", "en_core_web_sm"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden
datas += collect_data_files("bettertranslator", includes=["data/*.json"])
binaries += collect_dynamic_libs("blis")
hiddenimports += [
    "spacy",
    "thinc",
    "en_core_web_sm",
    "bettertranslator.services.phrase_segmentation",
    "bettertranslator.services.phrase_analyzer",
]

a = Analysis(
    [os.path.join(ROOT, "src", "bettertranslator", "__main__.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BetterTranslator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="BetterTranslator",
)
