# Bundled OCR models

`PP-OCRv6_det_small.onnx`, `PP-OCRv6_rec_small.onnx`, and `ppocrv6_dict.txt`
are the PP-OCRv6 Small detection/recognition models and character dictionary
used by RapidOCR.

- Source: PaddleOCR / RapidOCR
- License: Apache-2.0
- Upstream: https://github.com/PaddlePaddle/PaddleOCR and
  https://github.com/RapidAI/RapidOCR

The files are redistributed unmodified. `bettertranslator` only loads them
from this directory; it never downloads OCR weights at runtime.
