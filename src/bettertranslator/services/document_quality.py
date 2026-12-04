"""Page/region image quality metrics and gated OCR preprocessing.

This is Stage 2 of the document-understanding pipeline: measure OpenCV-derived
quality signals on rendered page/region images, then run only the enhancement
that the measurements call for. Clarity (Laplacian variance and Tenengrad) is
reported but never "fixed" here -- this module intentionally performs no
super-resolution or sharpening. Enhancement is limited to denoise, deskew and
CLAHE, each gated by its own flag in :class:`QualityReport`.

Blank and tiny images are handled without raising. A payload that cannot be
decoded as an image raises :class:`ValueError`.

The report type is local to this stage for now; Task 4 maps it onto the
Document IR quality contract when the pipeline is wired together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

QualityReason = Literal[
    "blank_image",
    "tiny_image",
    "low_clarity",
    "skewed",
    "low_contrast",
    "noisy",
]

# Gate defaults. These are the values used unless a caller passes a custom
# QualityThresholds instance to assess_quality().
DEFAULT_SKEW_THRESHOLD_DEGREES = 1.0
DEFAULT_MIN_CONTRAST = 0.25
DEFAULT_MAX_NOISE_SCORE = 0.03
DEFAULT_MIN_LAPLACIAN_VARIANCE = 100.0
DEFAULT_MIN_TENENGRAD = 15_000.0
DEFAULT_BLANK_STD_MAX = 1.0
DEFAULT_MIN_DIMENSION = 32

# Measurement parameters. Kept as named constants so the report is reproducible
# and no behavior depends on inline literals.
MIN_METRIC_DIMENSION = 3
CONTRAST_LOW_PERCENTILE = 1.0
CONTRAST_HIGH_PERCENTILE = 99.0
CONTRAST_SMOOTHING_KERNEL_SIZE = 3
NOISE_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float64,
)
GRAYSCALE_MAX = 255.0

# Skew search: coarse scan over the whole range, then a fine pass around the
# coarse winner. Analysis is downscaled to keep the scan cheap.
SKEW_SEARCH_LIMIT_DEGREES = 10.0
SKEW_COARSE_STEP_DEGREES = 0.5
SKEW_FINE_STEP_DEGREES = 0.1
SKEW_COARSE_STEPS_PER_FINE_RANGE = 5
SKEW_ANALYSIS_MAX_EDGE = 600
SKEW_MIN_ANALYSIS_DIMENSION = 8

# Enhancement parameters.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
DENOISE_KERNEL_SIZE = 3
MIN_ENHANCEMENT_DIMENSION = 3
MIN_DESKEW_ANGLE_DEGREES = 0.1
DESKEW_BORDER_VALUE = 255


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """Configurable gates applied to the measured quality metrics."""

    skew_degrees: float = DEFAULT_SKEW_THRESHOLD_DEGREES
    min_contrast: float = DEFAULT_MIN_CONTRAST
    max_noise_score: float = DEFAULT_MAX_NOISE_SCORE
    min_laplacian_variance: float = DEFAULT_MIN_LAPLACIAN_VARIANCE
    min_tenengrad: float = DEFAULT_MIN_TENENGRAD
    blank_std_max: float = DEFAULT_BLANK_STD_MAX
    min_dimension: int = DEFAULT_MIN_DIMENSION


DEFAULT_THRESHOLDS = QualityThresholds()


class QualityReport(BaseModel):
    """Measured image quality and the preprocessing gates it triggers.

    ``estimated_skew_deg`` is the signed OpenCV rotation angle that would make
    the text horizontal (positive means counter-clockwise correction), so it can
    be passed straight to :func:`enhance_for_ocr`. ``contrast`` is the robust
    p1-p99 grayscale spread (after light noise smoothing) scaled to 0..1.
    ``noise_score`` is an Immerkaer Gaussian-noise estimate scaled by 255.
    Clarity metrics are diagnostic only: this stage does not sharpen or upscale.
    """

    width: int = Field(ge=0)
    height: int = Field(ge=0)
    laplacian_variance: float = Field(ge=0)
    tenengrad: float = Field(ge=0)
    estimated_skew_deg: float
    contrast: float = Field(ge=0.0, le=1.0)
    noise_score: float = Field(ge=0.0)
    needs_deskew: bool = False
    needs_contrast: bool = False
    needs_denoise: bool = False
    needs_enhancement: bool = False
    reasons: list[QualityReason] = Field(default_factory=list)


def _decode_gray(png: bytes) -> np.ndarray:
    """Decode encoded image bytes to a single-channel uint8 array."""
    if not png:
        raise ValueError("cannot decode an empty image payload")
    buffer = np.frombuffer(png, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError("cannot decode image payload")
    return image


def _laplacian_variance(gray: np.ndarray) -> float:
    if min(gray.shape) < MIN_METRIC_DIMENSION:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _tenengrad(gray: np.ndarray) -> float:
    if min(gray.shape) < MIN_METRIC_DIMENSION:
        return 0.0
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(grad_x * grad_x + grad_y * grad_y))


def _contrast(gray: np.ndarray) -> float:
    # Light smoothing keeps sensor noise from widening the percentiles and
    # masking genuinely low tonal contrast.
    if min(gray.shape) >= CONTRAST_SMOOTHING_KERNEL_SIZE:
        gray = cv2.GaussianBlur(
            gray,
            (CONTRAST_SMOOTHING_KERNEL_SIZE, CONTRAST_SMOOTHING_KERNEL_SIZE),
            0,
        )
    low = float(np.percentile(gray, CONTRAST_LOW_PERCENTILE))
    high = float(np.percentile(gray, CONTRAST_HIGH_PERCENTILE))
    return float(np.clip((high - low) / GRAYSCALE_MAX, 0.0, 1.0))


def _noise_score(gray: np.ndarray) -> float:
    if min(gray.shape) < MIN_METRIC_DIMENSION:
        return 0.0
    response = cv2.filter2D(
        gray.astype(np.float64),
        cv2.CV_64F,
        NOISE_KERNEL,
        borderType=cv2.BORDER_REFLECT,
    )
    sigma = float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(response)) / 6.0)
    return sigma / GRAYSCALE_MAX


def _projection_variance(mask: np.ndarray, angle: float) -> float:
    height, width = mask.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    projection = rotated.sum(axis=1, dtype=np.float64)
    return float(np.var(projection))


def _estimate_skew(gray: np.ndarray) -> float:
    """Estimate the signed rotation that aligns text rows with the horizontal."""
    height, width = gray.shape
    if min(height, width) < SKEW_MIN_ANALYSIS_DIMENSION:
        return 0.0

    scale = min(1.0, SKEW_ANALYSIS_MAX_EDGE / float(max(height, width)))
    analysis = gray
    if scale < 1.0:
        analysis = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    _, ink_mask = cv2.threshold(
        analysis,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    if not ink_mask.any():
        return 0.0

    coarse_steps = round(SKEW_SEARCH_LIMIT_DEGREES / SKEW_COARSE_STEP_DEGREES)
    best_angle = 0.0
    best_score = _projection_variance(ink_mask, best_angle)
    for step in range(-coarse_steps, coarse_steps + 1):
        angle = step * SKEW_COARSE_STEP_DEGREES
        score = _projection_variance(ink_mask, angle)
        if score > best_score:
            best_angle = angle
            best_score = score

    for fine_step in range(
        -SKEW_COARSE_STEPS_PER_FINE_RANGE,
        SKEW_COARSE_STEPS_PER_FINE_RANGE + 1,
    ):
        angle = best_angle + fine_step * SKEW_FINE_STEP_DEGREES
        score = _projection_variance(ink_mask, angle)
        if score > best_score:
            best_angle = angle
            best_score = score

    return round(best_angle, 2)


def assess_quality(
    png: bytes,
    *,
    thresholds: QualityThresholds = DEFAULT_THRESHOLDS,
) -> QualityReport:
    """Measure a rendered page/region and report which enhancements it needs.

    Deterministic for a given payload, OpenCV build and threshold set. Blank
    images report ``blank_image`` and trigger no enhancement; images smaller
    than ``thresholds.min_dimension`` additionally report ``tiny_image``.
    """
    gray = _decode_gray(png)
    height, width = gray.shape
    contrast = _contrast(gray)

    if float(np.std(gray)) <= thresholds.blank_std_max:
        return QualityReport(
            width=width,
            height=height,
            laplacian_variance=0.0,
            tenengrad=0.0,
            estimated_skew_deg=0.0,
            contrast=contrast,
            noise_score=0.0,
            reasons=["blank_image"],
        )

    laplacian_variance = _laplacian_variance(gray)
    tenengrad = _tenengrad(gray)
    noise_score = _noise_score(gray)
    estimated_skew_deg = _estimate_skew(gray)

    reasons: list[QualityReason] = []
    if min(height, width) < thresholds.min_dimension:
        reasons.append("tiny_image")
    if (
        laplacian_variance < thresholds.min_laplacian_variance
        and tenengrad < thresholds.min_tenengrad
    ):
        reasons.append("low_clarity")
    if abs(estimated_skew_deg) >= thresholds.skew_degrees:
        reasons.append("skewed")
    if contrast < thresholds.min_contrast:
        reasons.append("low_contrast")
    if noise_score > thresholds.max_noise_score:
        reasons.append("noisy")

    needs_deskew = "skewed" in reasons
    needs_contrast = "low_contrast" in reasons
    needs_denoise = "noisy" in reasons

    return QualityReport(
        width=width,
        height=height,
        laplacian_variance=laplacian_variance,
        tenengrad=tenengrad,
        estimated_skew_deg=estimated_skew_deg,
        contrast=contrast,
        noise_score=noise_score,
        needs_deskew=needs_deskew,
        needs_contrast=needs_contrast,
        needs_denoise=needs_denoise,
        needs_enhancement=needs_deskew or needs_contrast or needs_denoise,
        reasons=reasons,
    )


def _deskew(gray: np.ndarray, angle: float) -> np.ndarray:
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = max(1, round(height * sine + width * cosine))
    new_height = max(1, round(height * cosine + width * sine))
    matrix[0, 2] += new_width / 2.0 - width / 2.0
    matrix[1, 2] += new_height / 2.0 - height / 2.0
    return cv2.warpAffine(
        gray,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=DESKEW_BORDER_VALUE,
    )


def enhance_for_ocr(png: bytes, report: QualityReport) -> bytes:
    """Apply only the enhancements flagged by ``report`` and return PNG bytes.

    Denoise, deskew and CLAHE run only when their corresponding flag is set;
    when the aggregate ``needs_enhancement`` flag is false the original payload
    is returned untouched. There is deliberately no upscaling or sharpening.
    """
    if not report.needs_enhancement:
        return png
    if not (report.needs_denoise or report.needs_deskew or report.needs_contrast):
        return png

    gray = _decode_gray(png)
    if min(gray.shape) < MIN_ENHANCEMENT_DIMENSION:
        return png

    enhanced = gray
    if report.needs_denoise and min(enhanced.shape) >= DENOISE_KERNEL_SIZE:
        enhanced = cv2.medianBlur(enhanced, DENOISE_KERNEL_SIZE)
    if report.needs_deskew and abs(report.estimated_skew_deg) >= MIN_DESKEW_ANGLE_DEGREES:
        enhanced = _deskew(enhanced, report.estimated_skew_deg)
    if report.needs_contrast:
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        enhanced = clahe.apply(enhanced)

    success, encoded = cv2.imencode(".png", enhanced)
    if not success:
        raise ValueError("could not encode enhanced image as PNG")
    return bytes(encoded.tobytes())
