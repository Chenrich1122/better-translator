from __future__ import annotations

import cv2
import numpy as np
import pytest

from bettertranslator.services.document_quality import (
    DEFAULT_THRESHOLDS,
    QualityReport,
    QualityThresholds,
    assess_quality,
    enhance_for_ocr,
)

IMAGE_WIDTH = 480
IMAGE_HEIGHT = 320
TEXT_LINES = (
    "The quick brown fox",
    "jumps over the lazy dog",
    "Document quality gate",
    "OpenCV metrics test",
    "Skew and contrast",
)


def make_text_image(
    *,
    background: int = 255,
    foreground: int = 0,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> np.ndarray:
    image = np.full((height, width), background, dtype=np.uint8)
    for index, text in enumerate(TEXT_LINES):
        cv2.putText(
            image,
            text,
            (30, 50 + index * 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            foreground,
            2,
            cv2.LINE_AA,
        )
    return image


def encode_png(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image)
    assert success
    return bytes(encoded.tobytes())


def decode_png(png: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    return image


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = round(height * sine + width * cosine)
    new_height = round(height * cosine + width * sine)
    matrix[0, 2] += new_width / 2.0 - width / 2.0
    matrix[1, 2] += new_height / 2.0 - height / 2.0
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def test_blurred_image_has_lower_clarity_and_is_reported() -> None:
    sharp_png = encode_png(make_text_image())
    blurred_png = encode_png(cv2.GaussianBlur(make_text_image(), (9, 9), 2.0))

    sharp = assess_quality(sharp_png)
    blurred = assess_quality(blurred_png)

    assert sharp.laplacian_variance > blurred.laplacian_variance * 10
    assert sharp.tenengrad > blurred.tenengrad * 3
    assert sharp.noise_score > blurred.noise_score
    assert "low_clarity" not in sharp.reasons
    assert "low_clarity" in blurred.reasons
    # Clarity is diagnostic only: this stage has no sharpening/super-resolution.
    assert blurred.needs_enhancement is False


def test_skewed_text_is_flagged_and_deskewed() -> None:
    skewed_png = encode_png(rotate_image(make_text_image(), -5.0))

    report = assess_quality(skewed_png)
    assert abs(report.estimated_skew_deg) >= 4.5
    assert report.needs_deskew is True
    assert report.needs_enhancement is True
    assert "skewed" in report.reasons

    enhanced_png = enhance_for_ocr(skewed_png, report)
    enhanced_report = assess_quality(enhanced_png)
    assert abs(enhanced_report.estimated_skew_deg) < DEFAULT_THRESHOLDS.skew_degrees


def test_low_contrast_is_flagged_for_clahe() -> None:
    low_contrast_png = encode_png(make_text_image(background=220, foreground=175))

    report = assess_quality(low_contrast_png)
    assert report.contrast < DEFAULT_THRESHOLDS.min_contrast
    assert report.needs_contrast is True
    assert report.needs_enhancement is True
    assert "low_contrast" in report.reasons

    enhanced_png = enhance_for_ocr(low_contrast_png, report)
    enhanced_report = assess_quality(enhanced_png)
    assert enhanced_report.contrast > report.contrast


def test_noisy_image_is_flagged_for_denoise() -> None:
    generator = np.random.default_rng(42)
    clean = make_text_image().astype(np.int16)
    noised = np.clip(
        clean + generator.normal(0.0, 20.0, clean.shape),
        0,
        255,
    ).astype(np.uint8)

    report = assess_quality(encode_png(noised))
    assert report.noise_score > DEFAULT_THRESHOLDS.max_noise_score
    assert report.needs_denoise is True
    assert report.needs_enhancement is True
    assert "noisy" in report.reasons

    enhanced_report = assess_quality(enhance_for_ocr(encode_png(noised), report))
    assert enhanced_report.noise_score < report.noise_score


def test_clean_image_needs_no_enhancement_and_round_trips() -> None:
    clean_png = encode_png(make_text_image())

    report = assess_quality(clean_png)

    assert report.needs_deskew is False
    assert report.needs_contrast is False
    assert report.needs_denoise is False
    assert report.needs_enhancement is False
    assert report.reasons == []
    assert enhance_for_ocr(clean_png, report) == clean_png


def test_assessment_and_enhancement_are_deterministic() -> None:
    image = rotate_image(make_text_image(background=220, foreground=175), -4.0)
    png = encode_png(image)

    first = assess_quality(png)
    second = assess_quality(png)

    assert first == second
    assert enhance_for_ocr(png, first) == enhance_for_ocr(png, second)


def test_empty_payload_raises_value_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        assess_quality(b"")
    with pytest.raises(ValueError, match="decode"):
        assess_quality(b"not an image")


def test_blank_image_is_reported_and_not_enhanced() -> None:
    blank_png = encode_png(np.full((120, 160), 255, dtype=np.uint8))

    report = assess_quality(blank_png)

    assert (report.width, report.height) == (160, 120)
    assert report.reasons == ["blank_image"]
    assert report.laplacian_variance == 0.0
    assert report.tenengrad == 0.0
    assert report.estimated_skew_deg == 0.0
    assert report.contrast == 0.0
    assert report.noise_score == 0.0
    assert report.needs_enhancement is False
    assert enhance_for_ocr(blank_png, report) == blank_png


@pytest.mark.parametrize("shape", [(2, 2), (10, 10)])
def test_tiny_images_are_handled_safely(shape: tuple[int, int]) -> None:
    image = np.zeros(shape, dtype=np.uint8)
    image[::2, ::2] = 255
    png = encode_png(image)

    report = assess_quality(png)

    assert (report.width, report.height) == (shape[1], shape[0])
    assert "tiny_image" in report.reasons
    assert decode_png(enhance_for_ocr(png, report)).shape == shape


def test_single_pixel_image_is_handled_safely() -> None:
    png = encode_png(np.array([[128]], dtype=np.uint8))

    report = assess_quality(png)

    assert (report.width, report.height) == (1, 1)
    assert report.reasons == ["blank_image"]
    assert report.needs_enhancement is False
    assert decode_png(enhance_for_ocr(png, report)).shape == (1, 1)


def test_thresholds_are_configurable() -> None:
    skewed_png = encode_png(rotate_image(make_text_image(), -3.0))

    default_report = assess_quality(skewed_png)
    relaxed_report = assess_quality(
        skewed_png,
        thresholds=QualityThresholds(skew_degrees=5.0),
    )

    assert default_report.needs_deskew is True
    assert relaxed_report.needs_deskew is False


def test_enhancement_returns_decodable_png_for_all_flagged_operations() -> None:
    generator = np.random.default_rng(7)
    low_contrast = make_text_image(background=240, foreground=210).astype(np.int16)
    noisy = np.clip(
        low_contrast + generator.normal(0.0, 35.0, low_contrast.shape),
        0,
        255,
    ).astype(np.uint8)
    png = encode_png(rotate_image(noisy, -6.0))

    report = assess_quality(png)
    assert report.needs_deskew is True
    assert report.needs_contrast is True
    assert report.needs_denoise is True
    assert report.needs_enhancement is True

    enhanced_png = enhance_for_ocr(png, report)
    enhanced = decode_png(enhanced_png)

    assert enhanced.ndim == 2
    assert enhanced.dtype == np.uint8
    assert enhanced.size > 0
    enhanced_report = assess_quality(enhanced_png)
    assert abs(enhanced_report.estimated_skew_deg) < abs(report.estimated_skew_deg)


def test_manual_report_without_enhancement_returns_original_payload() -> None:
    png = encode_png(make_text_image())
    report = QualityReport(
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
        laplacian_variance=1.0,
        tenengrad=1.0,
        estimated_skew_deg=9.0,
        contrast=0.01,
        noise_score=1.0,
        reasons=["skewed", "low_contrast", "noisy"],
    )

    assert report.needs_enhancement is False
    assert enhance_for_ocr(png, report) == png
