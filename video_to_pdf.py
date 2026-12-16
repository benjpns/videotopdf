"""Convert a video of book pages into an image-based PDF."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pikepdf
import pytesseract
import pypdfium2
from PIL import Image, ImageOps
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_HAND_RECHECK_INTERVAL_SECONDS = 0.1
_HAND_CLEAR_CONFIRMATION_SAMPLES = 3
_HAND_SKIN_OVERLAP_THRESHOLD = 0.0005
_DUPLICATE_HASH_THRESHOLD = 8
_SINGLE_PDF_RENDER_SCALE = 2.0
_SINGLE_FOLD_OVERLAP_RATIO = 0.02


@dataclass
class FrameCandidate:
    frame: np.ndarray
    hand_mask: np.ndarray
    landmark_mask: np.ndarray
    cleaned_frame: np.ndarray
    sharpness: float
    printed_page_numbers: tuple[int, ...] | None = None


@dataclass
class PageFingerprint:
    gray: np.ndarray
    hand_mask: np.ndarray
    perceptual_hash: np.ndarray
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray | None
    recognized_text: str


def difference_hash(image: np.ndarray) -> np.ndarray:
    """Return a 64-bit difference hash for a BGR or grayscale image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return resized[:, 1:] > resized[:, :-1]


def _perceptual_hash(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low_frequencies = cv2.dct(resized.astype(np.float32))[:8, :8]
    median = np.median(low_frequencies.flatten()[1:])
    return low_frequencies > median


def _ensure_hand_model() -> Path:
    cache_base = os.environ.get("LOCALAPPDATA")
    cache_directory = (
        Path(cache_base) if cache_base else Path.home() / ".cache"
    ) / "VideoToPdf"
    cache_directory.mkdir(parents=True, exist_ok=True)
    model_path = cache_directory / "hand_landmarker.task"
    if model_path.exists():
        if zipfile.is_zipfile(model_path):
            return model_path
        raise RuntimeError(
            f"Cached hand model is invalid; remove it and retry: {model_path}"
        )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="hand-landmarker-",
            suffix=".download",
            dir=cache_directory,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urllib.request.urlopen(_HAND_MODEL_URL, timeout=60) as response:
                shutil.copyfileobj(response, temporary_file)
        if not zipfile.is_zipfile(temporary_path):
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError("Downloaded MediaPipe hand model is invalid.")
        os.replace(temporary_path, model_path)
    except (OSError, urllib.error.URLError) as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the MediaPipe hand model. Check your internet "
            "connection and try again."
        ) from error
    return model_path


def _create_hand_landmarker() -> Any:
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(_ensure_hand_model())
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def _page_bounds(image: np.ndarray) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    scale = min(1.0, 640 / width)
    small = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bright = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY)[1]
    closed = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    components = [
        component
        for component in stats[1:]
        if component[cv2.CC_STAT_AREA] > gray.size * 0.02
    ]
    if not components:
        return 0, 0, width, height

    small_x0 = min(component[cv2.CC_STAT_LEFT] for component in components)
    small_y0 = min(component[cv2.CC_STAT_TOP] for component in components)
    small_x1 = max(
        component[cv2.CC_STAT_LEFT] + component[cv2.CC_STAT_WIDTH]
        for component in components
    )
    small_y1 = max(
        component[cv2.CC_STAT_TOP] + component[cv2.CC_STAT_HEIGHT]
        for component in components
    )
    margin = max(2, round(min(small.shape[:2]) * 0.02))
    x0 = max(0, round(small_x0 / scale) - margin)
    y0 = max(0, round(small_y0 / scale) - margin)
    x1 = min(width, round(small_x1 / scale) + margin)
    y1 = min(height, round(small_y1 / scale) + margin)
    return x0, y0, x1, y1


def _skin_color_mask(frame: np.ndarray) -> np.ndarray:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    x0, y0, x1, y1 = _page_bounds(frame)
    page_region = frame[y0:y1, x0:x1]
    ycrcb = cv2.cvtColor(page_region, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8),
    )
    hsv = cv2.cvtColor(page_region, cv2.COLOR_BGR2HSV)
    saturated_skin = cv2.inRange(
        hsv,
        np.array([0, 60, 30], dtype=np.uint8),
        np.array([25, 255, 255], dtype=np.uint8),
    )
    skin = cv2.bitwise_and(skin, saturated_skin)
    skin = cv2.morphologyEx(
        skin, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    minimum_component_area = max(64, round(skin.size * 0.001))
    filtered_skin = np.zeros_like(skin)
    for component in range(1, component_count):
        if stats[component, cv2.CC_STAT_AREA] >= minimum_component_area:
            filtered_skin[labels == component] = 255
    skin = filtered_skin
    skin = cv2.dilate(skin, np.ones((9, 9), dtype=np.uint8), iterations=1)
    mask[y0:y1, x0:x1] = skin
    return mask


def _page_area_mask(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / width)
    small = cv2.resize(
        frame,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)[1]
    closed = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8)
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    small_mask = np.zeros(gray.shape, dtype=np.uint8)
    minimum_area = gray.size * 0.02
    for contour in contours:
        if cv2.contourArea(contour) > minimum_area:
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(polygon) < 4 or not cv2.isContourConvex(polygon):
                polygon = cv2.convexHull(contour)
            cv2.fillConvexPoly(small_mask, polygon, 255)
    page_mask = cv2.resize(
        small_mask, (width, height), interpolation=cv2.INTER_NEAREST
    )
    dilation = max(3, round(min(height, width) * 0.02))
    if dilation % 2 == 0:
        dilation += 1
    return cv2.dilate(
        page_mask, np.ones((dilation, dilation), dtype=np.uint8), iterations=1
    )


def _detect_hand_mask(
    frame: np.ndarray, landmarker: Any, timestamp_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    import mediapipe as mp

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    for hand in result.hand_landmarks:
        points = np.array(
            [
                [
                    min(width - 1, max(0, round(landmark.x * width))),
                    min(height - 1, max(0, round(landmark.y * height))),
                ]
                for landmark in hand
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)

    dilation = max(5, round(min(height, width) * 0.01))
    if dilation % 2 == 0:
        dilation += 1
    kernel = np.ones((dilation, dilation), dtype=np.uint8)
    landmark_mask = cv2.dilate(mask, kernel, iterations=1)
    if np.any(landmark_mask):
        skin_mask = _skin_color_mask(frame)
        support_margin = max(5, round(min(height, width) * 0.02))
        support_size = support_margin * 2 + 1
        nearby_landmarks = cv2.dilate(
            landmark_mask,
            np.ones((support_size, support_size), dtype=np.uint8),
            iterations=1,
        )
        skin_mask = cv2.bitwise_and(skin_mask, nearby_landmarks)
        mask = cv2.bitwise_or(landmark_mask, skin_mask)
    else:
        mask = landmark_mask
    return (
        cv2.dilate(mask, kernel, iterations=1),
        landmark_mask,
    )


def _hand_overlaps_page(
    frame: np.ndarray, hand_mask: np.ndarray, landmark_mask: np.ndarray
) -> bool:
    if np.any(landmark_mask):
        return True

    page_mask = _page_area_mask(frame)
    if not np.any(page_mask):
        x0, y0, x1, y1 = _page_bounds(frame)
        page_mask[y0:y1, x0:x1] = 255

    skin_mask = cv2.bitwise_and(hand_mask, page_mask)
    page_area = np.count_nonzero(page_mask)
    return (
        np.count_nonzero(skin_mask)
        >= page_area * _HAND_SKIN_OVERLAP_THRESHOLD
    )


def _remove_hand(frame: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    if not np.any(hand_mask):
        return frame
    return cv2.inpaint(frame, hand_mask, 5, cv2.INPAINT_TELEA)


def _extract_page_text(candidate: FrameCandidate) -> str | None:
    x0, y0, x1, y1 = _page_bounds(candidate.frame)
    page = candidate.cleaned_frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    try:
        text = pytesseract.image_to_string(gray, config="--psm 6")
    except pytesseract.TesseractNotFoundError:
        return None
    words = "".join(
        character if character.isalnum() else " "
        for character in text.casefold()
    )
    return " ".join(words.split())


def _read_page_number_region(
    page: np.ndarray, x0: int, x1: int, use_otsu: bool = False
) -> int | None:
    height = page.shape[0]
    crop = page[
        round(height * 0.88) : round(height * 0.96),
        x0:x1,
    ]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
    scale = max(1, min(8, round(800 / gray.shape[0])))
    if use_otsu:
        scale = min(scale, 6)
    enlarged = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    if use_otsu:
        enlarged = cv2.threshold(
            enlarged,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )[1]
    text = pytesseract.image_to_string(
        enlarged,
        config="--psm 6 -c tessedit_char_whitelist=0123456789",
    )
    numbers = {
        int(number)
        for number in re.findall(r"(?<!\d)\d{1,4}(?!\d)", text)
    }
    return next(iter(numbers)) if len(numbers) == 1 else None


def _read_page_number_edges(
    page: np.ndarray,
) -> tuple[int | None, int | None, int | None]:
    data = pytesseract.image_to_data(
        cv2.cvtColor(page, cv2.COLOR_BGR2GRAY),
        config="--psm 11",
        output_type=pytesseract.Output.DICT,
    )
    height, width = page.shape[:2]
    best_numbers: dict[str, tuple[float, int]] = {}
    for index, word in enumerate(data["text"]):
        number_text = word.strip().strip(".,:;()[]{}")
        if not number_text.isdecimal():
            continue
        confidence = float(data["conf"][index])
        if confidence < 30:
            continue
        top = int(data["top"][index])
        word_height = int(data["height"][index])
        if top + word_height < height * 0.88:
            continue

        center = int(data["left"][index]) + int(data["width"][index]) / 2
        if center <= width * 0.25:
            region = "left"
        elif center >= width * 0.75:
            region = "right"
        elif width * 0.4 <= center <= width * 0.6:
            region = "center"
        else:
            continue
        if region not in best_numbers or confidence > best_numbers[region][0]:
            best_numbers[region] = (confidence, int(number_text))

    return (
        best_numbers["left"][1] if "left" in best_numbers else None,
        best_numbers["right"][1] if "right" in best_numbers else None,
        best_numbers["center"][1] if "center" in best_numbers else None,
    )


def _extract_printed_page_numbers(
    candidate: FrameCandidate,
) -> tuple[int, ...] | None:
    x0, y0, x1, y1 = _page_bounds(candidate.frame)
    page = candidate.cleaned_frame[y0:y1, x0:x1]
    width = page.shape[1]
    left_page_number = _read_page_number_region(
        page, 0, round(width * 0.24)
    )
    right_page_number = _read_page_number_region(
        page, round(width * 0.85), width
    )
    if (
        left_page_number is not None
        and right_page_number == left_page_number + 1
    ):
        return left_page_number, right_page_number

    alternate_left = _read_page_number_region(
        page, 0, round(width * 0.24), use_otsu=True
    )
    alternate_right = _read_page_number_region(
        page, round(width * 0.85), width, use_otsu=True
    )
    left_candidates = {
        number
        for number in (left_page_number, alternate_left)
        if number is not None
    }
    right_candidates = {
        number
        for number in (right_page_number, alternate_right)
        if number is not None
    }
    adjacent_pairs = {
        (left, right)
        for left in left_candidates
        for right in right_candidates
        if right == left + 1
    }
    if len(adjacent_pairs) == 1:
        return next(iter(adjacent_pairs))
    if len(adjacent_pairs) > 1:
        return None

    edge_numbers = _read_page_number_edges(page)
    left_values = (
        {edge_numbers[0]}
        if edge_numbers[0] is not None
        else left_candidates
    )
    right_values = (
        {edge_numbers[1]}
        if edge_numbers[1] is not None
        else right_candidates
    )
    adjacent_pairs = {
        (left, right)
        for left in left_values
        for right in right_values
        if right == left + 1
    }
    if len(adjacent_pairs) == 1:
        return next(iter(adjacent_pairs))
    if len(adjacent_pairs) > 1:
        return None

    left_page_number = next(iter(left_values)) if len(left_values) == 1 else None
    right_page_number = (
        next(iter(right_values)) if len(right_values) == 1 else None
    )
    if left_page_number is not None or right_page_number is not None:
        if (
            left_page_number is not None
            and right_page_number is not None
            and right_page_number != left_page_number + 1
        ):
            return None
        return tuple(
            number
            for number in (left_page_number, right_page_number)
            if number is not None
        )
    if width / page.shape[0] <= 1.4 and edge_numbers[2] is not None:
        return (edge_numbers[2],)

    if width / page.shape[0] > 1.4:
        return None
    centered_page_number = _read_page_number_region(
        page, round(width * 0.24), round(width * 0.76)
    )
    return (
        (centered_page_number,)
        if centered_page_number is not None
        else None
    )


def _report_page_number_sequence(
    candidates: list[FrameCandidate],
    page_numbers: list[tuple[int, ...] | None],
) -> None:
    _status(
        "Page-number OCR before PDF creation: checking "
        f"{len(candidates)} candidate page(s)..."
    )
    recognized_numbers = [
        number
        for numbers in page_numbers
        if numbers is not None
        for number in numbers
    ]
    unique_numbers = sorted(set(recognized_numbers))
    if not unique_numbers:
        _status(
            "Warning: OCR could not read any printed page numbers; "
            "completeness cannot be checked."
        )
        return

    _status(
        f"Page-number OCR: read {len(recognized_numbers)} printed number(s) "
        f"from {sum(numbers is not None for numbers in page_numbers)}"
        f"/{len(candidates)} candidate(s), {len(unique_numbers)} unique, "
        f"range {unique_numbers[0]}-{unique_numbers[-1]}."
    )
    missing_ranges = [
        (previous + 1, current - 1)
        for previous, current in zip(unique_numbers, unique_numbers[1:])
        if current > previous + 1
    ]
    if missing_ranges:
        missing_text = ", ".join(
            str(start) if start == end else f"{start}-{end}"
            for start, end in missing_ranges
        )
        _status(
            "Warning: Missing printed page number(s) before PDF creation: "
            f"{missing_text}. Review the video or rescan with a shorter "
            "sample interval."
        )
    elif all(numbers is not None for numbers in page_numbers):
        _status(
            "Page-number check: no internal gaps detected before PDF creation."
        )

    unreadable_count = sum(numbers is None for numbers in page_numbers)
    if unreadable_count:
        _status(
            "Warning: OCR could not read a page number on "
            f"{unreadable_count} candidate page(s); completeness is "
            "not fully verified."
        )


def _check_page_number_sequence(
    candidates: list[FrameCandidate], *, report: bool = True
) -> bool:
    try:
        page_numbers = [
            _extract_printed_page_numbers(candidate)
            for candidate in candidates
        ]
    except pytesseract.TesseractNotFoundError:
        _status(
            "Warning: Tesseract OCR is unavailable; printed page-number "
            "completeness cannot be checked."
        )
        return False

    for candidate, numbers in zip(candidates, page_numbers):
        candidate.printed_page_numbers = numbers

    if report:
        _report_page_number_sequence(candidates, page_numbers)
    return True


def _page_fingerprint(
    candidate: FrameCandidate, recognized_text: str
) -> PageFingerprint:
    x0, y0, x1, y1 = _page_bounds(candidate.frame)
    page = candidate.frame[y0:y1, x0:x1]
    hand_mask = candidate.landmark_mask[y0:y1, x0:x1]
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    features_mask = cv2.bitwise_not(hand_mask)
    detector = cv2.ORB_create(nfeatures=1600, fastThreshold=7)
    keypoints, descriptors = detector.detectAndCompute(gray, features_mask)
    return PageFingerprint(
        gray=gray,
        hand_mask=hand_mask,
        perceptual_hash=_perceptual_hash(page),
        keypoints=keypoints,
        descriptors=descriptors,
        recognized_text=recognized_text,
    )


def _text_similarity(first: str, second: str) -> float:
    if not first or not second:
        return 0.0
    return SequenceMatcher(
        None, first.split(), second.split(), autojunk=False
    ).ratio()


def _registered_pages_match(
    reference: PageFingerprint, candidate: PageFingerprint
) -> bool:
    if reference.descriptors is None or candidate.descriptors is None:
        return False
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        reference.descriptors, candidate.descriptors, k=2
    )
    good_matches = [
        first
        for pair in matches
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < 0.75 * second.distance
    ]
    if len(good_matches) < 12:
        return False

    source_points = np.float32(
        [
            candidate.keypoints[match.trainIdx].pt
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)
    destination_points = np.float32(
        [
            reference.keypoints[match.queryIdx].pt
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)
    transform, inliers = cv2.findHomography(
        source_points, destination_points, cv2.RANSAC, 4.0
    )
    if transform is None or inliers is None:
        return False
    inlier_count = int(np.count_nonzero(inliers))
    descriptor_count = min(
        len(reference.descriptors), len(candidate.descriptors)
    )
    inlier_ratio = inlier_count / descriptor_count
    if inlier_count < 12 or not 0.05 <= inlier_ratio <= 0.9:
        return False

    height, width = reference.gray.shape
    warped = cv2.warpPerspective(
        candidate.gray, transform, (width, height)
    )
    valid = cv2.warpPerspective(
        np.full(candidate.gray.shape, 255, dtype=np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
    ) > 0
    warped_hand = cv2.warpPerspective(
        candidate.hand_mask,
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
    ) > 0
    valid &= (reference.hand_mask == 0) & ~warped_hand
    if np.count_nonzero(valid) < 500:
        return False

    reference_pixels = reference.gray[valid].astype(np.float32)
    candidate_pixels = warped[valid].astype(np.float32)
    candidate_variance = float(np.var(candidate_pixels))
    if candidate_variance < 1:
        return False
    covariance = float(
        np.mean(
            (reference_pixels - reference_pixels.mean())
            * (candidate_pixels - candidate_pixels.mean())
        )
    )
    brightness_scale = covariance / candidate_variance
    brightness_offset = float(
        reference_pixels.mean()
        - brightness_scale * candidate_pixels.mean()
    )
    correlation = float(np.corrcoef(reference_pixels, candidate_pixels)[0, 1])
    normalized_error = float(
        np.mean(
            np.abs(
                reference_pixels
                - (brightness_scale * candidate_pixels + brightness_offset)
            )
        )
    )
    return correlation >= 0.7 and normalized_error <= 18


def _deduplicate_pages(
    candidates: list[FrameCandidate],
    threshold: int,
    text_similarity_threshold: float = 0.9,
) -> tuple[list[FrameCandidate], int]:
    unique_candidates: list[FrameCandidate] = []
    fingerprints: list[PageFingerprint] = []
    removed_count = 0
    ocr_available = True

    for candidate in candidates:
        recognized_text = ""
        if ocr_available:
            recognized_text = _extract_page_text(candidate)
            if recognized_text is None:
                ocr_available = False
                _status(
                    "Warning: Tesseract OCR is unavailable; text-based "
                    "duplicate detection is skipped. Install Tesseract OCR "
                    "to enable it."
                )
                recognized_text = ""
        fingerprint = _page_fingerprint(candidate, recognized_text)
        duplicate_index = None
        for index, known_fingerprint in enumerate(fingerprints):
            known_page_numbers = unique_candidates[index].printed_page_numbers
            if (
                candidate.printed_page_numbers is not None
                and known_page_numbers is not None
                and candidate.printed_page_numbers != known_page_numbers
            ):
                continue
            text_matches = (
                len(fingerprint.recognized_text) >= 20
                and len(known_fingerprint.recognized_text) >= 20
                and _text_similarity(
                    known_fingerprint.recognized_text,
                    fingerprint.recognized_text,
                )
                >= text_similarity_threshold
            )
            hash_distance = np.count_nonzero(
                fingerprint.perceptual_hash
                != known_fingerprint.perceptual_hash
            )
            image_matches = (
                hash_distance <= threshold
                and _registered_pages_match(known_fingerprint, fingerprint)
            )
            if text_matches or image_matches:
                duplicate_index = index
                break
        if duplicate_index is None:
            unique_candidates.append(candidate)
            fingerprints.append(fingerprint)
        else:
            removed_count += 1
            if candidate.sharpness > unique_candidates[duplicate_index].sharpness:
                unique_candidates[duplicate_index] = candidate
                fingerprints[duplicate_index] = fingerprint

    return unique_candidates, removed_count


def _verify_pdf_output(pdf_path: Path, expected_page_count: int) -> None:
    with pypdfium2.PdfDocument(str(pdf_path)) as document:
        actual_page_count = len(document)
        if actual_page_count != expected_page_count:
            raise RuntimeError(
                "PDF quality check failed: expected "
                f"{expected_page_count} page(s), found {actual_page_count}."
            )
        for page_number, page in enumerate(document, start=1):
            rendered_page = page.render(scale=0.1).to_pil()
            if rendered_page.width <= 0 or rendered_page.height <= 0:
                raise RuntimeError(
                    "PDF quality check failed: "
                    f"page {page_number} could not be rendered."
                )


def _parse_page_numbers_to_delete(
    selection: str, page_count: int
) -> set[int]:
    pages_to_delete: set[int] = set()
    if not selection.strip():
        return pages_to_delete

    for item in selection.split(","):
        item = item.strip()
        if not item:
            raise ValueError("Enter page numbers separated by commas.")
        if "-" in item:
            bounds = item.split("-")
            if len(bounds) != 2 or not all(bound.strip() for bound in bounds):
                raise ValueError(f"Invalid page range: {item}")
            try:
                first_page, last_page = (
                    int(bound.strip()) for bound in bounds
                )
            except ValueError as error:
                raise ValueError(f"Invalid page range: {item}") from error
            if first_page > last_page:
                raise ValueError(f"Page range must be ascending: {item}")
            pages_to_delete.update(range(first_page, last_page + 1))
        else:
            try:
                pages_to_delete.add(int(item))
            except ValueError as error:
                raise ValueError(f"Invalid page number: {item}") from error

    invalid_pages = sorted(
        page for page in pages_to_delete if page < 1 or page > page_count
    )
    if invalid_pages:
        raise ValueError(
            "Page number(s) out of range: "
            + ", ".join(str(page) for page in invalid_pages)
        )
    if len(pages_to_delete) == page_count:
        raise ValueError("At least one page must remain in the PDF.")
    return pages_to_delete


def delete_pdf_pages(pdf_path: Path, selection: str) -> int:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input filename must end in .pdf.")

    pdf_path = pdf_path.resolve()
    with pypdfium2.PdfDocument(str(pdf_path)) as document:
        page_count = len(document)
    pages_to_delete = _parse_page_numbers_to_delete(selection, page_count)
    if not pages_to_delete:
        raise ValueError("Specify at least one page to delete.")

    temporary_pdf: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{pdf_path.stem}-",
            suffix=".pdf",
            dir=str(pdf_path.parent),
            delete=False,
        ) as temporary_file:
            temporary_pdf = Path(temporary_file.name)

        with pikepdf.Pdf.open(pdf_path) as document:
            for page_number in sorted(pages_to_delete, reverse=True):
                del document.pages[page_number - 1]
            document.save(temporary_pdf)

        remaining_count = page_count - len(pages_to_delete)
        _verify_pdf_output(temporary_pdf, remaining_count)
        os.replace(temporary_pdf, pdf_path)
    except pikepdf.PdfError as error:
        raise RuntimeError(f"Could not edit PDF: {error}") from error
    finally:
        if temporary_pdf is not None:
            temporary_pdf.unlink(missing_ok=True)

    deleted_pages = ", ".join(
        str(page_number) for page_number in sorted(pages_to_delete)
    )
    print(
        f"Deleted page(s) {deleted_pages} from {pdf_path}; "
        f"{remaining_count} page(s) remain."
    )
    return remaining_count


def split_pdf_spreads(pdf_path: Path) -> Path:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input filename must end in .pdf.")

    input_path = pdf_path.resolve()
    output_path = input_path.with_name(f"{input_path.stem}_single.pdf")
    if output_path.exists():
        raise FileExistsError(f"Output PDF already exists: {output_path}")

    temporary_pdf: Path | None = None
    try:
        with pypdfium2.PdfDocument(str(input_path)) as source:
            if not len(source):
                raise ValueError("Input PDF contains no pages.")

            with tempfile.NamedTemporaryFile(
                prefix=f".{output_path.stem}-",
                suffix=".pdf",
                dir=str(output_path.parent),
                delete=False,
            ) as temporary_file:
                temporary_pdf = Path(temporary_file.name)

            output = canvas.Canvas(str(temporary_pdf), pageCompression=1)
            output_page_count = 0
            for page in source:
                rendered = page.render(scale=_SINGLE_PDF_RENDER_SCALE).to_pil()
                spread = ImageOps.autocontrast(
                    rendered.convert("RGB"), cutoff=1
                )
                split_x = spread.width // 2
                if split_x == 0:
                    raise ValueError(
                        "Input PDF has a page too narrow to split into two "
                        "pages."
                    )
                fold_overlap = max(
                    1,
                    round(spread.width * _SINGLE_FOLD_OVERLAP_RATIO / 2),
                )

                for start_x, end_x in (
                    (0, min(spread.width, split_x + fold_overlap)),
                    (max(0, split_x - fold_overlap), spread.width),
                ):
                    single_page = spread.crop(
                        (start_x, 0, end_x, spread.height)
                    )
                    page_width = single_page.width / _SINGLE_PDF_RENDER_SCALE
                    page_height = single_page.height / _SINGLE_PDF_RENDER_SCALE
                    output.setPageSize((page_width, page_height))
                    output.drawImage(
                        ImageReader(single_page),
                        0,
                        0,
                        width=page_width,
                        height=page_height,
                    )
                    output.showPage()
                    output_page_count += 1
            output.save()

        _verify_pdf_output(temporary_pdf, output_page_count)
        os.link(temporary_pdf, output_path)
    finally:
        if temporary_pdf is not None:
            temporary_pdf.unlink(missing_ok=True)

    print(
        f"Split PDF into {output_page_count} page(s): {output_path}"
    )
    return output_path


def _prompt_for_page_deletions(page_count: int) -> set[int]:
    if not sys.stdin.isatty():
        return set()

    while True:
        try:
            selection = input(
                "Enter pages to delete (e.g. 2, 4-6; Enter keeps all, "
                "q cancels): "
            ).strip()
        except EOFError:
            print("\nNo input received; keeping all pages.")
            return set()
        if selection.casefold() in {"", "q", "quit", "all"}:
            return set()
        try:
            return _parse_page_numbers_to_delete(selection, page_count)
        except ValueError as error:
            print(f"Invalid selection: {error}")


def _write_pdf_from_images(
    page_paths: list[Path], pdf_path: Path, dpi: int
) -> None:
    document = canvas.Canvas(str(pdf_path), pageCompression=1)
    footer_height = 24
    for page_number, page_path in enumerate(page_paths, start=1):
        with Image.open(page_path) as image:
            width, height = image.size
        image_size = (width * 72 / dpi, height * 72 / dpi)
        page_size = (image_size[0], image_size[1] + footer_height)
        document.setPageSize(page_size)
        document.drawImage(
            ImageReader(str(page_path)),
            0,
            footer_height,
            width=image_size[0],
            height=image_size[1],
        )
        document.setFont("Helvetica", 9)
        document.drawCentredString(page_size[0] / 2, 7, str(page_number))
        document.showPage()
    document.save()


def _sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _status(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _ordered_corners(points: np.ndarray) -> np.ndarray:
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _straighten_page(frame: np.ndarray) -> np.ndarray | None:
    """Find and perspective-correct a large four-corner page, if present."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    minimum_area = height * width * 0.2
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < minimum_area:
            break
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue

        corners = _ordered_corners(polygon.reshape(4, 2).astype(np.float32))
        top_left, top_right, bottom_right, bottom_left = corners
        output_width = int(
            max(
                np.linalg.norm(bottom_right - bottom_left),
                np.linalg.norm(top_right - top_left),
            )
        )
        output_height = int(
            max(
                np.linalg.norm(top_right - bottom_right),
                np.linalg.norm(top_left - bottom_left),
            )
        )
        if output_width < 2 or output_height < 2:
            continue

        destination = np.array(
            [
                [0, 0],
                [output_width - 1, 0],
                [output_width - 1, output_height - 1],
                [0, output_height - 1],
            ],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(corners, destination)
        return cv2.warpPerspective(frame, transform, (output_width, output_height))
    return None


def convert_video_to_pdf(
    video_path: Path,
    pdf_path: Path,
    sample_interval: float = 0.1,
    dpi: int = 150,
    auto_crop: bool = False,
) -> int:
    """Create a PDF from the sharpest clear frame in each hand-to-hand interval."""
    _status("Working on it...")
    if sample_interval <= 0:
        raise ValueError("Sample interval must be greater than zero.")
    if dpi <= 0:
        raise ValueError("DPI must be greater than zero.")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Output filename must end in .pdf.")
    if video_path.resolve() == pdf_path.resolve():
        raise ValueError("Input video and output PDF must be different files.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Could not determine the video's frame rate.")

    reported_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frame_count = (
        int(reported_frame_count)
        if np.isfinite(reported_frame_count) and reported_frame_count > 0
        else None
    )
    if total_frame_count is None:
        _status(f"Video found: {video_path} ({fps:.2f} FPS)")
    else:
        duration_seconds = total_frame_count / fps
        _status(
            f"Video found: {video_path} "
            f"({duration_seconds:.1f} seconds, {fps:.2f} FPS)"
        )
    _status("Conversion begins: sampling frames and detecting hands...")
    frame_step = max(1, round(fps * sample_interval))
    hand_recheck_step = min(
        frame_step, max(1, round(fps * _HAND_RECHECK_INTERVAL_SECONDS))
    )
    _status(
        "Sampling for hand appearances every "
        f"{hand_recheck_step / fps:.2f} seconds; keeping the sharpest clear "
        "frame between appearances."
    )
    _status("Preparing hand detector (first run may download its model)...")

    progress_step = max(1, round(fps))
    next_sample_frame = 0
    next_progress_frame = 0
    progress_started = False
    rechecking_for_clear = False
    clear_confirmation_count = 0
    hand_active = False
    hand_appearance_count = 0
    selected_frames: list[FrameCandidate] = []
    interval_candidate: FrameCandidate | None = None
    interval_sharpness = -1.0
    pending_clear_candidate: FrameCandidate | None = None
    pending_clear_sharpness = -1.0
    sampled_count = 0
    hand_obstructed_count = 0
    last_timestamp_ms = -1
    hand_landmarker: Any | None = None

    def finish_interval() -> None:
        nonlocal interval_candidate, interval_sharpness
        if interval_candidate is not None:
            selected_frames.append(interval_candidate)
        interval_candidate = None
        interval_sharpness = -1.0

    try:
        hand_landmarker = _create_hand_landmarker()
        frame_number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number >= next_progress_frame:
                elapsed_seconds = frame_number / fps
                if total_frame_count is None:
                    progress = f"{elapsed_seconds:.1f} seconds elapsed"
                else:
                    percent = min(100, frame_number * 100 / total_frame_count)
                    progress = (
                        f"{percent:.0f}% "
                        f"({elapsed_seconds:.1f}/{duration_seconds:.1f} seconds)"
                    )
                sys.stderr.write(f"\rScanning frames: {progress}")
                sys.stderr.flush()
                progress_started = True
                next_progress_frame = frame_number + progress_step
            if frame_number >= next_sample_frame:
                sampled_count += 1
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    round(frame_number * 1000 / fps),
                )
                last_timestamp_ms = timestamp_ms
                hand_mask, landmark_mask = _detect_hand_mask(
                    frame, hand_landmarker, timestamp_ms
                )
                hand_obstructed = _hand_overlaps_page(
                    frame, hand_mask, landmark_mask
                )
                next_sample_frame = frame_number + hand_recheck_step
                clear_confirmation_pending = False
                hand_just_cleared = False
                if hand_obstructed:
                    hand_obstructed_count += 1
                    if not hand_active:
                        hand_appearance_count += 1
                        if hand_appearance_count == 1:
                            interval_candidate = None
                            interval_sharpness = -1.0
                        else:
                            finish_interval()
                    pending_clear_candidate = None
                    pending_clear_sharpness = -1.0
                    rechecking_for_clear = True
                    clear_confirmation_count = 0
                    hand_active = True
                elif rechecking_for_clear:
                    clear_confirmation_count += 1
                    if clear_confirmation_count < _HAND_CLEAR_CONFIRMATION_SAMPLES:
                        clear_confirmation_pending = True
                    else:
                        rechecking_for_clear = False
                        clear_confirmation_count = 0
                        hand_just_cleared = True
                        hand_active = False
                else:
                    hand_active = False
                cleaned_frame = _remove_hand(frame, hand_mask)
                frame_sharpness = _sharpness(cleaned_frame)
                candidate = FrameCandidate(
                    frame=frame,
                    hand_mask=hand_mask,
                    landmark_mask=landmark_mask,
                    cleaned_frame=cleaned_frame,
                    sharpness=frame_sharpness,
                )
                if clear_confirmation_pending:
                    if frame_sharpness > pending_clear_sharpness:
                        pending_clear_candidate = candidate
                        pending_clear_sharpness = frame_sharpness
                elif not hand_obstructed:
                    if hand_just_cleared:
                        if (
                            pending_clear_candidate is not None
                            and pending_clear_sharpness > frame_sharpness
                        ):
                            candidate = pending_clear_candidate
                            frame_sharpness = pending_clear_sharpness
                        pending_clear_candidate = None
                        pending_clear_sharpness = -1.0
                    if frame_sharpness > interval_sharpness:
                        interval_candidate = candidate
                        interval_sharpness = frame_sharpness
            frame_number += 1
        finish_interval()
    finally:
        capture.release()
        if progress_started:
            sys.stderr.write("\rScanning frames: complete.\n")
            sys.stderr.flush()
        if hand_landmarker is not None:
            hand_landmarker.close()

    if not selected_frames:
        raise ValueError(
            "No unobstructed page frames were found in the video."
        )

    _status(
        f"Hand check: skipped {hand_obstructed_count} sampled frame(s) "
        "with hands over the page."
    )
    _status(
        "Clear-frame selection: "
        f"{len(selected_frames)} sharpest unobstructed frame(s), one per "
        "hand-appearance interval."
    )
    if hand_appearance_count:
        _status(
            f"Hand appearances: {hand_appearance_count}; "
            f"clear captures: {len(selected_frames)}."
        )
        if len(selected_frames) != hand_appearance_count:
            _status(
                "Warning: not every hand appearance yielded a clear page "
                "capture; review the hand detections and video boundaries."
            )
    page_numbers_available = _check_page_number_sequence(
        selected_frames, report=False
    )
    selected_frames, duplicate_count = _deduplicate_pages(
        selected_frames, threshold=_DUPLICATE_HASH_THRESHOLD
    )
    if page_numbers_available:
        _report_page_number_sequence(
            selected_frames,
            [candidate.printed_page_numbers for candidate in selected_frames],
        )
    _status(
        f"Duplicate filtering: removed {duplicate_count} duplicate page(s); "
        f"{len(selected_frames)} unique page(s) remain."
    )

    output_path = pdf_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fallback_count = 0
    fallback_by_page: list[bool] = []
    hand_removed_count = sum(
        bool(np.any(candidate.hand_mask)) for candidate in selected_frames
    )
    with tempfile.TemporaryDirectory(
        prefix=".video-to-pdf-", dir=str(output_path.parent)
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        page_paths: list[Path] = []
        _status(f"Writing PDF: {len(selected_frames)} page(s)...")
        for page_number, candidate in enumerate(selected_frames, start=1):
            frame = candidate.cleaned_frame
            page = _straighten_page(frame) if auto_crop else None
            page_fallback = auto_crop and page is None
            fallback_by_page.append(page_fallback)
            if auto_crop and page is None:
                fallback_count += 1
                page = frame
            if page is None:
                page = frame
            rgb_page = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
            page_path = temporary_path / f"page-{page_number:04d}.jpg"
            Image.fromarray(rgb_page).save(
                page_path, format="JPEG", quality=95, optimize=True
            )
            page_paths.append(page_path)

        temporary_pdf = temporary_path / "output.pdf"
        _write_pdf_from_images(page_paths, temporary_pdf, dpi)
        _status("PDF quality check: verifying every output page...")
        _verify_pdf_output(temporary_pdf, len(page_paths))
        os.replace(temporary_pdf, output_path)

        print(
            f"\nPDF created and verified: {output_path} "
            f"({len(page_paths)} page(s))."
        )
        pages_to_delete = _prompt_for_page_deletions(len(page_paths))
        if pages_to_delete:
            kept_indexes = [
                index
                for index in range(len(page_paths))
                if index + 1 not in pages_to_delete
            ]
            kept_page_paths = [page_paths[index] for index in kept_indexes]
            edited_pdf = temporary_path / "edited.pdf"
            _write_pdf_from_images(kept_page_paths, edited_pdf, dpi)
            _status("PDF quality check: verifying edited pages...")
            _verify_pdf_output(edited_pdf, len(kept_page_paths))
            os.replace(edited_pdf, output_path)
            page_paths = kept_page_paths
            selected_frames = [
                selected_frames[index] for index in kept_indexes
            ]
            fallback_count = sum(
                fallback_by_page[index] for index in kept_indexes
            )
            hand_removed_count = sum(
                bool(np.any(candidate.hand_mask))
                for candidate in selected_frames
            )
            _status(
                f"Removed {len(pages_to_delete)} page(s); "
                f"{len(page_paths)} page(s) remain."
            )

    _status(
        f"PDF quality check passed: all {len(page_paths)} page(s) are present "
        "and readable."
    )
    print(
        f"Created {output_path} with {len(selected_frames)} pages "
        f"from {sampled_count} sampled frames "
        f"({duplicate_count} duplicate page(s) removed; hand masked on "
        f"{hand_removed_count} page(s))."
    )
    _status(f"Total pages: {len(selected_frames)}")
    _status(f"Completed: {output_path}")
    if fallback_count:
        print(
            f"Warning: page boundaries were not detected for "
            f"{fallback_count} page(s); those pages use the full video frame.",
            file=sys.stderr,
        )
    return len(selected_frames)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a book-page video into an image-based PDF, keeping the "
            "sharpest clear frame between hand appearances and filtering "
            "duplicate pages."
        ),
        epilog=(
            "Standalone commands (operate on an existing PDF only): "
            "video_to_pdf.py del <pdf> <pages>; "
            "video_to_pdf.py single <pdf>"
        ),
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("pdf", type=Path, help="Output PDF file")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.1,
        metavar="SECONDS",
        help=(
            "Requested hand-check interval; capped at 0.1 seconds "
            "(default: 0.1)"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Resolution used for PDF page dimensions (default: 150)",
    )
    parser.add_argument(
        "--auto-crop",
        action="store_true",
        help="Try to detect and straighten a page in each selected frame",
    )
    return parser


def build_delete_pages_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} del",
        description="Delete pages from an existing PDF without video scanning.",
    )
    parser.add_argument("pdf", type=Path, help="PDF file to edit in place")
    parser.add_argument(
        "pages",
        help='Page numbers/ranges to delete, e.g. "2,3" or "2,4-6"',
    )
    return parser


def build_single_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} single",
        description=(
            "Split every two-page spread in an existing PDF into separate "
            "left and right pages, with improved contrast."
        ),
    )
    parser.add_argument("pdf", type=Path, help="Input PDF file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    command_line = list(sys.argv[1:] if argv is None else argv)
    if command_line and command_line[0].casefold() == "del":
        delete_parser = build_delete_pages_parser()
        arguments = delete_parser.parse_args(command_line[1:])
        try:
            delete_pdf_pages(arguments.pdf, arguments.pages)
        except (
            OSError,
            ValueError,
            RuntimeError,
            pikepdf.PdfError,
        ) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    if command_line and command_line[0].casefold() == "single":
        single_parser = build_single_parser()
        arguments = single_parser.parse_args(command_line[1:])
        try:
            split_pdf_spreads(arguments.pdf)
        except (
            OSError,
            ValueError,
            RuntimeError,
            pypdfium2.PdfiumError,
        ) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    parser = build_parser()
    arguments = parser.parse_args(command_line)
    try:
        convert_video_to_pdf(
            arguments.video,
            arguments.pdf,
            sample_interval=arguments.sample_interval,
            dpi=arguments.dpi,
            auto_crop=arguments.auto_crop,
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        cv2.error,
        pytesseract.TesseractError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
