from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pypdfium2
from PIL import Image
from reportlab.pdfgen import canvas

from video_to_pdf import (
    FrameCandidate,
    _check_page_number_sequence,
    _deduplicate_pages,
    _detect_hand_mask,
    delete_pdf_pages,
    _extract_printed_page_numbers,
    _hand_overlaps_page,
    _parse_page_numbers_to_delete,
    _perceptual_hash,
    _prompt_for_page_deletions,
    _remove_hand,
    _select_consistent_page_sequence,
    _skin_color_mask,
    _straighten_page,
    _verify_pdf_output,
    convert_video_to_pdf,
    difference_hash,
    find_missing_pdf_pages,
    main,
)


class VideoToPdfTests(unittest.TestCase):
    def test_page_deletion_parser_accepts_ranges_and_requires_a_page_remain(
        self,
    ) -> None:
        self.assertEqual(
            _parse_page_numbers_to_delete("2, 4-6", page_count=6),
            {2, 4, 5, 6},
        )
        with self.assertRaisesRegex(ValueError, "out of range"):
            _parse_page_numbers_to_delete("7", page_count=6)
        with self.assertRaisesRegex(ValueError, "At least one page"):
            _parse_page_numbers_to_delete("1-6", page_count=6)

    def test_interactive_page_prompt_retries_invalid_selection(self) -> None:
        class InteractiveInput(StringIO):
            def isatty(self) -> bool:
                return True

        output = StringIO()
        with (
            patch("video_to_pdf.sys.stdin", InteractiveInput("1-3\n2\n")),
            redirect_stdout(output),
        ):
            pages_to_delete = _prompt_for_page_deletions(page_count=3)

        self.assertEqual(pages_to_delete, {2})
        self.assertIn("At least one page must remain", output.getvalue())

    def test_del_command_edits_existing_pdf_without_video_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "existing.pdf"
            document = canvas.Canvas(str(pdf_path))
            for page_number in range(1, 4):
                document.drawString(40, 40, f"Original page {page_number}")
                document.showPage()
            document.save()

            output = StringIO()
            with (
                patch("video_to_pdf.convert_video_to_pdf") as convert,
                redirect_stdout(output),
            ):
                result = main(["del", str(pdf_path), "2,3"])

            self.assertEqual(result, 0)
            convert.assert_not_called()
            self.assertIn("Deleted page(s) 2, 3", output.getvalue())
            with pypdfium2.PdfDocument(str(pdf_path)) as edited_document:
                self.assertEqual(len(edited_document), 1)
                self.assertEqual(
                    edited_document[0]
                    .get_textpage()
                    .get_text_range()
                    .strip(),
                    "Original page 1",
                )

    def test_single_command_splits_spreads_left_to_right_and_enhances_contrast(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "spread.pdf"
            original = canvas.Canvas(str(pdf_path), pagesize=(200, 100))
            original.setFillColorRGB(0.8, 0.8, 0.8)
            original.rect(0, 0, 200, 100, fill=1, stroke=0)
            original.setFillColorRGB(0.65, 0.65, 0.65)
            original.rect(20, 20, 60, 60, fill=1, stroke=0)
            original.rect(120, 20, 60, 60, fill=1, stroke=0)
            original.setFillColorRGB(1, 0, 0)
            original.rect(80, 42, 15, 16, fill=1, stroke=0)
            original.setFillColorRGB(0, 0, 0)
            original.rect(98, 42, 4, 16, fill=1, stroke=0)
            original.setFillColorRGB(0, 0, 1)
            original.rect(180, 42, 15, 16, fill=1, stroke=0)
            original.showPage()
            original.setFillColorRGB(0.8, 0.8, 0.8)
            original.rect(0, 0, 200, 100, fill=1, stroke=0)
            original.setFillColorRGB(0.65, 0.65, 0.65)
            original.rect(20, 20, 60, 60, fill=1, stroke=0)
            original.rect(120, 20, 60, 60, fill=1, stroke=0)
            original.setFillColorRGB(0, 1, 0)
            original.rect(80, 42, 15, 16, fill=1, stroke=0)
            original.setFillColorRGB(1, 1, 0)
            original.rect(180, 42, 15, 16, fill=1, stroke=0)
            original.save()
            original_bytes = pdf_path.read_bytes()

            output = StringIO()
            with (
                patch("video_to_pdf.convert_video_to_pdf") as convert,
                redirect_stdout(output),
            ):
                result = main(["single", str(pdf_path)])

            output_path = pdf_path.with_name("spread_single.pdf")
            self.assertEqual(result, 0)
            self.assertIn(str(output_path), output.getvalue())
            convert.assert_not_called()
            self.assertEqual(pdf_path.read_bytes(), original_bytes)

            with pypdfium2.PdfDocument(str(output_path)) as split_document:
                self.assertEqual(len(split_document), 4)
                left_page, right_page = [
                    split_document[page_number]
                    .render(scale=1)
                    .to_pil()
                    .convert("RGB")
                    for page_number in range(2)
                ]

            background = np.asarray(left_page.getpixel((5, 5)), dtype=float)
            text = np.asarray(left_page.getpixel((50, 50)), dtype=float)
            original_spread = pypdfium2.PdfDocument(str(pdf_path))
            try:
                original_render = (
                    original_spread[0]
                    .render(scale=1)
                    .to_pil()
                    .convert("RGB")
                )
                original_background = np.asarray(
                    original_render.getpixel((5, 5)), dtype=float
                )
                original_text = np.asarray(
                    original_render.getpixel((50, 50)), dtype=float
                )
            finally:
                original_spread.close()

            self.assertGreater(
                np.abs(background.mean() - text.mean()),
                np.abs(original_background.mean() - original_text.mean()),
            )
            self.assertGreater(
                left_page.getpixel((88, 50))[0],
                left_page.getpixel((88, 50))[2],
            )
            self.assertGreater(
                right_page.getpixel((88, 50))[2],
                right_page.getpixel((88, 50))[0],
            )
            self.assertLess(left_page.getpixel((100, 50))[0], 80)
            self.assertLess(right_page.getpixel((2, 50))[0], 80)
            with pypdfium2.PdfDocument(str(output_path)) as split_document:
                green_page = split_document[2].render(scale=1).to_pil()
                yellow_page = split_document[3].render(scale=1).to_pil()
            self.assertGreater(
                green_page.getpixel((88, 50))[1],
                green_page.getpixel((88, 50))[0],
            )
            self.assertGreater(
                yellow_page.getpixel((88, 50))[0],
                yellow_page.getpixel((88, 50))[2],
            )

    def test_single_command_refuses_to_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "spread.pdf"
            document = canvas.Canvas(str(pdf_path))
            document.showPage()
            document.save()
            output_path = pdf_path.with_name("spread_single.pdf")
            output_path.write_bytes(b"keep this existing file")

            error = StringIO()
            with redirect_stderr(error):
                result = main(["single", str(pdf_path)])

            self.assertEqual(result, 1)
            self.assertIn("already exists", error.getvalue())
            self.assertEqual(
                output_path.read_bytes(), b"keep this existing file"
            )

    def test_single_command_rejects_non_pdf_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "not-a-pdf.txt"
            path.write_text("not a PDF", encoding="utf-8")
            error = StringIO()
            with (
                patch("video_to_pdf.convert_video_to_pdf") as convert,
                redirect_stderr(error),
            ):
                result = main(["single", str(path)])

            self.assertEqual(result, 1)
            self.assertIn("must end in .pdf", error.getvalue())
            convert.assert_not_called()

    def test_page_number_ocr_uses_numbers_near_page_edges(self) -> None:
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        candidate = FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
        with patch(
            "video_to_pdf.pytesseract.image_to_string",
            side_effect=["112", "113"],
        ):
            page_numbers = _extract_printed_page_numbers(candidate)

        self.assertEqual(page_numbers, (112, 113))

    def test_inconsistent_spread_numbers_are_reported_as_unreadable(self) -> None:
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        candidate = FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
        empty_ocr_data = {
            "text": [],
            "conf": [],
            "top": [],
            "height": [],
            "left": [],
            "width": [],
        }

        with (
            patch(
                "video_to_pdf.pytesseract.image_to_string",
                side_effect=["152", "113", "152", "113"],
            ),
            patch(
                "video_to_pdf.pytesseract.image_to_data",
                return_value=empty_ocr_data,
            ),
        ):
            page_numbers = _extract_printed_page_numbers(candidate)

        self.assertIsNone(page_numbers)

    def test_full_page_ocr_corrects_an_inconsistent_spread_reading(self) -> None:
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        candidate = FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
        ocr_data = {
            "text": ["112", "113"],
            "conf": ["90", "90"],
            "top": ["85", "85"],
            "height": ["10", "10"],
            "left": ["10", "85"],
            "width": ["10", "10"],
        }

        with (
            patch(
                "video_to_pdf.pytesseract.image_to_string",
                side_effect=["152", "113", "152", "113"],
            ),
            patch(
                "video_to_pdf.pytesseract.image_to_data",
                return_value=ocr_data,
            ),
        ):
            page_numbers = _extract_printed_page_numbers(candidate)

        self.assertEqual(page_numbers, (112, 113))

    def test_page_number_check_reports_gaps_before_pdf_creation(self) -> None:
        candidates = []
        for _ in range(4):
            frame = np.zeros((10, 10, 3), dtype=np.uint8)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            candidates.append(
                FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
            )
        status = StringIO()

        with (
            patch(
                "video_to_pdf._extract_printed_page_numbers",
                side_effect=[(10, 11), (12, 13), (15, 16), None],
            ),
            redirect_stderr(status),
        ):
            _check_page_number_sequence(candidates)

        self.assertIn("Page-number OCR before PDF creation:", status.getvalue())
        self.assertIn(
            "Missing printed page number(s) before PDF creation: 14",
            status.getvalue(),
        )
        self.assertIn("could not read a page number on 1", status.getvalue())

    def test_pdf_quality_check_reports_missing_output_pages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "one-page.pdf"
            document = canvas.Canvas(str(pdf_path))
            document.drawString(10, 10, "1")
            document.showPage()
            document.save()

            with self.assertRaisesRegex(
                RuntimeError, "expected 2 page\\(s\\), found 1"
            ):
                _verify_pdf_output(pdf_path, expected_page_count=2)

    def test_pdf_quality_check_retries_once_then_continues_unverified(
        self,
    ) -> None:
        timeout = subprocess.TimeoutExpired("verify-pdf", 200)
        status = StringIO()
        with (
            patch(
                "video_to_pdf.subprocess.run",
                side_effect=[timeout, timeout],
            ) as run,
            redirect_stderr(status),
        ):
            verified = _verify_pdf_output(Path("output.pdf"), 1)

        self.assertFalse(verified)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(
            all(
                call.kwargs["timeout"] == 200
                for call in run.call_args_list
            )
        )
        self.assertIn("retrying once", status.getvalue())
        self.assertIn("continuing without verification", status.getvalue())

    def test_pdf_quality_check_succeeds_after_one_timeout(self) -> None:
        timeout = subprocess.TimeoutExpired("verify-pdf", 200)
        status = StringIO()
        with (
            patch(
                "video_to_pdf.subprocess.run",
                side_effect=[
                    timeout,
                    subprocess.CompletedProcess("verify-pdf", 0),
                ],
            ) as run,
            redirect_stderr(status),
        ):
            verified = _verify_pdf_output(Path("output.pdf"), 1)

        self.assertTrue(verified)
        self.assertEqual(run.call_count, 2)
        self.assertIn("retrying once", status.getvalue())

    def test_page_deletion_continues_after_quality_check_timeouts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "two-pages.pdf"
            document = canvas.Canvas(str(pdf_path))
            document.showPage()
            document.showPage()
            document.save()
            timeout = subprocess.TimeoutExpired("verify-pdf", 200)
            status = StringIO()

            with (
                patch(
                    "video_to_pdf.subprocess.run",
                    side_effect=[timeout, timeout],
                ),
                redirect_stderr(status),
            ):
                remaining_count = delete_pdf_pages(pdf_path, "2")

            self.assertEqual(remaining_count, 1)
            self.assertIn("continuing without verification", status.getvalue())
            with pypdfium2.PdfDocument(str(pdf_path)) as result:
                self.assertEqual(len(result), 1)

    def test_video_conversion_can_skip_interactive_page_deletion_prompt(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            video_path = Path(temporary_directory) / "input.mov"
            video_path.touch()
            pdf_path = Path(temporary_directory) / "output.pdf"
            frame = np.full((120, 160, 3), 220, dtype=np.uint8)
            empty_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            frames = iter(((True, frame), (False, None)))
            capture = SimpleNamespace(
                isOpened=lambda: True,
                get=lambda prop: (
                    1.0
                    if prop in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)
                    else 0.0
                ),
                read=lambda: next(frames),
                release=lambda: None,
            )
            status = StringIO()

            with (
                patch("video_to_pdf.cv2.VideoCapture", return_value=capture),
                patch(
                    "video_to_pdf._create_hand_landmarker",
                    return_value=SimpleNamespace(close=lambda: None),
                ),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    return_value=(empty_mask, empty_mask),
                ),
                patch("video_to_pdf._hand_overlaps_page", return_value=False),
                patch("video_to_pdf._remove_hand", side_effect=lambda image, _mask: image),
                patch("video_to_pdf._sharpness", return_value=1.0),
                patch("video_to_pdf._check_page_number_sequence", return_value=False),
                patch(
                    "video_to_pdf._deduplicate_pages",
                    side_effect=lambda candidates, **_kwargs: (candidates, 0),
                ),
                patch(
                    "video_to_pdf._prompt_for_page_deletions"
                ) as deletion_prompt,
                redirect_stderr(status),
            ):
                convert_video_to_pdf(
                    video_path,
                    pdf_path,
                    prompt_for_deletions=False,
                )

            deletion_prompt.assert_not_called()
            self.assertTrue(pdf_path.is_file())

    def test_difference_hash_recognizes_matching_frames(self) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.putText(frame, "Page 1", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        self.assertEqual(
            np.count_nonzero(difference_hash(frame) != difference_hash(frame.copy())),
            0,
        )

    def test_similar_text_pages_are_not_removed_as_duplicates(self) -> None:
        page_text = [
            [
                "This book contains many thoughtful passages about history and nature.",
                "A careful reader turns each page and studies the printed details.",
            ]
            * 14,
            [
                "During the winter season, distant mountains appear beneath gray clouds.",
                "Travelers follow narrow roads through quiet towns and open fields.",
            ]
            * 14,
        ]
        candidates = []
        for lines in page_text:
            frame = np.full((720, 520, 3), 245, dtype=np.uint8)
            for line_number, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (18, 24 + line_number * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    (20, 20, 20),
                    1,
                    cv2.LINE_AA,
                )
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            candidates.append(
                FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
            )

        self.assertEqual(
            np.count_nonzero(
                _perceptual_hash(candidates[0].frame)
                != _perceptual_hash(candidates[1].frame)
            ),
            0,
        )
        unique_pages, _ = _deduplicate_pages(candidates, threshold=32)

        self.assertEqual(len(unique_pages), 2)

    def test_pages_with_90_percent_matching_ocr_text_are_deduplicated(self) -> None:
        candidates = []
        for color in (245, 230, 15):
            frame = np.full((120, 160, 3), color, dtype=np.uint8)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            candidates.append(
                FrameCandidate(frame, mask, mask, frame.copy(), 1.0)
            )
        matching_text = [f"word{index}" for index in range(100)]
        ninety_percent_match = matching_text[:90] + [
            f"other{index}" for index in range(10)
        ]

        with patch(
            "video_to_pdf._extract_page_text",
            side_effect=[
                " ".join(matching_text),
                " ".join(ninety_percent_match),
                " ".join(f"different{index}" for index in range(100)),
            ],
        ):
            unique_pages, removed_count = _deduplicate_pages(
                candidates,
                threshold=0,
                text_similarity_threshold=0.9,
            )

        self.assertEqual(len(unique_pages), 2)
        self.assertEqual(removed_count, 1)

    def test_different_printed_page_numbers_are_not_deduplicated(self) -> None:
        candidates = []
        for page_numbers in ((10, 11), (12, 13)):
            frame = np.full((120, 160, 3), 245, dtype=np.uint8)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            candidates.append(
                FrameCandidate(
                    frame,
                    mask,
                    mask,
                    frame.copy(),
                    1.0,
                    printed_page_numbers=page_numbers,
                )
            )

        with patch(
            "video_to_pdf._extract_page_text",
            return_value="the same recognized page text" * 10,
        ):
            unique_pages, removed_count = _deduplicate_pages(
                candidates, threshold=64
            )

        self.assertEqual(len(unique_pages), 2)
        self.assertEqual(removed_count, 0)

    def test_auto_crop_straightens_a_large_page(self) -> None:
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        corners = np.array([[80, 30], [320, 50], [300, 260], [60, 240]])
        cv2.fillConvexPoly(frame, corners, (255, 255, 255))

        page = _straighten_page(frame)

        self.assertIsNotNone(page)
        assert page is not None
        self.assertGreater(page.shape[0], 150)
        self.assertGreater(page.shape[1], 150)

    def test_skin_mask_removes_hand_color_and_ignores_small_noise(self) -> None:
        frame = np.full((300, 400, 3), 245, dtype=np.uint8)
        hand_color = (80, 130, 180)
        cv2.ellipse(frame, (200, 150), (35, 70), 0, 0, 360, hand_color, -1)
        cv2.rectangle(frame, (20, 20), (29, 29), hand_color, -1)

        hand_mask = _skin_color_mask(frame)
        cleaned = _remove_hand(frame, hand_mask)

        self.assertEqual(hand_mask[150, 200], 255)
        self.assertEqual(hand_mask[24, 24], 0)
        self.assertFalse(np.array_equal(cleaned[150, 200], frame[150, 200]))

    def test_hand_overlap_only_rejects_masks_on_the_page(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30, 30), (170, 170), (255, 255, 255), -1)
        hand_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        landmark_mask = np.zeros_like(hand_mask)

        landmark_mask[95, 95] = 255
        hand_mask[95, 95] = 255
        self.assertTrue(_hand_overlaps_page(frame, hand_mask, landmark_mask))

        hand_mask.fill(0)
        landmark_mask.fill(0)
        hand_mask[95:98, 95:98] = 255
        self.assertFalse(_hand_overlaps_page(frame, hand_mask, landmark_mask))

        hand_mask.fill(0)
        hand_mask[95:105, 95:105] = 255
        self.assertTrue(_hand_overlaps_page(frame, hand_mask, landmark_mask))

        hand_mask.fill(0)
        hand_mask[98:123, 95:120] = 255
        self.assertTrue(_hand_overlaps_page(frame, hand_mask, landmark_mask))

        hand_mask.fill(0)
        cv2.rectangle(hand_mask, (0, 0), (20, 20), 255, -1)
        self.assertFalse(_hand_overlaps_page(frame, hand_mask, landmark_mask))

        landmark_mask[5:20, 5:20] = 255
        self.assertTrue(_hand_overlaps_page(frame, hand_mask, landmark_mask))

    def test_skin_mask_between_pages_is_not_treated_as_page_obstruction(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20, 30), (80, 170), (255, 255, 255), -1)
        cv2.rectangle(frame, (120, 30), (180, 170), (255, 255, 255), -1)
        hand_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        landmark_mask = np.zeros_like(hand_mask)
        cv2.rectangle(hand_mask, (90, 85), (110, 115), 255, -1)

        self.assertFalse(_hand_overlaps_page(frame, hand_mask, landmark_mask))

    def test_approximated_page_contour_detects_hand_on_trapezoid(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        page_corners = np.array(
            [[35, 20], [165, 35], [180, 175], [20, 160]], dtype=np.int32
        )
        cv2.fillConvexPoly(frame, page_corners, (255, 255, 255))
        hand_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.rectangle(hand_mask, (80, 80), (100, 100), 255, -1)

        self.assertTrue(
            _hand_overlaps_page(frame, hand_mask, np.zeros_like(hand_mask))
        )

    def test_skin_colored_page_art_is_ignored_without_hand_landmarks(self) -> None:
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.ellipse(frame, (100, 120), (35, 50), 0, 0, 360, (80, 130, 180), -1)
        result = SimpleNamespace(hand_landmarks=[])
        fake_mediapipe = SimpleNamespace(
            Image=lambda **_kwargs: None,
            ImageFormat=SimpleNamespace(SRGB=1),
        )
        landmarker = SimpleNamespace(
            detect_for_video=lambda *_args: result
        )

        with patch.dict("sys.modules", {"mediapipe": fake_mediapipe}):
            hand_mask, landmark_mask = _detect_hand_mask(
                frame, landmarker, timestamp_ms=0
            )

        self.assertFalse(np.any(hand_mask))
        self.assertFalse(np.any(landmark_mask))

    def test_video_conversion_keeps_sharpest_frame_per_hand_interval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "book.avi"
            pdf_path = directory / "book.pdf"
            edited_pdf_path = directory / "book-edited.pdf"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (160, 120),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")

            first_page = np.full((120, 160, 3), 230, dtype=np.uint8)
            cv2.putText(
                first_page,
                "Page 1",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                2,
            )
            second_page = np.full((120, 160, 3), 230, dtype=np.uint8)
            cv2.putText(
                second_page,
                "Page 2",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 0),
                2,
            )
            for frame_number in range(10):
                frame = first_page.copy()
                marker_value = 240 if frame_number == 5 else 80
                frame[:12, :12] = marker_value
                writer.write(frame)
            for frame_number in range(10):
                frame = second_page.copy()
                marker_value = 220 if frame_number == 5 else 90
                frame[:12, :12] = marker_value
                writer.write(frame)
            writer.release()

            status = StringIO()
            clear_mask = np.zeros((120, 160), dtype=np.uint8)
            hand_mask = clear_mask.copy()
            cv2.rectangle(hand_mask, (60, 35), (95, 85), 255, -1)
            written_pages: list[np.ndarray] = []
            image_fromarray = Image.fromarray

            def detect_hand(
                _frame: np.ndarray, _landmarker: object, timestamp_ms: int
            ) -> tuple[np.ndarray, np.ndarray]:
                if timestamp_ms in (0, 1000):
                    return hand_mask, clear_mask
                return clear_mask, clear_mask

            def capture_page_image(
                image: np.ndarray, *args: object, **kwargs: object
            ) -> Image.Image:
                written_pages.append(image.copy())
                return image_fromarray(image, *args, **kwargs)

            with (
                patch(
                    "video_to_pdf._create_hand_landmarker",
                ),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    side_effect=detect_hand,
                ),
                patch(
                    "video_to_pdf._hand_overlaps_page",
                    side_effect=lambda _frame, mask, _landmarks: bool(
                        np.any(mask)
                    ),
                ),
                patch(
                    "video_to_pdf._sharpness",
                    side_effect=lambda frame: float(frame[0, 0, 0]),
                ),
                patch(
                    "video_to_pdf._extract_printed_page_numbers",
                    side_effect=[(1,), (2,), (1,), (2,)],
                ),
                patch("video_to_pdf._extract_page_text", return_value=None),
                patch(
                    "video_to_pdf._prompt_for_page_deletions",
                    return_value=set(),
                ) as deletion_prompt,
                patch(
                    "video_to_pdf.Image.fromarray",
                    side_effect=capture_page_image,
                ),
                patch("video_to_pdf._verify_pdf_output") as verify_pdf,
                redirect_stderr(status),
            ):
                result = main(
                    [
                        str(video_path),
                        str(pdf_path),
                        "--sample-interval",
                        "0.5",
                    ]
                )

            self.assertEqual(result, 0)
            deletion_prompt.assert_called_once_with(2)
            status_text = status.getvalue()
            expected_messages = [
                "Working on it...",
                "Video found:",
                "Conversion begins:",
                "Scanning frames:",
                "Clear-frame selection: 2",
                "Page-number OCR before PDF creation:",
                "Page-number check: no internal gaps detected before PDF creation.",
                "Duplicate filtering: removed 0 duplicate page(s); 2 unique page(s) remain.",
                "Writing PDF:",
                "PDF quality check skipped for video conversion; output was not render-verified.",
                "Total pages: 2",
                "Completed:",
            ]
            positions = [status_text.index(message) for message in expected_messages]
            self.assertEqual(positions, sorted(positions))
            verify_pdf.assert_not_called()
            self.assertTrue(pdf_path.is_file())
            with pypdfium2.PdfDocument(str(pdf_path)) as document:
                self.assertEqual(len(document), 2)
                self.assertEqual(
                    [
                        document[index]
                        .get_textpage()
                        .get_text_range()
                        .strip()
                        for index in range(len(document))
                    ],
                    ["", ""],
                )
            self.assertEqual(len(written_pages), 2)
            self.assertGreater(int(written_pages[0][0, 0, 0]), 180)
            self.assertGreater(int(written_pages[1][0, 0, 0]), 160)

            edited_status = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker"),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    side_effect=detect_hand,
                ),
                patch(
                    "video_to_pdf._hand_overlaps_page",
                    side_effect=lambda _frame, mask, _landmarks: bool(
                        np.any(mask)
                    ),
                ),
                patch(
                    "video_to_pdf._sharpness",
                    side_effect=lambda frame: float(frame[0, 0, 0]),
                ),
                patch(
                    "video_to_pdf._extract_printed_page_numbers",
                    side_effect=[(1,), (2,)],
                ),
                patch("video_to_pdf._extract_page_text", return_value=None),
                patch(
                    "video_to_pdf._prompt_for_page_deletions",
                    return_value={2},
                ),
                redirect_stderr(edited_status),
            ):
                edited_result = main(
                    [
                        str(video_path),
                        str(edited_pdf_path),
                        "--sample-interval",
                        "0.5",
                    ]
                )

            self.assertEqual(edited_result, 0)
            self.assertIn(
                "Removed 1 page(s); 1 page(s) remain.",
                edited_status.getvalue(),
            )
            with pypdfium2.PdfDocument(str(edited_pdf_path)) as document:
                self.assertEqual(len(document), 1)
                self.assertEqual(
                    document[0].get_textpage().get_text_range().strip(),
                    "",
                )

    def test_13_hand_appearances_produce_13_page_captures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "quick-page-turns.avi"
            pdf_path = directory / "quick-page-turns.pdf"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (160, 120),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")

            for page_number in range(1, 14):
                page = np.full((120, 160, 3), 255, dtype=np.uint8)
                cv2.putText(
                    page,
                    f"Page {page_number}",
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2,
                )
                for _ in range(10):
                    writer.write(page)
            writer.release()

            clear_mask = np.zeros((120, 160), dtype=np.uint8)
            hand_mask = clear_mask.copy()
            cv2.rectangle(hand_mask, (60, 35), (95, 85), 255, -1)

            def detect_hand(
                _frame: np.ndarray, _landmarker: object, timestamp_ms: int
            ) -> tuple[np.ndarray, np.ndarray]:
                if timestamp_ms in range(0, 13000, 1000):
                    return hand_mask, clear_mask
                return clear_mask, clear_mask

            status = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker"),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    side_effect=detect_hand,
                ),
                patch(
                    "video_to_pdf._hand_overlaps_page",
                    side_effect=lambda _frame, mask, _landmarks: bool(
                        np.any(mask)
                    ),
                ),
                patch(
                    "video_to_pdf._extract_printed_page_numbers",
                    side_effect=[(page_number,) for page_number in range(1, 14)],
                ),
                patch("video_to_pdf._extract_page_text", return_value=None),
                redirect_stderr(status),
            ):
                result = main(
                    [
                        str(video_path),
                        str(pdf_path),
                        "--sample-interval",
                        "2",
                    ]
                )

            self.assertEqual(result, 0)
            self.assertIn(
                "Sampling for hand appearances every 0.10 seconds",
                status.getvalue(),
            )
            self.assertIn("Hand appearances: 13; clear captures: 13.", status.getvalue())
            self.assertIn(
                "Duplicate filtering: removed 0 duplicate page(s); 13 unique page(s) remain.",
                status.getvalue(),
            )
            with pypdfium2.PdfDocument(str(pdf_path)) as document:
                self.assertEqual(len(document), 13)

    def test_video_conversion_filters_repeated_pages_between_hand_turns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "repeated-pages.avi"
            pdf_path = directory / "repeated-pages.pdf"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (520, 720),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")

            first_page = np.full((720, 520, 3), 245, dtype=np.uint8)
            first_lines = [
                "A forest contains many kinds of trees.",
                "Plants grow throughout the changing seasons.",
                "Animals find shelter among the branches.",
                "Rain and sunlight nourish the soil below.",
            ]
            for line_number, line in enumerate(first_lines):
                cv2.putText(
                    first_page,
                    line,
                    (35, 100 + line_number * 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (20, 20, 20),
                    2,
                )

            second_page = np.full((720, 520, 3), 245, dtype=np.uint8)
            second_lines = [
                "Rivers flow from mountains toward the sea.",
                "Water moves through valleys and open plains.",
                "Many fish and birds live along the banks.",
                "Floods reshape the land over many years.",
            ]
            for line_number, line in enumerate(second_lines):
                cv2.putText(
                    second_page,
                    line,
                    (35, 100 + line_number * 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (20, 20, 20),
                    2,
                )
            repeated_page = cv2.warpAffine(
                first_page,
                np.float32([[1, 0, 8], [0, 1, 6]]),
                (520, 720),
                borderValue=(245, 245, 245),
            )

            for frame in (
                [first_page] * 10
                + [second_page] * 10
                + [repeated_page] * 10
            ):
                writer.write(frame)
            writer.release()

            clear_mask = np.zeros((720, 520), dtype=np.uint8)
            hand_mask = clear_mask.copy()
            cv2.rectangle(hand_mask, (220, 280), (300, 400), 255, -1)

            def detect_hand(
                _frame: np.ndarray, _landmarker: object, timestamp_ms: int
            ) -> tuple[np.ndarray, np.ndarray]:
                if timestamp_ms in (0, 1000, 2000):
                    return hand_mask, clear_mask
                return clear_mask, clear_mask

            status = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker"),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    side_effect=detect_hand,
                ),
                patch(
                    "video_to_pdf._hand_overlaps_page",
                    side_effect=lambda _frame, mask, _landmarks: bool(
                        np.any(mask)
                    ),
                ),
                patch(
                    "video_to_pdf._extract_printed_page_numbers",
                    side_effect=[(1,), (2,), (1,)],
                ),
                patch("video_to_pdf._extract_page_text", return_value=None),
                redirect_stderr(status),
            ):
                result = main(
                    [
                        str(video_path),
                        str(pdf_path),
                        "--sample-interval",
                        "0.5",
                    ]
                )

            self.assertEqual(result, 0)
            status_text = status.getvalue()
            self.assertIn("Hand appearances: 3; clear captures: 3.", status_text)
            self.assertIn(
                "Duplicate filtering: removed 1 duplicate page(s); 2 unique page(s) remain.",
                status_text,
            )
            with pypdfium2.PdfDocument(str(pdf_path)) as document:
                self.assertEqual(len(document), 2)

    def test_video_conversion_skips_hand_obstructed_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "hand-obstructed.avi"
            pdf_path = directory / "hand-obstructed.pdf"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (160, 120),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")

            clear_page = np.full((120, 160, 3), 255, dtype=np.uint8)
            cv2.putText(
                clear_page,
                "Page content",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )
            obstructed_page = clear_page.copy()
            cv2.rectangle(
                obstructed_page, (60, 35), (95, 85), (80, 130, 180), -1
            )
            for frame in (
                [obstructed_page]
                + [clear_page] * 5
                + [obstructed_page] * 14
            ):
                writer.write(frame)
            writer.release()

            clear_mask = np.zeros((120, 160), dtype=np.uint8)
            hand_mask = np.zeros_like(clear_mask)
            cv2.rectangle(hand_mask, (58, 33), (97, 87), 255, -1)
            def detect_hand(
                _frame: np.ndarray, _landmarker: object, timestamp_ms: int
            ) -> tuple[np.ndarray, np.ndarray]:
                if (
                    timestamp_ms == 0
                    or timestamp_ms == 200
                    or timestamp_ms >= 600
                ):
                    return hand_mask, clear_mask
                return clear_mask, clear_mask

            with (
                patch("video_to_pdf._create_hand_landmarker"),
                patch(
                    "video_to_pdf._detect_hand_mask",
                    side_effect=detect_hand,
                ),
            ):
                result = main(
                    [
                        str(video_path),
                        str(pdf_path),
                        "--sample-interval",
                        "0.5",
                    ]
                )

            self.assertEqual(result, 0)
            with pypdfium2.PdfDocument(str(pdf_path)) as document:
                self.assertEqual(len(document), 1)

    def test_invalid_sample_interval_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Sample interval"):
            convert_video_to_pdf(
                Path("missing.mp4"),
                Path("output.pdf"),
                sample_interval=0,
            )

    def test_consistent_page_sequence_rejects_isolated_ocr_outlier(self) -> None:
        raw = [(6,), (107,), (9,), (10,)]
        self.assertEqual(
            _select_consistent_page_sequence(raw),
            [(6,), None, (9,), (10,)],
        )

    def test_missing_command_reports_gaps_in_spread_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "spread.pdf"
            doc = canvas.Canvas(str(pdf_path), pagesize=(400, 220))
            for idx in range(2):
                doc.drawString(40, 100, f"Spread {idx + 1}")
                doc.showPage()
            doc.save()

            output = StringIO()
            with (
                patch(
                    "video_to_pdf._extract_printed_page_numbers",
                    side_effect=[(10, 11), (14, 15)],
                ),
                redirect_stdout(output),
            ):
                result = main(["missing", str(pdf_path)])

            self.assertEqual(result, 0)
            text = output.getvalue()
            self.assertIn("Missing printed page(s): 12-13", text)
            self.assertIn("add-missing <video>", text)

            report = None
            with patch(
                "video_to_pdf._extract_printed_page_numbers",
                side_effect=[(10, 11), (14, 15)],
            ):
                report = find_missing_pdf_pages(pdf_path, report=False)
            self.assertEqual(len(report.gaps), 1)
            self.assertEqual(report.gaps[0].missing_numbers, (12, 13))
            self.assertEqual(report.gaps[0].insert_before_pdf_index, 1)

    def test_add_missing_recovers_spread_and_prompts_confirmation(self) -> None:
        class InteractiveInput(StringIO):
            def isatty(self) -> bool:
                return True

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "book.avi"
            pdf_path = directory / "book.pdf"

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (320, 180),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")
            pages = []
            colors = ((200, 40, 40), (40, 180, 40), (40, 40, 200))
            for idx, label in enumerate(("Spread 10-11", "Spread 12-13", "Spread 14-15")):
                frame = np.full((180, 320, 3), 245, dtype=np.uint8)
                cv2.rectangle(frame, (20, 20), (300, 50), colors[idx], -1)
                cv2.putText(
                    frame,
                    label,
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (15, 15, 15),
                    2,
                )
                pages.append(frame)
                for _ in range(5):
                    writer.write(frame)
            writer.release()

            doc = canvas.Canvas(str(pdf_path), pagesize=(320, 180))
            for idx in (0, 2):
                rgb = cv2.cvtColor(pages[idx], cv2.COLOR_BGR2RGB)
                img_path = directory / f"src-{idx}.jpg"
                Image.fromarray(rgb).save(img_path)
                doc.drawImage(str(img_path), 0, 0, width=320, height=180)
                doc.showPage()
            doc.save()

            def fake_ocr(candidate: FrameCandidate) -> tuple[int, ...] | None:
                resized = cv2.resize(
                    candidate.frame, (320, 180), interpolation=cv2.INTER_AREA
                )
                diffs = [
                    float(np.mean(np.abs(resized.astype(float) - p.astype(float))))
                    for p in pages
                ]
                best = int(np.argmin(diffs))
                return ((10, 11), (12, 13), (14, 15))[best]

            # 1) Cancelling with 'q' leaves PDF unchanged
            cancel_out = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker", side_effect=RuntimeError("no model")),
                patch("video_to_pdf._extract_printed_page_numbers", side_effect=fake_ocr),
                patch("video_to_pdf.sys.stdin", InteractiveInput("q\n")),
                redirect_stdout(cancel_out),
                redirect_stderr(StringIO()),
            ):
                cancel_res = main(["add-missing", str(video_path), str(pdf_path)])
            self.assertEqual(cancel_res, 0)
            self.assertIn("No pages added.", cancel_out.getvalue())
            with pypdfium2.PdfDocument(str(pdf_path)) as doc_after_cancel:
                self.assertEqual(len(doc_after_cancel), 2)

            # 2) Confirming with Enter inserts the missing spread between pages 1 and 2
            confirm_out = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker", side_effect=RuntimeError("no model")),
                patch("video_to_pdf._extract_printed_page_numbers", side_effect=fake_ocr),
                patch("video_to_pdf.sys.stdin", InteractiveInput("\n")),
                redirect_stdout(confirm_out),
                redirect_stderr(StringIO()),
            ):
                confirm_res = main(["add-missing", str(video_path), str(pdf_path)])
            self.assertEqual(confirm_res, 0)
            self.assertIn("Added 1 page(s)", confirm_out.getvalue())
            with pypdfium2.PdfDocument(str(pdf_path)) as doc_after_add:
                self.assertEqual(len(doc_after_add), 3)

    def test_add_missing_splits_spread_for_single_page_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            video_path = directory / "book.avi"
            pdf_path = directory / "book_single.pdf"

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10,
                (320, 180),
            )
            self.assertTrue(writer.isOpened(), "MJPG video writer is unavailable")
            spread_12_13 = np.full((180, 320, 3), 245, dtype=np.uint8)
            cv2.rectangle(spread_12_13, (20, 40), (120, 140), (200, 40, 40), -1)
            cv2.rectangle(spread_12_13, (200, 40), (300, 140), (40, 40, 200), -1)
            for _ in range(5):
                writer.write(spread_12_13)
            writer.release()

            # Build a 3-page single-page PDF missing printed page 12 (has 11, 13, 14)
            doc = canvas.Canvas(str(pdf_path), pagesize=(160, 180))
            for _ in range(3):
                doc.showPage()
            doc.save()

            out = StringIO()
            with (
                patch("video_to_pdf._create_hand_landmarker", side_effect=RuntimeError("no model")),
                patch("video_to_pdf._extract_single_printed_page_number", side_effect=[(11,), (13,), (14,)]),
                patch("video_to_pdf._extract_printed_page_numbers", return_value=(12, 13)),
                redirect_stdout(out),
                redirect_stderr(StringIO()),
            ):
                res = main(["add-missing", str(video_path), str(pdf_path), "--yes"])

            self.assertEqual(res, 0)
            self.assertIn("Added 1 page(s)", out.getvalue())
            with pypdfium2.PdfDocument(str(pdf_path)) as updated:
                self.assertEqual(len(updated), 4)
                # Inserted page at index 1 should be the left half (reddish/blue BGR=(200,40,40))
                inserted_pil = updated[1].render(scale=1).to_pil().convert("RGB")
                pixel = inserted_pil.getpixel((inserted_pil.width // 2, inserted_pil.height // 2))
                self.assertGreater(pixel[2], pixel[0])


if __name__ == "__main__":
    unittest.main()
