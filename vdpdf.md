A practical Python stack for a **video of someone flipping through a book → PDF**:

- **OpenCV (`opencv-python`)** — read video frames, detect page boundaries, correct perspective, and identify when a page is still long enough to capture.
- **FFmpeg** (optional) — reliable video decoding and frame extraction, especially for large or unusual video files. You can start with OpenCV alone.
- **Pillow** — resize, rotate, crop, and save the cleaned page images.
- **ReportLab** — assemble the images into a multi-page PDF. Alternatively, use **img2pdf** for a simpler image-to-PDF step.
- **OCR (optional): Tesseract via `pytesseract`, or PaddleOCR** — recognize text. Without OCR, the PDF pages are images; with OCR, you can make the text searchable.

**Suggested pipeline:** extract frames → detect stable page views and skip blurred/duplicate frames → find each page’s corners → straighten and crop the page → order the pages → assemble them into a PDF. OCR can be added afterward.

For a first version, I’d use **OpenCV + Pillow + ReportLab**. Page detection is usually the hardest part: lighting, shadows, curved pages, and hands can make boundaries difficult to detect, so a short test video with clear contrast and steady page holds will help.