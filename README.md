# Video to PDF

Convert a video of someone flipping through a book into an image-based PDF.
The CLI samples the video and keeps the sharpest unobstructed frame from each
interval started by a hand appearance. When hand appearances are detected,
the interval before the first appearance is not included, so 13 appearances
produce up to 13 captures. Samples with
hand-mask pixels overlapping or immediately bordering the page are skipped
rather than inpainted into the PDF. The mask combines MediaPipe landmarks with
a nearby, saturation-filtered skin-color fill only when landmarks confirm a
hand, so colored page illustrations are not treated as hands. Polygon-
approximated contours help locate page areas.
After a hand clears, the video is rechecked at roughly 0.1-second intervals;
three consecutive clear samples confirm the hand has moved away. The sharpest
clear frame among those confirmation samples and the rest of the interval is
kept. Printed page numbers are checked with Tesseract after duplicate
filtering, and the app warns about gaps or unreadable numbers. Page-number
sequence checking does not remove pages; separate duplicate filtering compares
page images and OCR text. Tesseract must be installed and available on `PATH`
for the page-number check.

## Run

Activate the virtual environment and pass an input video and output PDF:

```powershell
.\.venv\Scripts\Activate.ps1
python .\video_to_pdf.py .\book.mp4 .\book.pdf
```

By default, the app checks for hands every 0.1 seconds throughout the video.
The `--sample-interval` option can request even denser sampling; larger values
are capped at 0.1 seconds so brief hand appearances are less likely to be
missed. Use `--auto-crop` to try to find and straighten large page boundaries;
if no boundary is found, the full frame is used.
The terminal shows conversion stages, frame-scan progress, the number of clear
frames selected, detected hand appearances, pages removed as duplicates, and
the final page count. Similar page images or OCR text are filtered, keeping the
sharpest frame for each unique page. The output PDF numbers pages sequentially
at the bottom and is checked to confirm every page is present and readable;
the verified count is the number of unique pages after filtering.
The first run downloads the MediaPipe hand model (about 8 MB) to the local
application cache. Hand removal uses OpenCV inpainting and is approximate;
MediaPipe may miss hands in some views. Use a smaller `--sample-interval` if
pages are turned quickly.

```powershell
python .\video_to_pdf.py .\book.mp4 .\book.pdf --sample-interval 1 --auto-crop
python .\video_to_pdf.py --help
```

The resulting PDF contains page images and is not searchable. OCR checks for
missing printed page numbers; recognized text is not embedded in the PDF.

## Test

```powershell
python -m unittest discover -s tests -v
```
