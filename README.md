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

## Setup

Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and make sure
it is available on `PATH` for page-number checks, text-based duplicate
detection, and recovery.

On Linux, install Tesseract using your distribution's package manager:

```bash
# Debian / Ubuntu
sudo apt install tesseract-ocr

# Fedora
sudo dnf install tesseract

# Arch Linux
sudo pacman -S tesseract
```

Create a virtual environment and install the Python dependencies if you have
not already:

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux (bash):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Activate the virtual environment and pass an input video and output PDF:

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
python .\video_to_pdf.py .\book.mp4 .\book.pdf
```

Linux (bash):

```bash
source .venv/bin/activate
python3 ./video_to_pdf.py ./book.mp4 ./book.pdf
```

By default, the app checks for hands every 0.1 seconds throughout the video.
The `--sample-interval` option can request even denser sampling; larger values
are capped at 0.1 seconds so brief hand appearances are less likely to be
missed. Use `--auto-crop` to try to find and straighten large page boundaries;
if no boundary is found, the full frame is used.
The terminal shows conversion stages, frame-scan progress, the number of clear
frames selected, detected hand appearances, pages removed as duplicates, and
the final page count. Similar page images or OCR text are filtered, keeping the
sharpest frame for each unique page. The video-to-PDF workflow skips the
page-by-page output quality check. Interactive CLI runs prompt for pages to
delete (for example `2, 4-6`); press Enter or type `q` to keep all pages. The
Streamlit app skips this terminal prompt and keeps all pages. At least one page
must remain when deleting pages. The app does not add its own page numbers;
printed numbers in the original page images remain unchanged. Non-interactive
CLI runs also skip the deletion prompt. The separate PDF editing, splitting,
and recovery operations still run quality checks. Each quality-check attempt
is limited to 200 seconds and is retried once if it times out. If both attempts
time out, the app warns that the output is unverified and continues; other
quality-check failures still stop the operation.
The first run downloads the MediaPipe hand model (about 8 MB) to the local
application cache (`%LOCALAPPDATA%\VideoToPdf` on Windows, or
`~/.cache/VideoToPdf` on Linux when `LOCALAPPDATA` is unset). Hand removal uses
OpenCV inpainting and is approximate; MediaPipe may miss hands in some views.
Use a smaller `--sample-interval` if pages are turned quickly.

Windows (PowerShell):

```powershell
python .\video_to_pdf.py .\book.mp4 .\book.pdf --sample-interval 1 --auto-crop
python .\video_to_pdf.py --help
```

Linux (bash):

```bash
python3 ./video_to_pdf.py ./book.mp4 ./book.pdf --sample-interval 1 --auto-crop
python3 ./video_to_pdf.py --help
```

## Web interface

Launch the Streamlit interface from the project folder:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\app.py --server.address 127.0.0.1
```

Linux (bash):

```bash
./.venv/bin/python -m streamlit run ./app.py --server.address 127.0.0.1
```

The browser interface supports creating a PDF, checking printed page numbers,
recovering pages from a source video, splitting two-page spreads, and deleting
selected PDF pages. It downloads processed files without changing the uploaded
originals. Tesseract OCR must still be installed separately and available on
`PATH` for page-number checks and recovery.
The Create a PDF screen includes recording guidance for steady framing, even
lighting, a simple background, and using a visible hand movement for each page
turn.
During conversion, the interface reports frame-scanning and PDF-building
progress, including duplicate-page filtering. File upload controls are in the
sidebar. It lists PDFs uploaded or created during the session and lets users
select, download, or delete them.

To delete pages from an existing PDF without scanning the video, use the
standalone `del` subcommand. Page numbers are one-based; lists and inclusive
ranges are supported:

Windows (PowerShell):

```powershell
python .\video_to_pdf.py del .\book.pdf "2,3"
python .\video_to_pdf.py del .\book.pdf "2,4-6"
```

Linux (bash):

```bash
python3 ./video_to_pdf.py del ./book.pdf "2,3"
python3 ./video_to_pdf.py del ./book.pdf "2,4-6"
```

This edits the PDF in place after validating the result. It preserves page
content, including any page numbers printed in the original footer.

To split every two-page spread in an existing PDF into individual pages
without opening or scanning a video, use the standalone `single` subcommand:

Windows (PowerShell):

```powershell
python .\video_to_pdf.py single .\book.pdf
```

Linux (bash):

```bash
python3 ./video_to_pdf.py single ./book.pdf
```

The command writes `book_single.pdf` beside the input, keeping the left page
before the right page for each spread. It keeps a 2% overlap at the center fold
and preserves all source pixels at the outer edges. It improves contrast,
verifies that all output pages can be rendered, and never overwrites an existing
output or the input PDF.

To scan an existing PDF for missing printed page numbers, use `missing`:

Windows (PowerShell):

```powershell
python .\video_to_pdf.py missing .\book.pdf
python .\video_to_pdf.py missing .\book_single.pdf --video .\book.MOV
```

Linux (bash):

```bash
python3 ./video_to_pdf.py missing ./book.pdf
python3 ./video_to_pdf.py missing ./book_single.pdf --video ./book.MOV
```

To automatically search the source video for those missing pages, prompt for
confirmation, and insert them at the right position in the PDF, use
`add-missing`:

Windows (PowerShell):

```powershell
python .\video_to_pdf.py add-missing .\book.MOV .\book.pdf
python .\video_to_pdf.py add-missing .\book.MOV .\book_single.pdf --pages "12,13" --yes
```

Linux (bash):

```bash
python3 ./video_to_pdf.py add-missing ./book.MOV ./book.pdf
python3 ./video_to_pdf.py add-missing ./book.MOV ./book_single.pdf --pages "12,13" --yes
```

`add-missing` detects whether the PDF uses two-page spreads or single pages,
locates matching frames in the source video (preferring unobstructed frames),
splits spreads when updating a single-page PDF, verifies the updated PDF, and
saves it in place.

The resulting PDF contains page images and is not searchable. OCR checks for
missing printed page numbers; recognized text is not embedded in the PDF.

## Test

Windows (PowerShell):

```powershell
python -m unittest discover -s tests -v
```

Linux (bash):

```bash
python3 -m unittest discover -s tests -v
```
