"""Streamlit interface for the video-to-PDF tools."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
from pathlib import Path
import tempfile

import cv2
import pikepdf
import pypdfium2
import pytesseract
import streamlit as st

from video_to_pdf import (
    add_missing_pages_from_video,
    convert_video_to_pdf,
    delete_pdf_pages,
    find_missing_pdf_pages,
    split_pdf_spreads,
)


_PROCESSING_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    cv2.error,
    pikepdf.PdfError,
    pypdfium2.PdfiumError,
    pytesseract.TesseractError,
)


def _save_upload(uploaded_file, directory: str) -> Path:
    filename = Path(uploaded_file.name).name
    destination = Path(directory) / filename
    destination.write_bytes(uploaded_file.getvalue())
    return destination


def _pdf_library() -> dict[str, dict[str, str | bytes]]:
    return st.session_state.setdefault("pdf_library", {})


def _store_pdf(name: str, data: bytes, kind: str) -> None:
    file_id = hashlib.sha256(
        kind.encode("utf-8") + b"\0" + name.encode("utf-8") + b"\0" + data
    ).hexdigest()
    _pdf_library()[file_id] = {"name": name, "data": data, "kind": kind}


def _remember_uploaded_pdf(widget_key: str) -> None:
    uploaded_file = st.session_state.get(widget_key)
    if uploaded_file is not None:
        _store_pdf(
            Path(uploaded_file.name).name,
            uploaded_file.getvalue(),
            "Uploaded",
        )


def _select_pdf(file_id: str) -> None:
    st.session_state["selected_pdf_id"] = file_id


def _delete_pdf(file_id: str) -> None:
    _pdf_library().pop(file_id, None)
    if st.session_state.get("selected_pdf_id") == file_id:
        st.session_state.pop("selected_pdf_id", None)


def _render_pdf_library(container) -> None:
    with container:
        st.markdown("### PDF files")
        st.caption("Files are kept for this session; select one to download or delete it.")
        files = _pdf_library()
        if not files:
            st.caption("Uploaded and created PDFs will appear here.")
            return

        selected_id = st.session_state.get("selected_pdf_id")
        for file_id, file_info in files.items():
            with st.container(key=f"pdf-row-{file_id}"):
                name_column, delete_column = st.columns(
                    [0.84, 0.16],
                    gap="small",
                    vertical_alignment="center",
                )
                with name_column:
                    marker = "● " if selected_id == file_id else ""
                    st.button(
                        f"{marker}{file_info['name']}",
                        key=f"pdf-select-{file_id}",
                        help=f"{file_info['kind']} PDF — select to download",
                        on_click=_select_pdf,
                        args=(file_id,),
                        use_container_width=True,
                    )
                with delete_column:
                    st.button(
                        "×",
                        key=f"pdf-delete-{file_id}",
                        help="Delete this PDF from the session",
                        on_click=_delete_pdf,
                        args=(file_id,),
                        use_container_width=True,
                    )

        selected_file = files.get(selected_id)
        if selected_file is not None:
            st.download_button(
                "Download selected",
                data=selected_file["data"],
                file_name=selected_file["name"],
                mime="application/pdf",
                use_container_width=True,
            )


def _show_logs(logs: StringIO) -> None:
    content = logs.getvalue().strip()
    if content:
        with st.expander("Processing details"):
            st.code(content, language=None)


def _render_missing_report(report) -> None:
    st.metric("PDF pages", report.page_count)
    if report.gaps:
        for gap in report.gaps:
            missing = ", ".join(str(number) for number in gap.missing_numbers)
            st.warning(
                f"Possible missing printed page(s): {missing}. "
                "OCR can misread page numbers; review the recognized numbers below."
            )
    elif report.unreadable_pdf_pages:
        st.info(
            "No gaps were found among the readable numbers, but some PDF pages "
            "did not have a readable printed page number."
        )
    else:
        st.success("No missing printed page numbers detected.")

    rows = [
        {
            "PDF page": index,
            "Printed page(s)": (
                ", ".join(str(number) for number in numbers)
                if numbers is not None
                else "Unreadable"
            ),
        }
        for index, numbers in enumerate(report.page_numbers, start=1)
    ]
    with st.expander("Review recognized page numbers", expanded=True):
        st.dataframe(rows, hide_index=True, width="stretch")


st.set_page_config(
    page_title="Video to PDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {
        background: #ffffff;
        color: #1f2937;
    }
    .block-container { max-width: 1080px; padding-top: 2rem; }
    [data-testid="stSidebar"] {
        background: #ffffff;
        color: #1f2937;
    }
    .stApp h1, .stApp h2, .stApp h3 { color: #111827; }
    [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"],
    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #1f2937;
    }
    [data-testid="stCaptionContainer"] p { color: #4b5563; }
    [data-testid="stFileUploader"] button {
        color: #374151 !important;
        background: #f8fafc !important;
        border: 1px solid #d1d5db !important;
        border-radius: 0.45rem !important;
        min-height: 2rem !important;
        padding: 0.2rem 0.65rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.12);
        transition: transform 120ms ease, box-shadow 120ms ease,
            background-color 120ms ease;
    }
    [data-testid="stFileUploader"] button:hover {
        background: #e5e7eb !important;
        box-shadow: 0 4px 8px rgba(15, 23, 42, 0.22);
        transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] button:active {
        box-shadow: inset 0 2px 3px rgba(15, 23, 42, 0.2);
        transform: translateY(0);
    }
    [data-testid="stSidebar"] [class*="st-key-pdf-row-"] {
        background: #ffffff;
        border-radius: 0.4rem;
        padding: 0 0.15rem;
    }
    [data-testid="stSidebar"] [class*="st-key-pdf-select-"] button {
        color: #1f2937 !important;
        background: transparent !important;
        border-color: transparent !important;
        box-shadow: none !important;
        justify-content: flex-start;
        overflow-wrap: anywhere;
        text-align: left;
    }
    [data-testid="stSidebar"] [class*="st-key-pdf-select-"] button:hover {
        background: #f3f4f6 !important;
    }
    [data-testid="stSidebar"] [class*="st-key-pdf-delete-"] button {
        color: #b91c1c !important;
        background: transparent !important;
        border-color: transparent !important;
        box-shadow: none !important;
        font-size: 1.2rem;
        opacity: 0;
        padding: 0 !important;
        pointer-events: none;
        transition: opacity 120ms ease;
    }
    [data-testid="stSidebar"] [class*="st-key-pdf-row-"]:hover
    [class*="st-key-pdf-delete-"] button,
    [data-testid="stSidebar"] [class*="st-key-pdf-row-"]:focus-within
    [class*="st-key-pdf-delete-"] button {
        opacity: 1;
        pointer-events: auto;
    }
    div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 0.65rem;
        min-height: 2.8rem;
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Video to PDF")
    st.caption("Turn book videos into PDFs and manage existing files.")
    task = st.radio(
        "Choose a task",
        (
            "Create a PDF",
            "Check missing pages",
            "Recover missing pages",
            "Split two-page spreads",
            "Delete PDF pages",
        ),
        label_visibility="collapsed",
    )
    if task == "Create a PDF":
        st.markdown("### Upload video")
        video_upload = st.file_uploader(
            "Choose a video",
            type=["mov", "mp4", "avi", "mkv", "m4v"],
            help="Select the video of pages being turned.",
            key="create_video",
        )
    elif task == "Check missing pages":
        st.markdown("### Upload PDF")
        pdf_upload = st.file_uploader(
            "Choose a PDF",
            type=["pdf"],
            key="check_pdf",
            on_change=_remember_uploaded_pdf,
            args=("check_pdf",),
        )
    elif task == "Recover missing pages":
        st.markdown("### Upload files")
        pdf_upload = st.file_uploader(
            "PDF to update",
            type=["pdf"],
            key="recover_pdf",
            on_change=_remember_uploaded_pdf,
            args=("recover_pdf",),
        )
        video_upload = st.file_uploader(
            "Original video",
            type=["mov", "mp4", "avi", "mkv", "m4v"],
            key="recover_video",
        )
    elif task == "Split two-page spreads":
        st.markdown("### Upload PDF")
        pdf_upload = st.file_uploader(
            "Choose a spread PDF",
            type=["pdf"],
            key="split_pdf",
            on_change=_remember_uploaded_pdf,
            args=("split_pdf",),
        )
    else:
        st.markdown("### Upload PDF")
        pdf_upload = st.file_uploader(
            "Choose a PDF",
            type=["pdf"],
            key="delete_pdf",
            on_change=_remember_uploaded_pdf,
            args=("delete_pdf",),
        )
    st.divider()
    st.caption(
        "Page-number checks use Tesseract OCR. Install Tesseract separately "
        "and make sure it is available on PATH."
    )
    pdf_library_panel = st.container()

st.title(task)

if task == "Create a PDF":
    st.write(
        "Choose a video in the sidebar. The converter keeps sharp, clear page "
        "frames, filters duplicates, and creates a downloadable PDF."
    )
    with st.expander("Recording tips for the best results"):
        st.markdown(
            """
            - **Keep the camera steady:** use a tripod or fixed overhead mount.
              Frame the whole book and avoid zooming or moving the camera.
            - **Use bright, even light:** avoid glare, reflections, and strong
              shadows across the page.
            - **Choose a simple background:** use a flat, non-reflective surface
              that contrasts with the book, and keep it unchanged.
            - **Turn one page at a time:** briefly bring your hand into the
              frame to turn a page, then move it completely out of view.
            - **Pause between turns:** let each page lie flat and stay still,
              with the text and page number unobstructed, before turning again.

            Clear hand appearances help the app identify page turns. A steady,
            unobstructed view also helps reduce blurry, skipped, or duplicate
            pages, though you should still review the finished PDF.
            """
        )
    col1, col2 = st.columns(2)
    with col1:
        sample_interval = st.number_input(
            "Frame check interval (seconds)",
            min_value=0.01,
            max_value=0.1,
            value=0.1,
            step=0.01,
            help="Smaller intervals check more often and may take longer.",
        )
    with col2:
        dpi = st.number_input(
            "PDF resolution (DPI)",
            min_value=72,
            max_value=300,
            value=150,
            step=1,
        )
    auto_crop = st.checkbox(
        "Straighten and crop page boundaries when detected",
        value=False,
    )

    if st.button(
        "Create PDF",
        type="primary",
        disabled=video_upload is None,
        use_container_width=True,
    ):
        output_name = f"{Path(video_upload.name).stem or 'book'}.pdf"
        logs = StringIO()
        status_message = st.empty()
        progress_bar = st.progress(0, text="Preparing video...")

        def update_status(message: str) -> None:
            status_message.info(message)

        def update_progress(stage: str, fraction: float | None) -> None:
            if fraction is not None:
                progress_bar.progress(
                    fraction,
                    text=f"{stage}: {fraction:.0%}",
                )

        try:
            with tempfile.TemporaryDirectory(prefix="video-to-pdf-web-") as directory:
                video_path = _save_upload(video_upload, directory)
                output_path = Path(directory) / output_name
                with st.spinner("Scanning the video and building your PDF..."):
                    with redirect_stdout(logs), redirect_stderr(logs):
                        page_count = convert_video_to_pdf(
                            video_path,
                            output_path,
                            sample_interval=sample_interval,
                            dpi=int(dpi),
                            auto_crop=auto_crop,
                            status_callback=update_status,
                            progress_callback=update_progress,
                            prompt_for_deletions=False,
                        )
                pdf_data = output_path.read_bytes()
            _store_pdf(output_name, pdf_data, "Created")
            status_message.success(
                f"PDF ready: {page_count} page(s). It is now listed in the sidebar."
            )
            progress_bar.progress(1.0, text="PDF complete")
            st.download_button(
                "Download PDF",
                data=pdf_data,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
            )
        except _PROCESSING_ERRORS as error:
            status_message.error(f"Could not create the PDF: {error}")
        _show_logs(logs)

elif task == "Check missing pages":
    st.write(
        "Scan the PDF uploaded in the sidebar for gaps in its printed page-number "
        "sequence. Review the recognized numbers before treating an OCR warning "
        "as a real missing page."
    )
    if st.button(
        "Check page numbers",
        type="primary",
        disabled=pdf_upload is None,
        use_container_width=True,
    ):
        try:
            with tempfile.TemporaryDirectory(prefix="video-to-pdf-web-") as directory:
                pdf_path = _save_upload(pdf_upload, directory)
                with st.spinner("Reading printed page numbers..."):
                    report = find_missing_pdf_pages(pdf_path, report=False)
            _render_missing_report(report)
        except _PROCESSING_ERRORS as error:
            st.error(f"Could not check the PDF: {error}")

elif task == "Recover missing pages":
    st.write(
        "Search the source video for missing pages and download an updated copy. "
        "Upload both files in the sidebar; the uploaded PDF is not changed."
    )
    pages = st.text_input(
        "Printed page numbers to search (optional)",
        placeholder="For example: 108-109",
        help="Leave blank to search for gaps detected in the PDF.",
    )
    st.info(
        "OCR may report false gaps. Review the PDF first, or enter the exact "
        "printed page numbers you want the video searched for."
    )
    confirmed = st.checkbox(
        "I reviewed the pages to search and want to add any matches found."
    )
    if st.button(
        "Search video and prepare PDF",
        type="primary",
        disabled=pdf_upload is None or video_upload is None or not confirmed,
        use_container_width=True,
    ):
        logs = StringIO()
        try:
            with tempfile.TemporaryDirectory(prefix="video-to-pdf-web-") as directory:
                pdf_path = _save_upload(pdf_upload, directory)
                video_path = _save_upload(video_upload, directory)
                with st.spinner("Searching the video for the requested pages..."):
                    with redirect_stdout(logs), redirect_stderr(logs):
                        added_count = add_missing_pages_from_video(
                            video_path,
                            pdf_path,
                            pages_selection=pages.strip() or None,
                            auto_confirm=True,
                        )
                pdf_data = pdf_path.read_bytes()
                output_name = Path(pdf_upload.name).name
            if added_count:
                _store_pdf(output_name, pdf_data, "Recovered")
                st.success(f"Added {added_count} page(s) to the PDF copy.")
                st.download_button(
                    "Download updated PDF",
                    data=pdf_data,
                    file_name=output_name,
                    mime="application/pdf",
                    type="primary",
                )
            else:
                st.info("No matching pages were added.")
        except _PROCESSING_ERRORS as error:
            st.error(f"Could not recover pages: {error}")
        _show_logs(logs)

elif task == "Split two-page spreads":
    st.write(
        "Turn each two-page spread in a PDF into separate left and right pages. "
        "Choose the PDF in the sidebar; the original upload remains unchanged."
    )
    if st.button(
        "Split into single pages",
        type="primary",
        disabled=pdf_upload is None,
        use_container_width=True,
    ):
        logs = StringIO()
        try:
            with tempfile.TemporaryDirectory(prefix="video-to-pdf-web-") as directory:
                pdf_path = _save_upload(pdf_upload, directory)
                with st.spinner("Splitting and checking the PDF..."):
                    with redirect_stdout(logs), redirect_stderr(logs):
                        output_path = split_pdf_spreads(pdf_path)
                pdf_data = output_path.read_bytes()
                output_name = output_path.name
            _store_pdf(output_name, pdf_data, "Created")
            st.success("Single-page PDF ready.")
            st.download_button(
                "Download single-page PDF",
                data=pdf_data,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
            )
        except _PROCESSING_ERRORS as error:
            st.error(f"Could not split the PDF: {error}")
        _show_logs(logs)

else:
    st.write(
        "Choose a PDF from the sidebar, remove selected pages, and download the edited copy. "
        "The uploaded original is not changed."
    )
    pages_to_delete = st.text_input(
        "PDF page numbers to delete",
        placeholder="For example: 2, 4-6",
        help="These are PDF page positions, not printed page numbers.",
    )
    confirmed = st.checkbox("I understand these pages will be removed from the copy.")
    if st.button(
        "Remove selected pages",
        type="primary",
        disabled=pdf_upload is None or not pages_to_delete.strip() or not confirmed,
        use_container_width=True,
    ):
        logs = StringIO()
        try:
            with tempfile.TemporaryDirectory(prefix="video-to-pdf-web-") as directory:
                pdf_path = _save_upload(pdf_upload, directory)
                with st.spinner("Removing pages and checking the PDF..."):
                    with redirect_stdout(logs), redirect_stderr(logs):
                        remaining_count = delete_pdf_pages(
                            pdf_path, pages_to_delete
                        )
                pdf_data = pdf_path.read_bytes()
                output_name = Path(pdf_upload.name).name
            _store_pdf(output_name, pdf_data, "Edited")
            st.success(f"Updated copy ready: {remaining_count} page(s) remain.")
            st.download_button(
                "Download edited PDF",
                data=pdf_data,
                file_name=output_name,
                mime="application/pdf",
                type="primary",
            )
        except _PROCESSING_ERRORS as error:
            st.error(f"Could not remove pages: {error}")
        _show_logs(logs)

_render_pdf_library(pdf_library_panel)
