"""
extract.py — Multi-format document text extraction
=====================================================
Supports PDF, DOCX, and TXT file uploads for the Fake Paper Detector.

Extraction strategy:
  PDF  → pdfplumber first (best layout/whitespace handling),
         falls back to PyPDF2 if pdfplumber fails on a given file.
  DOCX → python-docx, reads all paragraphs + table cells.
  TXT  → standard decode, tries utf-8 then latin-1.

Every function returns (text: str | None, error: str | None).
Exactly one of the two is ever set.
"""

import io

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_EXTRACTED_CHARS = 20  # below this, we treat extraction as "failed"


def allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


# ─────────────────────────────────────────────────────────────────
# PDF
# ─────────────────────────────────────────────────────────────────
def _extract_pdf_pdfplumber(file_bytes: bytes):
    import pdfplumber

    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        if pdf.pages and pdf.pages[0].extract_text() is None and len(pdf.pages) == 1:
            pass  # handled by the overall empty-text check below
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)
    return "\n\n".join(text_parts).strip()


def _extract_pdf_pypdf2(file_bytes: bytes):
    import PyPDF2

    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("ENCRYPTED")
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            text_parts.append(page_text)
    return "\n\n".join(text_parts).strip()


def extract_pdf(file_bytes: bytes):
    # Quick encryption check via PyPDF2 first, since pdfplumber raises a
    # less friendly error on encrypted files.
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
                if reader.is_encrypted:
                    return None, "This PDF is password-protected. Please upload an unlocked file."
            except Exception:
                return None, "This PDF is password-protected. Please upload an unlocked file."
    except Exception:
        pass  # fall through to extraction attempts below

    text, err = None, None

    try:
        text = _extract_pdf_pdfplumber(file_bytes)
    except Exception:
        text = None

    if not text or len(text) < MIN_EXTRACTED_CHARS:
        try:
            text = _extract_pdf_pypdf2(file_bytes)
        except ValueError:
            return None, "This PDF is password-protected. Please upload an unlocked file."
        except Exception as e:
            return None, f"Couldn't read this PDF — the file may be corrupted ({type(e).__name__})."

    if not text or len(text.strip()) < MIN_EXTRACTED_CHARS:
        return None, (
            "No readable text found in this PDF. It may be a scanned image "
            "without a text layer — try a text-based PDF or paste the text directly."
        )

    return text, None


# ─────────────────────────────────────────────────────────────────
# DOCX
# ─────────────────────────────────────────────────────────────────
def extract_docx(file_bytes: bytes):
    try:
        import docx
    except ImportError:
        return None, "Server is missing the python-docx library."

    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except Exception:
        return None, "Couldn't open this Word document — it may be corrupted or in an unsupported format (.doc instead of .docx)."

    parts = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    text = "\n".join(parts).strip()
    if len(text) < MIN_EXTRACTED_CHARS:
        return None, "This Word document doesn't contain enough readable text to analyse."

    return text, None


# ─────────────────────────────────────────────────────────────────
# TXT
# ─────────────────────────────────────────────────────────────────
def extract_txt(file_bytes: bytes):
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = file_bytes.decode(encoding).strip()
            if len(text) < MIN_EXTRACTED_CHARS:
                return None, "This text file doesn't contain enough content to analyse."
            return text, None
        except (UnicodeDecodeError, AttributeError):
            continue
    return None, "Couldn't read this text file's encoding. Please save it as UTF-8 and try again."


# ─────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────
def extract_text_from_file(filename: str, file_bytes: bytes):
    """
    Main entry point. Returns (text, error).
    Caller is responsible for filename/size validation before calling this.
    """
    ext = get_extension(filename)

    if not file_bytes:
        return None, "The uploaded file is empty."

    if ext == "pdf":
        return extract_pdf(file_bytes)
    elif ext == "docx":
        return extract_docx(file_bytes)
    elif ext == "txt":
        return extract_txt(file_bytes)
    else:
        return None, f"Unsupported file type '.{ext}'. Please upload a PDF, DOCX, or TXT file."
