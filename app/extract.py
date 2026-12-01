"""Turn an uploaded file into plain text. Supports .txt, .md, .pdf, .docx."""
from __future__ import annotations

import io
from pathlib import Path


class ExtractionError(Exception):
    """Raised with a user-readable message when a file can't be read."""


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in (".txt", ".md", ""):
        return data.decode("utf-8", errors="replace")
    if ext == ".pdf":
        return _pdf(data)
    if ext == ".docx":
        return _docx(data)
    raise ExtractionError(
        f"Unsupported file type '{ext}'. Upload a PDF, DOCX or TXT file, or paste the text."
    )


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractionError("This PDF is password-protected. Remove the password and try again.")
        pages = [(page.extract_text() or "") for page in reader.pages]
    except ExtractionError:
        raise
    except (PyPdfError, ValueError, OSError) as exc:
        raise ExtractionError(f"Could not read this PDF ({exc.__class__.__name__}).") from exc

    text = "\n\n".join(pages).strip()
    if len(text) < 50:
        raise ExtractionError(
            "No text found in this PDF. It may be a scan or photo. "
            "OCR is not supported yet, so paste the text instead."
        )
    return text


def _docx(data: bytes) -> str:
    from docx import Document

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types on bad input
        raise ExtractionError("Could not read this DOCX file.") from exc

    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)
