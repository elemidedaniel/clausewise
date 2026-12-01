"""FastAPI app. Documents are processed in memory and never stored or logged."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .analyzers import Analyzer, AnalyzerError, GroqAnalyzer, MockAnalyzer, clean_role
from .core import analyze_document
from .extract import ExtractionError, extract_text
from .sample import SAMPLE_TEXT
from .schemas import AnalysisResult

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
# Lower this on a public deployment (e.g. MAX_DOC_CHARS=30000) to limit cost per request.
MAX_DOC_CHARS = int(os.getenv("MAX_DOC_CHARS", "120000"))
MIN_DOC_CHARS = 50

app = FastAPI(title="ClauseWise", version="0.1.0")


def get_analyzer() -> Analyzer:
    """A fresh analyzer per request, so token counts never leak between users."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key and os.getenv("CLAUSEWISE_MOCK", "0") != "1":
        return GroqAnalyzer(api_key=key, model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    return MockAnalyzer()


@app.get("/")
def index() -> FileResponse:
    # On Vercel, public/index.html is served from the CDN; this route serves it locally.
    return FileResponse(ROOT / "public" / "index.html")


@app.get("/api/health")
def health(analyzer: Analyzer = Depends(get_analyzer)) -> dict:
    return {"status": "ok", "mode": analyzer.mode, "model": analyzer.model}


@app.get("/api/sample")
def sample() -> dict:
    return {"text": SAMPLE_TEXT}


@app.post("/api/analyze", response_model=AnalysisResult)
def analyze(
    text: str | None = Form(None),
    file: UploadFile | None = File(None),
    role: str | None = Form(None),
    analyzer: Analyzer = Depends(get_analyzer),
) -> AnalysisResult:
    if file is not None and file.filename:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 5 MB.")
        try:
            doc_text = extract_text(file.filename, data)
        except ExtractionError as exc:
            raise HTTPException(400, str(exc)) from exc
    elif text:
        doc_text = text
    else:
        raise HTTPException(400, "Paste the contract text or upload a file.")

    if len(doc_text.strip()) < MIN_DOC_CHARS:
        raise HTTPException(400, "That is too short to be a contract. Paste or upload the full agreement.")
    if len(doc_text) > MAX_DOC_CHARS:
        raise HTTPException(413, f"Document is too long (limit {MAX_DOC_CHARS:,} characters).")

    analyzer.role = clean_role(role)
    try:
        return analyze_document(doc_text, analyzer)
    except AnalyzerError as exc:
        raise HTTPException(502, str(exc)) from exc
