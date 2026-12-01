import io

import pytest
from fastapi.testclient import TestClient

from app.analyzers import AnalyzerError, MockAnalyzer, parse_batch
from app.core import analyze_document, make_batches
from app.main import app, get_analyzer
from app.schemas import RawBatch, RawFlag
from app.segment import segment

SAMPLE = open("sample/sample_tenancy.txt", encoding="utf-8").read()


@pytest.fixture()
def client():
    app.dependency_overrides[get_analyzer] = lambda: MockAnalyzer()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_pipeline_on_sample_has_perfect_citations_and_flags():
    r = analyze_document(SAMPLE, MockAnalyzer())
    assert r.flags and r.verification.dropped == 0 and r.verification.citation_rate == 1.0
    assert r.flags[0].risk == "high"  # sorted high first
    for f in r.flags:  # offsets really point at the quoted text in the document
        assert SAMPLE.replace("\r\n", "\n")[f.quote_start : f.quote_end] == f.quote


class LyingAnalyzer:
    """Simulates a model that hallucinates one finding."""

    mode, model, tokens_used = "fake", "fake", 0

    def analyze_batch(self, clauses):
        real = next(c for c in clauses if "indemnify" in c.text)
        return RawBatch(
            flags=[
                RawFlag(clause_id=real.id, quote="shall indemnify the Landlord against all losses", plain_english="real"),
                RawFlag(clause_id=real.id, quote="the Landlord must pay the Tenant a bonus", plain_english="made up"),
            ]
        )

    def write_overview(self, contract_type, flags, facts):
        return f"{len(flags)} finding(s)"


def test_hallucinated_finding_never_reaches_the_user():
    r = analyze_document(SAMPLE, LyingAnalyzer())
    assert [f.plain_english for f in r.flags] == ["real"]
    assert r.verification.proposed == 2 and r.verification.dropped == 1
    assert r.verification.citation_rate == 0.5


def test_batching_respects_budget():
    clauses = segment(SAMPLE)
    batches = make_batches(clauses, max_chars=500)
    assert len(batches) > 1
    assert [c.id for b in batches for c in b] == [c.id for c in clauses]


def test_parse_batch_is_lenient():
    out = parse_batch({"flags": [{"clause_id": "C1", "quote": "abc", "plain_english": "ok"}, {"bad": 1}], "key_facts": "nope"})
    assert len(out.flags) == 1 and out.key_facts == []
    assert parse_batch("garbage") == RawBatch()


def test_api_analyze_text(client):
    res = client.post("/api/analyze", data={"text": SAMPLE})
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "mock" and body["flags"] and "not legal advice" in body["disclaimer"].lower()


def test_api_analyze_txt_file(client):
    res = client.post("/api/analyze", files={"file": ("c.txt", SAMPLE.encode(), "text/plain")})
    assert res.status_code == 200 and res.json()["clauses"]


def test_api_analyze_docx_file(client):
    from docx import Document

    doc = Document()
    for para in SAMPLE.split("\n"):
        doc.add_paragraph(para)
    buf = io.BytesIO()
    doc.save(buf)
    res = client.post("/api/analyze", files={"file": ("c.docx", buf.getvalue(), "application/octet-stream")})
    assert res.status_code == 200 and res.json()["flags"]


def test_api_rejects_empty_short_and_bad_files(client):
    assert client.post("/api/analyze").status_code == 400
    assert client.post("/api/analyze", data={"text": "hello"}).status_code == 400
    assert client.post("/api/analyze", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400
    assert client.post("/api/analyze", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code == 400


def test_api_rejects_oversized_text(client):
    assert client.post("/api/analyze", data={"text": "word " * 30000}).status_code == 413


def test_api_reports_analyzer_failure_as_502():
    class Broken(MockAnalyzer):
        def analyze_batch(self, clauses):
            raise AnalyzerError("The AI service returned an error: RateLimitError.")

    app.dependency_overrides[get_analyzer] = lambda: Broken()
    try:
        res = TestClient(app).post("/api/analyze", data={"text": SAMPLE})
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 502 and "AI service" in res.json()["detail"]


def test_health_sample_and_index(client):
    assert client.get("/api/health").json()["mode"] == "mock"
    assert "TENANCY" in client.get("/api/sample").json()["text"]
    assert "ClauseWise" in client.get("/").text
