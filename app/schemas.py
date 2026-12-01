"""Data models shared by the pipeline and the API."""
from __future__ import annotations

from pydantic import BaseModel, Field

CATEGORIES = [
    "payment",
    "termination",
    "renewal",
    "liability",
    "penalty",
    "deposit",
    "ip",
    "restriction",
    "confidentiality",
    "disputes",
    "changes",
    "privacy",
    "other",
]
RISKS = ("low", "medium", "high")

DISCLAIMER = (
    "ClauseWise explains contract wording in plain English to help you ask better "
    "questions. It is not legal advice and does not replace a qualified lawyer. "
    "Check every finding against the original text before relying on it."
)


class ClauseOut(BaseModel):
    id: str
    label: str
    text: str
    start: int
    end: int


# --- What the model (or mock) proposes. Nothing here is trusted yet. ---------


class RawFlag(BaseModel):
    clause_id: str
    category: str = "other"
    risk: str = "medium"
    plain_english: str
    why_it_matters: str = ""
    quote: str
    question_to_ask: str = ""


class RawFact(BaseModel):
    label: str
    value: str
    clause_id: str
    quote: str


class RawBatch(BaseModel):
    contract_type: str = ""
    flags: list[RawFlag] = Field(default_factory=list)
    key_facts: list[RawFact] = Field(default_factory=list)
    rejected: int = 0  # items in the model's answer that were unreadable and discarded


# --- What survives verification against the source text. ---------------------


class Flag(RawFlag):
    clause_label: str
    quote_start: int  # offsets into the full normalized document
    quote_end: int
    corrected: bool = False  # True if the quote was found in a different clause than cited


class Fact(RawFact):
    clause_label: str
    quote_start: int
    quote_end: int
    corrected: bool = False


class VerificationStats(BaseModel):
    proposed: int = 0
    verified: int = 0  # quote found in the cited clause
    corrected: int = 0  # quote found, but in a different clause; citation fixed
    dropped: int = 0  # quote not found in the document; finding discarded
    malformed: int = 0  # unreadable items in the model's answer, discarded before verification
    citation_rate: float = 0.0  # verified / proposed (strict)


class AnalysisResult(BaseModel):
    mode: str
    model: str
    contract_type: str
    overview: str
    key_facts: list[Fact]
    flags: list[Flag]
    clauses: list[ClauseOut]
    verification: VerificationStats
    warnings: list[str] = Field(default_factory=list)
    tokens_used: int
    elapsed_ms: int
    disclaimer: str = DISCLAIMER
