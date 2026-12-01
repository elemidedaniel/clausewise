"""Split contract text into clauses with stable IDs and exact source offsets.

Invariant (tested): for every clause, clause.text == normalize(text)[clause.start:clause.end].
That is what lets us verify quotes and highlight them in the original document.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CLAUSE_CHARS = 1800
MIN_CLAUSE_CHARS = 40

# Lines that start a numbered clause: "1. Rent", "2) Term", "3.1 Payment",
# "Article 4", "Section 5.2". A bare "1 January 2025" does NOT match.
_START_RE = re.compile(
    r"^[ \t]*(?:"
    r"(?:Article|Section|Clause)[ \t]+(?P<named>\d+(?:\.\d+)*)"
    r"|(?P<dotted>\d{1,2}(?:\.\d{1,2})+)"
    r"|(?P<simple>\d{1,2})[.)]"
    r")[ \t]+\S",
    re.IGNORECASE,
)
_PARAGRAPH_RE = re.compile(r"[^\n](?:[^\n]|\n(?!\s*\n))*")
_SENTENCE_END_RE = re.compile(r"[.;]\s")


@dataclass(frozen=True)
class Clause:
    id: str
    label: str
    text: str
    start: int
    end: int


def normalize(text: str) -> str:
    """Unify line endings and strip NULs. Offsets everywhere refer to this form."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _numbered_spans(text: str) -> list[tuple[int, int, str]] | None:
    starts: list[tuple[int, str]] = []
    pos = 0
    for line in text.split("\n"):
        m = _START_RE.match(line)
        if m:
            label = m.group("named") or m.group("dotted") or m.group("simple")
            starts.append((pos, label))
        pos += len(line) + 1
    if len(starts) < 2:
        return None
    spans: list[tuple[int, int, str]] = []
    if text[: starts[0][0]].strip():
        spans.append((0, starts[0][0], "Preamble"))
    for i, (s, label) in enumerate(starts):
        e = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        spans.append((s, e, label))
    return spans


def _paragraph_spans(text: str) -> list[tuple[int, int, str]]:
    return [
        (m.start(), m.end(), f"¶{i}")
        for i, m in enumerate(_PARAGRAPH_RE.finditer(text), start=1)
    ]


def _split_long(text: str, s: int, e: int) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    cur = s
    while e - cur > MAX_CLAUSE_CHARS:
        chunk = text[cur : cur + MAX_CLAUSE_CHARS]
        para = chunk.rfind("\n\n")
        if para >= MAX_CLAUSE_CHARS * 0.4:
            cut = para + 2
        else:
            ends = [m.end() for m in _SENTENCE_END_RE.finditer(chunk)]
            ends = [x for x in ends if x >= MAX_CLAUSE_CHARS * 0.4]
            cut = ends[-1] if ends else MAX_CLAUSE_CHARS
        pieces.append((cur, cur + cut))
        cur += cut
    pieces.append((cur, e))
    return pieces


def segment(text: str) -> list[Clause]:
    text = normalize(text)
    if not text.strip():
        return []

    spans = _numbered_spans(text) or _paragraph_spans(text)

    trimmed: list[tuple[int, int, str]] = []
    for s, e, label in spans:
        s, e = _trim(text, s, e)
        if e > s:
            trimmed.append((s, e, label))

    # Merge tiny fragments (usually bare headings) into the clause that follows.
    merged: list[tuple[int, int, str]] = []
    pending: tuple[int, int, str] | None = None
    for s, e, label in trimmed:
        if pending:
            s, label = pending[0], pending[2]
            pending = None
        if e - s < MIN_CLAUSE_CHARS:
            pending = (s, e, label)
            continue
        merged.append((s, e, label))
    if pending:
        if merged:
            ps, _, pl = merged[-1]
            merged[-1] = (ps, pending[1], pl)
        else:
            merged.append(pending)

    # Split oversized clauses so no single clause blows the model's context.
    final: list[tuple[int, int, str]] = []
    for s, e, label in merged:
        if e - s <= MAX_CLAUSE_CHARS:
            final.append((s, e, label))
            continue
        for i, (ps, pe) in enumerate(_split_long(text, s, e)):
            ps, pe = _trim(text, ps, pe)
            if pe > ps:
                final.append((ps, pe, label if i == 0 else f"{label} (cont.)"))

    return [
        Clause(id=f"C{i}", label=label, text=text[s:e], start=s, end=e)
        for i, (s, e, label) in enumerate(final, start=1)
    ]
