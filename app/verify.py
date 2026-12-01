"""Citation verification: the core of ClauseWise.

The model proposes findings with a clause ID and a verbatim quote. We never trust
either. A finding is kept only if its quote really appears in the user's document.
"""
from __future__ import annotations

import re

from .schemas import (
    CATEGORIES,
    RISKS,
    Fact,
    Flag,
    RawBatch,
    VerificationStats,
)
from .segment import Clause

MIN_QUOTE_CHARS = 8


def tidy_label(label: str) -> str:
    """Models sometimes return field names like 'non_compete_duration'. Show plain words instead."""
    text = re.sub(r"[_\s]+", " ", (label or "").replace("-", " ")).strip()
    if text and text == text.lower():
        text = text[0].upper() + text[1:]
    return text or "Term"


def _char_pattern(c: str) -> str:
    if c in "'‘’":
        return "['‘’]"
    if c in '"“”':
        return '["“”]'
    if c in "-–—‐":
        return "[-–—‐]"
    return re.escape(c)


def _quote_regex(quote: str) -> re.Pattern[str] | None:
    words = quote.strip().strip("\"'“”‘’").split()
    if not words or sum(len(w) for w in words) < MIN_QUOTE_CHARS:
        return None
    pattern = r"\s+".join("".join(_char_pattern(c) for c in w) for w in words)
    return re.compile(pattern, re.IGNORECASE)


def normalize_clause_id(raw: str) -> str:
    raw = (raw or "").strip().upper().replace(" ", "")
    if raw.isdigit():
        return f"C{raw}"
    return raw


def locate_quote(
    quote: str, clauses: list[Clause], cited_id: str
) -> tuple[Clause, int, int, bool] | None:
    """Find `quote` in the document.

    Returns (clause, start, end, corrected) with document-level offsets, or None.
    Whitespace, letter case, curly quotes and dash styles are ignored; wording is not.
    """
    rx = _quote_regex(quote)
    if rx is None:
        return None

    cited = next((c for c in clauses if c.id == normalize_clause_id(cited_id)), None)
    if cited is not None:
        m = rx.search(cited.text)
        if m:
            return cited, cited.start + m.start(), cited.start + m.end(), False

    # Wrong clause cited. Accept only if exactly one clause contains the quote.
    hits = [(c, m) for c in clauses if (m := rx.search(c.text))]
    if len(hits) == 1:
        c, m = hits[0]
        return c, c.start + m.start(), c.start + m.end(), True
    return None


def verify_batch(
    raw: RawBatch, clauses: list[Clause]
) -> tuple[list[Flag], list[Fact], VerificationStats]:
    stats = VerificationStats(malformed=raw.rejected)
    flags: list[Flag] = []
    facts: list[Fact] = []
    seen_flags: set[tuple[str, int, int]] = set()
    seen_facts: set[tuple[str, str]] = set()

    for rf in raw.flags:
        stats.proposed += 1
        hit = locate_quote(rf.quote, clauses, rf.clause_id)
        if hit is None:
            stats.dropped += 1
            continue
        clause, qs, qe, corrected = hit
        key = (clause.id, qs, qe)
        if key in seen_flags:
            stats.proposed -= 1  # duplicate of an already-counted finding
            continue
        seen_flags.add(key)
        stats.corrected += corrected
        stats.verified += not corrected
        flags.append(
            Flag(
                clause_id=clause.id,
                category=rf.category.strip().lower() if rf.category.strip().lower() in CATEGORIES else "other",
                risk=rf.risk.strip().lower() if rf.risk.strip().lower() in RISKS else "medium",
                plain_english=rf.plain_english.strip(),
                why_it_matters=rf.why_it_matters.strip(),
                quote=clause.text[qs - clause.start : qe - clause.start],
                question_to_ask=rf.question_to_ask.strip(),
                clause_label=clause.label,
                quote_start=qs,
                quote_end=qe,
                corrected=corrected,
            )
        )

    for fact in raw.key_facts:
        stats.proposed += 1
        hit = locate_quote(fact.quote, clauses, fact.clause_id)
        if hit is None:
            stats.dropped += 1
            continue
        clause, qs, qe, corrected = hit
        label = tidy_label(fact.label)
        dedupe = (label.lower(), fact.value.strip().lower())
        if dedupe in seen_facts:
            stats.proposed -= 1
            continue
        seen_facts.add(dedupe)
        stats.corrected += corrected
        stats.verified += not corrected
        facts.append(
            Fact(
                label=label,
                value=fact.value.strip(),
                clause_id=clause.id,
                quote=clause.text[qs - clause.start : qe - clause.start],
                clause_label=clause.label,
                quote_start=qs,
                quote_end=qe,
                corrected=corrected,
            )
        )

    return flags, facts, _finish(stats)


def _finish(stats: VerificationStats) -> VerificationStats:
    stats.citation_rate = round(stats.verified / stats.proposed, 3) if stats.proposed else 0.0
    return stats


def merge_stats(parts: list[VerificationStats]) -> VerificationStats:
    total = VerificationStats(
        proposed=sum(p.proposed for p in parts),
        verified=sum(p.verified for p in parts),
        corrected=sum(p.corrected for p in parts),
        dropped=sum(p.dropped for p in parts),
        malformed=sum(p.malformed for p in parts),
    )
    return _finish(total)
