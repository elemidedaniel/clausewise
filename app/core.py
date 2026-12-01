"""Pipeline: segment -> batch -> propose (LLM) -> verify against source -> overview."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .analyzers import Analyzer
from .schemas import AnalysisResult, ClauseOut, Fact, Flag
from .segment import Clause, normalize, segment
from .verify import merge_stats, verify_batch

# Small batches: models read a few clauses carefully but skim a whole contract in one go.
MAX_BATCH_CHARS = 4_000
MAX_BATCH_CLAUSES = 3
MAX_WORKERS = 3
RISK_ORDER = {"high": 0, "medium": 1, "low": 2}


def make_batches(
    clauses: list[Clause], max_chars: int = MAX_BATCH_CHARS, max_clauses: int = MAX_BATCH_CLAUSES
) -> list[list[Clause]]:
    batches: list[list[Clause]] = []
    current: list[Clause] = []
    size = 0
    for c in clauses:
        cost = len(c.text) + 40
        if current and (size + cost > max_chars or len(current) >= max_clauses):
            batches.append(current)
            current, size = [], 0
        current.append(c)
        size += cost
    if current:
        batches.append(current)
    return batches


def analyze_document(text: str, analyzer: Analyzer) -> AnalysisResult:
    started = time.perf_counter()
    text = normalize(text)
    clauses = segment(text)
    if not clauses:
        raise ValueError("No text to analyze.")

    all_flags: list[Flag] = []
    all_facts: list[Fact] = []
    stats = []
    contract_type = ""

    batches = make_batches(clauses)
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(batches))) as pool:
        raws = list(pool.map(analyzer.analyze_batch, batches))  # results stay in document order

    for raw in raws:
        flags, facts, s = verify_batch(raw, clauses)
        all_flags += flags
        all_facts += facts
        stats.append(s)
        contract_type = contract_type or raw.contract_type

    # A clause can appear in only one batch, but guard against repeats across batches.
    seen: set[tuple[str, int, int]] = set()
    unique_flags: list[Flag] = []
    for f in all_flags:
        k = (f.clause_id, f.quote_start, f.quote_end)
        if k not in seen:
            seen.add(k)
            unique_flags.append(f)
    unique_flags.sort(key=lambda f: (RISK_ORDER[f.risk], f.quote_start))
    seen_facts: set[tuple[str, str]] = set()
    unique_facts: list[Fact] = []
    for f in sorted(all_facts, key=lambda f: f.quote_start):
        k = (f.label.lower(), f.value.lower())
        if k not in seen_facts:
            seen_facts.add(k)
            unique_facts.append(f)
    all_facts = unique_facts

    verification = merge_stats(stats)
    warnings: list[str] = []
    if verification.malformed:
        warnings.append(
            f"{verification.malformed} item(s) in the AI's answer were in an unreadable format and were ignored."
        )
    if not unique_flags and len(clauses) >= 6:
        warnings.append(
            "No clauses were flagged. For a full agreement that is unusual: the AI may have been too "
            "cautious, or its answer may not have been usable. Try again or switch model. "
            "It does not mean the agreement is safe."
        )

    elif len(clauses) >= 8 and len(unique_flags) / len(clauses) < 0.2:
        warnings.append(
            f"Only {len(unique_flags)} of {len(clauses)} clauses were flagged. The AI may have missed "
            "some, so read every clause yourself."
        )

    if unique_flags:
        overview = analyzer.write_overview(contract_type, unique_flags, all_facts)
    else:
        # Never let a model write "0 high-risk clauses": no findings is not evidence of safety.
        overview = "No clauses were flagged. That does not mean the agreement is safe; read it in full."

    return AnalysisResult(
        mode=analyzer.mode,
        model=analyzer.model,
        contract_type=contract_type,
        overview=overview,
        key_facts=all_facts,
        flags=unique_flags,
        clauses=[ClauseOut(id=c.id, label=c.label, text=c.text, start=c.start, end=c.end) for c in clauses],
        verification=verification,
        warnings=warnings,
        tokens_used=analyzer.tokens_used,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
