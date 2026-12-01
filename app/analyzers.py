"""Analyzers propose findings. They are never trusted: verify.py checks every quote.

GroqAnalyzer  - real LLM via the Groq API (JSON mode, temperature 0).
MockAnalyzer  - offline keyword rules, so the app and tests run without a key.
"""
from __future__ import annotations

import json
import re
import time
from typing import Protocol

from pydantic import ValidationError

from .schemas import CATEGORIES, Fact, Flag, RawBatch, RawFact, RawFlag
from .segment import Clause


class AnalyzerError(Exception):
    """The analysis service failed. Message is safe to show to the user."""


class Analyzer(Protocol):
    mode: str
    model: str
    tokens_used: int

    def analyze_batch(self, clauses: list[Clause]) -> RawBatch: ...

    def write_overview(self, contract_type: str, flags: list[Flag], facts: list[Fact]) -> str: ...


def format_clauses(clauses: list[Clause]) -> str:
    return "\n\n".join(f"[{c.id}] (Clause {c.label})\n{c.text}" for c in clauses)


# --------------------------------------------------------------------------- Groq

BATCH_SYSTEM = f"""You are a careful contract-review assistant who explains contracts to non-lawyers. You are NOT a lawyer and you never give legal advice.

You will receive numbered clauses from ONE contract. Each is tagged like [C7] (Clause 4.2).

Return ONLY a JSON object with these keys:
- "contract_type": a short label such as "Residential tenancy agreement", or "" if unclear.
- "key_facts": a list of objects {{"label","value","clause_id","quote"}} for the main concrete terms stated in these clauses (parties, amounts, dates, notice periods, duration, deposit). Include only facts that are explicitly stated.
- "flags": a list of objects {{"clause_id","category","risk","plain_english","why_it_matters","quote","question_to_ask"}} for clauses a non-lawyer should read carefully because they are costly, one-sided, restrictive or easy to miss.

Rules:
1. Use only the text provided. Never invent clauses, numbers or terms. If a clause is ordinary and fair, do not flag it.
2. "clause_id" must be one of the tags shown, for example "C7".
3. "quote" must be copied EXACTLY, character for character, from that clause: at most 200 characters, no ellipses, no rewording.
4. "category" must be one of: {", ".join(CATEGORIES)}.
5. "risk" must be "low", "medium" or "high". Use "high" only when the clause can cost the reader significant money, rights or freedom.
6. "plain_english": one or two sentences in simple language. "why_it_matters": one sentence on the practical consequence. "question_to_ask": one question the reader could put to the other party, or "".
7. If nothing qualifies, return empty lists. Output valid JSON only, with no commentary."""

OVERVIEW_SYSTEM = """You write short plain-English overviews of contract review findings for non-lawyers. You are NOT a lawyer and never give legal advice.

You receive a list of verified key facts and flagged clauses. Return ONLY JSON: {"overview": "..."}.
The overview is 3 to 5 sentences. Base it ONLY on the findings provided: do not add terms, numbers or conclusions that are not in them. Mention how many clauses are high risk, name the one or two most important things to check, and end by suggesting the reader ask the other party about them. Do not say the contract is "safe", "fair" or "unfair"."""


class GroqAnalyzer:
    mode = "groq"

    def __init__(self, api_key: str, model: str):
        from groq import Groq

        self.client = Groq(api_key=api_key)
        self.model = model
        self.tokens_used = 0

    def _chat_json(self, system: str, user: str) -> dict:
        from groq import APIConnectionError, APIStatusError, RateLimitError

        last: Exception | None = None
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                if resp.usage:
                    self.tokens_used += resp.usage.total_tokens or 0
                return json.loads(resp.choices[0].message.content or "{}")
            except json.JSONDecodeError as exc:
                last = exc  # retry: JSON mode occasionally returns a truncated object
            except RateLimitError as exc:
                last = exc
                time.sleep(2**attempt)
            except (APIConnectionError, APIStatusError) as exc:
                raise AnalyzerError(f"The AI service returned an error: {exc.__class__.__name__}.") from exc
        raise AnalyzerError("The AI service did not return a usable answer. Please try again.") from last

    def analyze_batch(self, clauses: list[Clause]) -> RawBatch:
        data = self._chat_json(BATCH_SYSTEM, format_clauses(clauses))
        return parse_batch(data)

    def write_overview(self, contract_type: str, flags: list[Flag], facts: list[Fact]) -> str:
        payload = {
            "contract_type": contract_type,
            "key_facts": [{"label": f.label, "value": f.value} for f in facts],
            "flagged_clauses": [
                {"clause": f.clause_label, "risk": f.risk, "category": f.category, "summary": f.plain_english}
                for f in flags
            ],
        }
        data = self._chat_json(OVERVIEW_SYSTEM, json.dumps(payload))
        overview = data.get("overview")
        return overview.strip() if isinstance(overview, str) else ""


def parse_batch(data: object) -> RawBatch:
    """Leniently parse model output: one malformed item must not discard the rest."""
    if not isinstance(data, dict):
        return RawBatch()
    flags: list[RawFlag] = []
    for item in data.get("flags") or []:
        try:
            flags.append(RawFlag.model_validate(item))
        except ValidationError:
            continue
    facts: list[RawFact] = []
    for item in data.get("key_facts") or []:
        try:
            facts.append(RawFact.model_validate(item))
        except ValidationError:
            continue
    ctype = data.get("contract_type")
    return RawBatch(contract_type=ctype if isinstance(ctype, str) else "", flags=flags, key_facts=facts)


# --------------------------------------------------------------------------- Mock

_RULES: list[tuple[str, str, str, re.Pattern[str], str, str, str]] = [
    # category, risk, label, pattern, plain English, why it matters, question
    (
        "renewal", "medium", "auto-renewal",
        re.compile(r"automatically\s+(?:renew|extend)|renews?\s+automatically", re.I),
        "The agreement renews by itself unless you act.",
        "You could be bound for another term if you miss the cancellation window.",
        "How and by when do I have to cancel to avoid renewal?",
    ),
    (
        "termination", "high", "one-sided termination",
        re.compile(r"(?:landlord|company|provider|lender|employer|client)\s+may\s+terminate[^.]*(?:at any time|without cause|short notice|\d+\s+days)", re.I),
        "The other side can end the agreement on short notice.",
        "You could lose your home, job or service quickly.",
        "Can the notice period be the same for both sides?",
    ),
    (
        "deposit", "high", "forfeited deposit",
        re.compile(r"(?:deposit|advance)[^.]*(?:forfeit|non-?refundable|retain)|(?:forfeit|retain)[^.]*(?:deposit|advance)", re.I),
        "Some or all of your deposit may not come back.",
        "You could lose money you paid upfront.",
        "Under what exact conditions is the deposit returned?",
    ),
    (
        "penalty", "high", "late-payment penalty",
        re.compile(r"(?:late|overdue)[^.\n]*(?:penalt|interest|surcharge|per day|per week)|penalt[^.\n]*late", re.I),
        "Paying late triggers an extra charge.",
        "Small delays can add up to a large amount.",
        "Is there a grace period before the penalty starts?",
    ),
    (
        "liability", "high", "indemnity / broad liability",
        re.compile(r"indemnif|hold\s+harmless|liable\s+for\s+all|all\s+(?:losses|damages|costs)", re.I),
        "You may have to cover the other side's losses or costs.",
        "Your financial exposure could be larger than the agreement price.",
        "Can my liability be capped at a fixed amount?",
    ),
    (
        "changes", "medium", "unilateral changes",
        re.compile(r"(?:may|can|reserves?\s+the\s+right\s+to)\s+(?:change|modify|increase|amend|vary)[^.]*(?:at any time|without|notice)", re.I),
        "The other side can change terms or price without your agreement.",
        "The deal you signed may not be the deal you end up with.",
        "Can changes require my written consent?",
    ),
    (
        "restriction", "medium", "restriction",
        re.compile(r"non-?compete|exclusive(?:ly)?|shall\s+not\s+(?:sublet|assign|work)|may\s+not\s+(?:sublet|assign)", re.I),
        "This limits what you are allowed to do.",
        "It may stop you from other work, subletting or switching providers.",
        "How long does this restriction last, and where does it apply?",
    ),
    (
        "disputes", "low", "dispute resolution",
        re.compile(r"governing\s+law|arbitration|jurisdiction\s+of", re.I),
        "This sets where and how disputes are handled.",
        "It affects the cost and location of any disagreement.",
        "Is the dispute process affordable and convenient for me?",
    ),
]


def _first_sentence(text: str, match: re.Match[str]) -> str:
    start = max(text.rfind(". ", 0, match.start()), text.rfind("\n", 0, match.start()))
    start = 0 if start == -1 else start + 1
    end_m = re.search(r"[.\n]", text[match.end():])
    end = match.end() + end_m.start() + (1 if end_m and end_m.group() == "." else 0) if end_m else len(text)
    return re.sub(r"\s+", " ", text[start:end]).strip()[:200]


class MockAnalyzer:
    """Keyword rules. Demonstrates the pipeline offline; it is not an AI model."""

    mode = "mock"
    model = "keyword-rules"
    tokens_used = 0

    def analyze_batch(self, clauses: list[Clause]) -> RawBatch:
        flags: list[RawFlag] = []
        facts: list[RawFact] = []
        for c in clauses:
            for category, risk, _name, rx, plain, why, ask in _RULES:
                m = rx.search(c.text)
                if m:
                    flags.append(
                        RawFlag(
                            clause_id=c.id, category=category, risk=risk, plain_english=plain,
                            why_it_matters=why, quote=_first_sentence(c.text, m), question_to_ask=ask,
                        )
                    )
            amount = re.search(r"(?:NGN|N|₦|\$|£|USD)\s?\d[\d,]*(?:\.\d+)?", c.text)
            if amount:
                context = c.text[max(0, amount.start() - 30): amount.end() + 30].strip()
                facts.append(
                    RawFact(label="Amount mentioned", value=amount.group(0), clause_id=c.id, quote=context)
                )
        return RawBatch(contract_type="", flags=flags, key_facts=facts[:6])

    def write_overview(self, contract_type: str, flags: list[Flag], facts: list[Fact]) -> str:
        high = sum(f.risk == "high" for f in flags)
        if not flags:
            return "Demo mode found nothing to flag with its simple keyword rules. That does not mean the contract is safe; read it fully."
        top = ", ".join(sorted({f.category for f in flags if f.risk == "high"})) or "the flagged clauses"
        return (
            f"Demo mode (keyword rules, not an AI model) flagged {len(flags)} clause(s), {high} of them high risk. "
            f"Pay most attention to: {top}. Ask the other party about each flagged clause before you sign."
        )
