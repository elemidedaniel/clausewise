from app.schemas import RawBatch, RawFact, RawFlag
from app.segment import segment
from app.verify import locate_quote, normalize_clause_id, verify_batch

TEXT = (
    "1. Term\nThe tenancy runs for twelve months and renews automatically unless the Tenant gives notice.\n"
    "2. Deposit\nThe deposit of N300,000 is non-refundable if the Tenant leaves early.\n"
    "3. Notice\nThe Landlord’s notice period is seven (7) days—no more.\n"
)
CLAUSES = segment(TEXT)
C = {c.label: c for c in CLAUSES}


def flag(clause_id, quote, **kw):
    return RawFlag(clause_id=clause_id, quote=quote, plain_english="x", **kw)


def test_exact_quote_verifies_with_correct_offsets():
    q = "renews automatically unless the Tenant gives notice"
    hit = locate_quote(q, CLAUSES, C["1"].id)
    assert hit and not hit[3]
    _, s, e, _ = hit
    assert TEXT[s:e] == q


def test_whitespace_case_and_curly_quote_tolerance():
    assert locate_quote("the landlord's NOTICE period is seven (7) days-no more", CLAUSES, C["3"].id)
    assert locate_quote("renews   automatically\nunless the tenant", CLAUSES, C["1"].id)


def test_fabricated_quote_is_dropped():
    raw = RawBatch(flags=[flag(C["2"].id, "the deposit is always fully refundable within 14 days")])
    flags, _, stats = verify_batch(raw, CLAUSES)
    assert flags == [] and stats.dropped == 1 and stats.citation_rate == 0.0


def test_reworded_quote_is_dropped():
    raw = RawBatch(flags=[flag(C["2"].id, "deposit cannot be returned if tenant departs early")])
    assert verify_batch(raw, CLAUSES)[0] == []


def test_misattributed_quote_is_corrected_not_trusted():
    raw = RawBatch(flags=[flag(C["1"].id, "non-refundable if the Tenant leaves early")])
    flags, _, stats = verify_batch(raw, CLAUSES)
    assert len(flags) == 1
    assert flags[0].clause_id == C["2"].id and flags[0].corrected
    assert stats.corrected == 1 and stats.verified == 0 and stats.citation_rate == 0.0


def test_too_short_quote_rejected():
    assert locate_quote("days", CLAUSES, C["3"].id) is None


def test_unknown_clause_id_falls_back_to_search():
    hit = locate_quote("seven (7) days", CLAUSES, "C99")
    assert hit and hit[3]


def test_duplicate_findings_collapsed():
    q = "non-refundable if the Tenant leaves early"
    raw = RawBatch(flags=[flag(C["2"].id, q), flag(C["2"].id, q)])
    flags, _, stats = verify_batch(raw, CLAUSES)
    assert len(flags) == 1 and stats.proposed == 1


def test_invalid_category_and_risk_are_normalised():
    raw = RawBatch(flags=[flag(C["2"].id, "non-refundable if the Tenant leaves early", category="vibes", risk="SCARY")])
    f = verify_batch(raw, CLAUSES)[0][0]
    assert f.category == "other" and f.risk == "medium"


def test_facts_are_verified_too():
    good = RawFact(label="Deposit", value="N300,000", clause_id=C["2"].id, quote="deposit of N300,000")
    bad = RawFact(label="Rent", value="N5,000,000", clause_id=C["2"].id, quote="rent of N5,000,000 yearly")
    _, facts, stats = verify_batch(RawBatch(key_facts=[good, bad]), CLAUSES)
    assert [f.label for f in facts] == ["Deposit"]
    assert stats.dropped == 1


def test_normalize_clause_id():
    assert normalize_clause_id(" c7 ") == "C7"
    assert normalize_clause_id("7") == "C7"


def test_snake_case_fact_labels_are_shown_as_plain_words():
    from app.verify import tidy_label

    assert tidy_label("non_compete_duration") == "Non compete duration"
    assert tidy_label("termination_right_client") == "Termination right client"
    assert tidy_label("Total fee") == "Total fee"
    assert tidy_label("Start Date") == "Start Date"
    assert tidy_label("  ") == "Term"


def test_fact_label_is_tidied_in_output():
    fact = RawFact(label="liability_limit", value="unlimited", clause_id=C["2"].id, quote="deposit of N300,000")
    _, facts, _ = verify_batch(RawBatch(key_facts=[fact]), CLAUSES)
    assert facts[0].label == "Liability limit"
