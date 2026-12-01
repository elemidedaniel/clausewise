from app.segment import MAX_CLAUSE_CHARS, normalize, segment

NUMBERED = """AGREEMENT

1. Term
The tenancy runs for twelve months from the start date given above.

2. Rent
The tenant pays rent monthly, in advance, on the first day of each month.

2.1 Late rent
Rent paid after the fifth day of the month attracts a late fee of five percent.

3. Notice
Either party may end the agreement by giving thirty days written notice.
"""


def test_numbered_clauses_are_split():
    clauses = segment(NUMBERED)
    labels = [c.label for c in clauses]
    assert "2" in labels and "2.1" in labels and "3" in labels
    assert [c.id for c in clauses] == [f"C{i}" for i in range(1, len(clauses) + 1)]


def test_offsets_always_match_source():
    text = NUMBERED.replace("\n", "\r\n")  # Windows line endings
    norm = normalize(text)
    for c in segment(text):
        assert c.text == norm[c.start : c.end]


def test_date_at_line_start_is_not_a_clause():
    text = (
        "1. Term\nThe agreement is signed by both parties and takes effect immediately.\n"
        "2. Dates\nThe tenancy starts on\n1 January 2027 and ends a year later, unless renewed.\n"
    )
    labels = [c.label for c in segment(text)]
    assert labels == ["1", "2"]


def test_falls_back_to_paragraphs_when_unnumbered():
    text = (
        "This is the first paragraph of a letter-style agreement between two parties.\n\n"
        "This is the second paragraph and it contains the payment terms for the work.\n"
    )
    clauses = segment(text)
    assert len(clauses) == 2
    assert clauses[0].label.startswith("¶")


def test_tiny_heading_is_merged_into_next_clause():
    text = (
        "1. Rent\n"
        "1.1 The tenant pays rent of one hundred thousand naira monthly in advance.\n"
        "2. Term\nThe tenancy lasts twelve months and renews only by written agreement.\n"
    )
    clauses = segment(text)
    assert clauses[0].text.startswith("1. Rent")
    assert "one hundred thousand" in clauses[0].text


def test_oversized_clause_is_split_and_offsets_hold():
    sentence = "The tenant shall keep the premises clean and in good order at all times. "
    text = "1. Duties\n" + sentence * 80 + "\n2. Term\nThe term is twelve months from the start date."
    norm = normalize(text)
    clauses = segment(text)
    assert all(len(c.text) <= MAX_CLAUSE_CHARS for c in clauses)
    assert any("(cont.)" in c.label for c in clauses)
    for c in clauses:
        assert c.text == norm[c.start : c.end]


def test_empty_input():
    assert segment("") == []
    assert segment("   \n\n  ") == []
