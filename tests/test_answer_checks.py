from src.evaluation.answer_checks import amount_matches, extract_amounts, final_amount_matches, is_refusal

REAL_ANSWER = ("According to the provided context, Apple's total net sales for the three months ended "
               "June 27, 2026, were $109,417 million [Chunk 365 | Part I, Item 2].")


def test_citation_and_date_numbers_are_not_amounts():
    assert extract_amounts(REAL_ANSWER) == [(109417.0, 1e6)]


def test_real_answer_is_graded_correct():
    assert amount_matches(REAL_ANSWER, 109417000000, "USD")


def test_billions_with_rounding_is_correct():
    assert amount_matches("Revenue was about $109.4 billion.", 109417000000, "USD")


def test_bare_figure_from_a_millions_table_is_correct():
    assert amount_matches("Total net sales: 109,417 [Chunk 1]", 109417000000, "USD")


def test_wrong_period_figure_is_wrong():
    # last year's quarter, a classic retrieval mix-up
    assert not amount_matches("Net sales were $94,036 million.", 109417000000, "USD")


def test_fiscal_year_words_are_not_amounts():
    assert extract_amounts("In fiscal 2026 and Q3 FY26 there was no figure.") == []


def test_per_share_amounts_must_match_to_the_cent():
    assert amount_matches("Diluted EPS was $8.98.", 8.98, "USD/shares")
    assert not amount_matches("Diluted EPS was $8.89.", 8.98, "USD/shares")


def test_strict_grading_uses_the_final_amount():
    # the real case: right figure first, then a wrong calculation as the conclusion
    answer = ("Apple's cost of sales for fiscal 2025 is $220,960 million. "
              "Cost of revenue is $416,161 - $220,960 = $195,201 million.")
    assert amount_matches(answer, 220960000000, "USD")            # lenient: any amount
    assert not final_amount_matches(answer, 220960000000, "USD")  # strict: the conclusion


def test_strict_grading_accepts_a_correct_conclusion():
    assert final_amount_matches(REAL_ANSWER, 109417000000, "USD")


def test_section_numbers_are_not_amounts():
    assert extract_amounts("According to [Chunk 7], Part I, Item 2 shows $6,478.") == [(6478.0, None)]


def test_refusal_detection():
    assert is_refusal("I cannot answer this question based on the provided SEC context.")
    assert not is_refusal(REAL_ANSWER)
