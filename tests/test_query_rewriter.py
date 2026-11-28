from datetime import date

from src.retrieval.query_rewriter import fiscal_calendar, rewrite_periods

# A hand-made slice of Apple's fiscal calendar, so tests don't need SEC data
CALENDAR = {
    (2026, "Q1"): date(2025, 12, 27),
    (2026, "Q2"): date(2026, 3, 28),
    (2026, "Q3"): date(2026, 6, 27),
    (2026, "FY"): date(2026, 9, 26),
    (2025, "FY"): date(2025, 9, 27),
}


def test_rewrites_a_fiscal_quarter_to_the_filing_wording():
    assert rewrite_periods("What was Apple's revenue in Q3 of fiscal 2026?", CALENDAR) == (
        "What was Apple's revenue for the three months ended June 27, 2026?"
    )


def test_rewrites_first_nine_months():
    assert rewrite_periods("What was Apple's revenue in the first nine months of fiscal 2026?", CALENDAR) == (
        "What was Apple's revenue for the nine months ended June 27, 2026?"
    )


def test_rewrites_first_half():
    assert rewrite_periods("What was Apple's revenue in the first half of fiscal 2026?", CALENDAR) == (
        "What was Apple's revenue for the six months ended March 28, 2026?"
    )


def test_q1_end_falls_in_the_previous_calendar_year():
    # Q1 of fiscal 2026 ends in DECEMBER 2025
    assert rewrite_periods("What were Apple's total assets at the end of Q1 of fiscal 2026?", CALENDAR) == (
        "What were Apple's total assets as of December 27, 2025?"
    )


def test_rewrites_fiscal_year_end_balance():
    assert rewrite_periods("What was Apple's cash at the end of fiscal 2025?", CALENDAR) == (
        "What was Apple's cash as of September 27, 2025?"
    )


def test_rewrites_full_fiscal_year():
    assert rewrite_periods("What was Apple's revenue in fiscal 2026?", CALENDAR) == (
        "What was Apple's revenue for the fiscal year ended September 26, 2026?"
    )


def test_specific_rule_wins_over_plain_fiscal_year():
    # The plain "in fiscal 2026" rule must not fire inside "in the first nine months of fiscal 2026",
    # which would wrongly turn a nine-month question into a full-year one.
    result = rewrite_periods("What was Apple's revenue in the first nine months of fiscal 2026?", CALENDAR)
    assert "fiscal year ended" not in result
    assert "nine months ended June 27, 2026" in result


def test_common_ways_of_writing_a_fiscal_quarter_all_map_to_the_same_period():
    expected = "revenue for the three months ended June 27, 2026?"
    for question in ["revenue in Q3 of fiscal 2026?", "revenue in Q3 FY26?", "revenue in Q3 FY2026?",
                     "revenue in the third quarter of fiscal year 2026?", "revenue during FY2026 Q3?"]:
        assert rewrite_periods(question, CALENDAR) == expected, question


def test_two_digit_fiscal_year():
    assert rewrite_periods("revenue in fiscal 26?", CALENDAR) == "revenue for the fiscal year ended September 26, 2026?"


def test_fourth_quarter_ends_on_the_fiscal_year_end():
    assert rewrite_periods("revenue in Q4 of fiscal 2026?", CALENDAR) == (
        "revenue for the three months ended September 26, 2026?"
    )


def test_calendar_year_and_non_question_mentions_are_not_rewritten():
    for text in ["in 2026 we grew", "The fiscal year 2026 results"]:
        assert rewrite_periods(text, CALENDAR) == text


def test_unknown_period_is_left_unchanged():
    question = "What was Apple's revenue in Q3 of fiscal 2031?"
    assert rewrite_periods(question, CALENDAR) == question


def test_question_without_a_period_is_left_unchanged():
    question = "What are Apple's main risk factors?"
    assert rewrite_periods(question, CALENDAR) == question


def test_fiscal_calendar_uses_the_latest_date_in_each_filing():
    # A Q3 10-Q reports this year's AND last year's figures, all tagged fy=2026, fp=Q3.
    # The period the filing is about ends on the LATER date.
    company_facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        {"end": "2025-06-28", "val": 1, "accn": "A", "fy": 2026, "fp": "Q3", "form": "10-Q"},
        {"end": "2026-06-27", "val": 2, "accn": "A", "fy": 2026, "fp": "Q3", "form": "10-Q"},
    ]}}}}}
    assert fiscal_calendar(company_facts) == {(2026, "Q3"): date(2026, 6, 27)}


def test_fiscal_calendar_ignores_non_periodic_forms():
    company_facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        {"end": "2026-06-27", "val": 1, "accn": "A", "fy": 2026, "fp": "Q3", "form": "8-K"},
    ]}}}}}
    assert fiscal_calendar(company_facts) == {}
