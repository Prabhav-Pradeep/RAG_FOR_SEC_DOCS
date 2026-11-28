from src.evaluation.build_benchmark import (
    answer_forms, build_paraphrased_questions, build_unanswerable_questions, find_gold_chunks,
    fiscal_period_phrase, period_phrase,
)


# --- period_phrase: XBRL dates -> the filing's wording ---

def test_period_phrase_three_nine_and_twelve_months():
    assert period_phrase("2026-03-29", "2026-06-27") == "the three months ended June 27, 2026"
    assert period_phrase("2025-09-28", "2026-06-27") == "the nine months ended June 27, 2026"
    assert period_phrase("2025-09-28", "2026-09-26") == "the fiscal year ended September 26, 2026"


def test_period_phrase_53_week_year():
    # Apple's 53-week years are 370 days; once misclassified because range(300, 370) excludes 370
    assert period_phrase("2022-09-25", "2023-09-30").startswith("the fiscal year ended")


def test_period_phrase_balance_sheet_date():
    assert period_phrase(None, "2026-09-26") == "September 26, 2026"


# --- fiscal_period_phrase: the same periods, the way a user says them ---

def test_fiscal_period_phrase_quarters_follow_apples_october_start():
    assert fiscal_period_phrase("2026-03-29", "2026-06-27") == "in Q3 of fiscal 2026"
    assert fiscal_period_phrase(None, "2025-12-27") == "at the end of Q1 of fiscal 2026"
    assert fiscal_period_phrase(None, "2025-09-27") == "at the end of fiscal 2025"


# --- answer_forms: how the filing writes an XBRL value ---

def test_answer_forms_millions_per_share_and_negative():
    assert answer_forms(94036000000, "USD") == ["94,036"]
    assert answer_forms(1.53, "USD/shares") == ["1.53"]
    assert answer_forms(-36000000, "USD") == ["36"]


# --- find_gold_chunks: whole numbers, right filing only ---

def _chunk(text, accession):
    return {"page_content": text, "metadata": {"accession": accession}}


def test_gold_chunk_must_be_from_one_of_the_question_filings():
    question = {"value": 94036000000, "unit": "USD", "accessions": ["A"]}
    chunks = [_chunk("Total net sales: 94,036", "A"), _chunk("Total net sales: 94,036", "B")]
    assert find_gold_chunks(question, chunks) == [0]


def test_gold_chunk_needs_a_whole_number_match():
    question = {"value": 94036000000, "unit": "USD", "accessions": ["A"]}
    chunks = [_chunk("194,036", "A"), _chunk("94,036.5", "A"), _chunk("$94,036;", "A")]
    assert find_gold_chunks(question, chunks) == [2]


# --- question sets ---

def test_unanswerable_questions_cover_three_categories():
    questions = build_unanswerable_questions()
    assert {q["category"] for q in questions} == {"wrong_company", "future_period", "old_period"}
    assert len(questions) == 48
    assert len({q["id"] for q in questions}) == 48


def test_paraphrased_questions_keep_the_answer_key():
    original = [{"id": "x", "metric": "total net sales", "start": "2026-03-29", "end": "2026-06-27",
                 "value": 94036000000, "unit": "USD", "accessions": ["A"], "question": "..."}]
    [q] = build_paraphrased_questions(original)
    assert q["question"] == "What was Apple's revenue in Q3 of fiscal 2026?"
    assert (q["value"], q["unit"], q["accessions"]) == (94036000000, "USD", ["A"])
