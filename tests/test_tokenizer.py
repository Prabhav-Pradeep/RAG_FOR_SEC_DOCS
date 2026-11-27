from src.indexing.tokenizer import tokenize


# --- Numbers: commas between digits are deleted, decimals kept, so a number is ONE token ---

def test_number_with_dollar_and_commas_is_one_token():
    assert tokenize("Total net sales: $109,417; Services: 30,739") == [
        "total", "net", "sales", "109417", "services", "30739"
    ]


def test_number_with_decimal_and_percent_is_one_token():
    assert tokenize("Gross margin percentage 36.5%") == [
        "gross", "margin", "percentage", "36.5"
    ]


def test_plain_number_and_negative_in_parentheses():
    assert tokenize("around 2000 (2,124) to be precise") == ["around", "2000", "2124", "to", "be", "precise"]


def test_minus_sign_is_dropped():
    assert tokenize("at -55 degree celcius,") == ["at", "55", "degree", "celcius"]


def test_comma_not_between_digits_still_splits():
    # only the comma INSIDE a number is deleted; a normal comma separates words
    assert tokenize("sales,net") == ["sales", "net"]


# --- Words: every other symbol or whitespace splits ---

def test_symbols_inside_words_split():
    assert tokenize("Research and development (R&D) expense") == [
        "research", "and", "development", "r", "d", "expense"
    ]


def test_form_name_with_hyphen_splits():
    assert tokenize("Form 10-K") == ["form", "10", "k"]


def test_hyphenated_word_splits():
    assert tokenize("three-month subscription") == ["three", "month", "subscription"]


def test_possessive_s_becomes_its_own_token():
    assert tokenize("I bought iPhone's") == ["i", "bought", "iphone", "s"]


def test_newline_splits_tokens():
    # table pieces are lines joined by "\n"; split(" ") used to glue line edges together
    assert tokenize("to be precise \n After that") == ["to", "be", "precise", "after", "that"]


# --- The point of the whole step: a query and a chunk that SAY the same thing
#     must produce the same tokens, however each one is written ---

def test_query_and_chunk_number_give_same_token():
    assert tokenize("109,417") == tokenize("$109,417;") == tokenize("109417")


def test_curly_and_straight_apostrophes_give_same_tokens():
    # filings use the curly apostrophe (U+2019); users type the straight one
    assert tokenize("Apple’s") == tokenize("Apple's")


def test_real_table_line_matches_natural_question():
    chunk = "Net sales: Total net sales: Three Months Ended June 27, 2026: 109,417; Three Months Ended June 28, 2025: 94,036"
    question = "What were total net sales for the three months ended June 27, 2026? Was it $109,417?"
    for token in ["total", "net", "sales", "three", "months", "june", "27", "2026", "109417"]:
        assert token in tokenize(chunk)
        assert token in tokenize(question)
