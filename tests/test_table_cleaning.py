from src.ingestion.table_cleaning import RawTableMatcher, clean_table, number_key

# A small table built the way SEC filings build them:
#  - "$" sits in its own cell; rows without "$" span that cell with colspan
#  - header labels span several columns
SEC_STYLE_TABLE = """
<table>
  <tr><td></td><td colspan="4">Three Months Ended</td></tr>
  <tr><td></td><td colspan="2">June 27, 2026</td><td colspan="2">June 28, 2025</td></tr>
  <tr><td colspan="5">Net sales:</td></tr>
  <tr><td>Products</td><td>$</td><td>78,678</td><td>$</td><td>66,613</td></tr>
  <tr><td>Services</td><td colspan="2">30,739</td><td colspan="2">27,423</td></tr>
  <tr><td>Change</td><td colspan="2">(6</td><td>)%</td><td>3%</td></tr>
</table>
"""


# --- clean_table ---

def test_clean_table_aligns_colspan_columns():
    header, body = clean_table(SEC_STYLE_TABLE)
    assert header == [
        ["", "Three Months Ended", "Three Months Ended"],
        ["", "June 27, 2026", "June 28, 2025"],
    ]
    assert body[1] == ["Products", "$78,678", "$66,613"]
    assert body[2] == ["Services", "30,739", "27,423"]


def test_clean_table_keeps_numbers_as_text_with_commas():
    _, body = clean_table(SEC_STYLE_TABLE)
    assert "30,739" in body[2]          # not 30739 or 30739.0


def test_clean_table_full_width_label_kept_once():
    _, body = clean_table(SEC_STYLE_TABLE)
    assert body[0] == ["Net sales:", "", ""]


def test_clean_table_glues_closing_symbols_onto_number():
    _, body = clean_table(SEC_STYLE_TABLE)
    assert body[3][1] == "(6)%"


def test_clean_table_unreadable_html_returns_none():
    assert clean_table("<p>not a table</p>") is None


# --- matching unstructured tables to raw tables ---

def test_number_key_ignores_layout_and_commas():
    assert number_key("Products $ 78,678 $ 66,613") == ["78678", "66613"]


def test_matcher_pairs_tables_in_order_by_their_numbers():
    raw = "<table><tr><td>1,000</td></tr></table><table><tr><td>2,000</td></tr></table>"
    matcher = RawTableMatcher(raw)
    assert "2,000" in matcher.match("Total 2,000")
    assert matcher.unmatched == 0


def test_matcher_searches_forward_only():
    # once table 2 is matched, table 1 can't be matched again (the order is fixed)
    raw = "<table><tr><td>1,000</td></tr></table><table><tr><td>2,000</td></tr></table>"
    matcher = RawTableMatcher(raw)
    matcher.match("2,000")
    assert matcher.match("1,000") is None
    assert matcher.unmatched == 1


def test_matcher_refuses_tables_without_numbers():
    raw = "<table><tr><td>Name</td></tr></table>"
    matcher = RawTableMatcher(raw)
    assert matcher.match("Name") is None
    assert matcher.unmatched == 1
