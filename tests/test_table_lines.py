from src.ingestion.html_parser import combine_headers, row_to_line, table_rows_to_text
from src.ingestion.chunking_engine import split_table_lines


# --- combine_headers: header rows -> one name per column ---

def test_combine_headers_joins_each_column_top_to_bottom():
    assert combine_headers([
        ["", "Three Months Ended", "Nine Months Ended"],
        ["", "June 27, 2026", "June 27, 2026"],
    ]) == ["", "Three Months Ended June 27, 2026", "Nine Months Ended June 27, 2026"]


def test_combine_headers_same_no_repeat():
    assert combine_headers([
        ["", "dear friend"],
        ["", "dear friend"],
    ]) == ["", "dear friend"]


def test_combine_headers_no_headers():
    assert combine_headers([]) == []


# --- row_to_line: one row -> one self-describing line ---

def test_row_to_line_ideal():
    row = ["Products", "$78,678", "", "$272,629"]
    names = ["", "Three Months Ended June 27, 2026", "Three Months Ended June 28, 2025", "Nine Months Ended June 27, 2026"]
    assert row_to_line(row, names, "Net sales:") == (
        "Net sales: Products: Three Months Ended June 27, 2026: $78,678; "
        "Nine Months Ended June 27, 2026: $272,629"
    )


def test_row_to_line_empty_skip():
    row = ["Products", "$78,678", "", "$272,629"]
    names = ["", "Three Months Ended June 27, 2026", "Three Months Ended June 28, 2025", "Nine Months Ended June 27, 2026"]
    assert "June 28, 2025" not in row_to_line(row, names, "Net sales:")


def test_row_to_line_no_col_names():
    row = ["Products", "$78,678", "", "$272,629"]
    assert row_to_line(row, []) == "Products: $78,678, $272,629"


def test_row_to_line_label_colon_not_doubled():
    assert row_to_line(["Gross margin percentage:", "36.5%"], ["", "June 27, 2026"]) == (
        "Gross margin percentage: June 27, 2026: 36.5%"
    )


# --- table_rows_to_text: whole table -> lines, with parent rows ---

# Shared test data: a cut-down version of Apple's real income statement (defined once, reused by every test)
INCOME_HEADER = [
    ["", "Three Months Ended", "Three Months Ended"],
    ["", "June 27, 2026", "June 28, 2025"],
]
INCOME_BODY = [
    ["Net sales:", "", ""],
    ["Products", "$78,678", "$66,613"],
    ["Services", "30,739", "27,423"],
    ["Total net sales", "109,417", "94,036"],
    ["Cost of sales:", "", ""],
    ["Products", "47,153", "43,620"],
    ["Total cost of sales", "54,647", "50,318"],
    ["Gross margin", "54,770", "43,718"],
]


def test_table_rows_to_text_same_label_under_different_parents_gives_different_lines():
    lines = table_rows_to_text(INCOME_HEADER, INCOME_BODY).split("\n")
    revenue_line = lines[0]   # Products under "Net sales:"
    cost_line = lines[3]      # Products under "Cost of sales:"
    assert revenue_line.startswith("Net sales: Products:")
    assert cost_line.startswith("Cost of sales: Products:")
    assert revenue_line != cost_line


def test_table_rows_to_text_total_row_ends_the_group():
    lines = table_rows_to_text(INCOME_HEADER, INCOME_BODY).split("\n")
    # "Gross margin" comes after "Total cost of sales", so it has no parent prefix
    assert lines[-1].startswith("Gross margin:")


def test_table_rows_to_text_parent_rows_produce_no_line():
    lines = table_rows_to_text(INCOME_HEADER, INCOME_BODY).split("\n")
    # 8 body rows, 2 of them parents ("Net sales:", "Cost of sales:") -> 6 lines
    assert len(lines) == 6


def test_table_rows_to_text_uses_first_row_as_header_when_no_header_rows():
    text = table_rows_to_text([], [
        ["Periods", "Total Number of Shares Purchased"],
        ["Open market purchases", "27,594"],
    ])
    assert text == "Open market purchases: Total Number of Shares Purchased: 27,594"


# --- split_table_lines: greedy packing, header on every piece ---
# Token counts with the BGE tokenizer: "HEADER" = 1, each 3-word line = 3, "ten" = 1

PACK_LINES = ["one two three", "four five six", "seven eight nine", "ten"]


def _lines_of(piece):
    return piece.split("\n")[1:]   # drop the header line


def test_split_table_lines_packs_until_the_next_line_would_overflow():
    pieces = split_table_lines("HEADER", PACK_LINES, max_tokens=8)
    # 1 + 3 + 3 = 7 fits; adding 3 more would be 10 > 8, so a new piece starts: 1 + 3 + 1 = 5
    assert pieces == [
        "HEADER\none two three\nfour five six",
        "HEADER\nseven eight nine\nten",
    ]


def test_split_table_lines_every_piece_starts_with_header():
    pieces = split_table_lines("HEADER", PACK_LINES, max_tokens=5)
    assert len(pieces) > 1
    assert all(piece.split("\n")[0] == "HEADER" for piece in pieces)


def test_split_table_lines_no_lines_gives_no_pieces():
    assert split_table_lines("HEADER", []) == []


def test_split_table_lines_oversized_line_gets_its_own_piece():
    pieces = split_table_lines("HEADER", ["a b c d e f g h i j k l"], max_tokens=5)
    assert pieces == ["HEADER\na b c d e f g h i j k l"]   # no empty header-only piece before it


def test_split_table_lines_loses_and_duplicates_nothing():
    for budget in [3, 5, 8, 100]:
        pieces = split_table_lines("HEADER", PACK_LINES, max_tokens=budget)
        rebuilt = [line for piece in pieces for line in _lines_of(piece)]
        assert rebuilt == PACK_LINES
