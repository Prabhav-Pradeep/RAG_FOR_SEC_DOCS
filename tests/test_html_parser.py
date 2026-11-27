from src.ingestion.html_parser import ITEM_HEADING, PART_HEADING, remove_repeated_boilerplate


# --- Section heading regexes ---

def test_item_heading_captures_number_and_letter():
    assert ITEM_HEADING.match("Item 1A. Risk Factors").group(1) == "1A"
    assert ITEM_HEADING.match("ITEM 7. MANAGEMENT'S DISCUSSION").group(1) == "7"


def test_item_heading_requires_start_of_text():
    # an in-text reference must not move the section bookmark
    assert ITEM_HEADING.match("See Item 7. for details") is None


def test_part_heading_reads_iv_as_four_not_one():
    assert PART_HEADING.match("PART IV").group(1) == "IV"
    assert PART_HEADING.match("PART II — OTHER INFORMATION").group(1) == "II"
    assert PART_HEADING.match("Part I").group(1) == "I"


def test_part_heading_needs_a_whole_numeral():
    assert PART_HEADING.match("Partial results") is None
    assert PART_HEADING.match("Part Iowa") is None


# --- Footer / header filter ---

def _text(content):
    return {"type": "text", "content": content, "metadata": {}}


def test_repeated_footer_removed_whatever_the_page_number():
    footers = [_text(f"Apple Inc. | Q3 2026 Form 10-Q | {page}") for page in range(1, 31)]
    body = [_text("Total net sales increased 16% compared to the same quarter last year.")]
    kept = remove_repeated_boilerplate(footers + body)
    assert kept == body


def test_text_repeated_fewer_than_threshold_is_kept():
    # e.g. "The information required by this Item will be included in the Proxy Statement" appears 4x in a 10-K
    blocks = [_text("The information required by this Item will be included in the 2026 Proxy Statement.")] * 4
    assert remove_repeated_boilerplate(blocks) == blocks


def test_long_repeated_text_is_kept():
    # only SHORT repeated blocks count as boilerplate; a long repeated paragraph should stay visible
    long_paragraph = _text("x" * 150)
    blocks = [long_paragraph] * 20
    assert remove_repeated_boilerplate(blocks) == blocks


def test_tables_are_never_removed():
    table = {"type": "table", "content": "Apple Inc. | Form 10-K | 1", "metadata": {}}
    blocks = [table] * 20
    assert remove_repeated_boilerplate(blocks) == blocks
