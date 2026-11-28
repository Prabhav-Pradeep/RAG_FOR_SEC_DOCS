import re
import os
from collections import Counter
import pandas as pd
from io import StringIO
from unstructured.partition.html import partition_html
import logging
from src.ingestion.table_cleaning import RawTableMatcher, clean_table

# Boilerplate filter: a short text block whose text (ignoring digits) repeats
# this many times in one filing is a page header/footer, e.g. "Apple Inc. | Q3 2026 Form 10-Q | 6"
BOILERPLATE_MIN_REPEATS = 10
BOILERPLATE_MAX_LENGTH = 100

# Section headings. "ITEM 1A. RISK FACTORS" / "Item 1." -> captures "1A" / "1"
ITEM_HEADING = re.compile(r"^item\s+([0-9a-z]+)\.", re.IGNORECASE)
# "PART I", "PART II - OTHER INFORMATION", "PART IV" -> captures the numeral
# (iv is listed first so "IV" isn't matched as just "I")
PART_HEADING = re.compile(r"^part\s+(iv|i{1,3})\b", re.IGNORECASE)

# Table caption = the last CAPTION_PARTS text elements before a table, each cut to this many chars
CAPTION_PARTS = 2
CAPTION_MAX_CHARS_PER_PART = 200


def combine_headers(header_rows: list) -> list:
    """
    Turns the header rows into ONE name per column, by joining each column's
    header cells top to bottom (skip empty cells, and skip a cell equal to the one above it).

    [['', 'Three Months Ended', 'Nine Months Ended'],
     ['', 'June 27, 2026',      'June 27, 2026']]
        -> ['', 'Three Months Ended June 27, 2026', 'Nine Months Ended June 27, 2026']

    No header rows -> [].
    """
    if not header_rows:
        return []

    column_names = []
    for column in zip(*header_rows):   # column = that column's cells, top to bottom, e.g. ('', 'Three Months Ended', 'June 27, 2026')
        parts = []
        for cell in column:
            if cell and (not parts or cell != parts[-1]):
                parts.append(cell)
        column_names.append(" ".join(parts))
    return column_names


def row_to_line(row: list, column_names: list, parent: str = "") -> str:
    """
    One body row -> one self-describing line. Each value is tagged with its column name.
    row[0] is the row label; row[1:] are the values. Empty values are skipped.

    row          = ['Products', '$78,678', '', '$272,629']
    column_names = ['', 'Three Months Ended June 27, 2026', 'Three Months Ended June 28, 2025', 'Nine Months Ended June 27, 2026']
    parent       = 'Net sales:'
        -> 'Net sales: Products: Three Months Ended June 27, 2026: $78,678; Nine Months Ended June 27, 2026: $272,629'

    If column_names is empty (table had no header), just list the values:
        -> 'Products: $78,678, $272,629'
    """
    label = row[0].rstrip(":")
    if parent:
        label = f"{parent} {label}"

    values = []
    for j in range(1, len(row)):   # j = column index of each value (skipping the label column 0)
        value = row[j]
        if value=='':
            continue
        else:
            if len(column_names)!=0:
                values.append(f"{column_names[j]}: {value}")
            else:
                values.append(value)
    separator = "; " if column_names else ", "
    return f"{label}: " + separator.join(values)


NUMERIC_CELL = re.compile(r"[$(]*[\d,.]+\)?%?")   # $78,678  /  (1,234)  /  36.5%  /  2026


def table_rows_to_text(header_rows: list, body_rows: list) -> str:
    """
    Whole table -> text, one self-describing line per body row.

    A "parent" row has a label but no values (e.g. 'Net sales:'). It isn't written
    as its own line; instead its label is prefixed to the rows under it:
        ['Net sales:', '', '']          -> (remembered as parent)
        ['Products', '$78,678', ...]    -> 'Net sales: Products: Three Months Ended ...: $78,678; ...'
    """
    column_names = combine_headers(header_rows)

    # No header rows, but the first body row has no numeric values -> it IS the header
    # (pandas missed it), e.g. ['Periods', 'Total Number of Shares Purchased', ...]
    if not column_names and body_rows:
        first = body_rows[0]
        if not any(NUMERIC_CELL.fullmatch(cell) for cell in first[1:]):
            column_names = first
            body_rows = body_rows[1:]

    lines = []
    parent = ""
    for row in body_rows:
        if row[0] and all(v == '' for v in row[1:]):
            parent= row[0]
            continue
        else:
            lines.append(row_to_line(row, column_names, parent))
        if row[0].startswith("Total"):
            parent = ""

    return "\n".join(lines)


# ONE definition of "page header/footer", used both by the block filter and by the
# table-caption collector (they used to disagree, which let footers leak into captions).

def _boilerplate_key(text: str) -> str:
    return re.sub(r"\d", "", text).strip()


def find_boilerplate_keys(texts: list) -> set:
    """Digit-stripped forms of short texts that repeat BOILERPLATE_MIN_REPEATS+ times in a filing."""
    counts = Counter(_boilerplate_key(t) for t in texts if len(t) < BOILERPLATE_MAX_LENGTH)
    return {k for k, n in counts.items() if n >= BOILERPLATE_MIN_REPEATS}


def is_boilerplate(text: str, boilerplate_keys: set) -> bool:
    return len(text) < BOILERPLATE_MAX_LENGTH and _boilerplate_key(text) in boilerplate_keys


def remove_repeated_boilerplate(blocks: list) -> list:
    """Drops short text blocks that repeat across a filing once digits are ignored."""
    keys = find_boilerplate_keys([b["content"] for b in blocks if b["type"] == "text"])

    kept = []
    for b in blocks:
        if not (b["type"] == "text" and is_boilerplate(b["content"], keys)):
            kept.append(b)

    print(f"Removed {len(blocks) - len(kept)} boilerplate blocks (page headers/footers)")
    return kept

def parse_sec_html(filepath: str, doc_metadata: dict) -> list:
    """
    Parses HTML and attaches both document-level (Ticker/Year) 
    and chunk-level (Item 1A) metadata to every block.
    """
    print(f"Parsing: {filepath}...")
    elements = partition_html(filename=filepath)
    # Page headers/footers of THIS filing, known up front so captions can skip them too
    boilerplate_keys = find_boilerplate_keys([str(e).strip() for e in elements if e.category != "Table"])
    with open(filepath, encoding="utf-8") as f:
        table_matcher = RawTableMatcher(f.read())

    parsed_blocks = []
    # Two running bookmarks: item numbers restart in each Part
    # (10-Q Part I Item 2 = MD&A, Part II Item 2 = share buybacks)
    current_part = None
    current_item = None

    item_pattern = ITEM_HEADING
    part_pattern = PART_HEADING

    # Table captions: SEC tables are preceded by a title + units/description, e.g.
    #   'CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited)'
    #   '(In millions, except number of shares ...)'
    recent_texts = []        # the last few text elements since the previous table
    last_caption = ""        # caption of the previous table
    prev_was_table = False   # a table directly after a table is a continuation (same caption)

    for element in elements:
        category = element.category
        clean_text = str(element).strip()

        # 0. Work out this table's caption (or remember text that might become one)
        if category == "Table":
            table_caption = last_caption if prev_was_table else " ".join(recent_texts)
            last_caption = table_caption
            prev_was_table = True
            recent_texts = []
        elif category != "Image" and clean_text and not is_boilerplate(clean_text, boilerplate_keys):
            recent_texts = (recent_texts + [clean_text[:CAPTION_MAX_CHARS_PER_PART]])[-CAPTION_PARTS:]
            prev_was_table = False

        # 1. Update our bookmarks if we hit a new Part or Item heading
        if category in ["Title", "NarrativeText", "UncategorizedText"] and len(clean_text) < 150:
            part_match = part_pattern.match(clean_text)
            item_match = item_pattern.match(clean_text)
            if part_match:
                current_part = part_match.group(1).upper()
                current_item = None  # new Part: the old Item no longer applies
            elif item_match:
                current_item = item_match.group(1).upper()

        if current_part and current_item:
            current_item_section = f"Part {current_part}, Item {current_item}"
        elif current_item:
            current_item_section = f"Item {current_item}"
        elif current_part:
            current_item_section = f"Part {current_part}"
        else:
            current_item_section = "Unknown"

        # 2. Build the combined metadata dictionary for this specific block
        block_metadata = {
            "ticker": doc_metadata.get("ticker"),
            "period": doc_metadata.get("period"),
            "form": doc_metadata.get("form"),
            "accession": doc_metadata.get("accession"),
            "section": current_item_section  # Dynamically assigned!
        }
        
        # 3. Handle Text
        if category in ["Title", "NarrativeText", "ListItem", "Text"] and len(clean_text) > 20:
            parsed_blocks.append({
                "type": "text",
                "content": clean_text,
                "metadata": block_metadata
            })
                
        # 4. Handle Tables
        elif category == "Table":
            # Preferred path: rebuild the table from the ORIGINAL html (keeps colspan alignment)
            raw_table = table_matcher.match(clean_text)
            cleaned = clean_table(raw_table) if raw_table else None
            if cleaned:
                header_rows, body_rows = cleaned
                parsed_blocks.append({
                    "type": "table",
                    "content": table_rows_to_text(header_rows, body_rows),
                    "caption": table_caption,
                    "metadata": block_metadata
                })
                continue

            # Fallback: unstructured's simplified html (misaligned columns, but better than nothing)
            table_html = element.metadata.text_as_html
            if table_html:
                try:
                    dfs = pd.read_html(StringIO(table_html))
                    if dfs:
                        df = dfs[0]
                        df.dropna(how="all", axis=0, inplace=True)
                        df.dropna(how="all", axis=1, inplace=True)
                        markdown_table = df.to_markdown(index=False)
                        
                        parsed_blocks.append({
                            "type": "table",
                            "content": markdown_table,
                            "caption": table_caption,
                            "metadata": block_metadata # The table gets tagged with the section too!
                        })
                except Exception as e:
                    logging.warning(f"Dropped a table in {filepath}: {e}")
                    continue

    if table_matcher.unmatched:
        logging.warning(f"{table_matcher.unmatched} table(s) in {filepath} had no raw-HTML match; used fallback")

    # Second pass: needs the whole filing to count repeats, so it can't run inside the loop
    return remove_repeated_boilerplate(parsed_blocks)
if __name__ == "__main__":
    test_file = "data/raw_filings/0000320193_000032019325000079_aapl-20250927.htm" 
    dummy_metadata = {
        "ticker": "AAPL",
        "period": "2025-09-27",
        "form": "10-K"
    }
    if os.path.exists(test_file):
        blocks = parse_sec_html(test_file,dummy_metadata)
        
        for i, block in enumerate(blocks[:5]):
                print(f"\n--- Block {i} ({block['type'].upper()}) ---")
                print(f"Metadata: {block['metadata']}")
                print(f"Content: {block['content'][:150]}...")
    else:
        print(f"File not found: {test_file}. Update the test_file variable!")