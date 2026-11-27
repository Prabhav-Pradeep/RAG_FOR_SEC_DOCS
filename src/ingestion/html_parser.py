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


def table_rows_to_text(header_rows: list, body_rows: list) -> str:
    # TEMPORARY placeholder, step C replaces this: one " | "-separated line per row
    return "\n".join(" | ".join(row) for row in header_rows + body_rows)


def remove_repeated_boilerplate(blocks: list) -> list:
    """Drops short text blocks that repeat across a filing once digits are ignored."""
    def key(block):
        return re.sub(r"\d", "", block["content"]).strip()

    counts = Counter(key(b) for b in blocks if b["type"] == "text")

    kept = []
    for b in blocks:
        is_boilerplate = (
            b["type"] == "text"
            and len(b["content"]) < BOILERPLATE_MAX_LENGTH
            and counts[key(b)] >= BOILERPLATE_MIN_REPEATS
        )
        if not is_boilerplate:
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
    with open(filepath, encoding="utf-8") as f:
        table_matcher = RawTableMatcher(f.read())

    parsed_blocks = []
    # Two running bookmarks: item numbers restart in each Part
    # (10-Q Part I Item 2 = MD&A, Part II Item 2 = share buybacks)
    current_part = None
    current_item = None

    # Regex to catch headers like "ITEM 1A. RISK FACTORS" or "Item 1."
    item_pattern = re.compile(r"^item\s+([0-9a-z]+)\.", re.IGNORECASE)
    # Regex to catch "PART I", "PART II - OTHER INFORMATION", "PART IV"
    # (iv is listed first so "IV" isn't matched as just "I")
    part_pattern = re.compile(r"^part\s+(iv|i{1,3})\b", re.IGNORECASE)

    for element in elements:
        category = element.category
        clean_text = str(element).strip()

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