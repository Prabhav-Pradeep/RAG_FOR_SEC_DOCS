"""
Rebuilds SEC tables from the ORIGINAL filing HTML.

Why: unstructured's simplified table HTML (element.metadata.text_as_html) drops
`colspan`, so cells shift and numbers end up under the wrong column. The raw HTML
keeps colspan, and pandas expands it by copying a spanning cell into every column
it covers. So we:
  A. match each unstructured Table element to its raw <table> (same numbers, same order)
  B. read the raw table with pandas and clean it into header rows + body rows
"""
import re
import html
import logging
from io import StringIO

import pandas as pd

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")   # 78,678  /  2026  /  1.53
RAW_TABLE = re.compile(r"<table.*?</table>", re.S | re.I)
HTML_TAG = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# A. Matching
# ---------------------------------------------------------------------------
def number_key(text: str) -> list:
    """Every number in the text, in order, commas removed. Survives the colspan loss."""
    return [n.replace(",", "") for n in NUMBER.findall(text)]


class RawTableMatcher:
    """
    Pairs unstructured Table elements with raw <table> tags.
    Tables appear in the same order in both, so we search forward from the last match.
    (A filing has more raw tables than Table elements: layout tables like
    check boxes and signatures are treated as text by unstructured.)
    """

    def __init__(self, raw_html: str):
        self.raw_tables = []
        for table_html in RAW_TABLE.findall(raw_html):
            text = html.unescape(HTML_TAG.sub(" ", table_html))
            self.raw_tables.append((number_key(text), table_html))
        self.position = 0
        self.unmatched = 0

    def match(self, element_text: str):
        """Returns the raw table HTML, or None if no raw table has the same numbers."""
        key = number_key(element_text)
        if not key:
            # No numbers (e.g. an empty or text-only table): too ambiguous to match safely
            self.unmatched += 1
            return None
        for j in range(self.position, len(self.raw_tables)):
            raw_key, table_html = self.raw_tables[j]
            if raw_key == key:
                self.position = j + 1
                return table_html
        self.unmatched += 1
        return None


# ---------------------------------------------------------------------------
# B. Cleaning
# ---------------------------------------------------------------------------
def _clean_cell(value) -> str:
    return " ".join(str(value).replace("\xa0", " ").split())


def _merge_symbols(row: list) -> list:
    """
    SEC tables put "$" and the closing ")" of negatives (or "%") in their own cells.
    Glue them onto the number: ["$", "78,678"] -> ["", "$78,678"], ["(1,234", ")"] -> ["(1,234)", ""]
    A number spanning several columns appears as a run of copies ("22", "22", "%"),
    so the symbol is added to EVERY copy in the run, keeping the copies identical.
    """
    row = list(row)
    for j, cell in enumerate(row):
        if cell == "$":
            nxt = next((k for k in range(j + 1, len(row)) if row[k]), None)
            if nxt is not None and row[nxt] != "$":
                value, k = row[nxt], nxt
                while k < len(row) and row[k] == value:
                    row[k] = "$" + value
                    k += 1
            row[j] = ""
        elif cell in (")", "%", ")%"):
            prev = next((k for k in range(j - 1, -1, -1) if row[k]), None)
            if prev is not None:
                value, k = row[prev], prev
                while k >= 0 and row[k] == value:
                    row[k] = value + cell
                    k -= 1
            row[j] = ""
    return row


def _drop_redundant_columns(rows: list) -> list:
    """
    Removes columns that add nothing:
      - columns that are empty in every row
      - colspan copies: two neighbouring columns that, on every row, are equal or have
        one side empty. They're merged into one column keeping whichever value is present.
    Repeats until nothing changes.
    """
    n_cols = max(len(r) for r in rows)
    rows = [r + [""] * (n_cols - len(r)) for r in rows]
    cols = [j for j in range(n_cols) if any(r[j] for r in rows)]

    changed = True
    while changed:
        changed = False
        for a, b in zip(cols, cols[1:]):
            if all(r[a] == r[b] or r[a] == "" or r[b] == "" for r in rows):
                for r in rows:
                    r[b] = r[b] or r[a]
                cols.remove(a)
                changed = True
                break
    return [[r[j] for j in cols] for r in rows]


def clean_table(table_html: str):
    """
    Raw <table> HTML -> (header_rows, body_rows), each a list of rows of strings.
    Header rows = the leading rows with an empty first cell (e.g. "Three Months Ended", "June 27, 2026").
    Column 0 of the body is the row label ("Total net sales").
    Returns None if pandas can't read the table.
    """
    try:
        # thousands=None keeps "78,678" as text (not 78678.0); keep_default_na=False gives "" not NaN
        df = pd.read_html(StringIO(table_html), thousands=None, keep_default_na=False)[0]
    except (ValueError, IndexError) as e:
        logging.warning(f"pandas could not read a table: {e}")
        return None

    rows = [[_clean_cell(c) for c in row] for row in df.astype(str).values.tolist()]
    # A label spanning the full width ("ASSETS:") is copied into every column; keep it once
    rows = [[r[0]] + [""] * (len(r) - 1) if r[0] and all(c == r[0] for c in r) else r for r in rows]
    rows = [_merge_symbols(r) for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None
    rows = _drop_redundant_columns(rows)

    n_header = 0
    while n_header < len(rows) and rows[n_header][0] == "":
        n_header += 1
    header, body = rows[:n_header], rows[n_header:]

    # Columns that only exist in the header (e.g. the leftover end of a "Three Months Ended" span)
    if body:
        keep = [0] + [j for j in range(1, len(body[0])) if any(r[j] for r in body)]
        header = [[r[j] for j in keep] for r in header]
        body = [[r[j] for j in keep] for r in body]

    return header, body
