"""
The ONE tokenizer for BM25. The indexer (building) and the retriever (searching)
must both use this, or query tokens and chunk tokens stop matching.

Rules:
  - lowercase
  - inside numbers, DELETE commas so a number stays one token:  "$109,417" -> "109417"
    (and keep decimal points:  "36.5%" -> "36.5")
  - everywhere else, any symbol or whitespace SPLITS tokens:  "three-month" -> "three", "month"
"""
import re

COMMA_BETWEEN_DIGITS = re.compile(r"(?<=\d),(?=\d)")     # the comma in 109,417 (not the one in "sales, net")
TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")              # a number (optionally with decimals) OR a run of letters


def tokenize(text: str) -> list:
    text = text.lower()
    text = COMMA_BETWEEN_DIGITS.sub("", text)
    return TOKEN.findall(text)
