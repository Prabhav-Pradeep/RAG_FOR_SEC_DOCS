"""
Grading free-text answers against XBRL values.

Also the foundation for Phase 2's hallucination guard, which needs the same
"pull every amount out of an answer and normalise it" step.
"""
import re

REFUSAL_MARKERS = [
    "cannot answer", "can't answer", "unable to answer", "not able to answer",
    "does not contain", "doesn't contain", "no information", "not provided in the",
]

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
          "k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9}

_CITATION = re.compile(r"\[[^\]]*\]")                           # [Chunk 365 | Part I, Item 2]
_DATE = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October"
                   r"|November|December)\s+\d{1,2},?\s+\d{4}\b", re.I)
_PERIOD_WORDS = re.compile(r"\b(?:fiscal(?: year)?\s+|FY\s?|Q[1-4]\s*)\d{2,4}\b|\bQ[1-4]\b", re.I)
_AMOUNT = re.compile(
    r"(\(?)\$?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\)?"    # 109,417  /  109.4  /  (1,234)
    r"(?:\s*(thousand|million|billion|trillion|bn|mn|[kmb])\b)?",    # optional scale word
    re.I,
)
_YEAR = re.compile(r"^(?:19|20)\d{2}$")


def is_refusal(answer: str) -> bool:
    text = answer.lower()
    return any(marker in text for marker in REFUSAL_MARKERS)


def extract_amounts(answer: str) -> list:
    """
    Every amount in the answer as (number, scale or None), ignoring citations, dates and
    fiscal-period words, so "[Chunk 365]" or "June 27, 2026" are never read as answers.
        "$109,417 million [Chunk 365 | Part I]"  -> [(109417.0, 1e6)]
        "about $109.4 billion"                   -> [(109.4, 1e9)]
    """
    text = _CITATION.sub(" ", answer)
    text = _DATE.sub(" ", text)
    text = _PERIOD_WORDS.sub(" ", text)
    amounts = []
    for match in _AMOUNT.finditer(text):
        digits, scale_word = match.group(2), match.group(3)
        has_dollar = "$" in match.group(0)
        if _YEAR.match(digits) and not scale_word and not has_dollar:
            continue                                                   # a bare year like 2026
        if "." not in digits and "," not in digits and int(digits) < 100 and not scale_word and not has_dollar:
            continue                                                   # "Item 2", "Section 8", "3 chunks"
        scale = SCALES[scale_word.lower()] if scale_word else None
        amounts.append((float(digits.replace(",", "")), scale))
    return amounts


def _equals(number: float, scale, value: float, unit: str, tolerance: float) -> bool:
    if unit == "USD/shares":
        return abs(number - abs(value)) < 0.005
    candidates = [number * scale] if scale else [number, number * 1e6]
    return any(abs(c - abs(value)) <= tolerance * abs(value) for c in candidates)


def amount_matches(answer: str, value: float, unit: str, tolerance: float = 0.005) -> bool:
    """
    LENIENT: True if ANY amount in the answer equals the XBRL value, allowing for
      - scale words ("$109.4 billion")
      - a bare figure copied from a table that is "in millions" ("109,417")
      - rounding (default 0.5% relative tolerance; per-share amounts must match to the cent)
    Over-credits answers that list several figures, or compute a different one at the end.
    """
    return any(_equals(n, s, value, unit, tolerance) for n, s in extract_amounts(answer))


def final_amount_matches(answer: str, value: float, unit: str, tolerance: float = 0.005) -> bool:
    """
    STRICT: True if the LAST amount in the answer (its conclusion) equals the XBRL value.
    "...cost of sales is $220,960 million ... cost of revenue = $195,201 million" -> False
    """
    amounts = extract_amounts(answer)
    return bool(amounts) and _equals(*amounts[-1], value, unit, tolerance)
