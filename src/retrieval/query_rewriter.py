"""
Rewrites fiscal-period wording in a question into the wording the filings use, BEFORE retrieval.

Why: "Q3 of fiscal 2026" never appears in a filing; it says "Three Months Ended June 27, 2026".
Mapping one to the other needs the company's fiscal calendar, which no embedding model or
keyword index knows. The paraphrase diagnostic showed this rewording hurts retrieval the most.

The calendar comes from the company's own XBRL data, so it is company-specific (Apple's fiscal
year ends in September, Microsoft's in June) and needs no hardcoded rules.
Only retrieval sees the rewritten question; the LLM still sees what the user typed.
"""
import re
from datetime import date


def fiscal_calendar(company_facts: dict) -> dict:
    """
    {(fiscal_year, "Q1" | "Q2" | "Q3" | "FY"): end date (datetime.date)}

    Each 10-K/10-Q tags all its facts with the filing's OWN fiscal year/period (fy, fp),
    including last year's comparison figures. So for each filing, the latest end date it
    reports is the end of the period that filing is about.
    """
    per_filing = {}   # accn -> (fy, fp, latest end)
    for concept in company_facts["facts"].get("us-gaap", {}).values():
        for facts in concept["units"].values():
            for f in facts:
                if f.get("form") not in ("10-K", "10-Q") or "fy" not in f or "fp" not in f:
                    continue
                fy, fp, end = per_filing.get(f["accn"], (f["fy"], f["fp"], ""))
                per_filing[f["accn"]] = (fy, fp, max(end, f["end"]))

    return {(fy, fp): date.fromisoformat(end) for fy, fp, end in per_filing.values()}


def _date_text(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"     # "June 27, 2026", as filings write dates


# Building blocks for the many ways people write a fiscal year / quarter:
#   "fiscal 2026", "fiscal year 2026", "FY2026", "FY 2026", "FY26"
_FY = r"(?:fiscal(?: year)?\s+|FY\s?)((?:19|20)?\d{2})"
#   "Q3", "the third quarter", "third quarter"
_ORDINALS = {"first": "1", "second": "2", "third": "3", "fourth": "4"}
_Q = r"(?:Q([1-4])|(?:the\s+)?(first|second|third|fourth)\s+quarter)"


def _fiscal_year(text: str) -> int:
    year = int(text)
    return year + 2000 if year < 100 else year      # "26" -> 2026


def _quarter(groups) -> str:
    number, word = groups[0], groups[1]
    return number or _ORDINALS[word.lower()]


def _rule(period_key, template, year_group=-1):
    """A rewrite rule: which calendar entry the match refers to, and the filing wording to use."""
    def apply(match, calendar):
        groups = match.groups()
        key = (_fiscal_year(groups[year_group]), period_key(groups))
        if key not in calendar:
            return None                  # unknown period: leave the question unchanged
        return template.format(date=_date_text(calendar[key]))
    return apply


def _quarter_key(groups):
    q = _quarter(groups)
    return "FY" if q == "4" else f"Q{q}"           # Q4 ends on the fiscal year-end


# (pattern, rule). Order matters, most specific first: "in the first nine months of fiscal 2026"
# must not be caught by the plain "in fiscal 2026" rule.
_RULES = [
    (re.compile(rf"\b(?:in|during|for) the first nine months of {_FY}\b", re.I),
     _rule(lambda g: "Q3", "for the nine months ended {date}")),
    (re.compile(rf"\b(?:in|during|for) the first half of {_FY}\b", re.I),
     _rule(lambda g: "Q2", "for the six months ended {date}")),
    (re.compile(rf"\b(?:at|as of) the end of {_Q}(?:\s+of)?\s+{_FY}\b", re.I),
     _rule(_quarter_key, "as of {date}")),
    # "in Q3 of fiscal 2026", "in the third quarter of FY26", "in Q3 FY2026"
    (re.compile(rf"\b(?:in|during|for) {_Q}(?:\s+of)?\s+{_FY}\b", re.I),
     _rule(_quarter_key, "for the three months ended {date}")),
    # "in FY2026 Q3"
    (re.compile(rf"\b(?:in|during|for) {_FY}\s+Q([1-4])\b", re.I),
     _rule(lambda g: "FY" if g[1] == "4" else f"Q{g[1]}", "for the three months ended {date}", year_group=0)),
    (re.compile(rf"\b(?:at|as of) the end of {_FY}\b", re.I),
     _rule(lambda g: "FY", "as of {date}")),
    (re.compile(rf"\b(?:in|during|for) {_FY}\b", re.I),
     _rule(lambda g: "FY", "for the fiscal year ended {date}")),
]


def rewrite_periods(question: str, calendar: dict) -> str:
    """
    "What was Apple's revenue in Q3 of fiscal 2026?"
        -> "What was Apple's revenue for the three months ended June 27, 2026?"
    Questions without a recognised fiscal phrase, or for a period not in the calendar,
    are returned unchanged.
    """
    for pattern, replace in _RULES:
        match = pattern.search(question)
        if match:
            replacement = replace(match, calendar)
            if replacement is not None:
                return question[:match.start()] + replacement + question[match.end():]
            return question
    return question
