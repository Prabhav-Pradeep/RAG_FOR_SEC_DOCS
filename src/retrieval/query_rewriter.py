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


# (pattern, function(match, calendar) -> filing wording or None). Most specific first:
# "in the first nine months of fiscal 2026" must not be caught by the plain "in fiscal 2026" rule.
def _rule(period_key, template):
    def apply(match, calendar):
        groups = match.groups()
        fiscal_year = int(groups[-1])
        key = (fiscal_year, period_key(groups))
        if key not in calendar:
            return None                  # unknown period: leave the question unchanged
        return template.format(date=_date_text(calendar[key]))
    return apply


_RULES = [
    (re.compile(r"\bin the first nine months of fiscal (\d{4})", re.I),
     _rule(lambda g: "Q3", "for the nine months ended {date}")),
    (re.compile(r"\bin the first half of fiscal (\d{4})", re.I),
     _rule(lambda g: "Q2", "for the six months ended {date}")),
    (re.compile(r"\bat the end of Q([1-3]) of fiscal (\d{4})", re.I),
     _rule(lambda g: f"Q{g[0]}", "as of {date}")),
    (re.compile(r"\bin Q([1-3]) of fiscal (\d{4})", re.I),
     _rule(lambda g: f"Q{g[0]}", "for the three months ended {date}")),
    (re.compile(r"\bin Q4 of fiscal (\d{4})", re.I),          # Q4 ends on the fiscal year-end
     _rule(lambda g: "FY", "for the three months ended {date}")),
    (re.compile(r"\bat the end of fiscal (\d{4})", re.I),
     _rule(lambda g: "FY", "as of {date}")),
    (re.compile(r"\bin fiscal (\d{4})", re.I),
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
