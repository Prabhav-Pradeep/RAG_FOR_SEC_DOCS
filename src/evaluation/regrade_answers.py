"""
Re-grade saved answers (reports/answer_details_<tag>.csv) without calling the LLM again.
Used when the grader changes: answers are expensive (~20 s each on CPU), grading is instant.

Usage:  python -m src.evaluation.regrade_answers baseline llm_period_hint
"""
import csv
import os
import sys

from src.evaluation.build_benchmark import (
    build_numeric_questions, build_paraphrased_questions, indexed_accessions, load_company_facts,
)
from src.evaluation.evaluate_answers import REPORTS_DIR, summarize
from src.ingestion.sec_downloader import get_CIK_ticker


def main():
    exact = build_numeric_questions(load_company_facts(get_CIK_ticker("AAPL")), indexed_accessions())
    questions_by_id = {q["id"]: q for q in exact}          # paraphrased questions share ids and answers
    assert {q["id"] for q in build_paraphrased_questions(exact)} <= set(questions_by_id)

    for tag in sys.argv[1:]:
        path = os.path.join(REPORTS_DIR, f"answer_details_{tag}.csv")
        with open(path, encoding="utf-8") as f:
            details = list(csv.DictReader(f))
        for r in details:
            if r["set"] == "unanswerable":
                from src.evaluation.answer_checks import is_refusal
                r["outcome"] = "refused" if is_refusal(r["answer"]) else "answered"
        summary = summarize(details, questions_by_id)
        fields = sorted({k for s in summary for k in s}, key=lambda k: (k not in ("set", "questions"), k))
        with open(os.path.join(REPORTS_DIR, f"answer_eval_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["set", "id", "question", "category", "gold_in_top3",
                                                   "outcome", "lenient_correct", "answer"], restval="")
            writer.writeheader()
            writer.writerows(details)
        print(f"== {tag}")
        for s in summary:
            print("  ", s)


if __name__ == "__main__":
    main()
