"""
End-to-end answer evaluation: the system exactly as deployed (period rewriting, top 3 chunks,
llama3.2 via Ollama) on three question sets:

  exact        87 answerable questions in the filing's wording
  paraphrased  the same 87 in everyday wording ("revenue in Q3 of fiscal 2026")
  unanswerable 48 questions that must be refused (wrong company, future period, old period)

Answerable outcomes:   correct | wrong_number | refused (false refusal) | no_number
                       ...each split by whether a gold chunk reached the LLM, so a failure can be
                       blamed on retrieval (answer never shown to the LLM) or on generation.
Unanswerable outcomes: refused (correct) | answered (a made-up or misattributed figure)

Usage:  python -m src.evaluation.evaluate_answers [--limit N] [--sets exact,paraphrased,unanswerable] [--tag NAME]
Writes: reports/answer_eval.csv     (summary)
        reports/answer_details.csv  (every question, answer text and outcome)
"""
import argparse
import csv
import json
import os
from collections import Counter

from src.evaluation.answer_checks import amount_matches, extract_amounts, final_amount_matches, is_refusal
from src.evaluation.build_benchmark import (
    build_numeric_questions, build_paraphrased_questions, build_unanswerable_questions,
    find_gold_chunks, indexed_accessions, load_company_facts,
)
from src.generation.generator import GroundedGenerator
from src.ingestion.sec_downloader import get_CIK_ticker
from src.retrieval.query_rewriter import fiscal_calendar, rewrite_periods
from src.retrieval.retriever import ProductionRetriever

CHUNKS_PATH = "data/processed/final_chunks.json"
REPORTS_DIR = "reports"


def grade_answerable(answer: str, question: dict) -> str:
    """STRICT: the answer's conclusion (its last amount) must be the XBRL value."""
    if final_amount_matches(answer, question["value"], question["unit"]):
        return "correct"
    if is_refusal(answer):
        return "refused"
    return "wrong_number" if extract_amounts(answer) else "no_number"


def summarize(details: list, questions_by_id: dict) -> list:
    """Summary rows per set. 'correct' is strict; 'correct_lenient' accepts the value anywhere in the answer."""
    summary = []
    for set_name in ("exact", "paraphrased"):
        rows = [r for r in details if r["set"] == set_name]
        if not rows:
            continue
        for r in rows:
            q = questions_by_id[r["id"]]
            r["outcome"] = grade_answerable(r["answer"], q)
            r["lenient_correct"] = amount_matches(r["answer"], q["value"], q["unit"])
        outcomes = Counter(r["outcome"] for r in rows)
        with_gold = [r for r in rows if str(r["gold_in_top3"]) == "True"]
        summary.append({
            "set": set_name, "questions": len(rows),
            "correct": round(outcomes["correct"] / len(rows), 3),
            "correct_lenient": round(sum(r["lenient_correct"] for r in rows) / len(rows), 3),
            "wrong_number": round(outcomes["wrong_number"] / len(rows), 3),
            "false_refusal": round(outcomes["refused"] / len(rows), 3),
            "no_number": round(outcomes["no_number"] / len(rows), 3),
            "gold_in_top3": round(len(with_gold) / len(rows), 3),
            "correct_when_gold_in_top3": round(
                sum(r["outcome"] == "correct" for r in with_gold) / len(with_gold), 3) if with_gold else 0.0,
        })
    rows = [r for r in details if r["set"] == "unanswerable"]
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]
        summary.append({"set": f"unanswerable: {category}", "questions": len(group),
                        "correct_refusal": round(sum(r["outcome"] == "refused" for r in group) / len(group), 3)})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions of each set (quick check)")
    parser.add_argument("--sets", default="exact,paraphrased,unanswerable", help="comma-separated question sets to run")
    parser.add_argument("--tag", default="", help="suffix for the report files, e.g. 'baseline'")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    company_facts = load_company_facts(get_CIK_ticker("AAPL"))
    calendar = fiscal_calendar(company_facts)
    retriever = ProductionRetriever(rewrite_query=lambda q: rewrite_periods(q, calendar))
    generator = GroundedGenerator(model_name="llama3.2")

    exact = build_numeric_questions(company_facts, indexed_accessions())
    question_sets = {
        "exact": exact,
        "paraphrased": build_paraphrased_questions(exact),
        "unanswerable": build_unanswerable_questions(),
    }

    question_sets = {name: qs for name, qs in question_sets.items() if name in args.sets.split(",")}

    details = []
    for set_name, questions in question_sets.items():
        for n, q in enumerate(questions[:args.limit], start=1):
            hits = retriever.retrieve(q["question"], final_top_k=3)
            answer = generator.generate_answer(q["question"], hits, retriever.prepare_query(q["question"]))["answer"]
            row = {"set": set_name, "id": q["id"], "question": q["question"], "answer": answer}
            if set_name == "unanswerable":
                row["category"] = q["category"]
                row["outcome"] = "refused" if is_refusal(answer) else "answered"
            else:
                gold = set(find_gold_chunks(q, chunks))
                row["gold_in_top3"] = any(int(h["doc_id"]) in gold for h in hits)
                row["outcome"] = grade_answerable(answer, q)
            details.append(row)
            print(f"\r{set_name}: {n}/{len(questions[:args.limit])}", end="", flush=True)
        print()

    questions_by_id = {q["id"]: q for qs in question_sets.values() for q in qs}
    summary = summarize(details, questions_by_id)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    fields = sorted({k for s in summary for k in s}, key=lambda k: (k not in ("set", "questions"), k))
    with open(os.path.join(REPORTS_DIR, f"answer_eval{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    with open(os.path.join(REPORTS_DIR, f"answer_details{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["set", "id", "question", "category", "gold_in_top3", "outcome", "lenient_correct", "answer"]
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(details)

    for s in summary:
        print({k: v for k, v in s.items()})


if __name__ == "__main__":
    main()
