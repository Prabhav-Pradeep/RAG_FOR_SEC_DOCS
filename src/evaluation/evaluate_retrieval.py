"""
Runs the XBRL benchmark through every retrieval stage and reports Hit@k and MRR.

Each answerable question is retrieved ONCE; the same candidate lists are then scored
at four stages, so the stages are compared on exactly the same inputs:
    BM25 only           -> top 20 from BM25
    dense only          -> top 20 from FAISS
    hybrid (RRF)        -> the two fused, top 15
    hybrid + reranker   -> those 15 reordered by the cross-encoder (the system's real output order)

Usage:  python -m src.evaluation.evaluate_retrieval                 (exact-wording benchmark)
        python -m src.evaluation.evaluate_retrieval --paraphrased   (held-out, everyday wording)
        python -m src.evaluation.evaluate_retrieval --paraphrased metric|period   (diagnostic halves)
Writes: reports/retrieval_eval[_paraphrased].csv   (one row per stage)
        reports/retrieval_ranks[_paraphrased].csv  (one row per question: the rank at each stage)
"""
import argparse
import csv
import json
import os

from src.evaluation.build_benchmark import (
    build_numeric_questions, build_paraphrased_questions, find_gold_chunks, indexed_accessions, load_company_facts,
)
from src.evaluation.metrics import first_gold_rank, hit_at_k, mean_reciprocal_rank
from src.ingestion.sec_downloader import get_CIK_ticker
from src.retrieval.query_rewriter import fiscal_calendar, rewrite_periods
from src.retrieval.retriever import ProductionRetriever

CHUNKS_PATH = "data/processed/final_chunks.json"
REPORTS_DIR = "reports"
STAGES = ["BM25 only", "dense only", "hybrid (RRF)", "hybrid + reranker"]
K_VALUES = [1, 3, 5, 10]


def stage_rankings(retriever: ProductionRetriever, question: str) -> dict:
    """Doc ids, best first, at each stage of the pipeline."""
    dense = retriever.dense_search(question, top_k=20)
    sparse = retriever.sparse_search(question, top_k=20)
    fused = retriever.reciprocal_rank_fusion(dense, sparse, top_n=15)
    reranked = retriever.rerank(question, fused)
    return {
        "BM25 only": [int(h["doc_id"]) for h in sparse],
        "dense only": [int(h["doc_id"]) for h in dense],
        "hybrid (RRF)": [int(h["doc_id"]) for h in fused],
        "hybrid + reranker": [int(h["doc_id"]) for h in reranked],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paraphrased", nargs="?", const="both", choices=["both", "metric", "period"],
                        help="everyday-wording benchmark: both (default), or only the metric / only the period reworded")
    parser.add_argument("--rewrite", action="store_true", help="rewrite fiscal-period wording before retrieval")
    args = parser.parse_args()
    suffix = "" if not args.paraphrased else ("_paraphrased" if args.paraphrased == "both" else f"_paraphrased_{args.paraphrased}")
    suffix += "_rewritten" if args.rewrite else ""

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    company_facts = load_company_facts(get_CIK_ticker("AAPL"))
    questions = build_numeric_questions(company_facts, indexed_accessions())
    if args.paraphrased:
        questions = build_paraphrased_questions(questions, mode=args.paraphrased)
    retriever = ProductionRetriever()
    calendar = fiscal_calendar(company_facts)
    prepare = (lambda text: rewrite_periods(text, calendar)) if args.rewrite else (lambda text: text)

    ranks = {stage: [] for stage in STAGES}
    per_question = []
    for n, q in enumerate(questions, start=1):
        gold = find_gold_chunks(q, chunks)
        rankings = stage_rankings(retriever, prepare(q["question"]))
        row = {"id": q["id"], "question": q["question"], "gold_chunks": len(gold)}
        for stage in STAGES:
            rank = first_gold_rank(rankings[stage], gold)
            ranks[stage].append(rank)
            row[stage] = rank
        per_question.append(row)
        print(f"\r{n}/{len(questions)} questions", end="", flush=True)
    print()

    summary = []
    for stage in STAGES:
        result = {"stage": stage, "questions": len(ranks[stage])}
        for k in K_VALUES:
            result[f"Hit@{k}"] = round(hit_at_k(ranks[stage], k), 3)
        result["MRR"] = round(mean_reciprocal_rank(ranks[stage]), 3)
        summary.append(result)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, f"retrieval_eval{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    with open(os.path.join(REPORTS_DIR, f"retrieval_ranks{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_question[0].keys()))
        writer.writeheader()
        writer.writerows(per_question)

    print(f"\n{'stage':20}" + "".join(f"{'Hit@' + str(k):>9}" for k in K_VALUES) + f"{'MRR':>9}")
    for r in summary:
        print(f"{r['stage']:20}" + "".join(f"{r[f'Hit@{k}']:>9.3f}" for k in K_VALUES) + f"{r['MRR']:>9.3f}")


if __name__ == "__main__":
    main()
