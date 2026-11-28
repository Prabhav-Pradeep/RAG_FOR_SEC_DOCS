"""
Before/after ablation: how much did each Phase 0 fix contribute?

Rebuilds the index at several commits and scores each on the SAME 87 benchmark questions.
Each version runs in its own git worktree with ITS OWN code (so an old BM25 tokenizer is
paired with the old index), and is scored by a small self-contained script, because old
commits don't have the evaluation package.

Fairness:
  - Old chunks have no "accession" metadata (added later), so a chunk's filing is identified by
    its "period" metadata instead (one period per indexed filing).
  - Old, broken tables wrote numbers as pandas floats ("109417.0"); a gold chunk matches the value
    with OR without thousands separators, for every version, so formatting isn't scored as retrieval.

Usage:  python -m src.evaluation.ablation
Writes: reports/ablation.csv
"""
import csv
import json
import os
import shutil
import subprocess
import sys

from src.evaluation.build_benchmark import build_numeric_questions, indexed_accessions, load_company_facts
from src.ingestion.sec_downloader import get_CIK_ticker

VERSIONS = [
    ("1. before footer filter", "20e83d3"),
    ("2. + footer filter", "c8812e9"),
    ("3. + tables rebuilt from raw HTML", "1a666cc"),
    ("4. + BM25 tokenizer", "c66d12e"),
    ("5. + caption-footer fix (current)", "HEAD"),
]
REPO = os.path.abspath(".")
WORK = os.path.abspath(os.path.join("data", "_ablation_worktrees"))   # inside data/: git-ignored

# Runs INSIDE each worktree with that version's code. Self-contained on purpose.
SCORER = r'''
import json, re, sys
sys.path.insert(0, ".")
from src.retrieval.retriever import ProductionRetriever

questions = json.load(open(sys.argv[1], encoding="utf-8"))
chunks = json.load(open("data/processed/final_chunks.json", encoding="utf-8"))
period_of_accession = json.load(open(sys.argv[2], encoding="utf-8"))

def forms(q):
    if q["unit"] == "USD/shares":
        return [f"{q['value']:.2f}"]
    m = abs(q["value"]) / 1e6
    return [f"{m:,.0f}", f"{m:.0f}", f"{m:.1f}"]          # 94,036 / 94036 / 94036.0

def gold(q):
    periods = {period_of_accession[a] for a in q["accessions"]}
    pats = [re.compile(r"(?<![\d,.])" + re.escape(f) + r"(?![\d,]|\.\d)") for f in forms(q)]
    return {i for i, c in enumerate(chunks)
            if c["metadata"].get("period") in periods and any(p.search(c["page_content"]) for p in pats)}

r = ProductionRetriever()
ranks = []
for q in questions:
    g = gold(q)
    final = r.retrieve(q["question"], final_top_k=15)
    ids = [int(h["doc_id"]) for h in final]
    ranks.append(next((n for n, i in enumerate(ids, 1) if i in g), None))
json.dump(ranks, open(sys.argv[3], "w"))
'''


def run(cmd, cwd):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    return result.stdout


def main():
    from src.evaluation.metrics import hit_at_k, mean_reciprocal_rank

    facts = load_company_facts(get_CIK_ticker("AAPL"))
    questions = build_numeric_questions(facts, indexed_accessions())
    with open("data/processed/final_chunks.json", encoding="utf-8") as f:
        period_of_accession = {c["metadata"]["accession"]: c["metadata"]["period"] for c in json.load(f)}

    os.makedirs(WORK, exist_ok=True)
    q_path, p_path, s_path = (os.path.join(WORK, n) for n in ("questions.json", "periods.json", "scorer.py"))
    json.dump(questions, open(q_path, "w", encoding="utf-8"))
    json.dump(period_of_accession, open(p_path, "w", encoding="utf-8"))
    open(s_path, "w", encoding="utf-8").write(SCORER)

    python = sys.executable
    rows = []
    for name, commit in VERSIONS:
        tree = os.path.join(WORK, commit)
        if not os.path.exists(tree):
            run(["git", "worktree", "add", "--detach", tree, commit], REPO)
        raw = os.path.join(tree, "data", "raw_filings")
        os.makedirs(raw, exist_ok=True)
        for fname in os.listdir(os.path.join(REPO, "data", "raw_filings")):
            shutil.copy2(os.path.join(REPO, "data", "raw_filings", fname), raw)   # no re-download
        print(f"[{name}] building chunks + index...", flush=True)
        run([python, "run_pipeline.py"], tree)
        if not os.path.exists(os.path.join(tree, "data", "indices", "faiss_index.bin")) or commit != "HEAD":
            run([python, "-m", "src.indexing.indexer"], tree)               # older pipelines didn't index
        print(f"[{name}] scoring...", flush=True)
        out = os.path.join(WORK, f"ranks_{commit}.json")
        run([python, s_path, q_path, p_path, out], tree)
        ranks = json.load(open(out))
        rows.append({"version": name, "commit": commit, "questions": len(ranks),
                     **{f"Hit@{k}": round(hit_at_k(ranks, k), 3) for k in (1, 3, 5, 10)},
                     "MRR": round(mean_reciprocal_rank(ranks), 3)})
        print(rows[-1], flush=True)

    os.makedirs("reports", exist_ok=True)
    with open("reports/ablation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote reports/ablation.csv  (worktrees kept in", WORK, "; remove with: git worktree prune)")


if __name__ == "__main__":
    main()
