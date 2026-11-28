# SEC Filings RAG Engine

A fully local RAG system that answers questions about SEC 10-K and 10-Q filings (pulled from the SEC EDGAR API) with section-level citations. It combines hybrid retrieval (FAISS + BM25, fused with RRF, then a cross-encoder reranker) with financial tables rebuilt from the raw filing HTML, so every number is stored next to its row and column labels.

---

## Results so far

- **Dense retrieval was being drowned out by noise.** 18% of the index (89 of 501 chunks) was page footers like `Apple Inc. | 2026 Form 10-K | 6`; on 7 of 8 test questions, 11–20 of the dense top-20 results were footers. A company-agnostic filter now removes exactly those 89.
- **Financial tables were scrambled during parsing.** The HTML parser dropped `colspan`, putting values under the wrong period. All 46 tables are now rebuilt from the raw HTML (46/46 matched) and stored as self-describing lines; 0 table chunks exceed the 512-token embedding limit (previously 13).
- **The answer now reaches the LLM.** For *"Apple's total net sales in the quarter ended June 27, 2026"*, the answer chunk moved from dense rank 123 (never retrieved) into the final top 3, and the API answers **$109,417 million**, citing *Part I, Item 2*.
- **Citations point to real sections.** Chunks with an unknown section dropped from ~100% to 7.4%, and the remaining 7.4% is cover-page text.
- **An ablation over the project's history** shows the table rebuild was decisive: with the original parsing, the answer reached the LLM's top 3 for **0 of 87** benchmark questions; today, **84%**.
- **Measured on a benchmark with exact answers.** 135 questions generated from SEC XBRL data (87 answerable, 48 that must be refused). The system answers **80.5%** correctly end to end, **95.9%** when the answer reaches the LLM, and refuses **all 48** unanswerable questions (wrong company, future period, period not indexed).
- **Everyday wording is the weak spot, and the benchmark shows why.** On the same questions in everyday wording ("revenue in Q3 of fiscal 2026"), retrieval collapsed to Hit@3 0.16. A diagnostic traced most of it to fiscal-period wording, and rewriting periods with the company's XBRL fiscal calendar brought it back to **0.63** (end-to-end answers: 48% → 54%).

*All numbers: two Apple filings (FY2026 10-K, Q3 FY2026 10-Q), retrieval-only results averaged over 87 questions. Details, caveats and every report are in [Evaluation](#evaluation).*

---

## Architecture

```text
SEC EDGAR API ──► download 10-K / 10-Q (cached, rate-limited)
                     │
                     ▼
  parse HTML (unstructured) ──► text blocks + Part/Item section tracking
                     │          tables rebuilt from the RAW HTML (keeps colspan alignment)
                     ▼
  drop repeated page headers/footers ──► tables → self-describing lines
                     │
                     ▼
  chunk: text (tiktoken splitter) · tables (≤450 BGE tokens, caption header on every piece)
                     │
                     ▼
  index: FAISS (bge-small, cosine/inner product) + BM25 (shared tokenizer)
                     │
Question ──► dense top-20 + BM25 top-20 ──► RRF fusion (top 15) ──► cross-encoder rerank (top 3)
                     │
                     ▼
  Llama 3.2 via Ollama (local) ──► answer with [Chunk | Section] citations, or refusal
                     │
                     ▼
  FastAPI  POST /ask
```

---

## Engineering log: problems found and fixed

Each entry: what looked wrong, how I tracked it down, and what the fix changed, with numbers.

### 1. Page footers were silently disabling dense retrieval

**Symptom.** While checking the dense index, I ran *"What were Apple's total net sales in the quarter ended June 2026?"*. All of the top 5 results were page footers like `Apple Inc. | 2026 Form 10-K | 6`.

**Investigation.** 89 of 501 chunks (18%) were footers. Across 8 test questions, 11–20 of the dense top 20 were footers on 7 of them. The reranker hid most of it, but on 2 questions, 2 of the 3 chunks sent to the LLM were still footers. They win because short chunks score higher (mean similarity 0.683 vs ~0.50): a footer is *only* "Apple, 2026, Form 10-Q", which is exactly what the questions mention. Asking why the real answer couldn't compete is what exposed problem 2.

**Fix.** Footers have an invariant structure: the same text on every page, and only the page number changes. So I strip the digits and count repeats, and drop short text blocks (<100 chars) that repeat 10+ times in a filing. Footers repeated 26–63 times; the next most repeated text, only 4. Would this delete something important? Unlikely: a phrase that repeats inside normal paragraphs sits in *different* chunks, so no whole chunk repeats. A footer chunk is nothing but the footer. The length limit protects real text as well. No Apple-specific pattern is involved, so it works for any company.

**Result.** Exactly the 89 footers were removed, and 0 footers appear at any retrieval stage.

### 2. Financial tables were scrambled before they were ever embedded

**Symptom.** The chunk with the answer (`Total net sales 109,417`) ranked **123rd**. Its text was a markdown grid with the header `| 0 | 1 | 2 | …`, full of `nan`, with values under the wrong period, and 1,081 tokens long. The embedding model reads 512, and the rest is silently dropped.

**Investigation.** I traced one table stage by stage. SEC HTML lines up its columns with `colspan` (2,631 uses in a single 10-Q). `unstructured`, which I use to get clean text in document order, simplifies table HTML and **drops `colspan`**. So the cells shift before pandas ever sees them, and no amount of cleanup afterwards can recover the alignment.

**Fix.** A hybrid approach. `unstructured` still handles the text and the document order, but each table's content comes from a second pass over the **raw** HTML, where pandas respects `colspan`. To pair each `unstructured` table with its raw `<table>`, I match on the full sequence of numbers, which is identical in both versions, searching forward through the file (46/46 matched; empty tables fall back with a logged warning). Then:
- **Clean:** glue `$`, `)` and `%` onto their numbers, collapse duplicated colspan columns, keep `78,678` as text.
- **Linearize:** every row becomes a self-describing line, e.g. `Net sales: Products: Three Months Ended June 27, 2026: $78,678; …`. Parent rows like `Net sales:` prefix the rows under them, and a `Total …` row closes the group, so `Gross margin` isn't labelled as a cost of sales.
- **Split:** pack lines into pieces of ≤450 tokens, each with a header: ticker, form, period, section, and the table's caption, which carries the units (`In millions`). Every line carries its own labels, so a split anywhere is safe.

**Result.** The answer chunk moved from rank 123 to ~15 in dense search and into the final top 3. 0 table chunks exceed 512 tokens (previously 13), and the API answers *"$109,417 million"*, with the units coming from the caption.

### 3. Almost every chunk had `section: "Unknown"`

**Symptom.** Citations are supposed to say which section a chunk came from, but nearly all chunks were `Unknown`.

**Investigation.** The first guess was a bad regex. Printing the parsed headings showed the regex matched every one of them. The real causes were two filters in front of it:
1. Headings come out of the parser as `UncategorizedText`, and the check only accepted `Title` and `NarrativeText`.
2. A 100-character limit (there so that body text starting with "Item 2…" isn't mistaken for a heading) also blocked two real headings, Item 5 and Item 12. The longest real heading is ~115 characters, so I raised the limit to 150.

Item numbers also **restart in each Part**. In a 10-Q, Part I Item 2 is MD&A, while Part II Item 2 is share buybacks (Unregistered Sales of Equity Securities). Labelled only `Item 2`, the two would be cited identically.

**Fix.** Allow the third category, raise the limit, and add a second bookmark for Part I–IV, so labels read `Part II, Item 2`.

**Result.** Unknown sections went from ~100% to 7.4%, and that 7.4% is all cover-page text, which genuinely has no section. All 10-K Items 1–16 are found.

### 4. BM25 couldn't match exact terms

**Symptom.** Tokenization was `text.lower().split(" ")`. BM25 only counts *identical* tokens, so punctuation broke matches:

| in the chunk | in the question | match? |
|---|---|---|
| `sales:` | `sales` | ✗ |
| `$109,417;` | `109,417` | ✗ |
| `development:` | `development` | ✗ |
| `equivalents:\nMarketable` (newlines didn't split, so this was one token) | `equivalents` | ✗ |

There were also two separate copies of this code (indexer and retriever), so they could drift apart.

**Fix.** One shared `tokenize()` with two rules:
1. **Numbers stay whole:** commas between digits are deleted and decimals kept, so `$109,417`, `109,417` and `109417` all become `109417`, and `36.5%` becomes `36.5`.
2. **Everything else splits:** gluing words together produces gibberish (`three-month` → `threemonth` would never match "three month"), so every other symbol or whitespace splits.

13 unit tests cover it, including "a query and a chunk spelling the same number give the same token" and curly vs straight apostrophes (`Apple’s` = `Apple's`).

**Result.** The answer table's BM25 rank improved on all 4 test questions: 8→5, 7→1, 2→1, and not in the top 20 → 6.

### 5. Smaller fixes

- **Metadata:** form and year were hardcoded (`"10-K/Q"`, `"2023"`), so every chunk carried the wrong labels. They now come from EDGAR: the real form and the report date.
- **Stale index:** the index held 224 vectors while the chunk file had 501. The pipeline now rebuilds the index itself, and stops *before writing anything* if a run produces 0 chunks.
- **Dense index:** added BGE's query prefix. Normalization turned out not to matter: the model already outputs unit vectors, and for unit vectors L2 distance and inner product rank identically (‖a−b‖² = 2 − 2a·b).
- **Dependencies:** removed 11 unused packages from `requirements.txt`, added 6 missing ones, and pinned exact versions.
- **API:** removed a dead monkeypatch for a library the API never imports.

### 6. Footers were leaking back in through table captions

The benchmark's error analysis showed the dividends question losing to a chunk whose caption read `Apple Inc. | 2026 Form 10-K | 30`. Captions were built while parsing, but the footer filter ran after parsing, so a footer right before a table became part of its caption: 11 of 78 table pieces. One definition of "footer" is now shared by the filter and the caption builder. **Result:** 0 polluted captions, and the system's Hit@3 rose **0.75 → 0.84**: a few footer-carrying chunks had been pulling in dense search for nearly every Apple question.

### 7. "Q3 of fiscal 2026" never appears in a filing

The filing says "Three Months Ended June 27, 2026". Mapping one to the other needs the company's fiscal calendar (Apple's year ends in September, Microsoft's in June), which no embedding model or keyword index knows. The calendar is built from each company's own XBRL data (each filing is tagged with its fiscal year and period), and questions are rewritten before retrieval (`Q3 FY26`, `the third quarter of fiscal year 2026`, `FY2026 Q3` all handled; unknown periods are left alone). The LLM also gets the translation, since a 3B model can't make it either. Results are in [Evaluation](#evaluation).

---

## Evaluation

### The benchmark

SEC publishes every reported figure as machine-readable XBRL data: a concept (`NetIncomeLoss`), a value, the period it covers, and the filing it came from. That gives questions with **exact, known answers**, generated without hand labelling (`src/evaluation/build_benchmark.py`):

| set | size | example |
|---|---|---|
| answerable | 87 | *What was Apple's operating income for the three months ended June 27, 2026?* → $35,695 million |
| must refuse | 48 | wrong company (*Microsoft's*…), future period (*fiscal year ended September 25, 2027*), period not in the index (*fiscal 2020*) |
| everyday wording (held out, never tuned on) | 87 | *What was Apple's operating profit in Q3 of fiscal 2026?* (same answers) |

The question count is set by what is indexed (15 metrics × the periods in two filings), not padded. Gold chunks (chunks that contain the answer) are found at evaluation time from the filing's own number format, so the benchmark stays valid when the pipeline changes.

### Retrieval: which stage earns its place?

Hit@3 = the answer is in the 3 chunks the LLM sees.

| stage | exact wording | everyday wording |
|---|---|---|
| BM25 only | **0.90** | 0.05 |
| dense only | 0.43 | 0.14 |
| hybrid (RRF) | 0.83 | **0.33** |
| hybrid + reranker *(the system)* | 0.84 | 0.16 |

- On the filing's exact wording, BM25 alone is best: the questions share their words with the chunks.
- On everyday wording BM25 collapses, and fusing it with dense search more than doubles the best single retriever. That is the case for hybrid retrieval, measured.
- The reranker looked harmful on everyday wording. A diagnostic (rewording only the metric, or only the period) showed it handles synonyms well ("revenue" ≈ "net sales": Hit@3 0.48 → 0.63) and fails only on fiscal periods, which it can't compute. Fixing the periods instead of removing the reranker keeps both gains.

### Ablation: what each fix was worth

The pipeline rebuilt at earlier commits (each in its own git worktree, with its own code) and scored on the same 87 questions:

| version | Hit@3 | MRR |
|---|---|---|
| before the footer filter | **0.00** | 0.005 |
| + footer filter | 0.00 | 0.012 |
| + tables rebuilt from the raw HTML | **0.75** | 0.571 |
| + BM25 tokenizer | 0.75 | 0.568 |
| + caption-footer fix *(current)* | **0.84** | 0.600 |

- With the original table parsing, the answer was in the index for all 87 questions but reached the top 3 for none of them.
- The steps are cumulative, so order matters: the footer filter shows no gain on its own because, with tables still broken, there was nothing for it to unblock.
- The BM25 tokenizer improved BM25's own rankings but did not change the full system's Hit@3 on this benchmark.

### Fiscal-period rewriting

![Hit@3 by question wording, before and after period rewriting](reports/retrieval_by_wording.png)

Caveat: the everyday-wording questions were generated with templates, and the rewriter handles those phrasings, so this is an upper bound for real users. Unrecognised wording is left untouched rather than guessed.

### End to end: the LLM's answers

llama3.2 (3B, local) on the system as deployed. An answer is graded **correct** only if its final figure is the XBRL value (within rounding; "$109.4 billion" counts). A lenient grader that accepted the value anywhere in the answer over-credited answers that quote the right figure and then compute a different one.

| | exact wording | everyday wording | + period hint for the LLM |
|---|---|---|---|
| correct | **80.5%** | 48.3% | **54.0%** |
| correct when the answer reached the LLM | **95.9%** | 74.5% | 83.6% |
| wrong figure | 4.6% | 13.8% | 11.5% |
| refused | 14.9% | 36.8% | 34.5% |

| must-refuse category | refused |
|---|---|
| wrong company (retrieval *will* return Apple's figures) | **12/12** |
| future period | **24/24** |
| period not in the index | **12/12** |

- When retrieval misses, the model mostly refuses instead of guessing (12 of 14 misses on exact wording).
- Its errors are instructive: computing "operating income" as net sales minus operating expenses, reading "cost of revenue" as net sales minus cost of sales, quoting dividends *per share* as total dividends. These are what the planned numeric guard has to catch.

Every number above is a CSV in `reports/`, and each one can be regenerated with the commands in [Quickstart](#quickstart).

---

## Design decisions

- **Hybrid retrieval (dense + BM25).** Dense embeddings match *meaning* ("revenue" ≈ "net sales"), but they're weak on exact identifiers and figures. BM25 matches exact words and numbers (`109,417`, `R&D`) but misses paraphrases. Financial questions need both.
- **Fusing with RRF.** Reciprocal Rank Fusion combines the two lists by **rank**, not score (each chunk scores Σ 1/(k + rank)). Cosine similarities and BM25 scores live on incompatible scales, and RRF sidesteps normalizing them. `k = 60` is the standard constant and it's a hyperparameter; the Phase 1 benchmark will test whether it's the right one here.
- **Cross-encoder reranking, only on the top 15.** A cross-encoder reads the question and the chunk *together*, so it judges relevance far better than comparing two separately computed vectors. It's too slow to run over the whole index, so it only reranks what fusion already shortlisted. In practice, it was also what kept the footer noise (problem 1) away from the LLM most of the time.
- **Tables as self-describing lines, not markdown grids.** Embedding models are trained on sentences, not on pipes and empty cells. A line like `Net sales: Products: Three Months Ended June 27, 2026: $78,678` carries its row, parent row and column labels with the value. That's also what makes splitting safe: any piece still makes sense on its own.
- **Investigate before fixing.** Twice, the obvious guess was wrong. The section bug wasn't the regex, and the "unnormalized embeddings" were already unit length. Each fix here started with printing real data and measuring.
- **Fully local.** Llama 3.2 through Ollama, local embedding and reranking models. It costs nothing to run, and no filing or question leaves the machine.

---

## Known limitations and roadmap

Current limitations, and what's planned for each:

- **Small scale.** 1 company and 2 filings (~440 chunks), so the benchmark has 87 answerable questions. → Scale to ~30 companies × ~8 filings, with incremental ingestion (skip filings already indexed).
- **Templated questions.** The benchmark's questions come from templates, and the everyday-wording set shares phrasing with the period rewriter. → Add hand-written questions (and qualitative ones about risks and segments) as a second held-out set.
- **Everyday metric names.** With periods fixed, answers reach the LLM 63% of the time on everyday wording vs 84% on the filing's wording; the gap is synonyms ("revenue", "SG&A"). → Metadata filtering by form and period before search, and a reranker suited to financial tables.
- **Blocking API.** `/ask` is declared `async` but makes blocking calls (embedding, FAISS, reranker, LLM), so concurrent requests run one at a time. → Fix it, then load-test p50/p95 latency at 1, 5 and 20 concurrent users, before and after.
- **No numeric hallucination check.** About 5–12% of answers state a wrong figure, often a correct number followed by a wrong calculation. → After generation, check that every number in the answer appears in the chunk it cites, and measure the wrong-figure rate before and after.
- **Packaging.** → Docker / `docker compose up`, and GitHub Actions running the tests on every push.

---

## Tech stack

| Component | Technology |
|---|---|
| Data source | SEC EDGAR submissions API |
| Parsing | `unstructured` (text, document order) + `pandas.read_html` on the raw tables |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers) |
| Sparse search | `rank-bm25` with a custom tokenizer |
| Vector index | FAISS `IndexFlatIP` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Llama 3.2 via Ollama (local, OpenAI-compatible API) |
| API | FastAPI, Uvicorn, Pydantic |
| Tests | pytest |

---

## Repository structure

```text
├── run_pipeline.py              # download → parse → validate → chunk → index
├── src/
│   ├── ingestion/
│   │   ├── sec_downloader.py    # EDGAR API: ticker → CIK → filings (+ form, report date)
│   │   ├── html_parser.py       # text blocks, Part/Item tracking, footer filter, table → lines
│   │   ├── table_cleaning.py    # match tables to raw HTML, fix colspan alignment
│   │   ├── validation.py        # quality gate per filing
│   │   ├── chunking_engine.py   # text splitter; table splitting with caption headers
│   │   └── xbrl.py              # SEC XBRL company facts (cached)
│   ├── indexing/
│   │   ├── indexer.py           # FAISS + BM25 indices
│   │   └── tokenizer.py         # the one BM25 tokenizer (index + query)
│   ├── retrieval/
│   │   ├── retriever.py         # dense + BM25 → RRF → cross-encoder rerank
│   │   ├── fusion.py            # reciprocal rank fusion (pure function)
│   │   └── query_rewriter.py    # fiscal calendar from XBRL; "Q3 FY26" → the filing's wording
│   ├── generation/generator.py  # grounded prompt, citations, refusal fallback
│   ├── evaluation/
│   │   ├── build_benchmark.py   # questions with exact answers from XBRL; gold chunks
│   │   ├── evaluate_retrieval.py# Hit@k / MRR per stage, exact and everyday wording
│   │   ├── evaluate_answers.py  # end-to-end answers: correct / wrong / refused
│   │   ├── answer_checks.py     # pull amounts out of answers, strict and lenient grading
│   │   ├── regrade_answers.py   # re-grade saved answers without calling the LLM
│   │   ├── ablation.py          # rebuild old commits, score them on the same benchmark
│   │   ├── make_charts.py       # README chart
│   │   └── evaluator.py         # legacy RAGAS check (superseded)
│   └── api/main.py              # FastAPI POST /ask
├── reports/                     # every evaluation result as CSV, plus the chart
├── tests/                       # pytest unit tests
└── requirements.txt             # pinned
```

---

## Quickstart

Requires Python 3.12 and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Prabhav-Pradeep/RAG_SEC_finance_bro_type_shii.git
cd RAG_SEC_finance_bro_type_shii

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.2

# SEC requires a name and contact email on automated requests
cp .env.example .env              # then edit SEC_USER_AGENT in .env

# Download the filings, build chunks and indices (data/ is not in the repo)
python run_pipeline.py

# Run the tests
python -m pytest tests -q

# Evaluate (results go to reports/)
python -m src.evaluation.evaluate_retrieval                          # exact wording
python -m src.evaluation.evaluate_retrieval --paraphrased --rewrite  # everyday wording, with period rewriting
python -m src.evaluation.evaluate_answers                            # end to end with the LLM (~20 s/answer on CPU)

# Start the API, then open http://127.0.0.1:8000/docs
uvicorn src.api.main:app
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"query": "What were Apple total net sales in the quarter ended June 27, 2026?"}'
```

---

## Demo

**Server startup:**

![Server startup log](assets/server-startup.png)

**Swagger UI walkthrough:**

![FastAPI docs demo](assets/gif.gif)
