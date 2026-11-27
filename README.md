# SEC Filings RAG Engine

A fully local RAG system that answers questions about SEC 10-K and 10-Q filings (pulled from the SEC EDGAR API) with section-level citations. It combines hybrid retrieval (FAISS + BM25, fused with RRF, then a cross-encoder reranker) with financial tables rebuilt from the raw filing HTML, so every number is stored next to its row and column labels.

---

## Results so far

- **Dense retrieval was being drowned out by noise.** 18% of the index (89 of 501 chunks) was page footers like `Apple Inc. | 2026 Form 10-K | 6`; on 7 of 8 test questions, 11–20 of the dense top-20 results were footers. A company-agnostic filter now removes exactly those 89.
- **Financial tables were scrambled during parsing.** The HTML parser dropped `colspan`, putting values under the wrong period. All 46 tables are now rebuilt from the raw HTML (46/46 matched) and stored as self-describing lines; 0 table chunks exceed the 512-token embedding limit (previously 13).
- **The answer now reaches the LLM.** For *"Apple's total net sales in the quarter ended June 27, 2026"*, the answer chunk moved from dense rank 123 (never retrieved) into the final top 3, and the API answers **$109,417 million**, citing *Part I, Item 2*.
- **Citations point to real sections.** Chunks with an unknown section dropped from ~100% to 7.4%, and the remaining 7.4% is cover-page text.

*Measured on two Apple filings (FY2026 10-K, Q3 FY2026 10-Q) and checked by hand. A 150+ question benchmark with exact answers is in progress.*
i dont remember the numbers bruh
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

- **Small scale.** 1 company and 2 filings (~440 chunks). → Scale to ~30 companies × ~8 filings, with incremental ingestion (skip filings already indexed).
- **No real benchmark yet.** The numbers above come from a handful of hand-checked questions, and the existing RAGAS check is 3 questions with no ground truth. → A 150+ question benchmark with **exact answers generated from SEC XBRL data**, plus unanswerable questions to test refusals; Hit@k / MRR and answer accuracy; an ablation table so each component (BM25, dense, RRF, reranker, footer filter, table rebuild) has to earn its place with numbers.
- **Period ambiguity.** *"Cash and cash equivalents at the end of fiscal 2026"* can retrieve the 10-Q instead of the 10-K, because nothing ties "fiscal 2026" to a specific filing. → Filter by ticker, form and period *before* searching.
- **Blocking API.** `/ask` is declared `async` but makes blocking calls (embedding, FAISS, reranker, LLM), so concurrent requests run one at a time. → Fix it, then load-test p50/p95 latency at 1, 5 and 20 concurrent users, before and after.
- **No numeric hallucination check.** The prompt asks for grounded, cited answers, but nothing verifies them. → After generation, check that every number in the answer actually appears in the chunk it cites, and measure the unsupported-number rate before and after.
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
│   │   └── chunking_engine.py   # text splitter; table splitting with caption headers
│   ├── indexing/
│   │   ├── indexer.py           # FAISS + BM25 indices
│   │   └── tokenizer.py         # the one BM25 tokenizer (index + query)
│   ├── retrieval/retriever.py   # dense + BM25 → RRF → cross-encoder rerank
│   ├── generation/generator.py  # grounded prompt, citations, refusal fallback
│   ├── evaluation/evaluator.py  # RAGAS check (to be replaced by the XBRL benchmark)
│   └── api/main.py              # FastAPI POST /ask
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

# Download the filings, build chunks and indices (data/ is not in the repo)
python run_pipeline.py

# Run the tests
python -m pytest tests -q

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
