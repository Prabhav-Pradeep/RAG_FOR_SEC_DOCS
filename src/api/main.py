from fastapi import FastAPI
from pydantic import BaseModel

from src.generation.generator import GroundedGenerator
from src.ingestion.sec_downloader import get_CIK_ticker
from src.ingestion.xbrl import load_company_facts
from src.retrieval.query_rewriter import fiscal_calendar, rewrite_periods
from src.retrieval.retriever import ProductionRetriever

# 1. Initialize the Server App
app = FastAPI(title="SEC Financial RAG API", version="1.0")

# 2. Load the Engine into Memory (This happens once on startup)
print("Booting up SEC Engine...")
# Fiscal calendar from SEC XBRL data, so "Q3 of fiscal 2026" can be rewritten into the filings'
# own wording ("three months ended June 27, 2026") before retrieval.
calendar = fiscal_calendar(load_company_facts(get_CIK_ticker("AAPL")))
retriever = ProductionRetriever(rewrite_query=lambda q: rewrite_periods(q, calendar))
generator = GroundedGenerator(model_name="llama3.2")
print("Engine Online!")


# 3. Define the JSON Request Structure
class QueryRequest(BaseModel):
    query: str


# 4. Create the API Endpoint
@app.post("/ask")
async def ask_rag(request: QueryRequest):
    # Retrieve top 3 chunks
    hits = retriever.retrieve(request.query, final_top_k=3)

    # Generate grounded answer (the LLM also sees the period in the filings' wording)
    result = generator.generate_answer(request.query, hits, retriever.prepare_query(request.query))

    # Return formatted JSON response
    return {
        "question": request.query,
        "answer": result["answer"],
        "sources": [hit["payload"]["metadata"] for hit in hits]
    }
