"""
Builds a question-answer benchmark from SEC XBRL data.

SEC publishes every reported figure in machine-readable form ("company facts").
Each fact has a concept (e.g. NetIncomeLoss), a value, the period it covers
(start/end), and the accession number of the filing it came from. That lets us
generate questions whose correct answer is known exactly, with no hand labelling.
"""
import json
import os
import time

import requests

from src.ingestion.sec_downloader import header

XBRL_DIR = "data/xbrl"


# ---------------------------------------------------------------------------
# B1. Load company facts (downloaded once, then cached)
# ---------------------------------------------------------------------------
def load_company_facts(cik: str) -> dict:
    """cik as a 10-digit string, e.g. '0000320193'. Returns SEC's company-facts JSON."""
    os.makedirs(XBRL_DIR, exist_ok=True)
    path = os.path.join(XBRL_DIR, f"CIK{cik}.json")

    if not os.path.exists(path):
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        time.sleep(0.12)   # stay under SEC's 10 requests/second limit
        response = requests.get(url, headers=header, timeout=60)
        if response.status_code != 200:
            raise Exception(f"Failed to fetch {url}: {response.status_code}")
        with open(path, "wb") as f:
            f.write(response.content)

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def indexed_accessions(chunks_path: str = "data/processed/final_chunks.json") -> set:
    """
    Accession numbers of the filings that are actually IN THE INDEX, read from the
    chunks themselves. (Not from data/raw_filings: that folder also keeps older
    downloads the pipeline no longer processes.)
    """
    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)
    return {c["metadata"]["accession"] for c in chunks}


def facts_in_filings(company_facts: dict, accessions: set) -> list:
    """
    Flattens company facts into a list of dicts, keeping only facts reported in
    the given filings:
        {"concept", "label", "unit", "start" (None for balance-sheet items), "end", "val", "accn", "form"}
    """
    rows = []
    for concept, info in company_facts["facts"].get("us-gaap", {}).items():
        for unit, facts in info["units"].items():
            for fact in facts:
                if fact.get("accn") in accessions:
                    rows.append({
                        "concept": concept,
                        "label": info.get("label", ""),
                        "unit": unit,
                        "start": fact.get("start"),
                        "end": fact["end"],
                        "val": fact["val"],
                        "accn": fact["accn"],
                        "form": fact.get("form"),
                    })
    return rows
