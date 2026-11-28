"""
SEC XBRL "company facts": every figure a company has reported, in machine-readable form.
Used by serving (the fiscal calendar for query rewriting) and by the evaluation benchmark.
"""
import json
import os
import time

import requests

from src.ingestion.sec_client import sec_header

XBRL_DIR = "data/xbrl"


def load_company_facts(cik: str) -> dict:
    """cik as a 10-digit string, e.g. '0000320193'. Downloaded once, then cached in data/xbrl/."""
    os.makedirs(XBRL_DIR, exist_ok=True)
    path = os.path.join(XBRL_DIR, f"CIK{cik}.json")

    if not os.path.exists(path):
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        time.sleep(0.12)   # stay under SEC's 10 requests/second limit
        response = requests.get(url, headers=sec_header(), timeout=60)
        if response.status_code != 200:
            raise Exception(f"Failed to fetch {url}: {response.status_code}")
        with open(path, "wb") as f:
            f.write(response.content)

    with open(path, encoding="utf-8") as f:
        return json.load(f)
