"""The jobs API, exposed to the LLM as a LangChain tool.

The LLM reads the docstring + argument names to decide how to call `search_jobs`.
Network problems never raise: the tool returns {"ok": False, "error": ...} so the
graph can carry on and report the problem in the run notes.
"""
import os
import time
from typing import Any, Dict

import requests
from langchain_core.tools import tool

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
SUPPORTED_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
}
MAX_ATTEMPTS = 3


def parse_job(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the fields we need from one raw Adzuna result."""
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna sometimes *estimates* pay; "1" means predicted, not stated by the employer.
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "created": raw.get("created"),
        "contract_time": raw.get("contract_time"),
        "category": ((raw.get("category") or {}).get("label")),
        "description": (raw.get("description") or "")[:1500],
        "url": raw.get("redirect_url"),
    }


@tool
def search_jobs(
    what: str,
    where: str = "",
    country: str = "in",
    page: int = 1,
    max_days_old: int = 30,
    results_per_page: int = 50,
) -> Dict[str, Any]:
    """Search real, current job postings on the Adzuna jobs API.

    Args:
        what: Job title or keywords, e.g. "data analyst".
        where: City, state or region, e.g. "Bangalore" or "Texas". Empty = whole country.
        country: Two-letter Adzuna country code (in, us, gb, au, ca, de, fr, ...).
        page: Result page, starting at 1.
        max_days_old: Only return postings published within this many days.
        results_per_page: How many postings per page (max 50).

    Returns a dict: {"ok": True, "count": N, "jobs": [...]} or {"ok": False, "error": "..."}.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set in .env"}

    country = (country or "in").lower()
    if country not in SUPPORTED_COUNTRIES:
        return {"ok": False, "error": f"Unsupported country code '{country}'"}

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "results_per_page": min(max(results_per_page, 1), 50),
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where:
        params["where"] = where

    last_error = "unknown error"
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = requests.get(ADZUNA_URL.format(country=country, page=page), params=params, timeout=15)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code} (rate limit or server error)"
                time.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
            jobs = [parse_job(r) for r in resp.json().get("results", [])]
            return {"ok": True, "count": len(jobs), "jobs": jobs}
        except requests.Timeout:
            last_error = "request timed out"
            time.sleep(2 ** attempt)
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    return {"ok": False, "error": f"gave up after {MAX_ATTEMPTS} attempts: {last_error}"}
