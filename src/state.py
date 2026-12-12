"""Graph state: the single shared dictionary every node reads from and writes to.

LangGraph merges whatever a node returns into this state. `total=False` means a
field may be missing until some node fills it in (e.g. `brief` only exists at the end).
"""
from typing import Any, Dict, List, TypedDict


class State(TypedDict, total=False):
    # --- Step 1: the hiring request, exactly as the user gave it ---
    role: str                     # e.g. "Data Analyst"
    location: str                 # e.g. "Bangalore"
    details: str                  # optional: seniority, remote/on-site, currency...

    # --- Step 2: clarification (human-in-the-loop) ---
    is_clear: bool                # decision flag used by the first conditional edge
    clarifying_questions: List[str]   # 1-3 questions shown to the user at the pause
    user_answers: str             # the user's reply, added when the graph resumes
    request_resolved: bool        # False if the request is still ambiguous after the answers; caps confidence at Medium

    # --- Step 3: search + fetch ---
    search_plan: Dict[str, Any]   # title variants, location, country code, date range, target count
    postings: List[Dict[str, Any]]    # relevant, deduplicated job postings gathered so far
    retry_count: int              # how many times we have broadened the search (max 2)
    fetch_errors: List[str]       # API/tool problems, reported later in the run notes

    # --- Steps 4-5: analysis + output ---
    analysis: Dict[str, Any]      # computed numbers: recency, employers, salary stats, skills counts
    brief: Dict[str, Any]         # the final structured market brief (MarketBrief as a dict, i.e. the JSON)
    brief_markdown: str           # the same brief rendered as readable Markdown
    run_notes: List[str]          # human-readable log: questions asked, assumptions, fallbacks
