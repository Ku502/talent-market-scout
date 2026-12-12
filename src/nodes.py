"""The graph's nodes. Each node is a plain function: state in -> dict of state updates out."""
import os
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .schemas import ClarityCheck, SearchPlan
from .tools import SUPPORTED_COUNTRIES, search_jobs

MIN_POSTINGS = 20      # below this we call the result "too few" and try to broaden
MAX_RETRIES = 2        # at most two broadening attempts, then continue with what we have
MAX_TOOL_CALLS = 4     # cap tool calls per fetch round (protects API rate limits)


def get_llm():
    """Build the chat model. Swap provider here only; nothing else in the code cares."""
    from langchain_groq import ChatGroq

    return ChatGroq(model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"), temperature=0)


# --------------------------------------------------------------------------- helpers
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def dedupe(postings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate postings (same title + company + location, ignoring case/spacing)."""
    seen, unique = set(), []
    for p in postings:
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    return unique


def _run_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "search_jobs":
        return search_jobs.invoke(args)
    return {"ok": False, "error": f"model asked for unknown tool '{name}'"}


# --------------------------------------------------------------------------- nodes
def intake(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 1: store the request and initialise counters."""
    return {
        "retry_count": 0,
        "postings": [],
        "fetch_errors": [],
        "run_notes": [f"Request received: role='{state.get('role')}', location='{state.get('location')}'"],
    }


def check_clarity(state: Dict[str, Any]) -> Dict[str, Any]:
    """Decide whether the request is specific enough. The routing happens on the edge after this."""
    system = (
        "You check hiring requests before a job-market search. A request is CLEAR if the role names a "
        "specific occupation and the location is a specific place (city, state or country). "
        "It is NOT clear if the role is generic (e.g. 'Engineer' could be software, civil or mechanical; "
        "'Manager' of what?) or the location is ambiguous (e.g. 'Texas' - whole state or one city? "
        "'Springfield' - which one?). If not clear, write 1-3 short targeted questions. Do not ask about "
        "things that are already stated or irrelevant to a job search."
    )
    human = (
        f"Role: {state.get('role')}\nLocation: {state.get('location')}\n"
        f"Details: {state.get('details') or '(none)'}"
    )
    result: ClarityCheck = get_llm().with_structured_output(ClarityCheck).invoke(
        [SystemMessage(content=system), HumanMessage(content=human)]
    )
    questions = result.questions[:3] if not result.is_clear else []
    if not result.is_clear and not questions:  # model said "unclear" but asked nothing: use a safe default
        questions = ["Can you be more specific about the exact job title and the city or region?"]
    return {"is_clear": result.is_clear, "clarifying_questions": questions}


def clarify(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 2 (human-in-the-loop). interrupt() PAUSES the graph and surfaces the questions.

    The checkpointer saves the state. When the caller resumes with Command(resume=answer),
    this node runs again from the top and interrupt() returns the answer instead of pausing.
    """
    questions = state.get("clarifying_questions", [])
    answers = interrupt({"questions": questions})
    return {
        "user_answers": str(answers),
        "run_notes": state.get("run_notes", [])
        + [f"Asked: {questions}", f"User answered: {answers}"],
    }


def plan_search(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 3a: draft (or broaden) the search plan."""
    retry = state.get("retry_count", 0)
    system = (
        "You plan job-posting searches for a hiring-market report. Produce 2-4 job-title variants, the "
        "location to search, the Adzuna country code, a date range and a target number of postings."
    )
    if retry > 0:
        system += (
            f"\nThe previous search returned too few postings (broadening attempt {retry} of {MAX_RETRIES}). "
            "BROADEN it: add more title synonyms or related titles, widen the location (city -> state/region -> "
            "country) and extend max_days_old (30 -> 60 -> 90). Previous plan: "
            f"{state.get('search_plan')}"
        )
    human = (
        f"Role: {state.get('role')}\nLocation: {state.get('location')}\n"
        f"Details: {state.get('details') or '(none)'}\n"
        f"Clarifying answers from the user: {state.get('user_answers') or '(none needed)'}"
    )
    plan: SearchPlan = get_llm().with_structured_output(SearchPlan).invoke(
        [SystemMessage(content=system), HumanMessage(content=human)]
    )
    plan_dict = plan.model_dump()
    if plan_dict["country"].lower() not in SUPPORTED_COUNTRIES:
        plan_dict["country"] = "in"
    plan_dict["country"] = plan_dict["country"].lower()
    return {
        "search_plan": plan_dict,
        "run_notes": state.get("run_notes", []) + [f"Search plan (attempt {retry + 1}): {plan_dict}"],
    }


def fetch_postings(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 3b: the model decides which tool calls to make; we execute them, then dedupe."""
    plan = state["search_plan"]
    notes, errors = [], list(state.get("fetch_errors", []))

    system = (
        "You gather job postings. Call the search_jobs tool to collect postings for the plan below. "
        "Make one call per title variant (max 4 calls), using the plan's location, country and max_days_old."
    )
    calls: List[Dict[str, Any]] = []
    try:
        ai = get_llm().bind_tools([search_jobs]).invoke(
            [SystemMessage(content=system), HumanMessage(content=str(plan))]
        )
        calls = list(ai.tool_calls or [])[:MAX_TOOL_CALLS]
    except Exception as exc:  # e.g. malformed tool call from the model
        errors.append(f"Model tool-calling failed: {type(exc).__name__}: {exc}")

    if not calls:  # fallback: deterministic calls so a flaky model cannot break the run
        notes.append("Model made no usable tool calls; used a deterministic fallback search.")
        calls = [{"name": "search_jobs", "args": {"what": t}} for t in plan["title_variants"][:MAX_TOOL_CALLS]]

    fetched: List[Dict[str, Any]] = []
    for call in calls:
        args = dict(call.get("args") or {})
        args.setdefault("where", plan["location"])
        args.setdefault("max_days_old", plan["max_days_old"])
        if str(args.get("country", "")).lower() not in SUPPORTED_COUNTRIES:
            args["country"] = plan["country"]  # model gave a bad country: trust the plan
        result = _run_tool(call.get("name", ""), args)
        if result.get("ok"):
            fetched.extend(result["jobs"])
        else:
            errors.append(f"search_jobs({args.get('what')!r}) failed: {result.get('error')}")

    merged = dedupe(state.get("postings", []) + fetched)
    notes.append(f"Fetched {len(fetched)} postings this round; {len(merged)} unique in total.")
    return {
        "postings": merged,
        "fetch_errors": errors,
        "run_notes": state.get("run_notes", []) + notes,
    }


def broaden(state: Dict[str, Any]) -> Dict[str, Any]:
    """Bookkeeping node: count the retry, then the graph loops back to plan_search."""
    attempt = state.get("retry_count", 0) + 1
    return {
        "retry_count": attempt,
        "run_notes": state.get("run_notes", [])
        + [f"Only {len(state.get('postings', []))} postings (< {MIN_POSTINGS}); broadening search, attempt {attempt}/{MAX_RETRIES}."],
    }


def analyse(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 4 - DAY 2 STUB: real analysis (demand, pay, skills, batching) goes here."""
    n = len(state.get("postings", []))
    notes = list(state.get("run_notes", []))
    if n < MIN_POSTINGS:
        notes.append(f"Continuing with only {n} postings after {state.get('retry_count', 0)} broadening attempt(s); evidence is thin.")
    return {"analysis": {"posting_count": n}, "run_notes": notes}


def write_brief(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 5 - DAY 2 STUB: will produce the structured brief through a Pydantic model."""
    return {
        "brief": {
            "status": "Day 1 stub - real brief is built on Day 2",
            "postings_analysed": state.get("analysis", {}).get("posting_count", 0),
            "sample_titles": [p["title"] for p in state.get("postings", [])[:5]],
            "fetch_errors": state.get("fetch_errors", []),
            "run_notes": state.get("run_notes", []),
        }
    }
