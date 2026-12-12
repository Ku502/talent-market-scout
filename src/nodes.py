"""The graph's nodes. Each node is a plain function: state in -> dict of state updates out."""
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from . import analysis as an
from .render import brief_to_markdown
from .schemas import (
    BriefNarrative,
    ClarityCheck,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    SearchPlan,
    SkillsBatch,
)
from .tools import SUPPORTED_COUNTRIES, search_jobs

MIN_POSTINGS = 20      # below this we call the result "too few" and try to broaden
MAX_RETRIES = 2        # at most two broadening attempts, then continue with what we have
MAX_TOOL_CALLS = 4     # cap tool calls per fetch round (protects API rate limits)
BATCH_SIZE = 25        # postings per LLM call when extracting skills (keeps each call well inside the context window)


def get_llm():
    """Build the chat model. Swap provider here only; nothing else in the code cares."""
    from langchain_groq import ChatGroq

    return ChatGroq(model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"), temperature=0)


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


def structured_call(schema, messages, attempts: int = 3):
    """Ask the LLM for output in the shape of a Pydantic model; retry if it returns malformed output."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return get_llm().with_structured_output(schema).invoke(messages)
        except Exception as exc:  # malformed JSON, schema mismatch, transient API error...
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last_exc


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
    result: ClarityCheck = structured_call(
        ClarityCheck, [SystemMessage(content=system), HumanMessage(content=human)]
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
        "location to search, the Adzuna country code, a date range and a target number of postings. "
        "If the user's answers are vague or missing (for example 'whatever' or 'any'), or the role still covers "
        "several unrelated occupations, do not silently pick one: cover the likely interpretations in the title "
        "variants, write each assumption you made in 'assumptions', and set request_resolved to false."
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
    plan: SearchPlan = structured_call(SearchPlan, [SystemMessage(content=system), HumanMessage(content=human)])
    plan_dict = plan.model_dump()
    if plan_dict["country"].lower() not in SUPPORTED_COUNTRIES:
        plan_dict["country"] = "in"
    plan_dict["country"] = plan_dict["country"].lower()
    notes = [f"Search plan (attempt {retry + 1}): {plan_dict}"]
    update: Dict[str, Any] = {"search_plan": plan_dict}
    if retry == 0:  # judge the request once; broadening retries must not flip this flag
        update["request_resolved"] = plan.request_resolved
        notes += [f"Assumption: {a}" for a in plan.assumptions]
        if not plan.request_resolved:
            notes.append("Request stayed ambiguous after clarification, so several interpretations were searched; confidence is capped at Medium.")
    update["run_notes"] = state.get("run_notes", []) + notes
    return update


def fetch_postings(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 3b: the model decides which tool calls to make; we execute them, dedupe, keep relevant ones."""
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

    # Keep only postings whose title matches one of the planned title variants.
    relevant = [p for p in fetched if an.is_relevant(p.get("title", ""), plan["title_variants"])]
    merged = dedupe(state.get("postings", []) + relevant)
    notes.append(
        f"Fetched {len(fetched)} postings this round; {len(relevant)} relevant to the title variants; "
        f"{len(merged)} unique relevant in total."
    )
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
        + [f"Only {len(state.get('postings', []))} relevant postings (< {MIN_POSTINGS}); broadening search, attempt {attempt}/{MAX_RETRIES}."],
    }


# --------------------------------------------------------------------------- step 4: analyse
def extract_skills(postings: List[Dict[str, Any]]) -> Tuple[List[List[str]], str, int]:
    """Ask the LLM which skills each posting mentions, in batches of BATCH_SIZE.

    Batching keeps every call small, so 500 postings never overflow the context window; we simply
    make more calls and merge the per-posting results. If a batch fails (after retries), we fall back
    to dictionary matching for that batch instead of crashing.
    Returns (skills per posting, source label, number of batches).
    """
    system = (
        "You read job postings and list the skills each one explicitly mentions: tools, programming "
        "languages, platforms, methods. Use short standard names (e.g. 'SQL', 'Power BI'). Only include "
        "skills that appear in the text; never invent any. Return one entry per posting, using its [number]."
    )
    per_posting: List[List[str]] = []
    used_llm = used_fallback = False
    batches = 0
    for start in range(0, len(postings), BATCH_SIZE):
        batch = postings[start:start + BATCH_SIZE]
        batches += 1
        listing = "\n".join(
            f"[{i}] {p.get('title', '')} | {(p.get('description') or '')[:600]}".replace("\n", " ")
            for i, p in enumerate(batch)
        )
        got: Dict[int, List[str]] = {}
        try:
            result: SkillsBatch = structured_call(SkillsBatch, [SystemMessage(content=system), HumanMessage(content=listing)])
            got = {r.index: r.skills for r in result.results if 0 <= r.index < len(batch)}
            used_llm = True
        except Exception:
            pass
        for i, p in enumerate(batch):
            if i in got:
                per_posting.append(got[i])
            else:
                per_posting.append(sorted(an.keyword_skills(f"{p.get('title', '')} {p.get('description', '')}")))
                used_fallback = True
    source = "none" if not postings else "llm" if used_llm and not used_fallback else "llm+keyword_fallback" if used_llm else "keyword_fallback"
    return per_posting, source, batches


def analyse(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 4: compute demand, compensation and skills. Numbers come from code in analysis.py."""
    postings = state.get("postings", [])
    plan = state.get("search_plan", {}) or {}
    n = len(postings)
    notes = list(state.get("run_notes", []))
    currency = an.CURRENCY_BY_COUNTRY.get(plan.get("country", ""), "")

    per_posting, source, batches = extract_skills(postings)
    result = {
        "relevant_postings": n,
        "search_location": plan.get("location"),
        "max_days_old": plan.get("max_days_old"),
        "recency": an.recency_stats(postings),
        "top_employers": an.top_employers(postings),
        "employers_named": an.employers_named(postings),
        "salary": an.salary_stats(postings, currency),
        "skills": an.count_skills(per_posting, n),
        "skills_source": source,
        "skill_batches": batches,
        "request_resolved": state.get("request_resolved", True),
        "broadened": state.get("retry_count", 0),
        "requested_location": state.get("location"),
    }

    if n < MIN_POSTINGS:
        notes.append(f"Continuing with only {n} postings after {state.get('retry_count', 0)} broadening attempt(s); evidence is thin.")
    notes.append(f"Skills extracted in {batches} batch(es) of up to {BATCH_SIZE} postings (method: {source}).")
    if source in ("llm+keyword_fallback", "keyword_fallback"):
        notes.append("Some skill extraction fell back to dictionary matching because the LLM output was unusable.")
    sal = result["salary"]
    notes.append(
        f"Pay: {sal['disclosed_count']} of {n} postings state a salary (predicted salaries ignored); "
        f"amounts are annual {currency or 'local currency'} as reported by Adzuna."
    )
    return {"analysis": result, "run_notes": notes}


# --------------------------------------------------------------------------- step 5: brief
def _fallback_narrative(state: Dict[str, Any], analysis: Dict[str, Any]) -> BriefNarrative:
    """Used if the LLM cannot produce the narrative: plain template, flagged in the run notes."""
    n = analysis.get("relevant_postings", 0)
    plan = state.get("search_plan", {}) or {}
    return BriefNarrative(
        summary=f"{n} relevant postings were analysed for {state.get('role')} in {state.get('location')}. See the insights for demand, pay and skills.",
        suggested_title=(plan.get("title_variants") or [state.get("role", "")])[0],
        outlook="Competitive",
        outlook_reason="Default rating: the narrative step failed, so this was not judged from the evidence.",
    )


def write_brief(state: Dict[str, Any]) -> Dict[str, Any]:
    """Step 5: build the brief. Insights, skills and salary band come from code; the LLM writes
    only the summary, suggested title and hiring outlook, from the computed facts."""
    analysis = state.get("analysis", {})
    notes = list(state.get("run_notes", []))
    n = analysis.get("relevant_postings", 0)
    insights = an.build_insights(analysis)

    if n == 0:
        narrative = BriefNarrative(
            summary=f"No relevant postings were found for {state.get('role')} in {state.get('location')}, so no market view can be given.",
            suggested_title=state.get("role", ""),
            outlook="Hard to fill",
            outlook_reason="No postings found: treat as unknown or very niche; the evidence is too thin to judge.",
        )
    else:
        system = (
            "You write a short talent-market brief for a customer success manager. Use ONLY the facts in the JSON; "
            "do not invent numbers or employers. Pick exactly one hiring outlook:\n"
            "- Favourable: plenty of talent relative to demand; standard pay is competitive.\n"
            "- Competitive: many employers chasing the same profile; pay and ad quality matter.\n"
            "- Hard to fill: scarce talent or high demand; expect long time-to-hire or premium pay.\n"
            "Give a one-line reason that cites a fact. Suggest one job title that matches the titles most seen. "
            "If request_resolved is false, say in the summary that the request stayed ambiguous and the figures "
            "mix several roles."
        )
        facts = {
            "request": {"role": state.get("role"), "location": state.get("location"), "details": state.get("details"), "clarification": state.get("user_answers")},
            "searched_titles": (state.get("search_plan") or {}).get("title_variants"),
            "sample_titles": [p.get("title") for p in state.get("postings", [])[:15]],
            "analysis": analysis,
            "insights": insights,
        }
        try:
            narrative = structured_call(
                BriefNarrative, [SystemMessage(content=system), HumanMessage(content=json.dumps(facts, ensure_ascii=False, default=str))]
            )
        except Exception as exc:
            narrative = _fallback_narrative(state, analysis)
            notes.append(f"Narrative generation failed ({type(exc).__name__}); used a template summary and a default outlook.")

    if state.get("fetch_errors"):
        notes.append(f"{len(state['fetch_errors'])} fetch problem(s): " + "; ".join(state["fetch_errors"][:3]))

    brief = MarketBrief(
        summary=narrative.summary,
        insights=[Insight(**i) for i in insights],
        recommendations=Recommendations(
            suggested_title=narrative.suggested_title,
            salary_band=an.salary_band(analysis),
            top_skills=[s["skill"] for s in analysis.get("skills", [])[:8]],
        ),
        hiring_outlook=HiringOutlook(rating=narrative.outlook, reason=narrative.outlook_reason),
        run_notes=notes,
    ).model_dump()
    return {
        "brief": brief,
        "brief_markdown": brief_to_markdown(brief, state.get("role", ""), state.get("location", "")),
        "run_notes": notes,
    }
