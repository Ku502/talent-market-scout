"""Graph tests with a fake LLM and fake jobs API: no keys or network needed.

They prove the wiring: the clarify pause/resume, skipping it, the retry loop, and that the
brief is built end to end (including skills batching and the failure fallbacks).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from src import nodes  # noqa: E402
from src.graph import build_graph  # noqa: E402
from src.schemas import BriefNarrative, ClarityCheck, PostingSkills, SearchPlan, SkillsBatch  # noqa: E402
from src.tools import parse_job  # noqa: E402


class FakeStructured:
    def __init__(self, llm, schema):
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        self.llm.structured_calls[self.schema.__name__] = self.llm.structured_calls.get(self.schema.__name__, 0) + 1
        if self.schema is ClarityCheck:
            if self.llm.clear:
                return ClarityCheck(is_clear=True, questions=[])
            return ClarityCheck(is_clear=False, questions=["Which type of engineer?", "Whole state or one city?"])
        if self.schema is SearchPlan:
            plan = SearchPlan(title_variants=["Data Analyst", "Business Analyst"], location="Bangalore", country="in")
            if self.llm.vague:
                plan.request_resolved = False
                plan.assumptions = ["The user's answer was vague, so Data and Business Analyst were both searched."]
            return plan
        if self.schema is SkillsBatch:
            if self.llm.skills_fail:
                raise ValueError("malformed output")
            count = messages[1].content.count("\n") + 1
            return SkillsBatch(results=[PostingSkills(index=i, skills=["SQL", "Postgres"]) for i in range(count)])
        if self.schema is BriefNarrative:
            if self.llm.narrative_fail:
                raise ValueError("malformed output")
            return BriefNarrative(summary="Test summary.", suggested_title="Data Analyst", outlook="Competitive", outlook_reason="Many employers.")
        raise AssertionError(f"unexpected schema {self.schema}")


class FakeToolLLM:
    def invoke(self, messages):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst"}, "id": "1"}])


class FakeLLM:
    structured_calls: dict = {}

    def __init__(self, clear=True, skills_fail=False, narrative_fail=False, vague=False):
        self.clear, self.skills_fail, self.narrative_fail, self.vague = clear, skills_fail, narrative_fail, vague
        self.structured_calls = {}

    def with_structured_output(self, schema):
        return FakeStructured(self, schema)

    def bind_tools(self, tools):
        return FakeToolLLM()


class FakeSearch:
    """Returns `per_call` brand-new postings each call so we can control how many we 'find'."""

    def __init__(self, per_call, with_salary=True):
        self.per_call, self.calls, self.with_salary = per_call, 0, with_salary

    def invoke(self, args):
        self.calls += 1
        jobs = [
            {
                "id": f"{self.calls}-{i}", "title": f"Data Analyst {self.calls}-{i}", "company": f"Co{i % 5}",
                "location": "Bangalore", "description": "SQL and Python", "created": "2026-12-10T00:00:00Z",
                "salary_min": 800000 + i * 1000 if self.with_salary else None,
                "salary_max": 1000000 + i * 1000 if self.with_salary else None,
                "salary_is_predicted": False,
            }
            for i in range(self.per_call)
        ]
        return {"ok": True, "count": len(jobs), "jobs": jobs}


def run_graph(monkeypatch, llm, search, thread="t"):
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", search)
    monkeypatch.setattr(nodes.time, "sleep", lambda s: None)  # don't wait during retries
    return build_graph(MemorySaver()).invoke(
        {"role": "Data Analyst", "location": "Bangalore"}, {"configurable": {"thread_id": thread}}
    )


# ---------------------------------------------------------------- Day 1: wiring
def test_clear_request_skips_pause_and_builds_brief(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=30), "t1")
    assert "__interrupt__" not in result
    assert result["retry_count"] == 0
    brief = result["brief"]
    assert brief["hiring_outlook"]["rating"] == "Competitive"
    assert brief["recommendations"]["salary_band"].startswith("INR ")
    assert {"SQL", "PostgreSQL"} <= set(brief["recommendations"]["top_skills"])  # tied counts, so order is arbitrary
    assert {i["confidence"] for i in brief["insights"]} <= {"High", "Medium", "Low"}
    assert result["brief_markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_and_resumes(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(clear=False))
    monkeypatch.setattr(nodes, "search_jobs", FakeSearch(per_call=30))
    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t2"}}

    paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config)
    assert paused["__interrupt__"], "graph should pause"
    assert paused["__interrupt__"][0].value["questions"] == ["Which type of engineer?", "Whole state or one city?"]

    done = graph.invoke(Command(resume="Software engineer, Austin"), config)  # same thread_id
    assert "__interrupt__" not in done
    assert done["user_answers"] == "Software engineer, Austin"
    assert "brief" in done
    assert any("User answered" in n for n in done["brief"]["run_notes"])


def test_too_few_postings_retries_twice_then_continues(monkeypatch):
    fake = FakeSearch(per_call=3)
    result = run_graph(monkeypatch, FakeLLM(clear=True), fake, "t3")
    assert fake.calls == 3  # first fetch + 2 retries, never more
    assert result["retry_count"] == nodes.MAX_RETRIES
    assert result["analysis"]["relevant_postings"] == 9
    assert any("evidence is thin" in n for n in result["run_notes"])
    # With only 9 postings every insight must be Low confidence
    assert all(i["confidence"] == "Low" for i in result["brief"]["insights"])


# ---------------------------------------------------------------- Day 2: analysis + brief
def test_skills_are_batched_and_merged(monkeypatch):
    llm = FakeLLM(clear=True)
    result = run_graph(monkeypatch, llm, FakeSearch(per_call=60), "t4")
    assert result["analysis"]["skill_batches"] == 3  # 60 postings / BATCH_SIZE 25 -> 25 + 25 + 10
    assert llm.structured_calls["SkillsBatch"] == 3
    skills = {s["skill"]: s for s in result["analysis"]["skills"]}
    assert skills["PostgreSQL"]["count"] == 60  # "Postgres" merged into "PostgreSQL"
    assert skills["SQL"]["share"] == 1.0


def test_no_salary_data_is_reported_honestly(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=30, with_salary=False), "t5")
    brief = result["brief"]
    assert brief["recommendations"]["salary_band"] is None
    assert any("No posting discloses a stated salary" in i["text"] for i in brief["insights"])
    assert "Not enough disclosed pay data" in result["brief_markdown"]


def test_skills_llm_failure_falls_back_to_keywords(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True, skills_fail=True), FakeSearch(per_call=30), "t6")
    assert result["analysis"]["skills_source"] == "keyword_fallback"
    assert any(s["skill"] == "SQL" for s in result["analysis"]["skills"])  # found from the posting text
    assert any("fell back to dictionary matching" in n for n in result["brief"]["run_notes"])


def test_narrative_failure_uses_template(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True, narrative_fail=True), FakeSearch(per_call=30), "t7")
    assert any("Narrative generation failed" in n for n in result["brief"]["run_notes"])
    assert result["brief"]["summary"]  # still produced a brief


def test_zero_postings_still_returns_a_brief(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=0), "t8")
    assert result["analysis"]["relevant_postings"] == 0
    assert result["brief"]["hiring_outlook"]["rating"] == "Hard to fill"
    assert result["brief"]["insights"][0]["confidence"] == "Low"


def test_vague_answer_states_assumptions_and_caps_confidence(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True, vague=True), FakeSearch(per_call=30), "t9")
    insights = result["brief"]["insights"]
    assert "ambiguous" in insights[0]["text"]                       # caveat comes first
    assert all(i["confidence"] != "High" for i in insights)        # 30 postings would normally be High
    notes = result["brief"]["run_notes"]
    assert any(n.startswith("Assumption:") for n in notes)
    assert any("capped at Medium" in n for n in notes)


def test_broadened_search_is_disclosed_and_caps_confidence(monkeypatch):
    # 18 postings per fetch: the first round (18 < 20) triggers one broadening, giving 36 postings.
    # 36 postings would normally be High confidence.
    result = run_graph(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=18), "t11")
    assert result["retry_count"] == 1
    insights = result["brief"]["insights"]
    assert "broadened 1 time(s)" in insights[0]["text"]
    assert "requested: 'Bangalore'" in insights[0]["text"]
    assert all(i["confidence"] != "High" for i in insights)


def test_resolved_request_keeps_high_confidence(monkeypatch):
    result = run_graph(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=30), "t10")
    assert any(i["confidence"] == "High" for i in result["brief"]["insights"])
    assert not any("ambiguous" in i["text"] for i in result["brief"]["insights"])


def test_dedupe_and_parse():
    a = {"title": "Data  Analyst", "company": "Acme", "location": "Pune"}
    b = {"title": "data analyst", "company": "ACME", "location": "pune"}
    assert len(nodes.dedupe([a, b, {**a, "company": "Other"}])) == 2
    job = parse_job({"id": 1, "title": "X", "company": {"display_name": "C"}, "salary_is_predicted": "1"})
    assert job["company"] == "C" and job["salary_is_predicted"] is True
