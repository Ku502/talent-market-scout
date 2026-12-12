"""Smoke tests with a fake LLM and fake jobs API: no keys or network needed.

They prove the graph wiring: the clarify pause/resume, skipping it, and the retry loop.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from src import nodes  # noqa: E402
from src.graph import build_graph  # noqa: E402
from src.schemas import ClarityCheck, SearchPlan  # noqa: E402
from src.tools import parse_job  # noqa: E402


class FakeStructured:
    def __init__(self, schema, clear):
        self.schema, self.clear = schema, clear

    def invoke(self, messages):
        if self.schema is ClarityCheck:
            if self.clear:
                return ClarityCheck(is_clear=True, questions=[])
            return ClarityCheck(is_clear=False, questions=["Which type of engineer?", "Whole state or one city?"])
        return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], location="Bangalore", country="in")


class FakeToolLLM:
    def invoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst"}, "id": "1"}],
        )


class FakeLLM:
    def __init__(self, clear=True):
        self.clear = clear

    def with_structured_output(self, schema):
        return FakeStructured(schema, self.clear)

    def bind_tools(self, tools):
        return FakeToolLLM()


class FakeSearch:
    """Returns `per_call` brand-new postings each call so we can control how many we 'find'."""

    def __init__(self, per_call):
        self.per_call, self.calls = per_call, 0

    def invoke(self, args):
        self.calls += 1
        jobs = [
            {"id": f"{self.calls}-{i}", "title": f"Data Analyst {self.calls}-{i}", "company": f"Co{i}", "location": "Bangalore"}
            for i in range(self.per_call)
        ]
        return {"ok": True, "count": len(jobs), "jobs": jobs}


def test_clear_request_skips_pause(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(clear=True))
    monkeypatch.setattr(nodes, "search_jobs", FakeSearch(per_call=30))
    result = build_graph(MemorySaver()).invoke(
        {"role": "Data Analyst", "location": "Bangalore"}, {"configurable": {"thread_id": "t1"}}
    )
    assert "__interrupt__" not in result
    assert result["retry_count"] == 0
    assert result["brief"]["postings_analysed"] == 30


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
    assert done["brief"]["postings_analysed"] == 30


def test_too_few_postings_retries_twice_then_continues(monkeypatch):
    fake = FakeSearch(per_call=3)
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(clear=True))
    monkeypatch.setattr(nodes, "search_jobs", fake)
    result = build_graph(MemorySaver()).invoke(
        {"role": "Data Analyst", "location": "Bangalore"}, {"configurable": {"thread_id": "t3"}}
    )
    assert fake.calls == 3  # first fetch + 2 retries, never more
    assert result["retry_count"] == nodes.MAX_RETRIES
    assert result["brief"]["postings_analysed"] == 9
    assert any("evidence is thin" in n for n in result["run_notes"])


def test_dedupe_and_parse():
    a = {"title": "Data  Analyst", "company": "Acme", "location": "Pune"}
    b = {"title": "data analyst", "company": "ACME", "location": "pune"}
    assert len(nodes.dedupe([a, b, {**a, "company": "Other"}])) == 2
    job = parse_job({"id": 1, "title": "X", "company": {"display_name": "C"}, "salary_is_predicted": "1"})
    assert job["company"] == "C" and job["salary_is_predicted"] is True
