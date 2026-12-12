"""Tests for the web wrapper (app.py): fake LLM + fake jobs API, no keys or network."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402
from src import nodes  # noqa: E402
from test_graph import FakeLLM, FakeSearch  # noqa: E402  (same fakes as the graph tests)


def make_client(monkeypatch, llm, search):
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(nodes, "search_jobs", search)
    monkeypatch.setattr(nodes.time, "sleep", lambda s: None)
    app_module.jobs.clear()
    app_module.hits.clear()
    app_module.daily.update(day="", count=0)
    return TestClient(app_module.app)


def wait_for(client, job_id, wanted, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/runs/{job_id}").json()
        if job["status"] in wanted:
            return job
        time.sleep(0.05)
    raise AssertionError(f"run never reached {wanted}; last status {job['status']}")


def test_page_and_health(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(), FakeSearch(per_call=30))
    page = client.get("/")
    assert page.status_code == 200 and "Talent Market Scout" in page.text
    health = client.get("/health").json()
    assert health["ok"] is True and isinstance(health["keys_configured"], bool)  # never returns key values


def test_clear_request_runs_to_a_brief(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=30))
    job_id = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"}).json()["id"]
    job = wait_for(client, job_id, {"done", "error"})
    assert job["status"] == "done"
    assert job["brief"]["hiring_outlook"]["rating"] == "Competitive"
    assert job["markdown"].startswith("# Talent Market Brief")
    assert "created" not in job  # internal field is not exposed


def test_ambiguous_request_pauses_then_resumes_same_run(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(clear=False), FakeSearch(per_call=30))
    job_id = client.post("/api/runs", json={"role": "Engineer", "location": "Texas"}).json()["id"]

    paused = wait_for(client, job_id, {"needs_input", "done", "error"})
    assert paused["status"] == "needs_input"
    assert paused["questions"] == ["Which type of engineer?", "Whole state or one city?"]

    assert client.post(f"/api/runs/{job_id}/answer", json={"answer": "Software engineer, Austin"}).status_code == 200
    done = wait_for(client, job_id, {"done", "error"})
    assert done["status"] == "done"
    assert any("User answered: Software engineer, Austin" in n for n in done["brief"]["run_notes"])


def test_answer_when_not_waiting_is_rejected(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(clear=True), FakeSearch(per_call=30))
    job_id = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"}).json()["id"]
    wait_for(client, job_id, {"done", "error"})
    assert client.post(f"/api/runs/{job_id}/answer", json={"answer": "x"}).status_code == 409
    assert client.post("/api/runs/nope/answer", json={"answer": "x"}).status_code == 404
    assert client.get("/api/runs/nope").status_code == 404


def test_input_validation(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(), FakeSearch(per_call=30))
    assert client.post("/api/runs", json={"role": "", "location": "Pune"}).status_code == 422
    assert client.post("/api/runs", json={"role": "x" * 500, "location": "Pune"}).status_code == 422
    assert client.post("/api/runs", json={"role": "Analyst"}).status_code == 422


def test_failures_do_not_leak_details(monkeypatch):
    class Boom(FakeLLM):
        def with_structured_output(self, schema):
            raise RuntimeError("secret-key-abc123 leaked in provider error")

    client = make_client(monkeypatch, Boom(), FakeSearch(per_call=30))
    job_id = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"}).json()["id"]
    job = wait_for(client, job_id, {"error", "done"})
    assert job["status"] == "error"
    assert "secret-key" not in job["error"]


def test_rate_limits(monkeypatch):
    client = make_client(monkeypatch, FakeLLM(), FakeSearch(per_call=30))
    monkeypatch.setattr(app_module, "PER_HOUR", 2)
    body = {"role": "Data Analyst", "location": "Bangalore"}
    assert client.post("/api/runs", json=body).status_code == 200
    assert client.post("/api/runs", json=body).status_code == 200
    assert client.post("/api/runs", json=body).status_code == 429               # third run from the same IP in an hour

    monkeypatch.setattr(app_module, "PER_HOUR", 100)
    monkeypatch.setattr(app_module, "DAILY_LIMIT", 3)                            # two runs already counted today
    assert client.post("/api/runs", json=body).status_code == 200
    assert client.post("/api/runs", json=body).status_code == 429               # daily cap reached
