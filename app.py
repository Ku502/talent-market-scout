"""Minimal web API + page for the Talent Market Scout agent.

The graph is unchanged: this file only wraps it. A run executes in a background thread (it can take
30-60 seconds) and the page polls for its status, so no HTTP request has to stay open that long.

    POST /api/runs               start a run          -> {"id": ...}
    GET  /api/runs/{id}          poll its status      -> running | needs_input | done | error
    POST /api/runs/{id}/answer   answer the pause     -> resumes the SAME run (same thread_id)

Run locally:  uvicorn app:app --port 8000      (use ONE worker: paused runs live in memory)
"""
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()

from src.graph import build_graph  # noqa: E402  (after load_dotenv so keys are available)

log = logging.getLogger("scout")
INDEX = Path(__file__).parent / "web" / "index.html"

# Public demo protection: every run spends the owner's Groq and Adzuna quota.
PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "10"))    # new runs per IP per hour
DAILY_LIMIT = int(os.getenv("DAILY_RUN_LIMIT", "60"))     # new runs per day, all visitors together
JOB_TTL_SECONDS = 2 * 3600

app = FastAPI(title="Talent Market Scout")
graph = build_graph()                      # one graph and one MemorySaver for the whole process
executor = ThreadPoolExecutor(max_workers=4)
lock = threading.Lock()
jobs: Dict[str, Dict[str, Any]] = {}       # job id -> status and results (the id is also the thread_id)
hits: Dict[str, List[float]] = {}          # ip -> timestamps of recent runs
daily = {"day": "", "count": 0}


class RunRequest(BaseModel):
    role: str = Field(min_length=2, max_length=80)
    location: str = Field(min_length=2, max_length=80)
    details: str = Field(default="", max_length=300)


class AnswerRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=500)


# --------------------------------------------------------------------------- helpers
def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")  # set by the host's proxy
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_limits(ip: str) -> None:
    now = time.time()
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    with lock:
        if daily["day"] != today:
            daily.update(day=today, count=0)
        if daily["count"] >= DAILY_LIMIT:
            raise HTTPException(429, "The demo's daily run limit has been reached. Please try again tomorrow.")
        recent = [t for t in hits.get(ip, []) if now - t < 3600]
        if len(recent) >= PER_HOUR:
            raise HTTPException(429, "Too many runs from your address this hour. Please try again later.")
        recent.append(now)
        hits[ip] = recent
        daily["count"] += 1


def _prune() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    with lock:
        for job_id in [j for j, v in jobs.items() if v["created"] < cutoff]:
            del jobs[job_id]


def _update(job_id: str, **fields: Any) -> None:
    with lock:
        jobs[job_id].update(fields)


def _advance(job_id: str, payload: Any) -> None:
    """Run the graph until it finishes or pauses. Runs in a worker thread."""
    config = {"configurable": {"thread_id": job_id}}
    try:
        result = graph.invoke(payload, config)
        if result.get("__interrupt__"):  # paused at clarify(): hand the questions to the page
            _update(job_id, status="needs_input", questions=result["__interrupt__"][0].value["questions"])
        else:
            _update(job_id, status="done", brief=result["brief"], markdown=result["brief_markdown"])
    except Exception:  # never leak provider errors (they can contain request details) to visitors
        log.exception("run %s failed", job_id)
        _update(job_id, status="error", error="The agent could not finish this run (a model or jobs-API problem). Please try again.")


def _public(job: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in job.items() if k != "created"}


# --------------------------------------------------------------------------- routes
@app.get("/health")
def health() -> Dict[str, Any]:
    keys = ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
    return {"ok": True, "keys_configured": all(os.getenv(k) for k in keys)}  # booleans only, never values


@app.post("/api/runs")
def start_run(body: RunRequest, request: Request) -> Dict[str, str]:
    _check_limits(_client_ip(request))
    _prune()
    job_id = uuid.uuid4().hex
    with lock:
        jobs[job_id] = {"status": "running", "created": time.time()}
    executor.submit(_advance, job_id, {"role": body.role.strip(), "location": body.location.strip(), "details": body.details.strip()})
    return {"id": job_id}


@app.get("/api/runs/{job_id}")
def get_run(job_id: str) -> Dict[str, Any]:
    with lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown or expired run.")
        return _public(job)


@app.post("/api/runs/{job_id}/answer")
def answer(job_id: str, body: AnswerRequest) -> Dict[str, str]:
    with lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown or expired run.")
        if job["status"] != "needs_input":
            raise HTTPException(409, "This run is not waiting for an answer.")
        job["status"] = "running"
        job.pop("questions", None)
    executor.submit(_advance, job_id, Command(resume=body.answer.strip()))  # same thread_id -> resumes the pause
    return {"id": job_id}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX)
