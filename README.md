# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request (role + location) into an
evidence-backed talent market brief using real job postings from the Adzuna API.

> Status: Day 1 skeleton. Graph, state, clarifying pause/resume, Adzuna tool and retry loop work.
> Analysis and the structured brief are stubs (Day 2).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```

## Run
```bash
python main.py "Data Analyst" "Bangalore"
python main.py "Engineer" "Texas"        # ambiguous: the agent pauses and asks you questions
pytest -q                                # offline smoke tests (fake LLM + fake jobs API)
```

## Graph
```
intake -> check_clarity --clear--> plan_search -> fetch_postings --enough--> analyse -> write_brief
               |not clear                ^             |too few (max 2 retries)
               v                         |             v
        clarify (interrupt) -------------+----------- broaden
```
- Conditional edge 1 (`route_after_clarity`): clarify or skip.
- Conditional edge 2 (`route_after_fetch`): enough postings, or broaden and fetch again.
- `interrupt()` in `clarify` pauses; `Command(resume=...)` on the same `thread_id` continues (checkpointer: `MemorySaver`).

## Known limitations
- Analysis, salary normalisation, skills extraction and the structured brief are not built yet.
