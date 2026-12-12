# Talent Market Scout Agent



\*\*Live demo:\*\* https://talent-market-scout-2ms7.onrender.com (free tier, so the first load can take about a minute)



A human-in-the-loop LangGraph agent that turns a hiring request (role + location) into an
evidence-backed talent market brief using real job postings from the Adzuna API.

## Setup

```bash
python -m venv .venv \&\& source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env        # then fill in GROQ\_API\_KEY, ADZUNA\_APP\_ID, ADZUNA\_APP\_KEY
```

## Run

```bash
python main.py "Data Analyst" "Bangalore" --out samples/clear\_request
python main.py "Engineer" "Texas" --out samples/ambiguous\_request   # pauses and asks you questions
pytest -q                                                           # offline tests (fake LLM + fake jobs API)
```

`--out` writes `<prefix>.json` (the structured brief) and `<prefix>.md` (readable version).

### Web UI

```bash
uvicorn app:app --port 8000      # then open http://localhost:8000
```

A small FastAPI wrapper (`app.py`) runs the same graph in a background thread. The page polls the run; when the graph
pauses at `interrupt()` it shows the clarifying questions, and your answers are sent back as `Command(resume=...)` on
the same `thread\_id`.

**Deploy (Render, free tier):** Web Service from this repo. Build: `pip install -r requirements.txt`.
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`. Set `GROQ\_API\_KEY`, `ADZUNA\_APP\_ID`,
`ADZUNA\_APP\_KEY` in Render's environment settings (never in the repo). Optional: `LLM\_MODEL`, `RATE\_LIMIT\_PER\_HOUR`
(default 10), `DAILY\_RUN\_LIMIT` (default 60) to protect the public demo's quota. The free tier sleeps after \~15 min
idle, so the first request can take about a minute.

## Graph

```
intake -> check\_clarity --clear--> plan\_search -> fetch\_postings --enough--> analyse -> write\_brief
               |not clear                ^             |too few (max 2 retries)
               v                         |             v
        clarify (interrupt) -------------+----------- broaden
```

* Conditional edge 1 (`route\_after\_clarity`): clarify or skip.
* Conditional edge 2 (`route\_after\_fetch`): enough relevant postings, or broaden and fetch again (max 2 retries).
* `interrupt()` in `clarify` pauses; `Command(resume=...)` on the same `thread\_id` continues (checkpointer: `MemorySaver`).

## Design choices

* **Numbers come from code, not the LLM.** `src/analysis.py` computes counts, recency, employers, salary statistics and skill shares. The LLM only (a) extracts skills per posting and (b) writes the summary, suggested title and hiring outlook from the computed facts.
* **Relevance filter.** A posting is kept only if its title covers >= 60% of the words of a planned title variant, so "Data Scientist" is not counted for "Data Analyst".
* **Salary.** Annual amounts in the country's currency as reported by Adzuna. Salaries Adzuna merely *predicts* are ignored. Each posting counts once (midpoint of min/max). Values more than 10x away from the median are dropped and reported. A salary band is given only if at least 5 postings disclose pay.
* **Skills batching.** Skills are extracted in batches of 25 postings per LLM call and merged, so large result sets never overflow the context window. Spelling variants are merged (Postgres = PostgreSQL), and each skill counts once per posting.
* **Confidence tags.** High >= 30 postings, Medium 10-29, Low < 10. If fewer than 25% of postings disclose pay, the pay insight drops one level, because employers that publish pay are not a random sample.
* **Honest scope.** If the request stays ambiguous after the user's answers, or the search had to be broadened (for example Texas became the whole United States), the brief opens with a caveat insight saying so, and no insight may be tagged High.
* **Failure handling.** Malformed LLM output is retried 3 times. If skill extraction still fails, a dictionary matcher is used for that batch; if the narrative fails, a template summary is used. Both are flagged in the run notes. Adzuna calls retry with backoff on timeouts, rate limits and server errors.

## Known limitations

* Adzuna salary data is sparse and partly estimated; pay figures describe only postings that state pay.
* Job-board postings are not the whole market, and one role can appear under several titles.
* The dictionary fallback only knows common skills.
* State is kept in memory (`MemorySaver`), so a paused run is lost if the process exits. For the same reason the web app must run with a single worker.

