# Talent Market Scout Agent: write-up

## 1. Architecture

The agent is a LangGraph `StateGraph` over one typed state (`src/state.py`). Each field has a single owner:
the request (`role`, `location`, `details`), the clarification (`is_clear`, `clarifying_questions`, `user_answers`,
`request_resolved`), the search (`search_plan`, `postings`, `retry_count`, `fetch_errors`), and the output
(`analysis`, `brief`, `brief_markdown`, `run_notes`).

Nodes: `intake -> check_clarity -> (clarify) -> plan_search -> fetch_postings -> (broaden) -> analyse -> write_brief`.
The two routing decisions are conditional edges in the graph, not hidden inside prompts: `route_after_clarity`
(clarify or skip) and `route_after_fetch` (enough relevant postings, or broaden and fetch again, at most twice).

Design choices I would defend:
- **Numbers come from code, the LLM only reads and writes.** Counts, recency, employers, salary statistics and skill
  shares are computed in `analysis.py`, so every figure traces to real postings and is unit-tested. The LLM extracts
  skills per posting (in batches of 25) and writes only the summary, suggested title and hiring outlook from those facts.
- **Structured output everywhere.** Each LLM step returns a Pydantic model (`ClarityCheck`, `SearchPlan`, `SkillsBatch`,
  `BriefNarrative`) and the brief is a `MarketBrief`. Malformed output is retried three times, then falls back
  (dictionary skill matching, or a template summary), and the fallback is recorded in the run notes.
- **Tool calling with a safety net.** Adzuna is a `@tool` bound to the model. If the model makes no usable call, a
  deterministic fallback runs the planned searches, so a flaky model cannot stop a run.
- **Confidence is rule-based:** High >= 30 postings, Medium 10-29, Low < 10, one level lower if under 25% of
  postings disclose the figure. Salary uses only stated pay (Adzuna's predicted salaries are ignored).

## 2. Human-in-the-loop

`clarify` calls `interrupt({"questions": ...})`. The graph is compiled with a `MemorySaver` checkpointer, so the run
is saved under its `thread_id` and stops. `main.py` sees the `__interrupt__` entry, asks the questions in the terminal,
and resumes with `Command(resume=answer)` on the same `thread_id`. On resume the node re-runs from the top and
`interrupt()` returns the answer instead of pausing, so nothing before it may have side effects. The questions and
answers are written to the run notes.

## 3. Failure modes (what it gets wrong, and why)

- **Skill shares are understated.** Adzuna returns only a short snippet of each description, so a skill mentioned later
  in the posting is invisible (SQL appeared in only about 8% of Data Analyst postings).
- **Pay is thin.** Only 12-15% of postings disclosed pay in my runs, so medians rest on 6-7 postings. The agent tags
  them Low confidence, but the figure itself is weak. The 10x-from-median outlier rule is crude and can drop genuine pay.
- **Results are not repeatable.** The same "Engineer, Texas" search returned 15 postings in one run and 50 in another.
- **Vague answers are handled, not solved.** When I answered "whatever", the agent did not ask again. It searched four
  engineering disciplines and blended them. It now states its assumptions and caps confidence at Medium, but the
  numbers still mix roles.
- **Broadening changes the question.** Texas once widened to the whole United States. This was initially invisible in the
  brief; it is now disclosed in a caveat insight, but the figures still describe a wider market than was asked for.
- **Zero postings is rated "Hard to fill".** That may reflect weak Adzuna coverage, not scarce talent. "Unknown" would be more honest.
- **The hiring outlook is a model judgement** from computed facts. It has no ground truth such as time-to-hire data.
- **Relevance filtering is word overlap,** so synonyms ("BI Developer" for "Data Analyst") are missed.
- **Paused runs live in memory,** so they are lost if the process exits.
- I used `openai/gpt-oss-120b` on Groq because `llama-3.3-70b-versatile` was not available to my account.

## 4. What's next

1. A second pause where the user approves or edits the search plan before fetching, and a graph loop that re-asks once
   when an answer is vague, instead of guessing.
2. An "unknown" outlook, and caveats when coverage looks poor.
3. Better evidence: full posting text where the source's terms allow it, and a small hand-labelled set to measure
   skill-extraction accuracy.
4. Persistent checkpoints (`SqliteSaver`, needed before running more than one web worker) and parallel batches with `Send`.
5. A LangGraph `Store` to remember preferences such as currency across runs.

A minimal web UI (`app.py`, `web/index.html`) runs the same graph, shows the pause and resumes it; it is deployed on Render with per-IP and daily run limits.
