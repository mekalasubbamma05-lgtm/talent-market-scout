# Talent Market Scout Agent — Design Write-Up

## 1. Architecture: Graph & Typed State
The agent is an explicit LangGraph `StateGraph` (`agent.py`) backed by a typed `State(TypedDict)` (`models.py`):

```
START -> understand -> [route_clarity] -> clarify -> understand
                             |
                             +-> fetch -> analyse -> [route_enough] -> write_brief -> END
                                   ^                       |
                                   +------- broaden <------+
```

- **Separation of LLM vs. deterministic math:** Gemini handles semantic tasks via Pydantic structured outputs (`Understanding`, `BatchResult`, `Narrative`) and tool selection (`bind_tools([search_jobs])`). Python (`analysis.py`) computes every count, employer ranking, recency figure, skill frequency (deduplicated and counted once per posting via `ALIASES`), and annual salary quartile/median (`compute_stats`, `build_insights`), and `MarketBrief` (`models.py`) validates the final JSON brief. Separating counting from generation prevents LLM arithmetic drift and ensures every number traces directly to retrieved Adzuna postings.
- **Handling large volumes:** `fetch` collects up to 3 tool calls per round (`100` postings per call via pages 1–2), and `analyse` processes postings in `BATCH_SIZE = 50` chunks so runs exceeding 200 postings stay within the context window.
- **Retry loop:** `route_enough` runs after `analyse`, so it counts *relevant* postings. Below `MIN_POSTINGS` (20), `broaden` widens titles, dates (30, 60, 90 days) or area, at most twice, then the brief notes any shortfall.

## 2. Human-in-the-Loop
- **Where it pauses:** `understand` evaluates whether both the role discipline and location granularity are actionable. If `is_clear=False` (e.g., `"Engineer, Texas"`), `route_clarity` routes to `clarify`, which pauses execution with `interrupt(questions)` (1–3 targeted questions). Clear requests (e.g., `"Data Analyst, Bengaluru"`) skip `clarify` and proceed directly to `fetch`.
- **How resuming works:** The graph is compiled with `MemorySaver()` keyed by `thread_id`. When paused (`"__interrupt__"` in the result), `main()` collects the user's answers and calls `graph.invoke(Command(resume=answers), config)` on the same `thread_id`. Execution resumes at `clarify`, appends the Q&A pairs to `state["qa"]`, and re-evaluates `understand` (capped at `MAX_CLARIFY = 2` so vague answers never loop endlessly).

## 3. Honest Failure Modes
- **Adzuna description truncation:** The Adzuna search API returns shortened snippets rather than full job descriptions, which undercounts skills mentioned later in a posting (for example, only 4 SQL mentions across 46 Bengaluru Data Analyst postings).
- **Retry cost and relevance errors:** every broadened round analyses all postings again, which costs extra model calls. Relevance is the model's judgement, so it can wrongly drop or keep posts.
- **Possible repeats:** the same job listed in several cities is counted separately.
- **Salary period heuristics & low disclosure:** Many postings omit pay (only about 1 in 10 Bengaluru posts showed pay). When `salary_min`/`salary_max` are present without an explicit period, `annual_salary` uses country-specific thresholds to infer hourly (`* 2080`) or monthly (`* 12`), which can misclassify unusual day-rate or part-time contracts, and no cross-currency FX conversion is performed.
- **Outlook without candidate supply:** Adzuna only exposes job demand, not applicant volume, so `hiring_outlook` is an informed inference from posting volume and employer concentration rather than true supply/demand ratio.

## 4. What's Next
- **Cache analysis results:** analyse only the new postings after a broadened search.
- **Full-description & multi-board support:** Enrich snippets from public ATS feeds (Greenhouse/Lever) where permitted to improve skill recall, and add live FX normalization when users request a different currency.
- **Persistent checkpointing & tests:** Swap `MemorySaver` for `SqliteSaver` for durable pause/resume across restarts and add an automated `pytest` suite with mocked API responses.

