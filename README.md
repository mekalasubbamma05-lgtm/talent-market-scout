# Talent Market Scout Agent

Turns a hiring request (role, location, details) into a short market brief from real job posts.
Built with LangGraph, LangChain, Gemini and the Adzuna API.

## Setup

1. Install Python 3.10 or higher.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Gemini and Adzuna keys (you can also adjust `GEMINI_MODEL` in `.env` if needed).
4. `python agent.py`

The brief is printed and saved as JSON and Markdown in `samples/` (see the two sample runs already in `samples/`, and `WRITEUP.md` for the 1-page design summary).

## Graph

```
START -> understand -> (unclear) clarify -> understand
              |
            (clear) -> fetch -> analyse -> (enough) write_brief -> END
                         ^          |
                         +-- broaden (too few relevant posts, max 2 times)
```

- The AI reads the request, chooses searches through the `search_jobs` tool, extracts skills and writes the summary.
- Python does all counting and salary maths.
- Confidence: High is 30 or more supporting posts, Medium 10 to 29, Low under 10.

## Known limitations

- Adzuna descriptions are shortened, so skills can be undercounted.
- Each broadened search analyses all posts again, which costs extra AI calls.
- Hiring outlook is the AI's judgement from job posts only. There is no candidate supply data.
- Only countries covered by Adzuna are supported, and there is no currency conversion.
- Duplicate detection matches title, company and location, so reworded reposts can slip through.
- Pay under a threshold is assumed to be hourly or monthly.
- Memory is lost when the program closes.
