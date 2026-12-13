"""Data shapes: the graph state and the structured outputs we ask the AI for."""

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class State(TypedDict, total=False):
    role: str            # what the user typed
    location: str        # what the user typed
    details: str         # optional: seniority, remote, currency
    qa: list             # clarifying questions and the user's answers
    clarify_rounds: int  # how many times we have paused
    request: dict        # the cleaned-up request (an Understanding)
    postings: list       # unique job posts collected so far
    searches: list       # every search the tool has run
    retries: int         # how many times we broadened the search
    notes: list          # assumptions and problems, shown in the brief
    stats: dict          # numbers worked out by Python
    brief: dict          # the final report


class Understanding(BaseModel):
    """Whether the hiring request is clear enough to search."""

    is_clear: bool = Field(description="True if role and location are specific enough to search")
    questions: list[str] = Field(default_factory=list, description="1 to 3 short questions, only if not clear")
    role: str = Field(description="Best job title to search for")
    location: str = Field(description="City or region, or empty string for the whole country")
    country_code: str = Field(description="Two letter Adzuna country code, for example in, us, gb")
    seniority: str = Field(default="", description="Experience level, if the user gave one")
    work_mode: str = Field(default="", description="remote, on-site or hybrid, if given")
    currency: str = Field(default="", description="Currency the user asked for, if any")
    assumptions: list[str] = Field(default_factory=list)


class JobFacts(BaseModel):
    """What the AI reads from one job post."""

    id: int
    relevant: bool = Field(description="True if this post matches the requested role")
    skills: list[str] = Field(default_factory=list, description="Skills named in the post")


class BatchResult(BaseModel):
    jobs: list[JobFacts]


class Narrative(BaseModel):
    """The written parts of the brief."""

    summary: str = Field(description="2 or 3 sentences about this market")
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line")
    suggested_title: str = Field(description="Job title to put on the job ad, for example Junior Data Analyst. Only the title, no other words")


class Insight(BaseModel):
    """One evidence-backed finding with confidence tag and posting count."""

    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings: int


class SalaryBand(BaseModel):
    """Annual compensation summary in one currency."""

    low: int
    median: int
    high: int


class Recommendations(BaseModel):
    """Suggested title, salary band, and top skills for the job ad."""

    job_title: str
    salary_band: SalaryBand | None = None
    currency_and_period: str
    top_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Single overall hiring difficulty rating with a one-line reason."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QAItem(BaseModel):
    """Clarifying question asked and user's answer."""

    question: str
    answer: str


class RunNotes(BaseModel):
    """Audit trail for questions, postings analysed, searches, and assumptions."""

    questions_and_answers: list[QAItem] = Field(default_factory=list)
    postings_analysed: int
    removed_as_irrelevant: int
    searches: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured market brief validated via Pydantic."""

    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    sample_postings: list[str] = Field(default_factory=list)
