"""Pydantic models used for structured LLM output and for the final brief.

Every LLM answer is parsed into one of these models, never from free text.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ------------------------------------------------------------------ steps 2-3
class ClarityCheck(BaseModel):
    """Result of checking whether a hiring request is specific enough to search."""

    is_clear: bool = Field(
        description="True if the role and location are specific enough to search real job postings."
    )
    questions: List[str] = Field(
        default_factory=list,
        description="1-3 short, targeted clarifying questions. Empty if the request is clear.",
        max_length=3,
    )
    reason: str = Field(default="", description="One line on why the request is or is not clear.")


class SearchPlan(BaseModel):
    """A simple plan for what to search for."""

    title_variants: List[str] = Field(
        description="2-4 job-title variants to search, most specific first (e.g. 'Data Analyst', 'Business Analyst').",
        min_length=1,
        max_length=4,
    )
    location: str = Field(description="Location string to search, e.g. 'Bangalore' or 'Texas'.")
    country: str = Field(
        description="Adzuna country code: gb, us, in, au, ca, de, fr, nl, nz, pl, sg, za, br, it, es, at, be, ch, mx."
    )
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    target_postings: int = Field(default=50, description="How many postings we would like to analyse.")
    request_resolved: bool = Field(
        default=True,
        description=(
            "False if the request is STILL ambiguous after the user's answers (e.g. the answer was 'whatever' or "
            "'any', or the role could mean several unrelated occupations), so the search has to cover several "
            "interpretations. True if the role and location are pinned down."
        ),
    )
    assumptions: List[str] = Field(
        default_factory=list,
        description="Short statements of any assumptions made because the request or answers were vague. Empty if none.",
        max_length=3,
    )


# ------------------------------------------------------------------ step 4: skills extraction
class PostingSkills(BaseModel):
    """Skills mentioned in ONE posting."""

    index: int = Field(description="The [number] of the posting in the list you were given.")
    skills: List[str] = Field(
        default_factory=list,
        description="Skills, tools, languages or methods explicitly mentioned. Short names. Empty if none.",
        max_length=15,
    )


class SkillsBatch(BaseModel):
    """Skills for every posting in one batch."""

    results: List[PostingSkills]


# ------------------------------------------------------------------ step 5: the brief
class BriefNarrative(BaseModel):
    """The only parts of the brief the LLM writes. All numbers come from code, not from the model."""

    summary: str = Field(description="2-3 sentences on the market for this role and location, using only the facts given.")
    suggested_title: str = Field(description="One recommended job title for the job ad, based on the titles seen.")
    outlook: Outlook = Field(description="Exactly one hiring outlook rating.")
    outlook_reason: str = Field(description="One line explaining the rating, grounded in the facts given.")


class Insight(BaseModel):
    text: str
    confidence: Confidence
    posting_count: int = Field(description="Number of postings the insight is based on.")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[str] = Field(default=None, description="Middle 50% of disclosed pay, or null if too little pay data.")
    top_skills: List[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class MarketBrief(BaseModel):
    summary: str
    insights: List[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: List[str]
