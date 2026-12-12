"""Pydantic models used for structured LLM output (not parsed from free text)."""
from typing import List

from pydantic import BaseModel, Field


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
