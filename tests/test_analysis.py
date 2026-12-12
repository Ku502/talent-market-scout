"""Unit tests for the pure analysis maths (no LLM, no network)."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import analysis as an  # noqa: E402


def test_relevance_filter():
    variants = ["Data Analyst", "Business Analyst"]
    assert an.is_relevant("Senior Data Analyst", variants)
    assert an.is_relevant("Data Analyst - Marketing", variants)
    assert an.is_relevant("Lead Business Analyst II", variants)
    assert not an.is_relevant("Data Scientist", variants)        # only half the words match
    assert not an.is_relevant("Sales Executive", variants)
    assert an.is_relevant("Anything", [])                         # no variants -> keep everything


def test_skill_aliases_are_merged_and_counted_once_per_posting():
    per_posting = [["Postgres", "PostgreSQL", "sql"], ["PostgreSQL"], ["Excel", "MS Excel"], []]
    result = {s["skill"]: s for s in an.count_skills(per_posting, total=4)}
    assert result["PostgreSQL"]["count"] == 2   # variants in one posting count once
    assert result["PostgreSQL"]["share"] == 0.5
    assert result["Excel"]["count"] == 1
    assert result["SQL"]["count"] == 1


def test_keyword_fallback_uses_whole_words():
    found = an.keyword_skills("We use Python, PostgreSQL and Power BI. JavaScript is a plus.")
    assert {"Python", "PostgreSQL", "Power BI", "JavaScript"} <= found
    assert "Java" not in found                  # 'Java' must not match inside 'JavaScript'
    assert "Go" not in an.keyword_skills("good going")


def test_salary_stats_ignore_predicted_and_outliers():
    rows = [{"salary_min": v, "salary_max": v, "salary_is_predicted": False} for v in (100, 110, 120, 130, 140)]
    rows.append({"salary_min": 9999, "salary_max": 9999, "salary_is_predicted": True})   # predicted -> ignored
    rows.append({"salary_min": 50000, "salary_max": 50000, "salary_is_predicted": False})  # >10x median -> dropped
    rows.append({"salary_min": None, "salary_max": None})                                    # no pay
    s = an.salary_stats(rows, "INR")
    assert s["disclosed_count"] == 5
    assert s["outliers_dropped"] == 1
    assert s["median"] == 120 and s["p25"] == 110 and s["p75"] == 130
    assert s["disclosed_share"] == round(5 / 8, 2)


def test_salary_stats_with_no_data():
    s = an.salary_stats([{"title": "x"}], "USD")
    assert s["disclosed_count"] == 0 and "median" not in s


def test_confidence_thresholds_and_disclosure_downgrade():
    assert an.confidence_for(40) == "High"
    assert an.confidence_for(15) == "Medium"
    assert an.confidence_for(3) == "Low"
    assert an.confidence_for(40, disclosure_share=0.1) == "Medium"   # few employers disclose pay -> one level lower
    assert an.confidence_for(3, disclosure_share=0.1) == "Low"       # never below Low


def test_recency_stats():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    rows = [{"created": "2026-12-11T00:00:00Z"}, {"created": "2026-12-01T00:00:00Z"}, {"created": None}, {"created": "bad"}]
    r = an.recency_stats(rows, now=now)
    assert r["dated_count"] == 2 and r["share_last_7_days"] == 0.5 and r["median_age_days"] == 6.0


def test_salary_band_needs_five_disclosures():
    base = {"currency": "INR", "p25": 100, "p75": 200}
    assert an.salary_band({"salary": {**base, "disclosed_count": 4}}) is None
    assert an.salary_band({"salary": {**base, "disclosed_count": 5}}) == "INR 100 - INR 200 per year"
