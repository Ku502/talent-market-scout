"""Render the structured brief (a dict that matches MarketBrief) as readable Markdown."""
from typing import Any, Dict


def brief_to_markdown(brief: Dict[str, Any], role: str, location: str) -> str:
    rec = brief["recommendations"]
    outlook = brief["hiring_outlook"]
    lines = [
        f"# Talent Market Brief: {role}, {location}",
        "",
        f"**Hiring outlook: {outlook['rating']}**: {outlook['reason']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Insights",
    ]
    for ins in brief["insights"]:
        lines.append(f"- **[{ins['confidence']} confidence, {ins['posting_count']} postings]** {ins['text']}")
    lines += [
        "",
        "## Recommendations",
        f"- **Suggested job title:** {rec['suggested_title']}",
        f"- **Salary band:** {rec['salary_band'] or 'Not enough disclosed pay data to recommend a band'}",
        f"- **Skills to lead the job description with:** {', '.join(rec['top_skills']) or 'n/a'}",
        "",
        "## Run notes",
    ]
    lines += [f"- {note}" for note in brief["run_notes"]]
    return "\n".join(lines) + "\n"
