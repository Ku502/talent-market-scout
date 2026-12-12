"""Pure analysis functions (no LLM, no network): every number in the brief is computed here.

Keeping the maths in plain Python means each figure traces back to real postings and
can be unit-tested. The LLM is only used to extract skills and to write the narrative.
"""
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Adzuna returns salaries as ANNUAL amounts in the country's own currency.
CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "nz": "NZD", "sg": "SGD",
    "za": "ZAR", "br": "BRL", "mx": "MXN", "ch": "CHF", "pl": "PLN",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
}

# --------------------------------------------------------------------------- relevance
_SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "staff", "principal", "associate", "i", "ii", "iii", "iv"}


def _tokens(text: str) -> set:
    words = re.findall(r"[a-z0-9\+#\.]+", (text or "").lower())
    return {w.strip(".") for w in words if w.strip(".") and w not in _SENIORITY_WORDS}


def is_relevant(title: str, variants: List[str], threshold: float = 0.6) -> bool:
    """A posting is relevant if its title covers >= 60% of the words of at least one title variant.

    'Data Analyst' (2 words) therefore needs BOTH words, so 'Data Scientist' is rejected but
    'Senior Business Data Analyst' is accepted. Seniority words are ignored on both sides.
    """
    if not variants:
        return True
    title_tokens = _tokens(title)
    for variant in variants:
        wanted = _tokens(variant)
        if wanted and len(wanted & title_tokens) / len(wanted) >= threshold:
            return True
    return False


# --------------------------------------------------------------------------- skills
# Spelling variants merged into one canonical name ("Postgres" and "PostgreSQL" count together).
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server", "microsoft sql server": "SQL Server",
    "mysql": "MySQL", "sql": "SQL", "nosql": "NoSQL", "mongodb": "MongoDB", "redis": "Redis",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React", "angular": "Angular", "vue": "Vue",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI", "tableau": "Tableau", "looker": "Looker",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker", "terraform": "Terraform",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "aws": "AWS", "amazon web services": "AWS", "azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning", "deep learning": "Deep Learning",
    "nlp": "NLP", "natural language processing": "NLP", "llm": "LLMs", "llms": "LLMs",
    "python": "Python", "py": "Python", "pandas": "Pandas", "numpy": "NumPy",
    "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "java": "Java", "spring boot": "Spring Boot", "springboot": "Spring Boot", "spring": "Spring",
    "golang": "Go", "c++": "C++", "c#": "C#", ".net": ".NET", "kotlin": "Kotlin", "scala": "Scala",
    "django": "Django", "flask": "Flask", "fastapi": "FastAPI",
    "git": "Git", "ci/cd": "CI/CD", "jenkins": "Jenkins", "linux": "Linux",
    "etl": "ETL", "spark": "Spark", "apache spark": "Spark", "hadoop": "Hadoop", "kafka": "Kafka",
    "airflow": "Airflow", "dbt": "dbt", "snowflake": "Snowflake", "databricks": "Databricks",
    "langchain": "LangChain", "langgraph": "LangGraph", "rag": "RAG",
    "statistics": "Statistics", "data visualization": "Data Visualization", "data visualisation": "Data Visualization",
}


def _skill_key(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\.\+#/\-]", "", (name or "").lower())).strip()


def canonical_skill(name: str) -> str:
    """Map a skill spelling to its canonical name; unknown skills are kept as written."""
    key = _skill_key(name)
    return ALIASES.get(key, (name or "").strip())


def keyword_skills(text: str) -> set:
    """Fallback extractor used when the LLM fails: whole-word dictionary matching on the posting text."""
    found, lowered = set(), (text or "").lower()
    for term, canon in ALIASES.items():
        if len(term) < 2:
            continue
        if re.search(r"(?<![\w+#.])" + re.escape(term) + r"(?![\w+#])", lowered):
            found.add(canon)
    return found


def count_skills(per_posting: List[List[str]], total: int, top_n: int = 15) -> List[Dict[str, Any]]:
    """Count each skill ONCE per posting (so repeating 'SQL' ten times in one ad counts as one)."""
    counter: Counter = Counter()
    display: Dict[str, str] = {}
    for skills in per_posting:
        seen = set()
        for raw in skills:
            canon = canonical_skill(raw)
            key = canon.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            display.setdefault(key, canon)
        counter.update(seen)
    return [
        {"skill": display[key], "count": count, "share": round(count / total, 2) if total else 0.0}
        for key, count in counter.most_common(top_n)
    ]


# --------------------------------------------------------------------------- demand
def recency_stats(postings: List[Dict[str, Any]], now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    ages = []
    for p in postings:
        created = p.get("created")
        if not created:
            continue
        try:
            dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ages.append(max((now - dt).total_seconds() / 86400, 0.0))
    if not ages:
        return {"dated_count": 0, "median_age_days": None, "share_last_7_days": None}
    return {
        "dated_count": len(ages),
        "median_age_days": round(statistics.median(ages), 1),
        "share_last_7_days": round(sum(1 for a in ages if a <= 7) / len(ages), 2),
    }


def top_employers(postings: List[Dict[str, Any]], n: int = 5) -> List[Dict[str, Any]]:
    counter = Counter(p["company"].strip() for p in postings if (p.get("company") or "").strip())
    return [{"name": name, "count": count} for name, count in counter.most_common(n)]


def employers_named(postings: List[Dict[str, Any]]) -> int:
    return sum(1 for p in postings if (p.get("company") or "").strip())


# --------------------------------------------------------------------------- compensation
def salary_stats(postings: List[Dict[str, Any]], currency: str) -> Dict[str, Any]:
    """Annual pay in one currency, from postings that STATE a salary.

    - Pay that Adzuna only *predicted* (salary_is_predicted) is ignored: it is not employer data.
    - Each posting counts once, using the midpoint of its min/max.
    - Values more than 10x away from the median (e.g. an hourly rate typed as annual) are dropped and counted.
    """
    total = len(postings)
    values = []
    for p in postings:
        if p.get("salary_is_predicted"):
            continue
        nums = [float(x) for x in (p.get("salary_min"), p.get("salary_max")) if isinstance(x, (int, float)) and x > 0]
        if nums:
            values.append(sum(nums) / len(nums))

    dropped = 0
    if len(values) >= 3:
        median = statistics.median(values)
        kept = [v for v in values if median / 10 <= v <= median * 10]
        dropped, values = len(values) - len(kept), kept

    k = len(values)
    out: Dict[str, Any] = {
        "currency": currency,
        "period": "year",
        "disclosed_count": k,
        "disclosed_share": round(k / total, 2) if total else 0.0,
        "outliers_dropped": dropped,
    }
    if k:
        out["median"] = round(statistics.median(values))
        out["min"], out["max"] = round(min(values)), round(max(values))
        if k >= 2:
            q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q1), round(q3)
        else:
            out["p25"] = out["p75"] = out["median"]
    return out


# --------------------------------------------------------------------------- confidence + insights
def confidence_for(n: int, disclosure_share: Optional[float] = None) -> str:
    """Confidence tag from how many postings back an insight.

    High   >= 30 postings  (enough that one odd posting cannot move the result)
    Medium 10-29 postings
    Low    < 10 postings   (directional only)
    If only a minority of postings (< 25%) disclose the figure, drop one level: employers that publish
    pay are not a random sample of all employers.
    """
    levels = ["Low", "Medium", "High"]
    idx = 2 if n >= 30 else 1 if n >= 10 else 0
    if disclosure_share is not None and disclosure_share < 0.25 and idx > 0:
        idx -= 1
    return levels[idx]


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}".strip()


def salary_band(analysis: Dict[str, Any]) -> Optional[str]:
    s = analysis.get("salary", {})
    if s.get("disclosed_count", 0) < 5:
        return None
    return f"{_money(s['p25'], s['currency'])} - {_money(s['p75'], s['currency'])} per year"


def build_insights(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Turn computed numbers into insight sentences. Templates, not LLM text, so numbers cannot drift."""
    n = analysis.get("relevant_postings", 0)
    if n == 0:
        return [{
            "text": "No relevant postings were found for this role and location, so no market conclusions can be drawn.",
            "confidence": "Low",
            "posting_count": 0,
        }]

    insights = []

    # Demand + recency
    days = analysis.get("max_days_old")
    rec = analysis.get("recency", {})
    text = f"{n} relevant postings found" + (f" in the last {days} days" if days else "")
    if rec.get("dated_count"):
        text += f"; {round(rec['share_last_7_days'] * 100)}% were posted in the past 7 days (median age {rec['median_age_days']} days)"
    insights.append({"text": text + ".", "confidence": confidence_for(n), "posting_count": n})

    # Employers
    employers = analysis.get("top_employers", [])
    named = analysis.get("employers_named", 0)
    if employers:
        listing = ", ".join(f"{e['name']} ({e['count']})" for e in employers)
        insights.append({"text": f"Top hiring employers: {listing}.", "confidence": confidence_for(named), "posting_count": named})

    # Compensation
    s = analysis.get("salary", {})
    k = s.get("disclosed_count", 0)
    if k:
        text = (
            f"Median pay is {_money(s['median'], s['currency'])} per year; the middle 50% earn "
            f"{_money(s['p25'], s['currency'])} - {_money(s['p75'], s['currency'])}. "
            f"Only {round(s['disclosed_share'] * 100)}% of postings disclose pay ({k} of {n})"
        )
        if s.get("outliers_dropped"):
            text += f"; {s['outliers_dropped']} implausible value(s) were excluded"
        insights.append({"text": text + ".", "confidence": confidence_for(k, s["disclosed_share"]), "posting_count": k})
    else:
        insights.append({
            "text": "No posting discloses a stated salary, so a pay band cannot be estimated from this data.",
            "confidence": "Low",
            "posting_count": 0,
        })

    # Skills
    skills = analysis.get("skills", [])
    if skills:
        listing = ", ".join(f"{x['skill']} ({round(x['share'] * 100)}%)" for x in skills[:6])
        conf = confidence_for(n)
        if analysis.get("skills_source") == "keyword_fallback" and conf == "High":
            conf = "Medium"  # dictionary matching is cruder than LLM extraction
        insights.append({"text": f"Most requested skills (share of postings): {listing}.", "confidence": conf, "posting_count": n})
    else:
        insights.append({"text": "No skills could be extracted from the postings.", "confidence": "Low", "posting_count": n})

    # Caveats go FIRST so the reader sees them before any number. Either one means the figures do not cleanly
    # describe the request as made, so no insight may claim High confidence.
    caveats = []
    caveat_conf = "Low" if n < 10 else "Medium"
    broadened = analysis.get("broadened", 0)
    if broadened:
        caveats.append(
            f"The search was broadened {broadened} time(s) because too few postings matched. Final scope: "
            f"'{analysis.get('search_location')}', last {analysis.get('max_days_old')} days "
            f"(requested: '{analysis.get('requested_location')}'). The figures may not describe the requested place."
        )
    if not analysis.get("request_resolved", True):
        caveats.append(
            "The request stayed ambiguous after clarification, so several role interpretations were searched; "
            "the figures below mix them and should be read as directional."
        )
    if caveats:
        for ins in insights:
            if ins["confidence"] == "High":
                ins["confidence"] = "Medium"
        for text in reversed(caveats):
            insights.insert(0, {"text": text, "confidence": caveat_conf, "posting_count": n})
    return insights
