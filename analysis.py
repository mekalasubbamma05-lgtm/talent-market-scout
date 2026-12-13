"""All the maths. The AI never calculates numbers."""

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median, quantiles

from tools import CURRENCIES

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "js": "JavaScript",
    "javascript": "JavaScript", "reactjs": "React", "react.js": "React",
    "nodejs": "Node.js", "node": "Node.js", "node.js": "Node.js",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "k8s": "Kubernetes",
    "springboot": "Spring Boot", "spring boot": "Spring Boot", "sql": "SQL",
    "aws": "AWS", "pyspark": "PySpark", "amazon web services": "AWS",
    "devops": "DevOps", "dax": "DAX", "gcp": "GCP", "etl": "ETL",
    "nlp": "NLP", "ci/cd": "CI/CD", "cicd": "CI/CD", "genai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "ml": "Machine Learning",
}


def dedupe(jobs):
    """The same title, company and location counts as one job."""
    seen, unique = set(), []
    for job in jobs:
        key = tuple(re.sub(r"\W+", "", job[f].lower()) for f in ("title", "company", "location"))
        if key not in seen:
            seen.add(key)
            unique.append(job)
    return unique


def annual_salary(job, country):
    """Return one yearly figure for a post, or None if it has no usable salary."""
    values = [v for v in (job["salary_min"], job["salary_max"]) if v]
    if not values:
        return None
    pay = sum(values) / len(values)
    hourly_below, monthly_below = (1000, 100000) if country == "in" else (500, 10000)
    if pay < hourly_below:
        pay *= 2080   # hours in a working year
    elif pay < monthly_below:
        pay *= 12
    limit = 50_000_000 if country == "in" else 2_000_000
    return pay if pay <= limit else None


def confidence(evidence):
    """High: 30 or more posts. Medium: 10 to 29. Low: under 10."""
    return "High" if evidence >= 30 else "Medium" if evidence >= 10 else "Low"


def compute_stats(jobs, skills_per_job, country):
    total = len(jobs)

    # Demand
    employers = Counter(j["company"] for j in jobs if j["company"] != "Unknown")
    cutoff = datetime.now(timezone.utc) - timedelta(days=14)
    recent = 0
    for job in jobs:
        try:
            recent += datetime.fromisoformat(job["created"].replace("Z", "+00:00")) >= cutoff
        except (ValueError, TypeError):
            pass

    # Pay
    pays = [p for p in (annual_salary(j, country) for j in jobs) if p]
    salary = None
    if len(pays) >= 2:
        low, _, high = quantiles(pays, n=4, method="inclusive")
        salary = {"low": round(low), "median": round(median(pays)), "high": round(high)}

    # Skills, counted once per post
    counts = Counter()
    for skills in skills_per_job:
        normalized = set()
        for raw in skills:
            s = raw.strip()
            if not s:
                continue
            canon = ALIASES.get(s.lower())
            if not canon:
                canon = s if s.isupper() and len(s) <= 5 else s.title()
            normalized.add(canon)
        counts.update(normalized)

    return {
        "postings": total,
        "posted_last_14_days": recent,
        "top_employers": employers.most_common(5),
        "salary": salary,
        "salary_count": len(pays),
        "salary_share_percent": round(100 * len(pays) / total) if total else 0,
        "currency": CURRENCIES.get(country, ""),
        "period": "per year",
        "top_skills": counts.most_common(10),
    }


def build_insights(stats):
    """Every sentence here comes straight from the numbers."""
    total = stats["postings"]
    if not total:
        return [{"finding": "No relevant postings were found.", "confidence": "Low", "postings": 0}]
    items = [(f"{total} relevant postings found, {stats['posted_last_14_days']} from the last 14 days.", total)]
    if stats["top_employers"]:
        names = ", ".join(f"{name} ({n})" for name, n in stats["top_employers"][:3])
        items.append((f"Top employers: {names}.", sum(n for _, n in stats["top_employers"][:3])))
    s = stats["salary"]
    if s:
        items.append((
            f"Median pay is {stats['currency']} {s['median']:,} per year (middle 50%: "
            f"{s['low']:,} to {s['high']:,}). {stats['salary_share_percent']}% of posts show pay.",
            stats["salary_count"],
        ))
    else:
        items.append(("Too few posts show pay to give a salary range.", stats["salary_count"]))
    if stats["top_skills"]:
        names = ", ".join(f"{name} ({n})" for name, n in stats["top_skills"][:5])
        items.append((f"Most requested skills: {names}.", stats["top_skills"][0][1]))
    return [{"finding": text, "confidence": confidence(n), "postings": n} for text, n in items]
