"""Controlled skill vocabulary and alias map.

Used for (a) extracting skills from job descriptions and (b) comparing user
skills with job skills. Matching is exact-after-normalization or via an
explicit alias below; semantically related skills are *not* treated as equal.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable

# canonical display name -> aliases (all compared after normalization)
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python3", "py"),
    "Java": (),
    "JavaScript": ("js", "ecmascript", "java script"),
    "TypeScript": ("ts",),
    "Go": ("golang",),
    "Rust": (),
    "C": (),
    "C++": ("cpp", "c plus plus"),
    "C#": ("csharp", "c sharp"),
    "Ruby": (),
    "PHP": (),
    "Kotlin": (),
    "Swift": (),
    "Scala": (),
    "R": (),
    "SQL": (),
    "Bash": ("shell scripting", "shell"),
    "HTML": ("html5",),
    "CSS": ("css3",),
    "React": ("react.js", "reactjs"),
    "React Native": ("react-native",),
    "Next.js": ("nextjs", "next js"),
    "Angular": ("angularjs", "angular.js"),
    "Vue.js": ("vue", "vuejs"),
    "Svelte": (),
    "Node.js": ("node", "nodejs", "node js"),
    "Express": ("express.js", "expressjs"),
    "Django": (),
    "Flask": (),
    "FastAPI": ("fast api",),
    "Spring Boot": ("spring", "springboot"),
    "Ruby on Rails": ("rails", "ror"),
    ".NET": ("dotnet", "asp.net", ".net core"),
    "GraphQL": (),
    "REST APIs": ("rest", "restful", "rest api", "restful apis"),
    "gRPC": (),
    "PostgreSQL": ("postgres", "psql"),
    "MySQL": (),
    "MongoDB": ("mongo",),
    "Redis": (),
    "Elasticsearch": ("elastic search",),
    "Cassandra": (),
    "DynamoDB": (),
    "Snowflake": (),
    "BigQuery": (),
    "Kafka": ("apache kafka",),
    "RabbitMQ": (),
    "Spark": ("apache spark", "pyspark"),
    "Hadoop": (),
    "Airflow": ("apache airflow",),
    "dbt": (),
    "AWS": ("amazon web services",),
    "GCP": ("google cloud", "google cloud platform"),
    "Azure": ("microsoft azure",),
    "Docker": (),
    "Kubernetes": ("k8s",),
    "Terraform": (),
    "Ansible": (),
    "Linux": (),
    "Git": (),
    "CI/CD": ("ci cd", "continuous integration", "continuous delivery"),
    "Jenkins": (),
    "GitHub Actions": (),
    "Prometheus": (),
    "Grafana": (),
    "Machine Learning": ("ml",),
    "Deep Learning": (),
    "NLP": ("natural language processing",),
    "Computer Vision": (),
    "TensorFlow": (),
    "PyTorch": (),
    "scikit-learn": ("sklearn", "scikit learn"),
    "Pandas": (),
    "NumPy": (),
    "LLMs": ("llm", "large language models"),
    "Data Analysis": (),
    "Statistics": (),
    "Tableau": (),
    "Power BI": ("powerbi",),
    "Excel": ("microsoft excel",),
    "Figma": (),
    "Agile": ("scrum",),
    "Jira": (),
    "Microservices": ("microservice",),
    "System Design": (),
    "Distributed Systems": (),
    "Security": ("cybersecurity", "information security"),
    "Salesforce": (),
    "SEO": (),
    "Product Management": (),
}

# Short or ambiguous tokens that must not be extracted from free text.
_TEXT_EXTRACTION_BLOCKLIST = {"c", "r", "go", "rest", "spring", "node", "ml", "ts", "js",
                              "py", "shell", "agile", "security", "excel", "statistics",
                              "express", "elastic search", "mongo", "rails", "vue", "swift",
                              "ruby", "git", "linux", "spark", "scala"}


def normalize_skill(name: str) -> str:
    value = unicodedata.normalize("NFKC", name or "").casefold().strip()
    value = re.sub(r"\s+", " ", value)
    return value


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, aliases in SKILL_ALIASES.items():
        index[normalize_skill(canonical)] = canonical
        for alias in aliases:
            index[normalize_skill(alias)] = canonical
    return index


def canonical_skill(name: str) -> str:
    """Return the canonical display name when known, else the cleaned input."""
    norm = normalize_skill(name)
    return _alias_index().get(norm, (name or "").strip())


def skill_key(name: str) -> str:
    """Comparison key: canonical (alias-resolved) and normalized."""
    return normalize_skill(canonical_skill(name))


def dedupe_skills(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        canonical = canonical_skill(name)
        key = normalize_skill(canonical)
        if key and key not in seen:
            seen.add(key)
            out.append(canonical)
    return out


@lru_cache(maxsize=1)
def _extraction_patterns() -> list[tuple[str, re.Pattern]]:
    patterns: list[tuple[str, re.Pattern]] = []
    for alias, canonical in _alias_index().items():
        if alias in _TEXT_EXTRACTION_BLOCKLIST:
            continue
        escaped = re.escape(alias)
        patterns.append(
            (canonical, re.compile(rf"(?<![\w+#.]){escaped}(?![\w+#])", re.IGNORECASE))
        )
    patterns.sort(key=lambda p: -len(p[1].pattern))
    return patterns


# Case-sensitive extraction for short/ambiguous names (e.g. "Go", "R").
_CASE_SENSITIVE = {
    "Go": re.compile(r"(?<![\w.])(?:Go|Golang)(?![\w+#])(?!\s+(?:to|through|beyond|above|live|ahead|deep)\b)"),
    "Ruby": re.compile(r"(?<![\w.])Ruby(?![\w])"),
    "Swift": re.compile(r"(?<![\w.])Swift(?![\w])"),
    "Git": re.compile(r"(?<![\w.])Git(?![\w])"),
    "Linux": re.compile(r"(?<![\w.])Linux(?![\w])"),
    "Spark": re.compile(r"(?<![\w.])(?:Apache )?Spark(?![\w])"),
    "Scala": re.compile(r"(?<![\w.])Scala(?![\w])"),
    "Agile": re.compile(r"(?<![\w.])(?:Agile|Scrum)(?![\w])"),
    "Excel": re.compile(r"(?<![\w.])(?:Microsoft )?Excel(?![\w])"),
    "REST APIs": re.compile(r"(?<![\w.])(?:REST|RESTful)(?![\w])"),
    "Node.js": re.compile(r"(?<![\w.])Node(?:\.js|JS)?(?![\w])"),
    "Machine Learning": re.compile(r"(?<![\w.])ML(?![\w])"),
}


def extract_skills(text: str, limit: int = 40) -> list[str]:
    """Find vocabulary skills mentioned in ``text`` (whole-token matches)."""
    if not text:
        return []
    found: set[str] = set()
    for canonical, pattern in _extraction_patterns():
        if canonical not in found and pattern.search(text):
            found.add(canonical)
    for canonical, pattern in _CASE_SENSITIVE.items():
        if canonical not in found and pattern.search(text):
            found.add(canonical)
    return sorted(found, key=str.casefold)[:limit]
