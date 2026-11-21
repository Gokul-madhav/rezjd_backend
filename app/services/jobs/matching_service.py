"""Explainable baseline job ↔ profile matching (ALGORITHM_VERSION ``v1``).

Score = Σ(weight_d × score_d) / Σ(weight_d) over the dimensions that *can be
evaluated*. A dimension with missing inputs is excluded and its weight is
redistributed (renormalized) — it never receives free credit. When fewer
than two dimensions are evaluable, the overall score is still returned but
``confidence`` is "low" and the explanation says why.

Dimensions (default weights from config, product settings — not validated):
  skills 0.40 · role 0.20 · experience 0.15 · location 0.10
  description 0.10 · salary 0.05

The score is an estimate of profile/listing overlap, not a hiring
probability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Optional

from app import config
from app.services.jobs.normalization import normalize_key
from app.services.jobs.skills_vocab import canonical_skill, skill_key

# v2: relevance gate (role/skills must match for a high score), generic
# title words ("engineer", "manager", ...) no longer count as a role match.
ALGORITHM_VERSION = "v2"

LABEL_THRESHOLDS = (
    (75, "strong", "Strong match"),
    (55, "good", "Good match"),
    (35, "partial", "Partial match"),
    (0, "low", "Low match"),
)


def weights() -> dict[str, float]:
    return {
        "skills": config.JOB_MATCH_SKILL_WEIGHT,
        "role": config.JOB_MATCH_ROLE_WEIGHT,
        "experience": config.JOB_MATCH_EXPERIENCE_WEIGHT,
        "location": config.JOB_MATCH_LOCATION_WEIGHT,
        "description": config.JOB_MATCH_DESCRIPTION_WEIGHT,
        "salary": config.JOB_MATCH_SALARY_WEIGHT,
    }


def label_for(score: int) -> tuple[str, str]:
    for threshold, key, text in LABEL_THRESHOLDS:
        if score >= threshold:
            return key, text
    return "low", "Low match"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class ProfileInput:
    """Everything matching may use about a user (no PII beyond what's needed)."""

    skills: list[str] = field(default_factory=list)
    target_roles: list[str] = field(default_factory=list)
    current_title: Optional[str] = None
    past_titles: list[str] = field(default_factory=list)
    years_of_experience: Optional[float] = None
    project_technologies: list[str] = field(default_factory=list)
    preferred_locations: list[str] = field(default_factory=list)
    preferred_countries: list[str] = field(default_factory=list)
    preferred_workplace_types: list[str] = field(default_factory=list)
    preferred_employment_types: list[str] = field(default_factory=list)
    minimum_salary: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    summary_keywords: list[str] = field(default_factory=list)

    def version(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    @property
    def is_empty(self) -> bool:
        return not (self.skills or self.target_roles or self.current_title or self.past_titles)


@dataclass
class JobInput:
    title: str
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    description_text: Optional[str] = None
    experience_min_years: Optional[int] = None
    experience_max_years: Optional[int] = None
    seniority_level: Optional[str] = None
    workplace_type: str = "unknown"
    employment_type: Optional[str] = None
    location: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None
    salary_min: Optional[Decimal] = None
    salary_max: Optional[Decimal] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    content_hash: str = ""

    @classmethod
    def from_job(cls, job: Any, *, include_description: bool = True) -> "JobInput":
        return cls(
            title=job.title,
            required_skills=list(job.required_skills or []),
            preferred_skills=list(job.preferred_skills or []),
            description_text=job.description_text if include_description else None,
            experience_min_years=job.experience_min_years,
            experience_max_years=job.experience_max_years,
            seniority_level=job.seniority_level,
            workplace_type=job.workplace_type or "unknown",
            employment_type=job.employment_type,
            location=job.location,
            city=job.city,
            country=job.country,
            salary_min=job.salary_min,
            salary_max=job.salary_max,
            salary_currency=job.salary_currency,
            salary_period=job.salary_period,
            content_hash=job.content_hash or "",
        )


@dataclass
class Dimension:
    key: str
    weight: float
    score: Optional[int]  # None = not evaluable (excluded from the total)
    summary: str
    detail: dict = field(default_factory=dict)


@dataclass
class MatchResult:
    score: int
    label: str
    label_text: str
    confidence: str
    dimensions: list[Dimension]
    matched_skills: list[str]
    missing_skills: list[str]
    matched_preferred_skills: list[str]
    highlights: list[str]
    limitations: list[str]
    algorithm_version: str = ALGORITHM_VERSION

    def component(self, key: str) -> Optional[int]:
        return next((d.score for d in self.dimensions if d.key == key), None)

    def explanation(self) -> dict:
        return {
            "label": self.label,
            "label_text": self.label_text,
            "confidence": self.confidence,
            "highlights": self.highlights,
            "limitations": self.limitations,
            "matched_preferred_skills": self.matched_preferred_skills,
            "dimensions": [
                {"key": d.key, "weight": d.weight, "score": d.score, "summary": d.summary,
                 "detail": d.detail}
                for d in self.dimensions
            ],
            "disclaimer": "Estimated overlap between your profile and this listing — "
                          "not a hiring probability or guarantee.",
        }


# ---------------------------------------------------------------------------
# Role similarity
# ---------------------------------------------------------------------------
_ROLE_SYNONYMS = {
    "developer": "engineer", "programmer": "engineer", "dev": "engineer", "swe": "engineer",
    "sde": "engineer", "engineering": "engineer", "frontend": "front end",
    "front-end": "front end", "backend": "back end", "back-end": "back end",
    "fullstack": "full stack", "full-stack": "full stack", "ml": "machine learning",
    "ai": "artificial intelligence", "devops": "dev ops", "sre": "site reliability",
    "pm": "product manager", "ux": "user experience", "ui": "user interface",
    "qa": "quality assurance", "analytics": "analyst", "scientist": "scientist",
}
_LEVEL_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "staff", "principal", "intern", "internship",
    "associate", "head", "chief", "director", "manager", "i", "ii", "iii", "iv", "v", "mid",
    "level", "entry", "graduate", "new", "grad", "the", "of", "and", "for", "with", "a", "an",
    "remote", "hybrid", "onsite", "contract", "full", "time", "part",
}


# Head nouns shared by unrelated jobs ("Software Engineer" / "Sales Engineer",
# "Product Manager" / "Store Manager"). Sharing only these is not a role match.
_GENERIC_ROLE_WORDS = {
    "engineer", "manager", "analyst", "specialist", "consultant", "executive", "officer",
    "assistant", "coordinator", "administrator", "representative", "technician", "associate",
    "advisor", "agent", "operator", "worker", "staff", "member", "professional", "expert",
    "partner", "support", "services", "service", "team", "group", "department",
    "development", "business", "site", "general", "senior", "operations",
}


# Title words that place a job in the same field, so e.g. "Software Developer"
# and "Full Stack Engineer" count as related even with no specific word shared.
_ROLE_FAMILIES = (
    {"software", "full", "stack", "front", "back", "web", "mobile", "android", "ios", "application",
     "applications", "platform", "java", "python", "javascript", "react", "node", "net", "golang",
     "programming", "cloud", "dev", "ops", "reliability", "embedded", "firmware", "game"},
    {"data", "machine", "learning", "artificial", "intelligence", "scientist", "science", "bi",
     "business intelligence", "statistician", "nlp", "vision", "deep"},
    {"design", "designer", "user", "experience", "interface", "graphic", "visual", "product design"},
    {"marketing", "seo", "content", "brand", "growth", "social", "media", "digital", "copywriter"},
    {"sales", "account", "customer", "success"},
    {"finance", "financial", "accountant", "accounting", "audit", "tax", "treasury", "payroll"},
    {"hr", "human", "resources", "recruiter", "recruitment", "talent", "acquisition", "people"},
    {"quality", "assurance", "test", "testing", "tester", "automation", "sdet"},
    {"security", "cyber", "cybersecurity", "penetration", "soc", "infosec"},
)


def _role_tokens(title: str) -> set[str]:
    text = normalize_key(title)
    for src, dst in _ROLE_SYNONYMS.items():
        text = re.sub(rf"\b{re.escape(src)}\b", dst, text)
    tokens = {t for t in text.split() if t and t not in _LEVEL_WORDS and not t.isdigit()}
    return tokens


def role_similarity(a: str, b: str) -> float:
    ta, tb = _role_tokens(a), _role_tokens(b)
    if not ta or not tb:
        return 0.0
    shared = ta & tb
    overlap = len(shared)
    if overlap == 0:
        same_field = any((ta - _GENERIC_ROLE_WORDS) & fam and (tb - _GENERIC_ROLE_WORDS) & fam
                         for fam in _ROLE_FAMILIES)
        return 0.6 if same_field else 0.0
    # Containment favours "Software Engineer" vs "Senior Software Engineer, Payments".
    containment = overlap / min(len(ta), len(tb))
    jaccard = overlap / len(ta | tb)
    sim = 0.7 * containment + 0.3 * jaccard
    if not (shared - _GENERIC_ROLE_WORDS):
        # Only a generic word in common ("Software Engineer" vs "Sales Engineer").
        sim *= 0.35
    if any((ta - _GENERIC_ROLE_WORDS) & fam and (tb - _GENERIC_ROLE_WORDS) & fam for fam in _ROLE_FAMILIES):
        sim = max(sim, 0.6)  # same field (e.g. software / data / design)
    return round(sim, 3)


def role_keywords(titles: list[str]) -> set[str]:
    """Distinctive words from the user's role titles, for finding candidate jobs."""
    words: set[str] = set()
    for title in titles:
        for token in normalize_key(title or "").split():
            if len(token) >= 3 and token not in _LEVEL_WORDS and token not in _GENERIC_ROLE_WORDS                     and not token.isdigit():
                words.add(token)
    return words


# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------
def _score_skills(p: ProfileInput, j: JobInput, weight: float) -> tuple[Dimension, list, list, list]:
    user_keys: dict[str, str] = {}
    for name in p.skills + p.project_technologies:
        if isinstance(name, str) and name.strip():
            user_keys.setdefault(skill_key(name), canonical_skill(name))
    required = list(dict.fromkeys(canonical_skill(s) for s in j.required_skills if s))
    preferred = [
        s for s in dict.fromkeys(canonical_skill(s) for s in j.preferred_skills if s)
        if skill_key(s) not in {skill_key(r) for r in required}
    ]
    if not required and not preferred:
        return Dimension("skills", weight, None, "The listing does not specify skills we could identify."), [], [], []
    if not user_keys:
        return (
            Dimension("skills", weight, None,
                      "Add skills to your Career Workspace to compare them with this listing.",
                      {"job_skills": required + preferred}),
            [], required, [],
        )
    matched = [s for s in required if skill_key(s) in user_keys]
    missing = [s for s in required if skill_key(s) not in user_keys]
    matched_pref = [s for s in preferred if skill_key(s) in user_keys]

    if required:
        core = len(matched) / len(required)
        bonus = (len(matched_pref) / len(preferred)) * 0.15 if preferred else 0.0
        ratio = min(1.0, core * (0.85 if preferred else 1.0) + bonus)
    else:
        ratio = len(matched_pref) / len(preferred)
    evidence = {s: ("project" if skill_key(s) not in {skill_key(x) for x in p.skills} else "skills")
                for s in matched + matched_pref}
    summary = (
        f"{len(matched)} of {len(required)} listed skills found in your profile"
        if required else f"{len(matched_pref)} of {len(preferred)} preferred skills found"
    )
    return (
        Dimension("skills", weight, round(ratio * 100), summary,
                  {"matched": matched, "missing": missing, "matched_preferred": matched_pref,
                   "evidence": evidence}),
        matched, missing, matched_pref,
    )


def _score_role(p: ProfileInput, j: JobInput, weight: float) -> Dimension:
    candidates = [(r, "target role") for r in p.target_roles if r]
    if p.current_title:
        candidates.append((p.current_title, "current title"))
    candidates += [(t, "past role") for t in p.past_titles[:5] if t]
    if not candidates:
        return Dimension("role", weight, None, "Add target roles or a professional title to compare roles.")
    best, best_from, best_kind = 0.0, None, None
    for title, kind in candidates:
        sim = role_similarity(title, j.title)
        if kind == "past role":
            sim *= 0.85
        if sim > best:
            best, best_from, best_kind = sim, title, kind
    score = round(best * 100)
    if score >= 75:
        summary = f"Strong alignment with your {best_kind} “{best_from}”."
    elif score >= 40:
        summary = f"Partial alignment with your {best_kind} “{best_from}”."
    else:
        summary = "The job title does not closely match your target roles or titles."
    return Dimension("role", weight, score, summary, {"compared_with": best_from, "source": best_kind})


_SENIORITY_YEARS = {"intern": (0, 1), "junior": (0, 2), "mid": (2, 5), "senior": (5, 9),
                    "lead": (6, 12), "principal": (8, 20), "director": (10, 25), "executive": (12, 30)}


def _score_experience(p: ProfileInput, j: JobInput, weight: float) -> Dimension:
    if p.years_of_experience is None:
        return Dimension("experience", weight, None,
                         "Add your years of experience to compare with the listing.")
    years = float(p.years_of_experience)
    low, high, basis = j.experience_min_years, j.experience_max_years, "stated requirement"
    if low is None and high is None and j.seniority_level in _SENIORITY_YEARS:
        low, high = _SENIORITY_YEARS[j.seniority_level]
        basis = f"typical range for a {j.seniority_level}-level title (estimate)"
    if low is None and high is None:
        return Dimension("experience", weight, None,
                         "The listing does not state an experience requirement, so it cannot be compared.")
    if low is not None and years < low:
        gap = low - years
        # Gentle slope with a floor: most postings' stated minimums are
        # aspirational, not hard cutoffs, so being somewhat short of one
        # shouldn't crater the score - role/skills are what should flag a
        # job as genuinely irrelevant, not an experience-years gap alone.
        score = max(30, round(100 - gap * 12))
        summary = f"You have {years:g} years; the {basis} is {low}+ years."
    elif high is not None and years > high + 3:
        score = 70
        summary = f"You have {years:g} years, above the {basis} of {low or 0}–{high} years."
    else:
        score = 100
        rng = f"{low}+" if high is None else f"{low or 0}–{high}"
        summary = f"Your {years:g} years fits the {basis} ({rng} years)."
    if basis != "stated requirement":
        score = round(score * 0.8 + 10)  # dampen estimated comparisons toward neutral
    return Dimension("experience", weight, min(100, score), summary,
                     {"user_years": years, "job_min": low, "job_max": high, "basis": basis})


def _score_location(p: ProfileInput, j: JobInput, weight: float) -> Dimension:
    prefs_work = {w.lower() for w in p.preferred_workplace_types if w}
    prefs_loc = [normalize_key(l) for l in p.preferred_locations if l]
    prefs_country = {normalize_key(c) for c in p.preferred_countries if c}
    if not (prefs_work or prefs_loc or prefs_country):
        return Dimension("location", weight, None,
                         "Set location or work-mode preferences to compare locations.")
    parts: list[tuple[float, str]] = []
    if prefs_work:
        if j.workplace_type == "unknown":
            parts.append((0.5, "The listing does not state remote/hybrid/onsite."))
        elif j.workplace_type in prefs_work:
            parts.append((1.0, f"{j.workplace_type.capitalize()} matches your work-mode preference."))
        else:
            # A work-mode mismatch is a preference, not disqualifying -
            # worth a small floor rather than zeroing the dimension out.
            parts.append((0.25, f"Listing is {j.workplace_type}; you prefer {', '.join(sorted(prefs_work))}."))
    if prefs_loc or prefs_country:
        job_loc = normalize_key(" ".join(filter(None, [j.location, j.city, j.country])))
        if j.workplace_type == "remote" and ("remote" in prefs_loc or "remote" in prefs_work):
            parts.append((1.0, "Remote role matches your remote preference."))
        elif not job_loc:
            parts.append((0.5, "The listing has no location."))
        elif any(l and l in job_loc for l in prefs_loc) or (
            j.country and normalize_key(j.country) in prefs_country
        ):
            parts.append((1.0, f"Location “{j.location}” matches your preferences."))
        else:
            parts.append((0.25, f"Location “{j.location}” is outside your preferred locations."))
    score = round(sum(s for s, _ in parts) / len(parts) * 100)
    return Dimension("location", weight, score, " ".join(t for _, t in parts))


_WORD = re.compile(r"[a-z][a-z0-9+#.]{2,}")
_STOP = {"and", "the", "with", "for", "you", "our", "are", "will", "your", "that", "this",
         "have", "from", "work", "team", "who", "about", "all", "can", "has", "more", "into",
         "their", "they", "what", "years", "experience", "role", "job", "skills", "strong"}


# Only the start of a description is compared: it holds the summary and core
# requirements, and it lets recommendation lists fetch a short prefix instead
# of every full description (the dominant cost of ranking hundreds of jobs).
DESCRIPTION_SCORE_CHARS = 1500


def _score_description(p: ProfileInput, j: JobInput, weight: float) -> Dimension:
    text = (j.description_text or "")[:DESCRIPTION_SCORE_CHARS].lower()
    if len(text) < 200:
        return Dimension("description", weight, None, "The listing description is too short to compare.")
    terms = [t.lower() for t in (p.skills + p.project_technologies + p.target_roles + p.summary_keywords) if t]
    terms = list(dict.fromkeys(t for t in terms if len(t) >= 2))[:80]
    if not terms:
        return Dimension("description", weight, None,
                         "Add skills or a summary to compare with the description.")
    words = set(_WORD.findall(text)) - _STOP
    hits = [t for t in terms if (t in words) or (" " in t and t in text) or
            re.search(rf"(?<![\w]){re.escape(t)}(?![\w])", text)]
    ratio = len(hits) / min(len(terms), 15)
    score = round(min(1.0, ratio) * 100)
    return Dimension("description", weight, score,
                     f"{len(hits)} of your profile terms appear in the description.",
                     {"terms_found": hits[:15]})


def _annualize(amount: float, period: Optional[str]) -> Optional[float]:
    factor = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}.get(period or "year")
    return amount * factor if factor else None


def _score_salary(p: ProfileInput, j: JobInput, weight: float) -> Dimension:
    if p.minimum_salary is None:
        return Dimension("salary", weight, None, "No salary preference set.")
    if j.salary_min is None and j.salary_max is None:
        return Dimension("salary", weight, None, "Salary is not provided by the listing.")
    if p.salary_currency and j.salary_currency and p.salary_currency != j.salary_currency:
        return Dimension("salary", weight, None,
                         f"Listing salary is in {j.salary_currency}; your preference is in {p.salary_currency}.")
    want = _annualize(float(p.minimum_salary), p.salary_period)
    top = float(j.salary_max if j.salary_max is not None else j.salary_min)
    offer = _annualize(top, j.salary_period)
    if want is None or offer is None or want <= 0:
        return Dimension("salary", weight, None, "Salary could not be compared.")
    ratio = offer / want
    # Gentler slope with a floor: salary ranges are often negotiable and
    # listings frequently lowball the posted range, so falling short of a
    # stated minimum shouldn't zero this dimension out.
    score = 100 if ratio >= 1 else max(20, round(100 - (1 - ratio) * 120))
    period_note = "" if j.salary_period else " (period not stated; assumed annual)"
    return Dimension("salary", weight, score,
                     ("Listed range meets your minimum" if ratio >= 1 else "Listed range is below your minimum")
                     + period_note + ".")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def compute_match(profile: ProfileInput, job: JobInput) -> MatchResult:
    w = weights()
    skills_dim, matched, missing, matched_pref = _score_skills(profile, job, w["skills"])
    dims = [
        skills_dim,
        _score_role(profile, job, w["role"]),
        _score_experience(profile, job, w["experience"]),
        _score_location(profile, job, w["location"]),
        _score_description(profile, job, w["description"]),
        _score_salary(profile, job, w["salary"]),
    ]
    evaluable = [d for d in dims if d.score is not None and d.weight > 0]
    total_weight = sum(d.weight for d in evaluable)
    if total_weight <= 0:
        score = 0
    else:
        score = round(sum(d.weight * d.score for d in evaluable) / total_weight)
    score = max(0, min(100, int(score)))

    # Relevance gate: experience, location and salary say nothing about
    # whether this is the *kind* of job the user wants, so they must not be
    # able to lift an unrelated job (e.g. a Mechanical Engineer role for a
    # software developer) into a "good match". Scale the score down unless the
    # role or skills (or, failing both, the description) actually match.
    relevance_note = None
    by_key = {d.key: d for d in evaluable}
    core = [by_key[k].score for k in ("role", "skills") if k in by_key]
    if not core and "description" in by_key:
        core = [round(by_key["description"].score * 0.8)]
    if core:
        relevance = 0.5 * max(core) + 0.5 * (sum(core) / len(core))
        factor = 0.3 + 0.7 * min(1.0, relevance / 60.0)
        if factor < 1.0:
            score = round(score * factor)
            if relevance < 40:
                relevance_note = "Score lowered: the job title and skills don't closely match your profile."
    elif evaluable:
        # Nothing tells us whether the job is relevant - never call it a strong match.
        score = min(score, 45)
        relevance_note = "Score capped: we couldn't compare the role or skills for this job."
    score = max(0, min(100, int(score)))
    core_evaluable = sum(1 for d in evaluable if d.key in ("skills", "role"))
    confidence = "high" if len(evaluable) >= 4 and core_evaluable == 2 else (
        "medium" if len(evaluable) >= 2 and core_evaluable >= 1 else "low"
    )
    label, label_text = label_for(score)

    highlights: list[str] = []
    if matched:
        highlights.append("Relevant skills: " + ", ".join(matched[:8]) + ".")
    if missing:
        highlights.append("Not found in your profile (may be unverified, not absent): "
                          + ", ".join(missing[:8]) + ".")
    for d in dims:
        if d.score is not None and d.key in ("role", "experience", "location", "salary"):
            highlights.append(d.summary)
    limitations = [d.summary for d in dims if d.score is None]
    if relevance_note:
        limitations.insert(0, relevance_note)
    if confidence == "low":
        limitations.insert(0, "Limited data — this estimate is based on few comparable fields.")

    return MatchResult(
        score=score, label=label, label_text=label_text, confidence=confidence,
        dimensions=dims, matched_skills=matched, missing_skills=missing,
        matched_preferred_skills=matched_pref, highlights=highlights, limitations=limitations,
    )


def input_version(profile: ProfileInput, job: JobInput) -> str:
    raw = f"{profile.version()}:{job.content_hash}:{json.dumps(weights(), sort_keys=True)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def freshness(age_days: Optional[float]) -> float:
    """1.0 for brand-new listings, decaying with a ~30-day half-life."""
    if age_days is None:
        return 0.5
    return math.pow(0.5, max(0.0, age_days) / 30.0)
