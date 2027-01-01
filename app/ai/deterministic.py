"""Rule-based resume analysis: everything that does not need a language model.

Used to (a) skip model calls outright, (b) hand the model measured facts so
it does not spend tokens recounting them, and (c) aggregate and re-compute
scores in code so they are reproducible.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

from app.ai import requirements as job_requirements
from app.services.jobs.skills_vocab import extract_skills
from app.services.resume_parser import _split_sections, _strip_bullet

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?:\+?\d[\d\s().-]{8,}\d)")
_LINK = re.compile(r"(linkedin\.com|github\.com|gitlab\.com|https?://|www\.)", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![A-Za-z])\$?\d[\d,]*(?:\.\d+)?\s*(?:%|k\b|m\b|x\b|\+|percent|ms\b|hrs?\b|hours?\b|users?\b)?", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE_FORMATS = {
    "Mon YYYY": re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+(?:19|20)\d{2}\b", re.IGNORECASE),
    "MM/YYYY": re.compile(r"\b(?:0?[1-9]|1[0-2])\s*[/-]\s*(?:19|20)\d{2}\b"),
    "YYYY only": re.compile(r"(?<![/\-\w])(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|present|current|now)", re.IGNORECASE),
}
_WORD = re.compile(r"[A-Za-z][A-Za-z+#.'-]*")

RESUME_SECTIONS = ("summary", "experience", "education", "projects", "skills")
# Sections every resume is expected to have. "projects" is reported when
# present but never counted as missing: many roles have no project section.
REQUIRED_SECTIONS = ("summary", "experience", "education", "skills")
WEAK_OPENERS = (
    "worked on", "responsible for", "helped", "helped with", "assisted", "assisted with",
    "involved in", "participated in", "tasked with", "duties included", "worked with",
    "handled", "did", "made", "was part of", "took part in",
)
_PAST = re.compile(r"^[A-Z]?[a-z]+ed\b")
_PRESENT = re.compile(r"^[A-Z]?[a-z]+(?:ing|s)\b")
_JD_SIGNALS = (
    "responsibilities", "requirements", "qualifications", "we are looking", "you will",
    "what you'll do", "about the role", "job description", "must have", "nice to have",
    "preferred", "apply", "experience with", "years of experience", "the ideal candidate",
    "role", "position", "skills required", "who you are", "benefits", "salary",
)

ATS_MAX = {"headings": 15, "parse_safety": 10, "consistency": 10, "quantified": 20,
           "keywords": 25, "language": 10, "contact": 10}
MATCH_MAX = {"hard_skills": 30, "domain": 15, "experience": 20, "seniority": 15,
             "industry": 10, "education": 10}
# Below this many recognised job-description skills the vocabulary measure is
# too thin to override the model's own keyword judgement.
MIN_JD_SKILLS_FOR_COVERAGE = 5


def _bullets(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        is_bullet, body = _strip_bullet(raw.strip())
        if is_bullet and len(body) > 3:
            out.append(body)
    return out


def _has_metric(sentence: str) -> bool:
    without_years = _YEAR.sub(" ", sentence)
    return any(match.group(0).strip() for match in _NUMBER.finditer(without_years))


def resume_facts(resume_text: str) -> dict[str, Any]:
    """Measured structure of a resume (no judgement)."""
    header, sections = _split_sections(resume_text or "")
    head_text = "\n".join(header[:12]) or (resume_text or "")[:600]
    bullets = _bullets(resume_text or "")
    content_lines = [line for lines in sections.values() for line in lines]
    statements = bullets or [line for line in content_lines if len(line.split()) >= 6]
    quantified = [s for s in statements if _has_metric(s)]

    date_styles = [name for name, pattern in _DATE_FORMATS.items() if pattern.search(resume_text or "")]
    weak = []
    past = present = 0
    for statement in statements:
        low = statement.lower()
        opener = next((w for w in WEAK_OPENERS if low.startswith(w + " ") or low == w), None)
        if opener:
            weak.append({"text": statement[:300], "opener": opener})
        if _PAST.match(statement):
            past += 1
        elif _PRESENT.match(statement):
            present += 1

    normalized = Counter(re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip() for s in statements)
    repeated = [text for text, count in normalized.items() if count > 1 and len(text.split()) >= 4]
    long_paragraphs = [
        line[:300] for line in content_lines
        if len(line.split()) > 45 and not _strip_bullet(line)[0]
    ]
    return {
        "experience_years": job_requirements.experience_years(resume_text or ""),
        "sections_present": [name for name in RESUME_SECTIONS if sections.get(name)],
        "sections_missing": [name for name in REQUIRED_SECTIONS if not sections.get(name)],
        "other_sections": [name for name in sections if name not in RESUME_SECTIONS],
        "contact": {
            "email": bool(_EMAIL.search(head_text) or _EMAIL.search(resume_text or "")),
            "phone": bool(_PHONE.search(head_text)),
            "link": bool(_LINK.search(resume_text or "")),
        },
        "word_count": len(_WORD.findall(resume_text or "")),
        "bullet_count": len(bullets),
        "statement_count": len(statements),
        "quantified_count": len(quantified),
        "date_styles": date_styles,
        "weak_openers": weak[:12],
        "tense": {"past": past, "present": present},
        "repeated_statements": repeated[:8],
        "long_paragraphs": long_paragraphs[:6],
    }


def formatting_issues(facts: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if facts["sections_missing"]:
        issues.append("No clearly labelled section for: " + ", ".join(facts["sections_missing"]) + ".")
    contact = facts["contact"]
    missing_contact = [label for label, key in (("email", "email"), ("phone number", "phone")) if not contact[key]]
    if missing_contact:
        issues.append("Contact details missing: " + ", ".join(missing_contact) + ".")
    # Year-only ranges (typical for education) next to month ranges are normal;
    # only two different month notations count as inconsistent.
    month_styles = [style for style in facts["date_styles"] if style != "YYYY only"]
    if len(month_styles) > 1:
        issues.append("Dates use mixed formats (" + ", ".join(month_styles) + ").")
    if facts["statement_count"] and facts["bullet_count"] == 0:
        issues.append("Experience is written as paragraphs rather than bullet points.")
    if facts["long_paragraphs"]:
        issues.append(f"{len(facts['long_paragraphs'])} paragraph(s) run longer than 45 words.")
    tense = facts["tense"]
    if min(tense["past"], tense["present"]) >= 3:
        issues.append("Bullets mix past and present tense.")
    if facts["repeated_statements"]:
        issues.append(f"{len(facts['repeated_statements'])} statement(s) are repeated.")
    if facts["word_count"] < 150:
        issues.append("The resume is very short (under 150 words).")
    return issues


def keyword_coverage(resume_text: str, jd_text: str) -> dict[str, Any]:
    """Exact vocabulary-skill matching between the job description and resume."""
    jd_skills = extract_skills(jd_text or "", limit=60)
    resume_skills = {s.casefold() for s in extract_skills(resume_text or "", limit=200)}
    matched = [s for s in jd_skills if s.casefold() in resume_skills]
    missing = [s for s in jd_skills if s.casefold() not in resume_skills]
    # With only a handful of recognised skills a percentage would be noise.
    coverage = round(len(matched) / len(jd_skills), 3) if len(jd_skills) >= MIN_JD_SKILLS_FOR_COVERAGE else None
    return {"jd_skills": jd_skills, "matched": matched, "missing": missing, "coverage": coverage}


_ABSENT = re.compile(r"^\s*(?:no|missing|lacks?|lacking|does not mention|absent)\b", re.IGNORECASE)


def drop_false_gaps(gaps: list[str], resume_text: str) -> list[str]:
    """Remove "No mention of X" gaps when every skill they name is in the resume."""
    have = {s.casefold() for s in extract_skills(resume_text or "", limit=400)}
    kept = []
    for gap in gaps:
        named = {s.casefold() for s in extract_skills(gap, limit=20)}
        if _ABSENT.match(gap) and named and named <= have:
            continue
        kept.append(gap)
    return kept


def document_plausibility(resume_text: str, jd_text: str) -> tuple[str, list[str]]:
    """Cheap pre-check before any paid call.

    Returns ``("ok" | "reject" | "unsure", reasons)``. ``reject`` is reserved
    for inputs that are unambiguously unusable; anything borderline is
    ``unsure`` and goes to the model classifier.
    """
    reasons: list[str] = []
    resume_words = len(_WORD.findall(resume_text or ""))
    jd_words = len(_WORD.findall(jd_text or ""))
    if resume_words < 40:
        reasons.append("The resume is too short to be a resume/CV. Please upload your full resume.")
    if jd_words < 20:
        reasons.append("The job description is too short. Please paste the full job posting.")
    if reasons:
        return "reject", reasons

    facts = resume_facts(resume_text)
    resume_signals = len(facts["sections_present"]) + sum(facts["contact"].values())
    jd_low = (jd_text or "").lower()
    jd_signals = sum(1 for marker in _JD_SIGNALS if marker in jd_low)
    if resume_signals >= 4 and jd_signals >= 3:
        return "ok", []
    return "unsure", []


def findings_block(facts: dict[str, Any], coverage: dict[str, Any]) -> str:
    """Compact text handed to the analysis prompt."""
    contact = facts["contact"]
    lines = [
        "Sections found: " + (", ".join(facts["sections_present"]) or "none clearly labelled"),
        "Sections not found: " + (", ".join(facts["sections_missing"]) or "none"),
        f"Contact: email={'yes' if contact['email'] else 'no'}, phone={'yes' if contact['phone'] else 'no'}, "
        f"link={'yes' if contact['link'] else 'no'}",
        f"Statements: {facts['statement_count']} ({facts['bullet_count']} bullets), "
        f"{facts['quantified_count']} contain a number",
        "Date formats used: " + (", ".join(facts["date_styles"]) or "none detected"),
    ]
    if facts.get("experience_years"):
        lines.append(f"Experience, counted from the dated jobs: about {facts['experience_years']:g} years")
    if coverage["jd_skills"]:
        lines.append("Job skills found in resume: " + (", ".join(coverage["matched"]) or "none"))
        lines.append("Job skills NOT in resume: " + (", ".join(coverage["missing"]) or "none"))
    return "\n".join(lines)


def _clamp(value: Any, maximum: int) -> int:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return max(0, min(maximum, number))


def _measured_overrides(facts: dict[str, Any], coverage: dict[str, Any]) -> dict[str, int]:
    """Rubric items that code can measure exactly."""
    contact = facts["contact"]
    overrides = {
        "contact": 5 * int(contact["email"]) + 3 * int(contact["phone"]) + 2 * int(contact["link"]),
        "headings": round(
            ATS_MAX["headings"] * (len(REQUIRED_SECTIONS) - len(facts["sections_missing"])) / len(REQUIRED_SECTIONS)
        ),
    }
    if facts["statement_count"]:
        ratio = facts["quantified_count"] / facts["statement_count"]
        # Half of all statements carrying a real number earns full marks.
        overrides["quantified"] = round(ATS_MAX["quantified"] * min(1.0, ratio / 0.5))
    if coverage["coverage"] is not None and len(coverage["jd_skills"]) >= MIN_JD_SKILLS_FOR_COVERAGE:
        overrides["keywords"] = round(ATS_MAX["keywords"] * coverage["coverage"])
    return overrides


def _from_requirements(items: Any, resume_text: str) -> tuple[dict[str, int], dict[str, int]]:
    """(ATS, match) rubric items that follow from the checked requirements."""
    if not job_requirements.usable(items):
        return {}, {}
    shares = job_requirements.measure(items, resume_text)
    ats = {"keywords": round(ATS_MAX["keywords"] * shares["keywords"])} if "keywords" in shares else {}
    return ats, {key: round(MATCH_MAX[key] * shares[key]) for key in ("hard_skills", "domain") if key in shares}


def aggregate_scores(model_ats: Any, model_match: Any, facts: dict[str, Any],
                     coverage: dict[str, Any], requirements: Any = None, resume_text: str = "") -> dict[str, Any]:
    """Clamp the model's sub-scores, apply measured overrides, sum in code."""
    ats = {key: _clamp((model_ats or {}).get(key), maximum) for key, maximum in ATS_MAX.items()}
    match = {key: _clamp((model_match or {}).get(key), maximum) for key, maximum in MATCH_MAX.items()}
    measured = _measured_overrides(facts, coverage)
    ats.update(measured)
    if coverage["coverage"] is not None and len(coverage["jd_skills"]) >= MIN_JD_SKILLS_FOR_COVERAGE:
        # Blend: exact vocabulary coverage anchors the hard-skill score, the
        # model's judgement covers skills the vocabulary does not know.
        measured_hard = MATCH_MAX["hard_skills"] * coverage["coverage"]
        match["hard_skills"] = _clamp(0.6 * measured_hard + 0.4 * match["hard_skills"], MATCH_MAX["hard_skills"])
    from_job_ats, from_job_match = _from_requirements(requirements, resume_text)
    if from_job_ats or from_job_match:
        ats.update(from_job_ats)
        match.update(from_job_match)
        measured = {**measured, **from_job_ats}
    if any(r["kind"] == "experience" and r["status"] == "shown" for r in requirements or []):
        # The dated jobs cover the years asked for; a model that miscounted them cannot take that away.
        match["experience"] = max(match["experience"], round(0.9 * MATCH_MAX["experience"]))
        match["seniority"] = max(match["seniority"], round(0.5 * MATCH_MAX["seniority"]))
    return {
        "ats": ats,
        "match": match,
        "ats_max": dict(ATS_MAX),
        "match_max": dict(MATCH_MAX),
        "measured": sorted(measured) + (sorted(from_job_match) or (["hard_skills"] if "keywords" in measured else [])),
        "ats_score": sum(ats.values()),
        "match_score": sum(match.values()),
        **({"requirements": requirements} if from_job_ats or from_job_match else {}),
    }


def rescore_with_changes(breakdown: dict[str, Any], resume_text: str, jd_text: str,
                         accepted_texts: list[str],
                         replaced_texts: Optional[list[str]] = None,
                         edited_resume: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Recompute scores after accepted suggestions without a model call.

    Only the rubric items that code measures move (keywords, quantified
    statements, section headings, contact, hard-skill coverage). Items that
    were the model's judgement are kept from the original analysis, so the
    updated score can never rise for reasons the accepted text does not show.
    Returns ``None`` when the stored breakdown is unusable. ``edited_resume``
    is the resume with the accepted changes in place, when the caller has it.
    """
    try:
        ats = {key: _clamp(breakdown["ats"][key], maximum) for key, maximum in ATS_MAX.items()}
        match = {key: _clamp(breakdown["match"][key], maximum) for key, maximum in MATCH_MAX.items()}
    except (KeyError, TypeError):
        return None

    improved = edited_resume
    if improved is None:
        improved = resume_text or ""
        for original in replaced_texts or []:
            if original and original in improved:
                improved = improved.replace(original, " ", 1)
        improved = improved + "\n" + "\n".join(f"- {text}" for text in accepted_texts if text)

    before_cov = keyword_coverage(resume_text, jd_text)
    after_cov = keyword_coverage(improved, jd_text)
    before = _measured_overrides(resume_facts(resume_text), before_cov)
    after = _measured_overrides(resume_facts(improved), after_cov)
    for key, value in after.items():
        # Apply the measured change on top of the stored value; never below it.
        delta = value - before.get(key, value)
        ats[key] = _clamp(max(ats[key], ats[key] + delta), ATS_MAX[key])
    if (after_cov["coverage"] is not None and before_cov["coverage"] is not None
            and len(after_cov["jd_skills"]) >= MIN_JD_SKILLS_FOR_COVERAGE):
        gain = 0.6 * MATCH_MAX["hard_skills"] * (after_cov["coverage"] - before_cov["coverage"])
        match["hard_skills"] = _clamp(match["hard_skills"] + max(0.0, gain), MATCH_MAX["hard_skills"])
    result: dict[str, Any] = {}
    stored = breakdown.get("requirements")
    if job_requirements.usable(stored):
        after_rows = job_requirements.after_edits(stored, resume_text, improved)
        ats_now, match_now = _from_requirements(after_rows, improved)
        ats.update({key: max(_clamp(breakdown["ats"][key], ATS_MAX[key]), value) for key, value in ats_now.items()})
        match.update({key: max(_clamp(breakdown["match"][key], MATCH_MAX[key]), value)
                      for key, value in match_now.items()})
        was = {row["name"]: row["status"] for row in stored if isinstance(row, dict) and row.get("name")}
        result = {
            "newly_covered": [r["name"] for r in after_rows if r["status"] == "shown" and was.get(r["name"]) != "shown"],
            "still_missing": [r["name"] for r in after_rows if r["status"] == "absent" and r.get("must")],
        }
    return {"updated_ats_score": sum(ats.values()), "updated_match_score": sum(match.values()), **result}
