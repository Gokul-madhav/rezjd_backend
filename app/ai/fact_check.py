"""Deterministic fact checks for model-written resume suggestions.

A suggestion may only contain facts that already exist in the user's own
material (the resume plus their answers). These checks compare the suggested
text against that source and flag anything unsupported. They are evidence
checks, not a truth oracle: a suggestion that passes is *consistent with what
the user wrote*; a model-reported confidence is never used.

Validation status:

* ``verified``            every number/technology/claim is found in the source
* ``needs_confirmation``  something could not be found; the UI asks the user
* ``rejected``            malformed, empty or a no-op - never shown
"""
from __future__ import annotations

import re
from typing import Any, Optional

from app.services.jobs.skills_vocab import extract_skills

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z+#.]*")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from",
    "as", "is", "was", "were", "be", "been", "are", "that", "this", "it", "its", "into",
    "using", "used", "use", "via", "through", "across", "while", "which", "their", "our",
    "my", "i", "we", "new", "various", "multiple", "several", "including", "such",
}

# Phrases that assert a fact about scope, ownership or status. Each is only
# acceptable when the source material supports it (any listed evidence word).
_CLAIMS: list[tuple[str, re.Pattern[str], tuple[str, ...]]] = [
    ("leadership", re.compile(r"\b(led|lead|leading|headed|supervised|mentored|directed|spearheaded"
                              # Managing invoices is a duty; managing people is a claim.
                              r"|manag(?:ed|ing)(?=[^.\n]{0,40}\b(?:teams?|staff|people|interns?|engineers?|executives?|departments?|members|employees)\b))\b", re.I),
     ("led", "lead", "leading", "headed", "managed", "managing", "manager", "supervised", "mentored",
      "directed", "spearheaded", "team lead")),
    ("sole_ownership", re.compile(r"\b(single-handedly|independently|solely|sole owner|owned|took ownership|end-to-end ownership)\b", re.I),
     ("owned", "owner", "in charge", "single-handedly", "independently", "solely", "sole", "on my own", "alone", "end-to-end", "end to end")),
    ("production", re.compile(r"\b(production|in prod|live system|at scale|enterprise-scale|large-scale)\b", re.I),
     ("production", "prod", "live", "at scale", "enterprise", "large-scale", "large scale")),
    ("deployment", re.compile(r"\b(deployed|deploying|shipped|launched|released|rolled out)\b", re.I),
     ("deployed", "deploy", "deployment", "shipped", "launched", "released", "rolled out", "hosted", "published")),
    ("employment", re.compile(r"\b(full-time|full time|permanent employee|senior engineer|staff engineer)\b", re.I),
     ("full-time", "full time", "permanent", "senior", "staff")),
    ("research_result", re.compile(r"\b(state-of-the-art|published|peer-reviewed|outperform(?:ed|ing)?|benchmark(?:ed)?)\b", re.I),
     ("state-of-the-art", "published", "publication", "peer-reviewed", "outperform", "benchmark", "paper")),
    ("business_impact", re.compile(r"\b(revenue|profit|cost savings?|saved the company|customers?|clients?|users?)\b", re.I),
     ("revenue", "profit", "cost", "saved", "saving", "customer", "client", "user")),
]

_HELPED = re.compile(r"\b(?:helped|helping|assisted|assisting|supported|participated|contributed|shadowed|involved in)\b", re.I)
_SHARED = re.compile(r"\b(?:help\w*|assist\w*|support\w*|participat\w*|contribut\w*|shadow\w*|with the|alongside|as part of|took part)\b", re.I)

_FLAG_MESSAGES = {
    "unsupported_number": "Contains a number that is not in your resume or answers",
    "unsupported_technology": "Mentions a technology that is not in your resume or answers",
    "claim_requires_confirmation": "Makes a claim your resume does not state",
    "meaning_drift": "Wording moves a long way from the original sentence",
    "placement_unclear": "Choose which job or project this belongs to",
    "leaves_out_entry": "Leaves a whole project out of this version. Your original resume keeps it",
    "removes_line": "Takes this line out of your resume. It stays unless you accept",
    "role_upgraded": "Your resume says you helped with this. Accept only if you did it yourself",
    "job_term_unproven": "Uses a term from the job post that your resume and answers do not show",
    "borrowed_phrase": "Repeats the job post's own words about the company or the work. Check that they are true for you",
    "needs_user_information": "A stronger version needs a fact only you can supply",
}


# Tools that prove a practice the vocabulary knows under another name.
_IMPLIED = {"ci/cd": ("github actions", "gitlab ci", "jenkins", "circleci", "azure pipelines"),
            "javascript": ("typescript",), "prompt engineering": ("system prompt", "prompt template", "few-shot", "few shot"), "rest apis": ("fastapi", "flask api", "django rest", "express api"),
            "rest api": ("fastapi", "flask api", "django rest", "express api")}
for _name in ("vector database", "vector databases", "vector db", "vector store", "vector stores"):
    _IMPLIED[_name] = ("chromadb", "pinecone", "weaviate", "faiss", "qdrant", "milvus", "pgvector")


def unproven_terms(jd_text: str, source: str) -> list[str]:
    """Tools and abbreviations the job names and the candidate's material does not."""
    low = (source or "").lower()
    names = extract_skills(jd_text or "", limit=80) + re.findall(r"\b(?=\w*[A-Z]\w*[A-Z])[A-Z][A-Za-z0-9]{2,7}\b", jd_text or "")
    have = {s.casefold() for s in extract_skills(source or "", limit=200)}
    return [n for n in dict.fromkeys(names) if n.lower() not in low and not _known(n, have, low)][:40]


def _known(skill: str, skills: set[str], source_low: str) -> bool:
    name = skill.casefold()
    return name in skills or name in source_low or any(t in source_low for t in _IMPLIED.get(name, ()))


def _numbers(text: str) -> set[str]:
    return {match.group(0).replace(",", "").rstrip(".") for match in _NUMBER.finditer(text or "")}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 2}


def _stem(word: str) -> str:
    for suffix in ("ation", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def check_suggestion(
    *,
    suggestion_type: str,
    original: Optional[str],
    suggested: str,
    source_text: str,
    needs_info: Optional[str] = None,
) -> dict[str, Any]:
    """Return ``{"status", "flags", "messages"}`` for one suggestion.

    ``source_text`` is everything the user supplied: resume + answers.
    """
    suggested = (suggested or "").strip()
    original = (original or "").strip() or None
    if not suggested or len(suggested) < 3:
        return {"status": "rejected", "flags": ["empty"], "messages": ["Empty suggestion."]}
    if original and suggested.casefold() == original.casefold():
        return {"status": "rejected", "flags": ["no_change"], "messages": ["Identical to the original."]}

    flags: list[dict[str, Any]] = []
    source = source_text or ""
    source_low = source.lower()

    if suggestion_type != "structure":
        extra_numbers = sorted(_numbers(suggested) - _numbers(source))
        if extra_numbers:
            flags.append({"code": "unsupported_number", "values": extra_numbers[:8]})

        source_skills = {s.casefold() for s in extract_skills(source, limit=400)}
        extra_tech = [
            s for s in extract_skills(suggested, limit=60)
            # A skill is supported if the vocabulary found it, or the literal
            # word appears anywhere in the user's material.
            if not _known(s, source_skills, source_low)
        ]
        if extra_tech:
            flags.append({"code": "unsupported_technology", "values": extra_tech[:8]})

        # Abbreviations taken over from the job post (ECG, SAP, CFA) are claims too.
        known_low = {t.casefold() for t in extra_tech}
        extra_terms = sorted({t for t in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", suggested)
                              if t not in source and not re.search(rf"\b{t}s?\b", source, re.I) and t.casefold() not in known_low
                              and not (t == "CD" or "CI/CD" in suggested and t in ("CI", "CD"))})
        if extra_terms and not suggested.isupper():
            flags.append({"code": "unsupported_technology", "values": extra_terms[:8]})

        for name, pattern, evidence in _CLAIMS:
            match = pattern.search(suggested)
            if match and not any(word in source_low for word in evidence):
                flags.append({"code": "claim_requires_confirmation", "values": [name, match.group(0)]})

        if suggestion_type == "rewrite" and original and _HELPED.search(original) and not _SHARED.search(suggested):
            flags.append({"code": "role_upgraded", "values": [_HELPED.search(original).group(0)]})

        if suggestion_type == "rewrite" and original:
            before = {_stem(w) for w in _content_words(original)}
            after = {_stem(w) for w in _content_words(suggested)}
            if len(before) >= 4:
                kept = len(before & after) / len(before)
                if kept < 0.25:
                    flags.append({"code": "meaning_drift", "values": [f"{round(kept * 100)}% of original terms kept"]})

    if needs_info and str(needs_info).strip():
        flags.append({"code": "needs_user_information", "values": [str(needs_info).strip()[:500]]})

    codes = [flag["code"] for flag in flags]
    return {
        "status": "needs_confirmation" if flags else "verified",
        "flags": flags,
        "messages": [_FLAG_MESSAGES.get(code, code) for code in dict.fromkeys(codes)],
    }


def original_is_from_resume(original: Optional[str], resume_text: str) -> bool:
    """True when a rewrite's ``original`` really is text from the resume."""
    if not original:
        return True
    squash = lambda value: re.sub(r"\s+", " ", value or "").strip().casefold()  # noqa: E731
    needle, haystack = squash(original), squash(resume_text)
    if needle in haystack:
        return True
    # PDF extraction breaks lines mid-sentence; accept a strong word overlap.
    words = [w for w in needle.split() if len(w) > 3]
    if len(words) < 4:
        return False
    return sum(1 for w in words if w in haystack) / len(words) >= 0.85


# ---------------------------------------------------------------------------
# Final validation of a generated resume
# ---------------------------------------------------------------------------
_TEX_COMMENT = re.compile(r"(?<!\\)%.*")
_TEX_HREF = re.compile(r"\\href\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}")
# Sizes, colours and column widths set how the page looks; none of it is content.
_TEX_LAYOUT = re.compile(
    r"\\fontsize\{[^{}]*\}\{[^{}]*\}|\\(?:color|columncolor|rowcolor)(?:\[[^\]]*\])?\{[^{}]*\}|\\(?:textcolor|colorbox|raisebox|setlength|hspace|vspace|rule)\*?\{[^{}]*\}"
    r"|\{\s*\d*\.?\d+\s*\\(?:textwidth|linewidth|columnwidth)\s*\}|[pmb]\{\s*\d*\.?\d+\s*\\(?:textwidth|linewidth|columnwidth)\s*\}"
    r"|\{?\\dimexpr[^{}]*\}?|\d*\.\d+\\(?:height|depth|textwidth|linewidth)")
_TEX_LENGTH = re.compile(r"-?\d+(?:\.\d+)?\s*(?:pt|em|ex|cm|mm|in|bp)\b")
_TEX_COMMAND = re.compile(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?")
_TEX_NOISE = re.compile(r"\\[^a-zA-Z]|[{}$&~^]|@\{[^}]*\}")
_SPLIT_ITEMS = re.compile(r"\s*(?:\\;\s*\$\\cdot\$\s*\\;|\$\\cdot\$|\\\\|\s\|\s|\\textbar(?:\{\})?|(?<!\\)&)\s*")


# List and table set-up ("\\begin{itemize}[leftmargin=15pt]") is layout, not content.
_TEX_ENV = re.compile(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?")
_NUMERIC_MONTH = re.compile(r"\b(0?[1-9]|1[0-2])/((?:19|20)\d{2})\b")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def _named_months(text: str, source_low: str) -> str:
    """"06/2025" -> "jun 2025" when the source names that month, so a reformatted date is not a new number."""
    def name(match: re.Match[str]) -> str:
        month = _MONTHS[int(match.group(1)) - 1]
        return f"{month} {match.group(2)}" if re.search(rf"\b{month}", source_low) else match.group(0)

    return _NUMERIC_MONTH.sub(name, text)


def _tex_plain(line: str) -> str:
    line = _TEX_LAYOUT.sub(" ", _TEX_LAYOUT.sub(" ", _TEX_ENV.sub(" ", line)))
    line = _TEX_COMMENT.sub("", line)
    line = _TEX_HREF.sub(r"\1", line)
    line = _TEX_LENGTH.sub(" ", line)
    line = _TEX_COMMAND.sub(" ", line)
    line = _TEX_NOISE.sub(" ", line)
    return re.sub(r"\s+", " ", line).strip()


def unsupported_resume_content(latex: str, source_text: str, *, limit: int = 12) -> list[str]:
    """Statements in generated LaTeX that the user's material does not support.

    ``source_text`` is the original resume plus every approved change. A
    statement is reported when most of its meaningful words, or any number or
    recognised technology in it, cannot be found there - the signature of a
    model filling a template slot with invented content (a made-up
    certification, grade or award). Returns plain-text statements, best effort;
    an empty list means nothing suspicious was found, not a proof of accuracy.
    """
    if "\\begin{document}" in latex:
        latex = latex[latex.index("\\begin{document}"):]
    source_low = (source_text or "").lower()
    source_words = {_stem(w) for w in _content_words(source_text)}
    source_numbers = _numbers(source_text)
    source_skills = {s.casefold() for s in extract_skills(source_text or "", limit=400)}

    flagged: list[str] = []
    seen: set[str] = set()
    for raw_line in latex.splitlines():
        if "RezJd-Generated-Resume" in raw_line:
            continue
        for piece in _SPLIT_ITEMS.split(raw_line):
            text = _tex_plain(piece)
            words = _content_words(text)
            if not text or text.casefold() in seen:
                continue
            reasons = []
            extra_numbers = sorted(_numbers(_named_months(text, source_low)) - source_numbers)
            if extra_numbers:
                reasons.append("number " + ", ".join(extra_numbers[:3]))
            extra_tech = [s for s in extract_skills(text, limit=30)
                          if not _known(s, source_skills, source_low)]
            if extra_tech:
                reasons.append("technology " + ", ".join(extra_tech[:3]))
            if len(words) >= 3:
                stems = {_stem(w) for w in words}
                supported = len(stems & source_words) / len(stems)
                if supported < 0.6:
                    reasons.append("wording not found in your resume")
            if reasons:
                seen.add(text.casefold())
                flagged.append(f"{text[:200]} ({'; '.join(reasons)})")
                if len(flagged) >= limit:
                    return flagged
    return flagged
