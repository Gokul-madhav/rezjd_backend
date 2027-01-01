"""Request/response schemas with explicit bounds.

The API historically accepted unbounded strings.  These limits protect token
spend, memory and LaTeX compilation while remaining generous for real resumes
and job descriptions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from app import config
from app.services.templates import TEMPLATES

TEXT_MAX = config.MAX_TEXT_CHARS
_OPERATION_RE = r"^[A-Za-z0-9_-]{8,64}$"


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    jd_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    is_rezjd_generated: bool = False
    # Client-generated idempotency key; the server charges exactly once.
    operation_id: Optional[str] = Field(default=None, pattern=_OPERATION_RE)


class AnalyzeResponse(BaseModel):
    ats_score: int = Field(..., ge=0, le=100)
    match_score: int = Field(..., ge=0, le=100)
    gaps: List[str] = Field(..., max_length=50)
    resume_summary: str = Field(..., max_length=8_000)
    jd_summary: str = Field(..., max_length=8_000)

    # Resume Intelligence detail. All optional so older cached results and
    # clients keep working. ``breakdown`` holds the rubric sub-scores that
    # sum to the two headline scores; ``measured`` lists the items computed
    # by code rather than judged by the model.
    breakdown: Optional[Dict[str, Any]] = None
    matched_skills: List[str] = Field(default_factory=list, max_length=80)
    missing_skills: List[str] = Field(default_factory=list, max_length=80)
    keyword_coverage: Optional[float] = Field(default=None, ge=0, le=1)
    sections_present: List[str] = Field(default_factory=list, max_length=20)
    sections_missing: List[str] = Field(default_factory=list, max_length=20)
    formatting_issues: List[str] = Field(default_factory=list, max_length=30)
    stats: Optional[Dict[str, Any]] = None


class QuestionsRequest(BaseModel):
    gaps: List[str] = Field(..., min_length=1, max_length=20)
    resume_text: str = Field(..., max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)
    # The analysis operation id; groups this flow's AI usage. Not billed.
    operation_id: Optional[str] = Field(default=None, pattern=_OPERATION_RE)

    @field_validator("gaps")
    @classmethod
    def _bounded_gaps(cls, gaps: List[str]) -> List[str]:
        cleaned = [g.strip() for g in gaps if isinstance(g, str)]
        cleaned = [g for g in cleaned if g][:20]
        if not cleaned:
            raise ValueError("At least one non-empty gap is required.")
        if any(len(g) > 500 for g in cleaned):
            raise ValueError("Each gap must be at most 500 characters.")
        return cleaned


class QuestionDetail(BaseModel):
    question: str = Field(..., max_length=1_000)
    why: str = Field(default="", max_length=600)
    # Heading of the job or project the question is about, when it is about one.
    about: Optional[str] = Field(default=None, max_length=300)
    optional: bool = False
    # The gap this question is meant to close, by its short name.
    gap: Optional[str] = Field(default=None, max_length=300)


class QuestionsResponse(BaseModel):
    questions: List[str] = Field(..., max_length=20)
    # Same order as ``questions``: why each answer matters, and whether the
    # question can be skipped.
    details: List[QuestionDetail] = Field(default_factory=list, max_length=20)
    # Jobs and projects of the resume: where the candidate can say an answer belongs.
    places: List[str] = Field(default_factory=list, max_length=60)


class QAPair(BaseModel):
    question: str = Field(..., min_length=1, max_length=1_000)
    answer: str = Field(default="", max_length=8_000)


class SuggestionsRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)
    # May be empty: sentence rewrites need no answers.
    qa_pairs: List[QAPair] = Field(default_factory=list, max_length=20)
    operation_id: Optional[str] = Field(default=None, pattern=_OPERATION_RE)
    resume_id: Optional[UUID] = None
    # breakdown.requirements from /analyze: what the job asks for, already checked.
    requirements: List[Dict[str, Any]] = Field(default_factory=list, max_length=40)


class SuggestionValidation(BaseModel):
    # verified | needs_confirmation
    status: str = Field(default="verified", max_length=32)
    flags: List[Dict[str, Any]] = Field(default_factory=list, max_length=20)
    messages: List[str] = Field(default_factory=list, max_length=20)


class Suggestion(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    section: str = Field(..., max_length=100)
    original: Optional[str] = Field(default=None, max_length=8_000)
    suggestion: str = Field(..., min_length=1, max_length=8_000)
    reason: str = Field(default="", max_length=2_000)
    impact: Literal["high", "medium", "low"] = "medium"

    # rewrite: same achievement, better wording. addition: new text grounded
    # in the user's answers. structure: an organisational change.
    type: Literal["rewrite", "addition", "structure"] = "addition"
    category: Optional[str] = Field(default=None, max_length=60)
    style: Optional[str] = Field(default=None, max_length=40)
    jd_keywords: List[str] = Field(default_factory=list, max_length=20)
    evidence: Optional[str] = Field(default=None, max_length=2_000)
    needs_info: Optional[str] = Field(default=None, max_length=1_000)
    # Heading of the job or project an addition goes under (or the skills
    # category), copied from the resume. Null when it applies to a whole section.
    target: Optional[str] = Field(default=None, max_length=300)
    validation: SuggestionValidation = Field(default_factory=SuggestionValidation)
    status: Literal["pending", "accepted", "rejected", "edited", "needs_clarification"] = "pending"
    edited_text: Optional[str] = Field(default=None, max_length=8_000)


class SuggestionsResponse(BaseModel):
    suggestions: List[Suggestion] = Field(..., max_length=50)
    # Job and project headings found in the resume, for choosing a target.
    # A suggestion of category "new_project" is a whole project: its heading, then one point per line.
    targets: List[str] = Field(default_factory=list, max_length=60)
    # Identifies this set for the approval endpoints; null when suggestions
    # could not be stored (database not configured).
    batch_id: Optional[str] = None
    persisted: bool = False
    # (prompt_version_id, label) used for this generation; server-side only.
    _prompt: tuple = PrivateAttr(default=(None, None))


class RoastRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    mode: Literal["smooth", "funny", "brutal"] = "funny"


class RoastFinding(BaseModel):
    excerpt: str = Field(..., max_length=1_000)
    problem: str = Field(..., max_length=1_000)
    suggestion: str = Field(..., max_length=1_000)
    severity: Literal["high", "medium", "low"] = "medium"
    roast_line: str = Field(default="", max_length=600)


class RoastResponse(BaseModel):
    mode: Literal["smooth", "funny", "brutal"]
    overall_score: int = Field(..., ge=0, le=100)
    verdict: str = Field(..., max_length=2_000)
    findings: List[RoastFinding] = Field(..., max_length=20)
    priority_plan: List[str] = Field(..., max_length=10)


class GenerateResumeRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)
    accepted_suggestions: List[Suggestion] = Field(default_factory=list, max_length=50)
    template_id: str = Field(default="professional", max_length=64)
    target_pages: Optional[int] = None
    # The analysis operation id (groups AI usage for this resume flow).
    operation_id: Optional[str] = Field(default=None, pattern=_OPERATION_RE)
    # Rubric breakdown returned by /analyze. When supplied, updated scores
    # are recomputed in code instead of by another model call.
    analysis_breakdown: Optional[Dict[str, Any]] = None

    # Optional Career Workspace metadata.  These do not change generation
    # behaviour; when present and the database is available, the successful
    # generation is recorded in the Resume Library.
    resume_id: Optional[UUID] = None
    resume_title: Optional[str] = Field(default=None, max_length=200)
    target_role: Optional[str] = Field(default=None, max_length=200)
    target_company: Optional[str] = Field(default=None, max_length=200)
    source_resume_filename: Optional[str] = Field(default=None, max_length=255)

    @field_validator("template_id")
    @classmethod
    def _valid_template(cls, value: str) -> str:
        if value not in TEMPLATES:
            raise ValueError("Unknown resume template.")
        return value

    @field_validator("target_pages")
    @classmethod
    def _valid_target_pages(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        if value not in (1, 2):
            raise ValueError("target_pages must be 1 or 2.")
        return value


class GenerateResumeResponse(BaseModel):
    latex_source: str
    updated_ats_score: int = Field(..., ge=0, le=100)
    updated_match_score: int = Field(..., ge=0, le=100)
    # Present when the generation was saved to the Career Workspace.
    resume_id: Optional[UUID] = None
    resume_version_id: Optional[UUID] = None
    version_number: Optional[int] = None
    # Non-fatal persistence problem; the LaTeX/PDF result is still valid.
    persistence_warning: Optional[str] = None
    # Statements in the generated resume that could not be traced to the
    # user's resume or an approved suggestion, so the user can check them.
    integrity_warnings: List[str] = Field(default_factory=list)
    # Why the match score moved, and what still holds it back.
    newly_covered: List[str] = Field(default_factory=list)
    still_missing: List[str] = Field(default_factory=list)


class CompileResumeRequest(BaseModel):
    """LaTeX source to be compiled into a PDF."""

    latex_source: str = Field(
        ..., min_length=1, max_length=config.LATEX_MAX_SOURCE_CHARS
    )
