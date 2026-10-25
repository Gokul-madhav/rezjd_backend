"""Request/response schemas with explicit bounds.

The API historically accepted unbounded strings.  These limits protect token
spend, memory and LaTeX compilation while remaining generous for real resumes
and job descriptions.
"""
from __future__ import annotations

from typing import List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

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


class QuestionsRequest(BaseModel):
    gaps: List[str] = Field(..., min_length=1, max_length=20)
    resume_text: str = Field(..., max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)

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


class QuestionsResponse(BaseModel):
    questions: List[str] = Field(..., max_length=20)


class QAPair(BaseModel):
    question: str = Field(..., min_length=1, max_length=1_000)
    answer: str = Field(default="", max_length=8_000)


class SuggestionsRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)
    qa_pairs: List[QAPair] = Field(..., min_length=1, max_length=20)


class Suggestion(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    section: str = Field(..., max_length=100)
    original: Optional[str] = Field(default=None, max_length=8_000)
    suggestion: str = Field(..., min_length=1, max_length=8_000)
    reason: str = Field(default="", max_length=2_000)
    impact: Literal["high", "medium", "low"] = "medium"


class SuggestionsResponse(BaseModel):
    suggestions: List[Suggestion] = Field(..., max_length=50)


class GenerateResumeRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, max_length=TEXT_MAX)
    jd_text: str = Field(..., max_length=TEXT_MAX)
    accepted_suggestions: List[Suggestion] = Field(default_factory=list, max_length=50)
    template_id: str = Field(default="professional", max_length=64)
    target_pages: Optional[int] = None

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


class CompileResumeRequest(BaseModel):
    """LaTeX source to be compiled into a PDF."""

    latex_source: str = Field(
        ..., min_length=1, max_length=config.LATEX_MAX_SOURCE_CHARS
    )
