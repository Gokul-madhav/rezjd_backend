from pydantic import BaseModel
from typing import List, Optional


class AnalyzeRequest(BaseModel):
    resume_text: str
    jd_text: str
    is_rezjd_generated: bool = False  # True when the resume was built by RezJd


class AnalyzeResponse(BaseModel):
    ats_score: int
    match_score: int
    gaps: List[str]
    resume_summary: str
    jd_summary: str


class QuestionsRequest(BaseModel):
    gaps: List[str]
    resume_text: str
    jd_text: str


class QuestionsResponse(BaseModel):
    questions: List[str]


class QAPair(BaseModel):
    question: str
    answer: str


class SuggestionsRequest(BaseModel):
    resume_text: str
    jd_text: str
    qa_pairs: List[QAPair]


class Suggestion(BaseModel):
    id: str
    section: str          # e.g. "Skills", "Experience", "Summary"
    original: Optional[str]
    suggestion: str
    reason: str


class SuggestionsResponse(BaseModel):
    suggestions: List[Suggestion]


class GenerateResumeRequest(BaseModel):
    resume_text: str
    jd_text: str
    accepted_suggestions: List[Suggestion]
    template_id: str      # "professional" | "executive" | etc.
    preferred_pages: str = "auto"  # "1", "2", or "auto" (uses template default)


class GenerateResumeResponse(BaseModel):
    latex_source: str
    updated_ats_score: int
    updated_match_score: int
