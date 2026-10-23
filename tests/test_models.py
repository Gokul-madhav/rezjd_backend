"""Schema bounds and validation."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app import config
from app.models import (
    AnalyzeRequest,
    GenerateResumeRequest,
    QuestionsRequest,
    Suggestion,
)


def test_analyze_request_rejects_oversized_text():
    with pytest.raises(ValidationError):
        AnalyzeRequest(resume_text="a" * (config.MAX_TEXT_CHARS + 1), jd_text="j")


def test_analyze_request_rejects_empty_text():
    with pytest.raises(ValidationError):
        AnalyzeRequest(resume_text="", jd_text="j")


def test_operation_id_pattern_is_enforced():
    with pytest.raises(ValidationError):
        AnalyzeRequest(resume_text="r", jd_text="j", operation_id="bad id")
    assert AnalyzeRequest(resume_text="r", jd_text="j", operation_id="op_valid_01").operation_id == "op_valid_01"


def test_questions_gaps_are_bounded():
    with pytest.raises(ValidationError):
        QuestionsRequest(gaps=["g"] * 21, resume_text="r", jd_text="j")
    with pytest.raises(ValidationError):
        QuestionsRequest(gaps=["x" * 501], resume_text="r", jd_text="j")
    with pytest.raises(ValidationError):
        QuestionsRequest(gaps=["   "], resume_text="r", jd_text="j")


def test_resume_generation_validates_template():
    with pytest.raises(ValidationError):
        GenerateResumeRequest(
            resume_text="r", jd_text="j", accepted_suggestions=[], template_id="../../x"
        )
    ok = GenerateResumeRequest(
        resume_text="r", jd_text="j", accepted_suggestions=[], template_id="professional"
    )
    assert ok.template_id == "professional"


def test_resume_generation_validates_target_pages():
    with pytest.raises(ValidationError):
        GenerateResumeRequest(
            resume_text="r", jd_text="j", accepted_suggestions=[],
            template_id="professional", target_pages=3,
        )
    ok = GenerateResumeRequest(
        resume_text="r", jd_text="j", accepted_suggestions=[],
        template_id="professional", target_pages=2,
    )
    assert ok.target_pages == 2


def test_suggestion_impact_is_constrained():
    base = {"id": "s1", "section": "Skills", "suggestion": "Add Python", "reason": "ATS"}
    assert Suggestion(**base).impact == "medium"
    assert Suggestion(**base, impact="high").impact == "high"
    with pytest.raises(ValidationError):
        Suggestion(**base, impact="critical")


def test_invalid_template_rejected_over_http(client, auth_as):
    auth_as("user-1")
    response = client.post(
        "/resume/generate",
        json={
            "resume_text": "r",
            "jd_text": "j",
            "accepted_suggestions": [],
            "template_id": "../../etc/passwd",
        },
    )
    assert response.status_code == 422
