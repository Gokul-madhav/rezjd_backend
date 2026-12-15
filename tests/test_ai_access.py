"""Follow-up AI steps need a paid analysis; every AI step has a daily limit."""
from __future__ import annotations

import pytest

from app import config
from app.models import AnalyzeResponse
from app.services import latex_compiler
from app.services.db import get_database
from app.services.store import AppStore, UsageLimitReached
from tests.conftest import seed_analysis, seed_user

R, J, OP = "my resume text", "the job description", "op_paid_000001"

STEPS = {
    "/questions/": {"gaps": ["g"]},
    "/suggestions/": {"qa_pairs": []},
    "/suggestions/rewrite": {"original": "Did a thing."},
    "/resume/generate": {"accepted_suggestions": [], "template_id": "professional"},
}


@pytest.fixture()
def model_calls(monkeypatch):
    """Replace the model-backed functions; any call is recorded."""
    import app.routers.questions as questions
    import app.routers.resume as resume
    import app.routers.roast as roast
    import app.routers.suggestions as suggestions
    from app.models import QuestionsResponse, RoastResponse, SuggestionsResponse

    calls = []

    def fake(name, result):
        def run(*args, **kwargs):
            calls.append(name)
            return result
        return run

    monkeypatch.setattr(questions, "generate_questions", fake("questions", QuestionsResponse(questions=["q"])))
    monkeypatch.setattr(suggestions, "generate_suggestions", fake("suggestions", SuggestionsResponse(suggestions=[])))
    monkeypatch.setattr(suggestions, "rewrite_sentence", fake("rewrite", {
        "suggestion": "s", "reason": "", "jd_keywords": [], "needs_info": None,
        "style": "concise", "validation": {},
    }))
    monkeypatch.setattr(resume, "generate_latex_resume", fake("latex", "\\begin{document}x\\end{document}"))
    monkeypatch.setattr(resume, "calculate_updated_scores", fake("scores", {
        "updated_ats_score": 1, "updated_match_score": 1,
    }))
    monkeypatch.setattr(roast, "generate_roast", fake("roast", RoastResponse(
        mode="funny", overall_score=1, verdict="v", findings=[], priority_plan=[],
    )))
    return calls


def post(client, path, **overrides):
    return client.post(path, json={"resume_text": R, "jd_text": J, **STEPS[path], **overrides})


@pytest.mark.parametrize("path", STEPS)
def test_follow_up_needs_a_paid_analysis_of_the_same_documents(client, auth_as, model_calls, path):
    auth_as("user-1")
    assert post(client, path).status_code == 402
    assert post(client, path, operation_id="op_made_up_0001").status_code == 402

    seed_analysis("someone-else", OP, R, J)
    assert post(client, path, operation_id=OP).status_code == 402

    seed_analysis("user-1", OP, R, J)
    assert post(client, path, operation_id=OP, resume_text="another resume").status_code == 402
    assert post(client, path, operation_id=OP, jd_text="another job").status_code == 402
    assert model_calls == []

    assert post(client, path, operation_id=OP).status_code == 200
    assert model_calls


def test_unfinished_or_refunded_analysis_does_not_count(client, auth_as, model_calls):
    auth_as("user-1")
    seed_user("user-1", credits=1)
    store = AppStore()
    store.begin_operation("user-1", OP)
    assert post(client, "/questions/", operation_id=OP).status_code == 402
    store.reverse_operation("user-1", OP)
    assert post(client, "/questions/", operation_id=OP).status_code == 402
    assert model_calls == []


def test_real_analysis_unlocks_the_next_step(client, auth_as, model_calls, monkeypatch):
    import app.routers.analyze as analyze

    monkeypatch.setattr(analyze, "precheck_inputs", lambda *a: None)
    monkeypatch.setattr(analyze, "analyze_resume_jd", lambda *a: AnalyzeResponse(
        ats_score=1, match_score=1, gaps=["g"], resume_summary="", jd_summary="",
    ))
    auth_as("user-1")
    seed_user("user-1", credits=1)
    body = {"resume_text": R, "jd_text": J, "operation_id": OP}
    assert client.post("/analyze/", json=body).status_code == 200
    assert post(client, "/questions/", operation_id=OP).status_code == 200
    assert post(client, "/questions/", operation_id=OP, jd_text="another job").status_code == 402


def test_per_analysis_limit(client, auth_as, model_calls, monkeypatch):
    monkeypatch.setitem(config.AI_STEP_LIMITS, "questions", 2)
    auth_as("user-1")
    seed_analysis("user-1", OP, R, J)
    codes = [post(client, "/questions/", operation_id=OP).status_code for _ in range(3)]
    assert codes == [200, 200, 429] and len(model_calls) == 2
    # Other steps of the same analysis still work.
    assert post(client, "/suggestions/", operation_id=OP).status_code == 200


def test_daily_limit_spans_analyses_and_resets_the_next_day(client, auth_as, model_calls, monkeypatch):
    monkeypatch.setattr(config, "AI_DAILY_STEPS_PER_USER", 2)
    auth_as("user-1")
    seed_analysis("user-1", OP, R, J)
    seed_analysis("user-1", "op_paid_000002", R, J)
    assert post(client, "/questions/", operation_id=OP).status_code == 200
    assert post(client, "/questions/", operation_id="op_paid_000002").status_code == 200
    assert post(client, "/suggestions/", operation_id=OP).status_code == 429

    monkeypatch.setattr(AppStore, "_today", staticmethod(lambda: "2999-01-01"))
    assert post(client, "/suggestions/", operation_id=OP).status_code == 200


def test_roast_has_a_site_wide_daily_limit(client, model_calls, monkeypatch):
    monkeypatch.setattr(config, "ROAST_DAILY_TOTAL", 2)
    codes = [client.post("/roast/", json={"resume_text": R}).status_code for _ in range(3)]
    assert codes == [200, 200, 429] and len(model_calls) == 2
    monkeypatch.setattr(AppStore, "_today", staticmethod(lambda: "2999-01-01"))
    assert client.post("/roast/", json={"resume_text": R}).status_code == 200


def test_roast_has_a_daily_limit_per_visitor(client, model_calls, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(config, "RATE_LIMIT_ROAST_PER_MINUTE", 1000)
    from app import rate_limit

    monkeypatch.setattr(rate_limit, "check", lambda *a: None)  # per-minute limit tested elsewhere
    codes = [client.post("/roast/", json={"resume_text": R}).status_code
             for _ in range(config.ROAST_DAILY_PER_VISITOR + 1)]
    assert codes[-2:] == [200, 429] and len(model_calls) == config.ROAST_DAILY_PER_VISITOR


def test_pdf_repair_stops_at_the_daily_limit(client, auth_as, monkeypatch):
    import app.routers.resume as resume

    repairs = []

    async def fake_repair(error_log, source):
        repairs.append(1)
        return source

    async def broken_compile(source):
        return False, b"", "! Undefined control sequence"

    monkeypatch.setattr(config, "AI_DAILY_REPAIRS_PER_USER", 1)
    monkeypatch.setattr(resume, "repair_latex", fake_repair)
    monkeypatch.setattr(latex_compiler, "_engine_candidates", lambda: [])
    monkeypatch.setattr(latex_compiler, "_compile_texlive_net", broken_compile)
    auth_as("user-1")
    source = "\\documentclass{article}\\begin{document}x\\end{document}"
    for _ in range(2):
        assert client.post("/resume/compile", json={"latex_source": source}).status_code == 422
    assert len(repairs) == 1


def test_limit_errors_leave_the_user_record_unchanged(monkeypatch):
    monkeypatch.setattr(config, "AI_DAILY_REPAIRS_PER_USER", 0)
    seed_user("user-1", credits=3)
    with pytest.raises(UsageLimitReached):
        AppStore().use_latex_repair("user-1")
    assert get_database().get("users/user-1") == {"credits": 3}
