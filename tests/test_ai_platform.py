"""AI orchestration: prompts, routing, cost tracking, caching, suggestions, admin."""
from __future__ import annotations

import json
from concurrent.futures import Future
from decimal import Decimal

import pytest
from sqlalchemy import select

import main
from app.ai import deterministic, engine, fact_check, pricing, prompts
from app.ai.engine import AIContext, AITaskError, Usage, run_task
from app.ai.workflows import BUILTIN_LABEL, WORKFLOWS, list_workflows
from app.db.ai_models import AIPromptAssignment, AIPromptAuditLog, AIUsageLog, ResumeSuggestion
from app.models import QAPair
from app.services import gpt_service
from tests.conftest import seed_analysis, seed_user
from tests.sample_docs import JD, RESUME

ANALYSIS_JSON = {
    "ats": {"headings": 12, "parse_safety": 9, "consistency": 8, "quantified": 5, "keywords": 12,
            "language": 9, "contact": 9},
    "match": {"hard_skills": 18, "domain": 9, "experience": 14, "seniority": 10, "industry": 6,
              "education": 9},
    "requirements": {
        "1": [{"requirement": "Python", "terms": ["Python"], "kind": "tool", "evidence": "x", "status": "shown"}],
        "2": [{"requirement": "Docker, Kubernetes and CI/CD", "terms": ["Docker", "Kubernetes", "CI/CD"], "kind": "tool"}],
        "3": [{"requirement": "AWS", "terms": ["AWS"], "kind": "tool", "must": True, "status": "shown"}],
    },
    "formatting_issues": [],
    "resume_summary": "Backend engineer with Python experience.",
    "jd_summary": "Backend role on an ML platform team.",
}
QUESTIONS_JSON = {"questions": [
    {"question": "Have you used Kubernetes?", "why": "The role requires it.", "optional": False, "gap_indices": [1]},
    {"question": "Any AWS exposure?", "why": "Preferred skill.", "optional": True, "gap_indices": [5]},
]}
SUGGESTIONS_JSON = {"suggestions": [
    {"type": "rewrite", "section": "Experience", "category": "action_verb", "style": "concise",
     "original": "Worked on a machine learning model for detecting diseases from medical images.",
     "suggestion": "Developed a machine learning model to detect diseases from medical images.",
     "reason": "Stronger verb, same facts.", "jd_keywords": ["machine learning"], "impact": "high"},
    {"type": "rewrite", "section": "Experience", "category": "achievement",
     "original": "Improved model performance.",
     "suggestion": "Improved model performance by 45% and deployed it to production on Kubernetes.",
     "reason": "Adds impact.", "impact": "high"},
    {"type": "addition", "section": "Skills", "original": None,
     "suggestion": "Docker, Git", "reason": "Already listed skills.", "impact": "low"},
    {"type": "rewrite", "section": "Experience", "original": "A sentence that is not in the resume at all here.",
     "suggestion": "Something else entirely.", "reason": "x", "impact": "low"},
    {"type": "structure", "section": "Projects", "original": None,
     "suggestion": "Move the Resume Parser project above the internship.", "reason": "Relevance.",
     "impact": "medium"},
]}


def typeset(text: str) -> str:
    """A faithful draft: every line of the resume, as LaTeX items."""
    lines = [line.strip("•- ").replace("&", "\\&").replace("%", "\\%") for line in text.splitlines() if line.strip()]
    return "\\begin{document}\n" + "\n".join(f"\\item {line}" for line in lines) + "\n\\end{document}"


class FakeModel:
    """Records every model call and answers by workflow."""

    def __init__(self, responses: dict[str, object] | None = None):
        self.calls: list[tuple[str, str]] = []
        self.responses = responses or {}

    def __call__(self, model, system, user, params):
        workflow = self._workflow(system)
        self.calls.append((workflow, model))
        response = self.responses.get(workflow, self.responses.get("*"))
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(model)
        text = response if isinstance(response, str) else json.dumps(response)
        return text, Usage(input_tokens=1000, output_tokens=200, cached_tokens=0), "stop"

    @staticmethod
    def _workflow(system: str) -> str:
        for spec in list_workflows():
            if spec.system_prompt == system:
                return spec.key
        return "custom"


@pytest.fixture(autouse=True)
def _reset_ai_state():
    prompts.invalidate_cache()
    engine.invalidate_settings()
    yield
    engine.set_transport_for_tests(None)
    prompts.invalidate_cache()
    engine.invalidate_settings()
    pricing.set_pricing_override(None)


class _OneAfterTheOther:
    """The in-memory test database has one connection, so the two first steps do not overlap here."""

    def __init__(self, max_workers=None):
        pass

    def submit(self, fn, *args):
        done: Future = Future()
        done.set_result(fn(*args))
        return done

    def shutdown(self, wait=True):
        pass


@pytest.fixture()
def fake_model(monkeypatch):
    monkeypatch.setattr(gpt_service, "ThreadPoolExecutor", _OneAfterTheOther)
    model = FakeModel({
        "resume_analysis": ANALYSIS_JSON, "question_generation": QUESTIONS_JSON,
        "job_requirements": {"requirements": []},  # nothing usable: the analysis's own list is checked
        "resume_suggestions": SUGGESTIONS_JSON,
        "resume_review": {"changes": []},
        "latex_generation": typeset(RESUME),
        "sentence_rewrite": {"suggestion": "Built a machine learning model that detects diseases from medical images.",
                             "reason": "Clearer.", "jd_keywords": [], "needs_info": None},
    })
    engine.set_transport_for_tests(model)
    return model


# ---------------------------------------------------------------------------
# Prompt templates: rendering and validation
# ---------------------------------------------------------------------------
def test_every_builtin_prompt_validates_against_its_own_workflow():
    for spec in list_workflows():
        prompts.validate_prompt_fields(spec.key, spec.system_prompt, spec.user_prompt_template,
                                       spec.model_config, spec.output_schema)


def test_render_is_single_pass_and_does_not_expand_user_content():
    rendered = prompts.render_template("A {{resume_text}} B {{job_description}}",
                                       {"resume_text": "{{job_description}}", "job_description": "JD"})
    assert rendered == "A {{job_description}} B JD"


def test_validation_rejects_unsupported_missing_and_secret():
    spec = WORKFLOWS["question_generation"]
    with pytest.raises(prompts.PromptValidationError) as unsupported:
        prompts.validate_prompt_fields(spec.key, "Return JSON", "{{gaps}} {{max_questions}} {{credit_card}}")
    assert "credit_card" in str(unsupported.value)
    with pytest.raises(prompts.PromptValidationError) as missing:
        prompts.validate_prompt_fields(spec.key, "Return JSON", "{{gaps}} only")
    assert "max_questions" in str(missing.value)
    with pytest.raises(prompts.PromptValidationError) as secret:
        prompts.validate_prompt_fields(spec.key, "Return JSON sk-abcdefghijklmnopqrstuvwxyz123456",
                                       "{{gaps}} {{max_questions}}")
    assert "credential" in str(secret.value)


def test_validation_checks_model_allowlist_and_bounds():
    spec = WORKFLOWS["question_generation"]
    with pytest.raises(prompts.PromptValidationError):
        prompts.validate_prompt_fields(spec.key, spec.system_prompt, spec.user_prompt_template,
                                       {"model": "gpt-4o"}, allowed_models={"gpt-4o-mini"})
    with pytest.raises(prompts.PromptValidationError):
        prompts.validate_prompt_fields(spec.key, spec.system_prompt, spec.user_prompt_template,
                                       {"max_output_tokens": 10_000_000})


def test_context_caps_are_applied_per_variable():
    spec = WORKFLOWS["document_validation"]
    prepared = prompts.prepare_variables(spec, {"resume_excerpt": "x" * 9000, "jd_excerpt": "y", "extra": "z"})
    assert len(prepared["resume_excerpt"]) == 2500 and "extra" not in prepared


# ---------------------------------------------------------------------------
# Resolver: built-in fallback, database assignment, activation, rollback
# ---------------------------------------------------------------------------
def test_resolver_uses_builtin_without_database():
    resolved = prompts.get_active_prompt("resume_analysis")
    assert resolved.label == BUILTIN_LABEL and resolved.source == "builtin"
    assert resolved.model == "gpt-4o-mini"


def _new_active_version(db, workflow_key: str, marker: str):
    spec = WORKFLOWS[workflow_key]
    draft = prompts.create_draft(
        db, workflow_key, system_prompt=spec.system_prompt,
        user_prompt_template=spec.user_prompt_template + f"\n{marker}",
        model_config=None, output_schema=None, change_note=marker,
        admin_uid="admin-1", admin_email="admin@example.com",
    )
    prompts.activate_version(db, draft, admin_uid="admin-1", admin_email="admin@example.com")
    return draft


def test_registry_sync_activation_and_rollback(db_session):
    created = prompts.sync_registry(db_session)
    assert created["templates"] == len(WORKFLOWS)
    assert prompts.sync_registry(db_session) == {"templates": 0, "versions": 0, "assignments": 0}
    assert prompts.get_active_prompt("resume_analysis", db_session).label == "v1"

    v2 = _new_active_version(db_session, "resume_analysis", "MARKER-TWO")
    resolved = prompts.get_active_prompt("resume_analysis", db_session)
    assert resolved.label == "v2" and "MARKER-TWO" in resolved.user_prompt_template
    assert resolved.version_id == v2.id

    # The earlier version still exists untouched and is now archived.
    template = prompts.get_template(db_session, "resume_analysis")
    v1 = next(v for v in template.versions if v.version_number == 1)
    assert v1.status == "archived" and "MARKER-TWO" not in v1.user_prompt_template

    prompts.rollback_assignment(db_session, "resume_analysis", admin_uid="admin-1", admin_email=None)
    assert prompts.get_active_prompt("resume_analysis", db_session).label == "v1"
    actions = [a.action for a in db_session.scalars(select(AIPromptAuditLog))]
    assert {"create_draft", "activate", "rollback"} <= set(actions)


def test_published_versions_are_immutable(db_session):
    prompts.sync_registry(db_session)
    v2 = _new_active_version(db_session, "question_generation", "X")
    with pytest.raises(prompts.PromptValidationError):
        prompts.update_draft(db_session, v2, data={"system_prompt": "changed"},
                             admin_uid="admin-1", admin_email=None)


def test_invalid_draft_cannot_be_activated(db_session):
    prompts.sync_registry(db_session)
    draft = prompts.create_draft(
        db_session, "question_generation", system_prompt="Return JSON", user_prompt_template="{{nope}}",
        model_config=None, output_schema=None, change_note=None, admin_uid="a", admin_email=None,
    )
    with pytest.raises(prompts.PromptValidationError):
        prompts.activate_version(db_session, draft, admin_uid="a", admin_email=None)
    assignment = db_session.scalar(
        select(AIPromptAssignment).where(AIPromptAssignment.workflow_key == "question_generation")
    )
    assert assignment.active_version_id != draft.id


# ---------------------------------------------------------------------------
# Engine: routing, usage, cost, cache, fallback, bad output
# ---------------------------------------------------------------------------
def test_cost_estimate_uses_price_table_and_unknown_models_are_unpriced():
    assert pricing.estimate_cost("gpt-4o-mini", 1_000_000, 1_000_000) == Decimal("0.750000")
    assert pricing.estimate_cost("gpt-4o", 1000, 200) == Decimal("0.004500")
    assert pricing.estimate_cost("gpt-4o", 1000, 0, cached_tokens=1000) == Decimal("0.001250")
    assert pricing.estimate_cost("gpt-4o-2024-08-06", 1000, 0) == Decimal("0.002500")
    assert pricing.estimate_cost("some-future-model", 1000, 200) is None


def test_run_task_records_usage_and_cost(db_session, fake_model):
    result = run_task("question_generation", {"gaps": "[1] x", "max_questions": 5},
                      ctx=AIContext(uid="user-1", workflow_id="flow_0001"))
    assert result.model == "gpt-5.4-mini" and result.data["questions"]
    row = db_session.scalar(select(AIUsageLog))
    assert (row.task_type, row.model, row.firebase_uid, row.workflow_id) == (
        "question_generation", "gpt-5.4-mini", "user-1", "flow_0001")
    assert (row.input_tokens, row.output_tokens, row.success, row.cache_hit) == (1000, 200, True, False)
    assert row.estimated_cost_usd == Decimal("0.001650") and row.prompt_version_label == BUILTIN_LABEL


def test_cache_hit_skips_the_model_and_is_user_scoped(db_session, fake_model):
    variables = {"gaps": "[1] x", "max_questions": 5}
    run_task("question_generation", variables, ctx=AIContext(uid="user-1"))
    second = run_task("question_generation", variables, ctx=AIContext(uid="user-1"))
    assert second.cache_hit and len(fake_model.calls) == 1
    # Another user never receives the first user's cached output.
    other = run_task("question_generation", variables, ctx=AIContext(uid="user-2"))
    assert not other.cache_hit and len(fake_model.calls) == 2
    # Anonymous calls are never cached.
    run_task("question_generation", variables, ctx=AIContext())
    assert len(fake_model.calls) == 3
    hits = [r.cache_hit for r in db_session.scalars(select(AIUsageLog))]
    assert hits.count(True) == 1


def test_cache_is_invalidated_by_a_new_prompt_version(db_session, fake_model):
    prompts.sync_registry(db_session)
    variables = {"gaps": "[1] x", "max_questions": 5}
    run_task("question_generation", variables, ctx=AIContext(uid="user-1"))
    _new_active_version(db_session, "question_generation", "CHANGED")
    after = run_task("question_generation", variables, ctx=AIContext(uid="user-1"))
    assert not after.cache_hit and len(fake_model.calls) == 2


def test_fallback_model_is_used_after_primary_failure(db_session):
    model = FakeModel({"latex_repair": lambda m: (_ for _ in ()).throw(RuntimeError("boom"))
                       if m == "gpt-4o-mini" else "\\begin{document}ok\\end{document}"})
    engine.set_transport_for_tests(model)
    result = run_task("latex_repair", {"error_log": "err", "latex_source": "\\begin{document}"})
    assert result.model == "gpt-4o" and [m for _, m in model.calls] == ["gpt-4o-mini", "gpt-4o"]


def test_invalid_output_gets_one_reask_then_fails_and_is_logged(db_session):
    model = FakeModel({"resume_analysis": {"wrong": True}})
    engine.set_transport_for_tests(model)
    with pytest.raises(AITaskError):
        run_task("resume_analysis", {"resume_text": RESUME, "job_description": JD}, ctx=AIContext(uid="u"))
    assert len(model.calls) == 2  # bounded: one re-ask, never a loop
    row = db_session.scalar(select(AIUsageLog))
    assert row.success is False and row.error_class == "invalid_output" and row.attempts == 2


def test_disabled_workflow_is_refused(db_session, fake_model):
    from app.db.ai_models import SystemSetting

    db_session.add(SystemSetting(key="ai.disabled_workflows", value={"keys": ["resume_roast"]}))
    db_session.commit()
    engine.invalidate_settings()
    with pytest.raises(engine.AITaskDisabled):
        run_task("resume_roast", {"resume_text": RESUME, "tone_instructions": "x"})
    assert fake_model.calls == []


# ---------------------------------------------------------------------------
# Deterministic analysis
# ---------------------------------------------------------------------------
def test_plausibility_rejects_garbage_and_accepts_real_documents():
    assert deterministic.document_plausibility("hello", JD)[0] == "reject"
    assert deterministic.document_plausibility(RESUME, "hi")[0] == "reject"
    assert deterministic.document_plausibility(RESUME, JD)[0] == "ok"


def test_resume_facts_and_keyword_coverage():
    facts = deterministic.resume_facts(RESUME)
    assert set(facts["sections_present"]) == {"summary", "experience", "education", "projects", "skills"}
    assert facts["contact"] == {"email": True, "phone": True, "link": True}
    assert facts["bullet_count"] == 6
    assert any(w["opener"] == "worked on" for w in facts["weak_openers"])
    coverage = deterministic.keyword_coverage(RESUME, JD)
    assert "Python" in coverage["matched"] and "Kubernetes" in coverage["missing"]
    assert 0 < coverage["coverage"] < 1


def test_scores_are_summed_in_code_and_clamped():
    facts = deterministic.resume_facts(RESUME)
    coverage = deterministic.keyword_coverage(RESUME, JD)
    wild = {key: 999 for key in deterministic.ATS_MAX}
    breakdown = deterministic.aggregate_scores(wild, {key: 999 for key in deterministic.MATCH_MAX}, facts, coverage)
    assert breakdown["ats_score"] == sum(breakdown["ats"].values()) <= 100
    assert breakdown["match_score"] == sum(breakdown["match"].values()) <= 100
    assert breakdown["ats"]["contact"] == 10  # measured, not the model's 999
    assert "keywords" in breakdown["measured"]


def test_rescore_rises_only_with_supported_changes():
    facts = deterministic.resume_facts(RESUME)
    coverage = deterministic.keyword_coverage(RESUME, JD)
    breakdown = deterministic.aggregate_scores(ANALYSIS_JSON["ats"], ANALYSIS_JSON["match"], facts, coverage)
    base = {"updated_ats_score": breakdown["ats_score"], "updated_match_score": breakdown["match_score"]}
    assert deterministic.rescore_with_changes(breakdown, RESUME, JD, []) == base
    better = deterministic.rescore_with_changes(
        breakdown, RESUME, JD, ["Deployed services with Kubernetes on AWS using CI/CD pipelines."])
    assert better["updated_ats_score"] > base["updated_ats_score"]
    assert better["updated_match_score"] > base["updated_match_score"]
    assert deterministic.rescore_with_changes({"bad": 1}, RESUME, JD, []) is None


# ---------------------------------------------------------------------------
# Fact checks
# ---------------------------------------------------------------------------
def test_fact_check_flags_invented_numbers_tech_and_claims():
    verdict = fact_check.check_suggestion(
        suggestion_type="rewrite", original="Improved model performance.",
        suggested="Led a team that improved model performance by 45% using TensorFlow in production.",
        source_text=RESUME,
    )
    codes = {flag["code"] for flag in verdict["flags"]}
    assert verdict["status"] == "needs_confirmation"
    assert {"unsupported_number", "unsupported_technology", "claim_requires_confirmation"} <= codes


def test_fact_check_passes_a_faithful_rewrite_and_rejects_noops():
    ok = fact_check.check_suggestion(
        suggestion_type="rewrite",
        original="Worked on a machine learning model for detecting diseases from medical images.",
        suggested="Developed a machine learning model to detect diseases from medical images.",
        source_text=RESUME,
    )
    assert ok == {"status": "verified", "flags": [], "messages": []}
    same = fact_check.check_suggestion(suggestion_type="rewrite", original="Same text here.",
                                       suggested="same text here.", source_text=RESUME)
    assert same["status"] == "rejected"
    asks = fact_check.check_suggestion(suggestion_type="rewrite", original="Improved model performance.",
                                       suggested="Improved the performance of the model.", source_text=RESUME,
                                       needs_info="Which metric improved?")
    assert asks["status"] == "needs_confirmation"


def test_numbers_from_the_users_own_answers_are_supported():
    verdict = fact_check.check_suggestion(
        suggestion_type="addition", original=None,
        suggested="Reduced API latency by 30% with Redis caching.",
        source_text=RESUME + "\nI cut latency by about 30% using Redis.",
    )
    assert verdict["status"] == "verified"


# ---------------------------------------------------------------------------
# Resume pipeline through the engine
# ---------------------------------------------------------------------------
def test_full_flow_call_count_and_models(db_session, fake_model):
    ctx = AIContext(uid="user-1", workflow_id="flow_full_01")
    analysis = gpt_service.analyze_resume_jd(RESUME, JD, False, ctx)
    assert analysis.ats_score == sum(analysis.breakdown["ats"].values())
    assert "Kubernetes" in analysis.missing_skills and analysis.sections_missing == []
    questions = gpt_service.generate_questions(analysis.gaps, RESUME, JD, ctx)
    aws = next(d for d in questions.details if d.question == "Any AWS exposure?")
    assert aws.optional is True and questions.details[0].why
    # Every gap gets a question, in the order of the gaps; the model only asked about Kubernetes.
    assert questions.details[0].gap == "Kubernetes" and "CI/CD" in [d.gap for d in questions.details]
    suggestions = gpt_service.generate_suggestions(
        RESUME, JD, [QAPair(question=questions.questions[0], answer="No, I have not used it.")], ctx)
    accepted = [s.model_copy(update={"status": "accepted"}) for s in suggestions.suggestions if s.type == "rewrite"][:1]
    latex = gpt_service.generate_latex_resume(RESUME, accepted, "professional", None, ctx)
    scores = gpt_service.calculate_updated_scores(RESUME, JD, accepted, analysis.breakdown, ctx)

    assert "\\begin{document}" in latex and scores["updated_ats_score"] >= analysis.ats_score
    # Deterministic pre-check skipped the classifier; rescoring made no call.
    # The first two run side by side, in either order.
    assert sorted(fake_model.calls[:2]) == [("job_requirements", "gpt-5.4-mini"), ("resume_analysis", "gpt-4o-mini")]
    assert fake_model.calls[2:] == [
        ("question_generation", "gpt-5.4-mini"), ("resume_suggestions", "gpt-4.1"), ("resume_review", "gpt-5.4-mini"),
        ("latex_generation", "gpt-4.1-mini")]
    assert {r.workflow_id for r in db_session.scalars(select(AIUsageLog))} == {"flow_full_01"}


def test_suggestions_are_fact_checked_and_never_pre_accepted(db_session, fake_model):
    result = gpt_service.generate_suggestions(RESUME, JD, [], AIContext(uid="user-1"))
    by_text = {s.suggestion: s for s in result.suggestions}
    assert all(s.status in ("pending", "needs_clarification") for s in result.suggestions)
    assert "Something else entirely." not in by_text  # "original" was not from the resume
    faithful = by_text["Developed a machine learning model to detect diseases from medical images."]
    assert faithful.type == "rewrite" and faithful.validation.status == "verified"
    # Invented detail is not offered at all, and a removal is never part of "accept all".
    assert not any("45%" in s.suggestion for s in result.suggestions)
    assert all(s.validation.status == "needs_confirmation" for s in result.suggestions if s.type == "structure" and s.original)


def test_accepted_block_distinguishes_replace_add_and_uses_edits(fake_model):
    result = gpt_service.generate_suggestions(RESUME, JD, [], AIContext(uid="user-1"))
    rewrite = next(s for s in result.suggestions if s.type == "rewrite")
    edited = rewrite.model_copy(update={"status": "edited", "edited_text": "My own wording."})
    block = gpt_service._accepted_block([edited])
    assert "REPLACE: " + rewrite.original in block and "WITH: My own wording." in block


# ---------------------------------------------------------------------------
# HTTP: analysis is validated before a credit is reserved
# ---------------------------------------------------------------------------
def test_unusable_input_is_rejected_without_charging(client, auth_as, fake_model):
    auth_as("user-1")
    seed_user("user-1", credits=2)
    response = client.post("/analyze/", json={"resume_text": "hi", "jd_text": JD, "operation_id": "op_short_0001"})
    assert response.status_code == 422
    assert client.get("/billing/state").json()["credits"] == 2
    assert fake_model.calls == []


def test_analyze_endpoint_returns_breakdown_and_replays_without_a_second_call(client, auth_as, fake_model):
    auth_as("user-1")
    seed_user("user-1", credits=2)
    payload = {"resume_text": RESUME, "jd_text": JD, "operation_id": "op_real_00001"}
    first = client.post("/analyze/", json=payload)
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["breakdown"]["ats_max"]["keywords"] == 25 and body["keyword_coverage"] is not None
    assert client.post("/analyze/", json=payload).json() == body
    assert len(fake_model.calls) == 2 and client.get("/billing/state").json()["credits"] == 1


# ---------------------------------------------------------------------------
# HTTP: suggestion approval workflow and ownership
# ---------------------------------------------------------------------------
@pytest.fixture()
def api(client, sql_engine, fake_model):
    return client


def _generate(api, auth_as, uid="user-1"):
    auth_as(uid, email=f"{uid}@example.com")
    seed_analysis(uid, f"op_{uid}_batch01", RESUME, JD)
    response = api.post("/suggestions/", json={
        "resume_text": RESUME, "jd_text": JD, "qa_pairs": [], "operation_id": f"op_{uid}_batch01",
    })
    assert response.status_code == 200, response.text
    return response.json()


def test_suggestion_lifecycle_accept_edit_revert_bulk(api, auth_as):
    data = _generate(api, auth_as)
    assert data["persisted"] is True and data["batch_id"] == "op_user-1_batch01"
    ids = [s["id"] for s in data["suggestions"]]
    assert all(s["status"] != "accepted" for s in data["suggestions"])

    accepted = api.patch(f"/suggestions/{ids[0]}", json={"status": "accepted"})
    assert accepted.status_code == 200 and accepted.json()["status"] == "accepted"

    assert api.patch(f"/suggestions/{ids[1]}", json={"status": "edited"}).status_code == 422
    edited = api.patch(f"/suggestions/{ids[1]}", json={"status": "edited", "edited_text": "My version."})
    assert edited.json()["edited_text"] == "My version."
    original = edited.json()["original"]
    reverted = api.patch(f"/suggestions/{ids[1]}", json={"status": "pending"}).json()
    assert reverted["edited_text"] is None and reverted["original"] == original  # original preserved

    bulk = api.post(f"/suggestions/batches/{data['batch_id']}/decisions",
                    json={"ids": ids, "status": "rejected"})
    assert bulk.status_code == 200 and {s["status"] for s in bulk.json()["suggestions"]} == {"rejected"}
    stored = api.get(f"/suggestions/batches/{data['batch_id']}").json()
    assert len(stored["suggestions"]) == len(ids)


def test_users_cannot_read_or_change_each_others_suggestions(api, auth_as, db_session):
    data = _generate(api, auth_as, "user-1")
    target = data["suggestions"][0]["id"]
    auth_as("user-2", email="user-2@example.com")
    assert api.patch(f"/suggestions/{target}", json={"status": "accepted"}).status_code == 404
    assert api.get(f"/suggestions/batches/{data['batch_id']}").json()["suggestions"] == []
    bulk = api.post(f"/suggestions/batches/{data['batch_id']}/decisions",
                    json={"ids": [target], "status": "accepted"})
    assert bulk.json()["suggestions"] == []
    assert db_session.get(ResumeSuggestion, __import__("uuid").UUID(target)).status != "accepted"


def test_regenerate_updates_the_stored_suggestion_and_resets_its_decision(api, auth_as):
    data = _generate(api, auth_as)
    rewrite = next(s for s in data["suggestions"] if s["type"] == "rewrite")
    api.patch(f"/suggestions/{rewrite['id']}", json={"status": "accepted"})
    response = api.post("/suggestions/rewrite", json={
        "original": rewrite["original"], "section": rewrite["section"], "style": "technical",
        "previous_attempt": rewrite["suggestion"], "resume_text": RESUME, "jd_text": JD,
        "suggestion_id": rewrite["id"], "operation_id": data["batch_id"],
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["style"] == "technical" and body["updated"]["status"] == "pending"
    assert body["updated"]["suggestion"] == body["suggestion"] != rewrite["suggestion"]


def test_generate_drops_rejected_suggestions(api, auth_as, monkeypatch):
    import app.routers.resume as resume_router

    seen = {}

    def fake_latex(resume_text, accepted, template_id, target_pages, ctx):
        seen["accepted"] = [s.suggestion for s in accepted]
        return "\\begin{document}ok\\end{document}"

    monkeypatch.setattr(resume_router, "generate_latex_resume", fake_latex)
    auth_as("user-1")
    body = {
        "resume_text": RESUME, "jd_text": JD, "template_id": "professional",
        "operation_id": seed_analysis("user-1", "op_generate_01", RESUME, JD),
        "analysis_breakdown": {"ats": ANALYSIS_JSON["ats"], "match": ANALYSIS_JSON["match"]},
        "accepted_suggestions": [
            {"id": "a", "section": "Skills", "suggestion": "Keep me", "status": "accepted"},
            {"id": "b", "section": "Skills", "suggestion": "Drop me", "status": "rejected"},
            {"id": "c", "section": "Skills", "suggestion": "Unclear", "status": "needs_clarification"},
        ],
    }
    response = api.post("/resume/generate", json=body)
    assert response.status_code == 200, response.text
    assert seen["accepted"] == ["Keep me"]


# ---------------------------------------------------------------------------
# HTTP: admin authorization and Prompt Studio
# ---------------------------------------------------------------------------
ADMIN_ROUTES = [
    ("GET", "/api/v1/admin/prompts"), ("GET", "/api/v1/admin/prompts/resume_analysis"),
    ("POST", "/api/v1/admin/prompts/resume_analysis/versions"),
    ("POST", "/api/v1/admin/prompts/resume_analysis/rollback"),
    ("GET", "/api/v1/admin/ai/usage/summary"), ("GET", "/api/v1/admin/ai/usage/recent"),
    ("GET", "/api/v1/admin/ai/models"), ("GET", "/api/v1/admin/settings"),
    ("PUT", "/api/v1/admin/settings/features"), ("GET", "/api/v1/admin/overview"),
    ("GET", "/api/v1/admin/users"), ("GET", "/api/v1/admin/errors"), ("GET", "/api/v1/admin/audit"),
    ("GET", "/api/v1/admin/prompt-audit"), ("GET", "/api/v1/admin/job-sources/health"),
    ("POST", "/api/v1/admin/job-sources/detect"),
]


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
def test_admin_routes_reject_anonymous_and_ordinary_users(api, auth_as, method, path):
    assert api.request(method, path, json={}).status_code in (401, 403)
    auth_as("user-1", admin=False)
    assert api.request(method, path, json={}).status_code == 403


def test_prompt_studio_end_to_end(api, auth_as, fake_model):
    auth_as("admin-1", email="admin@example.com", admin=True)
    listing = api.get("/api/v1/admin/prompts").json()
    assert {w["workflow_key"] for w in listing["workflows"]} == set(WORKFLOWS)
    assert all(w["active_version"]["label"] == "v1" for w in listing["workflows"])

    detail = api.get("/api/v1/admin/prompts/question_generation").json()
    v1 = detail["versions"][0]
    draft = api.post("/api/v1/admin/prompts/question_generation/versions",
                     json={"from_version_id": v1["id"], "change_note": "tighter"}).json()
    assert draft["status"] == "draft" and draft["version_number"] == 2

    bad = api.patch(f"/api/v1/admin/prompt-versions/{draft['id']}",
                    json={"user_prompt_template": "{{gaps}} {{max_questions}} {{unknown_var}} JSON"})
    assert bad.status_code == 200  # drafts may be saved while invalid...
    check = api.post(f"/api/v1/admin/prompt-versions/{draft['id']}/validate").json()
    assert check["valid"] is False and "unknown_var" in " ".join(check["problems"])
    # ...but can never be activated or tested in that state.
    assert api.post(f"/api/v1/admin/prompt-versions/{draft['id']}/activate").status_code == 422
    assert api.post(f"/api/v1/admin/prompt-versions/{draft['id']}/test", json={"variables": {}}).status_code == 422

    api.patch(f"/api/v1/admin/prompt-versions/{draft['id']}", json={
        "user_prompt_template": v1["user_prompt_template"] + "\nBe brief.",
        "model_config": {"model": "gpt-4o-mini", "max_output_tokens": 900},
    })
    test = api.post(f"/api/v1/admin/prompt-versions/{draft['id']}/test",
                    json={"variables": {"gaps": "[1] Kubernetes", "max_questions": "4"}}).json()
    assert test["success"] and test["input_tokens"] == 1000 and test["estimated_cost_usd"] == 0.00027
    assert test["parsed_output"]["questions"] and test["version_status"] == "testing"
    # Testing never publishes.
    assert api.get("/api/v1/admin/prompts/question_generation").json()["active_version_id"] == v1["id"]

    assert api.post(f"/api/v1/admin/prompt-versions/{draft['id']}/activate").status_code == 200
    after = api.get("/api/v1/admin/prompts/question_generation").json()
    assert after["active_version_id"] == draft["id"] and after["previous_version_id"] == v1["id"]
    assert api.patch(f"/api/v1/admin/prompt-versions/{draft['id']}", json={"change_note": "x"}).status_code == 422

    rolled = api.post("/api/v1/admin/prompts/question_generation/rollback", json={}).json()
    assert rolled["active_version_id"] == v1["id"]
    actions = [e["action"] for e in api.get("/api/v1/admin/prompt-audit").json()["entries"]]
    assert "activate" in actions and "rollback" in actions
    assert len(api.get(f"/api/v1/admin/prompt-versions/{draft['id']}/test-runs").json()["test_runs"]) == 1


def test_usage_summary_and_settings(api, auth_as, fake_model):
    ctx = AIContext(uid="user-9", workflow_id="flow_sum_0001")
    gpt_service.analyze_resume_jd(RESUME, JD, False, ctx)
    gpt_service.generate_latex_resume(RESUME, [], "professional", None, ctx)
    gpt_service.analyze_resume_jd(RESUME, JD, False, ctx)  # cache hit

    auth_as("admin-1", email="admin@example.com", admin=True)
    summary = api.get("/api/v1/admin/ai/usage/summary?days=7").json()
    assert summary["totals"]["tasks"] == 5 and summary["totals"]["model_calls"] == 3
    assert summary["totals"]["cache_hits"] == 2 and summary["per_resume"]["resumes"] == 1
    assert summary["most_expensive_task"] == "job_requirements"  # same tokens everywhere, the dearer model
    assert summary["per_resume"]["avg_model_calls"] == 3.0
    assert "estimated" in summary["cost_basis"]

    assert api.put("/api/v1/admin/settings/ai.limits", json={"value": {"max_output_tokens_ceiling": 5}}).status_code == 422
    assert api.put("/api/v1/admin/settings/nope", json={"value": {}}).status_code == 404
    ok = api.put("/api/v1/admin/settings/ai.pricing",
                 json={"value": {"gpt-4o-mini": {"input": 1.0, "output": 2.0}}})
    assert ok.status_code == 200
    assert pricing.estimate_cost("gpt-4o-mini", 1_000_000, 0) is not None
    models = api.get("/api/v1/admin/ai/models").json()
    assert models["pricing_per_million_usd"]["gpt-4o-mini"]["input"] == 1.0
    assert api.get("/api/v1/admin/audit").json()["entries"][0]["action"] == "setting.update"
    overview = api.get("/api/v1/admin/overview").json()
    assert overview["ai"]["model_calls_30d"] == 3 and overview["users"]["active_30d"] == 1


def test_no_secrets_in_admin_responses(api, auth_as, monkeypatch):
    auth_as("admin-1", admin=True)
    blob = json.dumps([
        api.get("/api/v1/admin/settings").json(), api.get("/api/v1/admin/ai/models").json(),
        api.get("/api/v1/admin/prompts").json(), api.get("/api/v1/admin/overview").json(),
    ], default=str).lower()
    for needle in ("api_key", "sk-", "password", "postgresql", "rzp_", "private_key"):
        assert needle not in blob


def test_dashboard_is_scoped_to_the_caller(api, auth_as):
    _generate(api, auth_as, "user-1")
    mine = api.get("/api/v1/dashboard").json()
    assert mine["suggestions"]["pending"] >= 1 and mine["usage_30d"]["suggestion_sets"] == 1
    auth_as("user-2", email="user-2@example.com")
    theirs = api.get("/api/v1/dashboard").json()
    assert theirs["suggestions"] == {"accepted": 0, "rejected": 0, "pending": 0}
    assert theirs["usage_30d"]["suggestion_sets"] == 0 and theirs["resumes"]["recent"] == []
    main.app.dependency_overrides.clear()
    assert api.get("/api/v1/dashboard").status_code in (401, 403)


# ---------------------------------------------------------------------------
# Final validation: invented content in a generated resume
# ---------------------------------------------------------------------------
FAITHFUL_TEX = r"""\begin{document}
\section{Skills}
\begin{tabular*}{\textwidth}{@{}l@{\hspace{2em}}l@{}}
\small\textbf{Programming Languages} & \small Python, SQL\[2pt]
\end{tabular*}
\section{Experience}
\resumeSubheading{Software Engineer}{Jun 2022 - Present}{Acme Analytics}{Bengaluru}
\resumeItem{Built REST APIs with Python and FastAPI used by 4 internal teams.}
\resumeItem{Developed a machine learning model for detecting diseases from medical images.}
\section{Education}
\resumeSubheading{Pune Institute of Technology}{Pune}{B.Tech in Computer Science}{2018 - 2022}
\end{document}"""


def test_integrity_check_passes_a_faithful_resume():
    assert fact_check.unsupported_resume_content(FAITHFUL_TEX, RESUME) == []


def test_integrity_check_reports_invented_certifications_grades_and_awards():
    invented = FAITHFUL_TEX.replace(
        r"{B.Tech in Computer Science}", r"{B.Tech in Computer Science | CGPA: 8.5}"
    ).replace(r"\end{document}", r"""\section{Certifications}
\small{AWS Certified Solutions Architect \;$\cdot$\; Certified Kubernetes Administrator}
\item\small{\textbf{Hackathon Winner:} Led a team to develop a healthcare application in 24 hours.}
\end{document}""")
    report = " | ".join(fact_check.unsupported_resume_content(invented, RESUME))
    for needle in ("8.5", "AWS Certified Solutions Architect", "Certified Kubernetes Administrator", "Hackathon Winner"):
        assert needle in report
    assert "Built REST APIs" not in report


def test_generation_makes_one_corrective_retry_when_content_is_invented(db_session):
    bad = r"\begin{document}\resumeItem{Won the National Robotics Olympiad gold medal in 2019.}\end{document}"
    good = r"\begin{document}\resumeItem{Built REST APIs with Python and FastAPI used by 4 internal teams.}\end{document}"
    prompts_seen = []

    def transport(model, system, user, params):
        prompts_seen.append(user)
        return (bad if len(prompts_seen) == 1 else good), Usage(100, 50, 0), "stop"

    engine.set_transport_for_tests(transport)
    latex = gpt_service.generate_latex_resume(RESUME, [], "professional", None, AIContext(uid="u1"))
    assert len(prompts_seen) == 2 and "CORRECTION REQUIRED" in prompts_seen[1]
    assert "Robotics Olympiad" in prompts_seen[1] and "Robotics Olympiad" not in latex
    warnings = gpt_service.resume_integrity_warnings(latex, RESUME, [])
    # Nothing invented is left; what this short draft omits is reported.
    assert warnings and all(w.startswith("Left out of this version") for w in warnings)
    assert gpt_service.resume_integrity_warnings(typeset(RESUME), RESUME, []) == []
