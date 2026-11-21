"""Matching engine: dimensions, missing data, weights, stability, explanations."""
from __future__ import annotations

from decimal import Decimal

import pytest

from app.services.jobs import matching_service as ms
from app.services.jobs.matching_service import (
    ALGORITHM_VERSION,
    JobInput,
    ProfileInput,
    compute_match,
    input_version,
    label_for,
    role_similarity,
)

DESC = ("We build APIs with Python, FastAPI and PostgreSQL on AWS. You will design services, "
        "write tests and deploy with Docker. ") * 5


def profile(**kw) -> ProfileInput:
    base = dict(skills=["Python", "FastAPI", "PostgreSQL", "AWS"], target_roles=["Backend Engineer"],
                years_of_experience=4, preferred_workplace_types=["remote"])
    base.update(kw)
    return ProfileInput(**base)


def job(**kw) -> JobInput:
    base = dict(title="Senior Backend Engineer", required_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
                description_text=DESC, experience_min_years=3, workplace_type="remote",
                location="Remote, India", content_hash="h1")
    base.update(kw)
    return JobInput(**base)


def dim(result, key):
    return next(d for d in result.dimensions if d.key == key)


def test_exact_skill_matches_and_missing():
    r = compute_match(profile(), job())
    assert r.matched_skills == ["Python", "FastAPI", "PostgreSQL"]
    assert r.missing_skills == ["Docker"]
    assert dim(r, "skills").score == 75


def test_skill_aliases_match():
    r = compute_match(profile(skills=["python3", "Fast API", "postgres"]), job(required_skills=["Python", "FastAPI", "PostgreSQL"]))
    assert dim(r, "skills").score == 100


def test_project_technologies_count_as_evidence():
    r = compute_match(profile(skills=[], project_technologies=["Docker", "Python"]), job())
    assert set(r.matched_skills) == {"Python", "Docker"}
    assert dim(r, "skills").detail["evidence"]["Docker"] == "project"


def test_no_matching_skills():
    r = compute_match(profile(skills=["Figma"]), job())
    assert dim(r, "skills").score == 0 and r.matched_skills == []


def test_missing_profile_skills_is_not_scored_as_zero():
    r = compute_match(profile(skills=[]), job())
    d = dim(r, "skills")
    assert d.score is None and "Add skills" in d.summary
    assert r.missing_skills == ["Python", "FastAPI", "PostgreSQL", "Docker"]


def test_missing_job_skills_excludes_dimension():
    r = compute_match(profile(), job(required_skills=[], description_text="short"))
    assert dim(r, "skills").score is None
    assert any("does not specify skills" in l for l in r.limitations)


def test_preferred_skills_bonus():
    base = compute_match(profile(), job(required_skills=["Python", "Docker"]))
    bonus = compute_match(profile(), job(required_skills=["Python", "Docker"], preferred_skills=["AWS"]))
    assert dim(bonus, "skills").score > dim(base, "skills").score
    assert bonus.matched_preferred_skills == ["AWS"]


@pytest.mark.parametrize("a,b,minimum,maximum", [
    ("Backend Engineer", "Senior Backend Engineer", 0.9, 1.0),
    ("Software Engineer", "Software Developer", 0.9, 1.0),
    ("Backend Developer", "Back-end Engineer, Payments", 0.6, 1.0),
    ("Data Scientist", "Backend Engineer", 0.0, 0.0),
    ("", "Engineer", 0.0, 0.0),
])
def test_role_similarity(a, b, minimum, maximum):
    assert minimum <= role_similarity(a, b) <= maximum


def test_role_falls_back_to_current_title_and_past_roles():
    r = compute_match(profile(target_roles=[], current_title="Backend Developer"), job())
    assert dim(r, "role").score >= 90 and dim(r, "role").detail["source"] == "current title"
    r = compute_match(profile(target_roles=[], past_titles=["Backend Engineer"]), job())
    assert 70 <= dim(r, "role").score < 90


def test_role_not_evaluable_without_roles():
    r = compute_match(profile(target_roles=[]), job())
    assert dim(r, "role").score is None


def test_experience_compatibility():
    assert dim(compute_match(profile(years_of_experience=4), job()), "experience").score == 100
    # Being short of a stated minimum is a gentle slope with a floor (30),
    # not a cliff - most postings' minimums are aspirational, not hard cutoffs.
    below = dim(compute_match(profile(years_of_experience=1), job(experience_min_years=5)), "experience")
    assert below.score == 52 and "5+" in below.summary
    assert dim(compute_match(profile(years_of_experience=2), job(experience_min_years=3)), "experience").score == 88


def test_experience_missing_data_is_not_assumed_zero():
    r = compute_match(profile(years_of_experience=None), job())
    assert dim(r, "experience").score is None
    r = compute_match(profile(), job(experience_min_years=None, seniority_level=None))
    assert dim(r, "experience").score is None
    assert "does not state" in dim(r, "experience").summary


def test_experience_estimate_from_seniority_is_dampened():
    r = compute_match(profile(years_of_experience=1), job(experience_min_years=None, seniority_level="senior"))
    d = dim(r, "experience")
    assert "estimate" in d.detail["basis"] and 0 < d.score < 100


def test_location_and_remote_preferences():
    assert dim(compute_match(profile(), job()), "location").score == 100
    on = dim(compute_match(profile(), job(workplace_type="onsite", location="Paris")), "location")
    assert on.score == 25  # mismatch has a floor now, not zero - it's a preference, not disqualifying
    unknown = dim(compute_match(profile(), job(workplace_type="unknown")), "location")
    assert unknown.score == 50
    loc = dim(compute_match(profile(preferred_workplace_types=[], preferred_locations=["Bengaluru"]),
                            job(workplace_type="onsite", location="Bengaluru, India", city="Bengaluru",
                                country="India")), "location")
    assert loc.score == 100


def test_location_not_evaluable_without_preferences():
    r = compute_match(profile(preferred_workplace_types=[]), job())
    assert dim(r, "location").score is None


def test_missing_salary_is_excluded():
    r = compute_match(profile(minimum_salary=100000, salary_currency="USD"), job())
    assert dim(r, "salary").score is None
    assert any("Salary is not provided" in l for l in r.limitations)


def test_salary_comparison():
    p = profile(minimum_salary=100000, salary_currency="USD", salary_period="year")
    meets = compute_match(p, job(salary_min=Decimal("90000"), salary_max=Decimal("120000"),
                                 salary_currency="USD", salary_period="year"))
    assert dim(meets, "salary").score == 100
    low = compute_match(p, job(salary_max=Decimal("80000"), salary_currency="USD", salary_period="year"))
    assert dim(low, "salary").score == 76  # gentler slope + floor than before
    other = compute_match(p, job(salary_max=Decimal("90000"), salary_currency="EUR"))
    assert dim(other, "salary").score is None


def test_weights_renormalize_over_evaluable_dimensions():
    p = ProfileInput(skills=["Python"])
    j = JobInput(title="X", required_skills=["Python"], content_hash="h")
    r = compute_match(p, j)
    # Only skills is evaluable -> overall equals the skills score, not 40% of it.
    assert r.score == 100 and r.confidence == "low"


def test_score_boundaries_and_labels():
    perfect = compute_match(profile(), job(required_skills=["Python"]))
    assert 0 <= perfect.score <= 100
    empty = compute_match(ProfileInput(), JobInput(title="X"))
    assert empty.score == 0 and empty.label == "low"
    assert label_for(75) == ("strong", "Strong match")
    assert label_for(55)[0] == "good" and label_for(35)[0] == "partial" and label_for(34)[0] == "low"


def test_scoring_is_stable():
    a = compute_match(profile(), job())
    b = compute_match(profile(), job())
    assert a.score == b.score and a.explanation() == b.explanation()


def test_explanation_is_built_from_inputs():
    r = compute_match(profile(), job())
    exp = r.explanation()
    assert any("Python" in h for h in exp["highlights"])
    assert any("Docker" in h and "unverified" in h for h in exp["highlights"])
    assert "not a hiring probability" in exp["disclaimer"]
    assert {d["key"] for d in exp["dimensions"]} == {"skills", "role", "experience", "location", "description", "salary"}


def test_input_version_changes_with_profile_job_and_weights(monkeypatch):
    v1 = input_version(profile(), job())
    assert input_version(profile(skills=["Go"]), job()) != v1
    assert input_version(profile(), job(content_hash="h2")) != v1
    monkeypatch.setattr(ms.config, "JOB_MATCH_SKILL_WEIGHT", 0.5)
    assert input_version(profile(), job()) != v1


def test_algorithm_version_is_exposed():
    assert compute_match(profile(), job()).algorithm_version == ALGORITHM_VERSION == "v2"


# ---------------------------------------------------------------------------
# v2: unrelated jobs must not score high on experience/location alone
# ---------------------------------------------------------------------------

def _dev_profile():
    return profile(skills=["Python", "React", "SQL"], target_roles=["Software Developer"],
                   years_of_experience=3, preferred_workplace_types=[], preferred_locations=["Chennai"])


def _local_job(title, skills=()):
    return job(title=title, required_skills=list(skills), description_text=None,
               experience_min_years=2, workplace_type="onsite", location="Chennai, India")


@pytest.mark.parametrize("title", ["Mechanical Engineer", "Sales Engineer", "Store Manager",
                                   "Civil Site Engineer", "Business Development Executive"])
def test_unrelated_job_is_a_low_match_even_when_experience_and_location_fit(title):
    result = compute_match(_dev_profile(), _local_job(title))
    assert result.label == "low", (title, result.score)
    assert result.score < 35


@pytest.mark.parametrize("title,skills", [("Senior Software Engineer", ()), ("Backend Developer", ("Python", "SQL")),
                                          ("Software Development Engineer", ())])
def test_related_job_still_scores_well(title, skills):
    assert compute_match(_dev_profile(), _local_job(title, skills)).score >= 75


def test_same_field_titles_count_as_related():
    from app.services.jobs.matching_service import role_similarity
    assert role_similarity("Software Developer", "Full Stack Engineer") >= 0.6
    assert role_similarity("Software Engineer", "Sales Engineer") < 0.3


def test_role_keywords_skip_generic_and_level_words():
    from app.services.jobs.matching_service import role_keywords
    assert role_keywords(["Senior Software Engineer", "Data Analyst"]) == {"software", "data"}
