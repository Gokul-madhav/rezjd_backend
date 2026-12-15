"""Profile loading, match persistence, recommendations and in-app alerts.

Matches are cached in ``job_matches`` keyed by (user, job, algorithm
version). A cached row is reused only while ``profile_version`` (a hash of
the profile inputs, job content and weights) is unchanged, so edits to the
profile, preferences, job or weights refresh scores lazily on next request.
"""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, timezone
from typing import Iterable, NamedTuple, Optional

from sqlalchemy import Boolean, Date, and_, cast, func, literal, null, or_, select, union, union_all
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer, joinedload
from sqlalchemy.orm.attributes import set_committed_value

from app import config
from app.db.base import json_type
from app.db.job_models import Job, JobMatch, JobPreference, JobSkill, Notification, SavedJob
from app.db.models import CareerProfile, Experience, Project, Skill, User, UserSkill
from app.services.jobs.matching_service import (
    ALGORITHM_VERSION,
    JobInput,
    MatchResult,
    ProfileInput,
    DESCRIPTION_SCORE_CHARS,
    compute_match,
    freshness,
    input_version,
    label_for,
    role_keywords,
)
from app.services.jobs.normalization import normalize_key

logger = logging.getLogger(__name__)

_SUMMARY_WORD_LIMIT = 25


def load_profile_input(db: Session, user: User) -> ProfileInput:
    return _load_profile(db, user)[0]


def _load_profile(db: Session, user: User) -> tuple[ProfileInput, Optional[CareerProfile], Optional[JobPreference]]:
    """Everything that matching needs to know about the user, in two round trips."""
    profile, prefs = db.execute(
        select(CareerProfile, JobPreference).select_from(User)
        .outerjoin(CareerProfile, CareerProfile.user_id == User.id)
        .outerjoin(JobPreference, JobPreference.user_id == User.id)
        .where(User.id == user.id)
    ).one()
    no_flag, no_date, no_list = cast(null(), Boolean), cast(null(), Date), cast(null(), json_type())
    rows = db.execute(union_all(
        select(literal("skill").label("kind"), Skill.name.label("name"), no_flag.label("is_current"),
               no_date.label("start_date"), no_list.label("technologies"))
        .join(UserSkill, UserSkill.skill_id == Skill.id).where(UserSkill.user_id == user.id),
        select(literal("experience"), Experience.job_title, Experience.is_current, Experience.start_date, no_list)
        .where(Experience.user_id == user.id),
        select(literal("project"), Project.name, no_flag, no_date, Project.technologies)
        .where(Project.user_id == user.id),
    )).all()
    skills = [r.name for r in rows if r.kind == "skill"]
    # Current jobs first, then the most recently started; unknown dates last.
    experiences = sorted(
        (r for r in rows if r.kind == "experience"),
        key=lambda r: (bool(r.is_current), r.start_date or date.min), reverse=True,
    )
    tech = [t for r in rows if r.kind == "project" for t in (r.technologies or []) if isinstance(t, str)]

    target_roles = list(prefs.target_roles) if prefs and prefs.target_roles else []
    if not target_roles and profile and profile.target_roles:
        target_roles = list(profile.target_roles)
    locations = list(prefs.preferred_locations) if prefs and prefs.preferred_locations else []
    if not locations and profile and profile.preferred_locations:
        locations = list(profile.preferred_locations)
    required_pref_skills = list(prefs.required_skills) if prefs else []

    summary_terms: list[str] = []
    if profile and profile.professional_summary:
        from app.services.jobs.skills_vocab import extract_skills

        summary_terms = extract_skills(profile.professional_summary)[:_SUMMARY_WORD_LIMIT]

    years = float(profile.years_of_experience) if profile and profile.years_of_experience is not None else None
    current = profile.professional_title if profile and profile.professional_title else None
    if not current:
        cur = next((e for e in experiences if e.is_current), None)
        current = cur.name if cur else None

    result = ProfileInput(
        skills=sorted(set(skills + required_pref_skills), key=str.casefold),
        target_roles=target_roles,
        current_title=current,
        past_titles=[e.name for e in experiences if e.name and e.name != current][:5],
        years_of_experience=years,
        project_technologies=sorted(set(tech), key=str.casefold),
        preferred_locations=locations,
        preferred_countries=list(prefs.preferred_countries) if prefs else [],
        preferred_workplace_types=list(prefs.preferred_workplace_types) if prefs else [],
        preferred_employment_types=list(prefs.preferred_employment_types) if prefs else [],
        minimum_salary=float(prefs.minimum_salary) if prefs and prefs.minimum_salary is not None else None,
        salary_currency=prefs.salary_currency if prefs else None,
        salary_period=prefs.salary_period if prefs else None,
        summary_keywords=summary_terms,
    )
    return result, profile, prefs


def _persist(db: Session, user: User, job: Job, result: MatchResult, version: str,
             existing: Optional[JobMatch]) -> JobMatch:
    row = existing or JobMatch(user_id=user.id, job_id=job.id, algorithm_version=ALGORITHM_VERSION)
    row.profile_version = version
    row.match_score = result.score
    row.skill_match_score = result.component("skills")
    row.role_match_score = result.component("role")
    row.experience_match_score = result.component("experience")
    row.location_match_score = result.component("location")
    row.description_match_score = result.component("description")
    row.salary_match_score = result.component("salary")
    row.matched_skills = result.matched_skills
    row.missing_skills = result.missing_skills
    row.explanation = result.explanation()
    row.computed_at = datetime.now(timezone.utc)
    if existing is None:
        db.add(row)
    return row


def load_job_state(db: Session, user: User, job_ids: list[uuid.UUID]) -> tuple[dict[uuid.UUID, JobMatch], set]:
    """The user's stored scores and saved jobs among ``job_ids``, in one round trip."""
    if not job_ids:
        return {}, set()
    rows = db.execute(
        select(Job.id, JobMatch, SavedJob.id).select_from(Job)
        .outerjoin(JobMatch, and_(
            JobMatch.job_id == Job.id, JobMatch.user_id == user.id, JobMatch.algorithm_version == ALGORITHM_VERSION,
        ))
        .outerjoin(SavedJob, and_(SavedJob.job_id == Job.id, SavedJob.user_id == user.id))
        .where(Job.id.in_(job_ids))
    ).all()
    return {job_id: m for job_id, m, _ in rows if m is not None}, {job_id for job_id, _, saved in rows if saved}


def match_jobs(
    db: Session, user: User, jobs: Iterable[Job], profile: Optional[ProfileInput] = None,
    *, persist: bool = True, existing: Optional[dict[uuid.UUID, JobMatch]] = None,
) -> dict[uuid.UUID, JobMatch]:
    """Return fresh match rows for ``jobs`` (bounded by the caller)."""
    jobs = list(jobs)
    if not jobs:
        return {}
    profile = profile or load_profile_input(db, user)
    if existing is None:
        existing, _ = load_job_state(db, user, [j.id for j in jobs])
    out: dict[uuid.UUID, JobMatch] = {}
    dirty = False
    for job in jobs:
        job_input = JobInput.from_job(job)
        version = input_version(profile, job_input)
        cached = existing.get(job.id)
        if cached is not None and cached.profile_version == version:
            out[job.id] = cached
            continue
        result = compute_match(profile, job_input)
        out[job.id] = _persist(db, user, job, result, version, cached)
        dirty = True
    if dirty and persist:
        try:
            db.commit()
        except IntegrityError:
            # Concurrent request scored the same job first; scores are
            # deterministic so the other row is equivalent.
            db.rollback()
    return out


def _age_days(job: Job, now: datetime) -> Optional[float]:
    ref = job.posted_at or job.first_seen_at
    if ref is None:
        return None
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return (now - ref).total_seconds() / 86400


# Spelling variants so a "Frontend" target also finds "Front-End" / "Front End" titles.
_KEYWORD_VARIANTS = {
    "frontend": ("front-end", "front end"), "backend": ("back-end", "back end"),
    "fullstack": ("full-stack", "full stack"), "devops": ("dev ops",),
}
_DISCOVERY_CANDIDATES = 50
_FULL_SCORE_BUFFER = 40


def _load_description_prefixes(db: Session, jobs: list[Job]) -> None:
    """Fetch just the scored prefix of each description in one query.

    Set as a committed (read-only) value so it is never written back.
    """
    if not jobs:
        return
    rows = db.execute(
        select(Job.id, func.substr(Job.description_text, 1, DESCRIPTION_SCORE_CHARS))
        .where(Job.id.in_([j.id for j in jobs]))
    ).all()
    by_id = dict(rows)
    for job in jobs:
        set_committed_value(job, "description_text", by_id.get(job.id))


def _candidate_jobs(db: Session, user: User, profile: ProfileInput, prefs: Optional[JobPreference]) -> list[Job]:
    """Newest jobs that are plausibly relevant, instead of just the newest jobs.

    Three pools, each newest-first: jobs whose title contains a distinctive
    word from the user's roles, jobs tagged with one of the user's skills, and
    a small slice of the very latest jobs (for discovery). With thousands of
    jobs across every field, the plain newest-N would be mostly unrelated and
    relevant listings just outside that window would never be scored.
    """
    # Descriptions are left out here: reading them is by far the slowest part
    # (Postgres has to load each one from TOAST storage). recommend() fetches
    # them only for the few jobs that can actually be shown.
    filters = [Job.status == "active", Job.is_hidden.is_(False)]
    if prefs and prefs.preferred_employment_types:
        filters.append(
            (Job.employment_type.in_(prefs.preferred_employment_types)) | (Job.employment_type.is_(None))
        )
    newest = (Job.posted_at.desc().nulls_last(), Job.first_seen_at.desc())
    limit = config.JOB_RECOMMEND_CANDIDATES

    def pool(*extra, n: int):
        return select(Job.id).where(*filters, *extra).order_by(*newest).limit(n)

    words = role_keywords(profile.target_roles + ([profile.current_title] if profile.current_title else [])
                          + profile.past_titles[:3])
    patterns = set()
    for w in words:
        patterns.add(w)
        patterns.update(_KEYWORD_VARIANTS.get(w, ()))
    skill_ids = select(UserSkill.skill_id).where(UserSkill.user_id == user.id)
    pools = [
        pool(Job.id.in_(select(JobSkill.job_id).where(JobSkill.skill_id.in_(skill_ids))), n=limit),
        # Always a few of the very latest jobs (for discovery). With an empty
        # profile the skill pool is empty too, so allow the full limit then.
        pool(n=_DISCOVERY_CANDIDATES if (patterns or profile.skills) else limit),
    ]
    if patterns:
        pools.insert(0, pool(or_(*[Job.title.ilike(f"%{p}%") for p in sorted(patterns)]), n=limit))

    # One round trip for all pools (each Supabase round trip is the slow part,
    # not the query), then one to load the rows.
    ids = union(*[p.subquery().select() for p in pools]) if len(pools) > 1 else pools[0]
    return list(db.scalars(
        select(Job)
        .options(defer(Job.description), defer(Job.description_text), joinedload(Job.source))
        .where(Job.id.in_(select(ids.subquery().c.id)))
    ))


class Recommendations(NamedTuple):
    items: list[tuple[Job, JobMatch, float, str]]
    total: int
    profile: ProfileInput
    career_profile: Optional[CareerProfile]
    saved_ids: set[uuid.UUID]  # among the jobs that were fully scored


def recommend(
    db: Session, user: User, *, limit: int = 20, offset: int = 0, min_score: int = 0,
) -> Recommendations:
    """Rank recent active jobs for the user."""
    profile, career_profile, prefs = _load_profile(db, user)
    excluded = {normalize_key(c, company=True) for c in (prefs.excluded_companies if prefs else []) if c}

    candidates = [
        j for j in _candidate_jobs(db, user, profile, prefs) if j.normalized_company_key not in excluded
    ]
    now = datetime.now(timezone.utc)
    w_match, w_fresh = config.JOB_RECOMMEND_MATCH_WEIGHT, config.JOB_RECOMMEND_FRESHNESS_WEIGHT

    # Pass 1 - quick score of every candidate without its description (the
    # description is only 10% of the score and is slow to load).
    quick: dict[uuid.UUID, int] = {
        j.id: compute_match(profile, JobInput.from_job(j, include_description=False)).score for j in candidates
    }
    candidates.sort(key=lambda j: -((quick[j.id] / 100) * w_match + freshness(_age_days(j, now)) * w_fresh))
    # Pass 2 - full, persisted score (with description) only for jobs that can
    # appear on this page, plus a buffer for duplicates and min_score drops.
    full_n = min(len(candidates), offset + limit + _FULL_SCORE_BUFFER)
    top = candidates[:full_n]
    _load_description_prefixes(db, top)
    existing, saved_ids = load_job_state(db, user, [j.id for j in top])
    matches = match_jobs(db, user, top, profile, existing=existing)
    rest_total = sum(1 for j in candidates[full_n:] if quick[j.id] >= min_score)

    ranked: list[tuple[Job, JobMatch, float, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for job in top:
        match = matches.get(job.id)
        if match is None or match.match_score < min_score:
            continue
        key = (job.normalized_company_key, job.normalized_title_key)
        if key in seen_keys:
            continue  # same role listed in many locations: show once
        seen_keys.add(key)
        fresh = freshness(_age_days(job, now))
        rank = (match.match_score / 100) * w_match + fresh * w_fresh
        if job.id in saved_ids:
            rank -= 0.05  # already saved: keep, but favour new discoveries
        ranked.append((job, match, round(rank, 4), _reason(match, fresh)))
    ranked.sort(key=lambda r: (-r[2], -r[1].match_score, str(r[0].id)))
    return Recommendations(
        ranked[offset:offset + limit], len(ranked) + rest_total, profile, career_profile, saved_ids,
    )


def _reason(match: JobMatch, fresh: float) -> str:
    exp = match.explanation or {}
    parts: list[str] = []
    if match.matched_skills:
        parts.append(f"matches {len(match.matched_skills)} of your skills ({', '.join(match.matched_skills[:3])})")
    dims = {d["key"]: d for d in exp.get("dimensions", [])}
    role = dims.get("role")
    if role and role.get("score") is not None and role["score"] >= 60:
        parts.append("aligns with your target role")
    loc = dims.get("location")
    if loc and loc.get("score") == 100:
        parts.append("fits your location preferences")
    if fresh >= 0.8:
        parts.append("recently posted")
    if not parts:
        return f"{label_for(match.match_score)[1]} based on the information available."
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def create_job_alerts(db: Session, job_ids: list[uuid.UUID]) -> int:
    """Notify opted-in users about newly ingested jobs scoring >= their threshold.

    Bounded: at most 200 opted-in users × the new jobs of one run.
    """
    if not job_ids:
        return 0
    prefs_rows = list(db.scalars(
        select(JobPreference).where(JobPreference.alerts_enabled.is_(True)).limit(200)
    ))
    if not prefs_rows:
        return 0
    jobs = list(db.scalars(
        select(Job).options(defer(Job.description))
        .where(Job.id.in_(job_ids[:500]), Job.status == "active", Job.is_hidden.is_(False))
    ))
    created = 0
    for prefs in prefs_rows:
        user = db.get(User, prefs.user_id)
        if user is None:
            continue
        threshold = prefs.alert_min_score if prefs.alert_min_score is not None else config.JOB_ALERT_MIN_SCORE
        excluded = {normalize_key(c, company=True) for c in prefs.excluded_companies or []}
        matches = match_jobs(db, user, [j for j in jobs if j.normalized_company_key not in excluded])
        strong = sorted(
            ((j, matches[j.id]) for j in jobs if j.id in matches and matches[j.id].match_score >= threshold),
            key=lambda p: -p[1].match_score,
        )[:10]
        for job, match in strong:
            note = Notification(
                user_id=user.id, type="job_match", related_job_id=job.id,
                title=f"New {match.match_score}% match: {job.title}"[:200],
                message=f"{job.company_name} · {job.location or 'Location not specified'}"[:1000],
            )
            try:
                with db.begin_nested():
                    db.add(note)
                    db.flush()
                created += 1
            except IntegrityError:
                pass
    db.commit()
    return created
