"""Merge data extracted from an uploaded resume into the Career Workspace.

Merge policy (never destructive):

* profile: non-empty values from the resume update the profile; fields the
  resume does not mention keep their saved value.
* experience / education / projects / skills: entries already saved (matched
  on a normalized key) are kept as-is; only new entries are added.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from datetime import date
from typing import Any, Optional

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Education, Experience, Project, Skill, User, UserSkill
from app.schemas.career import (
    CareerProfileUpdate,
    EducationCreate,
    ExperienceCreate,
    ProjectCreate,
)
from app.services.career import (
    get_or_create_profile,
    get_or_create_skill,
    normalize_skill_name,
)

logger = logging.getLogger(__name__)

_MAX_ITEMS = 30
_PROFILE_FIELDS = (
    "full_name",
    "professional_title",
    "email",
    "phone",
    "location",
    "professional_summary",
    "linkedin_url",
    "github_url",
    "portfolio_url",
    "years_of_experience",
)


def _key(*parts: Optional[str]) -> str:
    joined = " ".join(p or "" for p in parts)
    value = unicodedata.normalize("NFKC", joined).casefold()
    return re.sub(r"[^0-9a-z]+", "", value)


def _parse_date(value: Any) -> Optional[date]:
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*(\d{4})(?:-(\d{1,2}))?", value)
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(2) or 1)
    if not (1900 <= year <= 2100 and 1 <= month <= 12):
        return None
    return date(year, month, 1)


def _dated(item: dict) -> dict:
    out = dict(item)
    out["start_date"] = _parse_date(item.get("start_date"))
    out["end_date"] = _parse_date(item.get("end_date"))
    out["is_current"] = bool(item.get("is_current"))
    if out["is_current"]:
        out["end_date"] = None
    if out["start_date"] and out["end_date"] and out["end_date"] < out["start_date"]:
        out["end_date"] = None
    return out


def _truncate(value: Any, limit: int) -> Any:
    return value[:limit] if isinstance(value, str) else value


def _list_of_dicts(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, dict)][:_MAX_ITEMS]


def _merge_profile(db: Session, user: User, data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    candidate = {
        field: data.get(field)
        for field in _PROFILE_FIELDS
        if data.get(field) not in (None, "", [])
    }
    if not candidate:
        return False
    for field in ("full_name", "professional_title", "location", "phone"):
        if field in candidate:
            candidate[field] = _truncate(candidate[field], 50 if field == "phone" else 200)
    if "professional_summary" in candidate:
        candidate["professional_summary"] = _truncate(candidate["professional_summary"], 8000)

    # Validate field-by-field so one bad value (e.g. a malformed email) does not
    # discard the rest of the profile.
    clean: dict[str, Any] = {}
    for field, value in candidate.items():
        try:
            parsed = CareerProfileUpdate.model_validate({field: value})
        except ValidationError:
            continue
        parsed_value = getattr(parsed, field)
        if parsed_value not in (None, ""):
            clean[field] = parsed_value
    if not clean:
        return False

    profile = get_or_create_profile(db, user.id)
    changed = False
    for field, value in clean.items():
        if getattr(profile, field) != value:
            setattr(profile, field, value)
            changed = True
    db.add(profile)
    return changed


_PROFILE_LISTS = ("certifications", "awards", "languages", "interests")


def _merge_profile_lists(db: Session, user: User, extracted: dict) -> int:
    """Append new certifications/awards/languages/interests; keep saved ones."""
    candidate = {
        name: [v for v in extracted.get(name) or [] if isinstance(v, str)]
        for name in _PROFILE_LISTS
    }
    if not any(candidate.values()):
        return 0
    profile = get_or_create_profile(db, user.id)
    added = 0
    for name, values in candidate.items():
        current = list(getattr(profile, name) or [])
        seen = {_key(v) for v in current}
        for value in values:
            key = _key(value)
            if key and key not in seen:
                current.append(value)
                seen.add(key)
        try:
            cleaned = CareerProfileUpdate.model_validate({name: current}).model_dump()[name]
        except ValidationError:
            continue
        if cleaned != (getattr(profile, name) or []):
            added += len(cleaned) - len(getattr(profile, name) or [])
            setattr(profile, name, cleaned)
    db.add(profile)
    return max(added, 0)


def _merge_experiences(db: Session, user: User, items: Any) -> tuple[int, int]:
    existing = {
        _key(e.company_name, e.job_title)
        for e in db.scalars(select(Experience).where(Experience.user_id == user.id))
    }
    next_order = len(existing)
    added = skipped = 0
    for raw in _list_of_dicts(items):
        item = _dated(raw)
        for field, limit in (("company_name", 200), ("job_title", 200), ("location", 200),
                             ("employment_type", 50), ("description", 8000)):
            item[field] = _truncate(item.get(field), limit)
        try:
            payload = ExperienceCreate.model_validate(
                {
                    **{k: item.get(k) for k in (
                        "company_name", "job_title", "employment_type", "location",
                        "start_date", "end_date", "is_current", "description",
                    )},
                    "achievements": [
                        _truncate(a, 1000) for a in (item.get("achievements") or [])
                        if isinstance(a, str)
                    ][:30],
                    "display_order": next_order,
                }
            )
        except ValidationError:
            skipped += 1
            continue
        key = _key(payload.company_name, payload.job_title)
        if key in existing:
            skipped += 1
            continue
        db.add(Experience(user_id=user.id, **payload.model_dump()))
        existing.add(key)
        next_order += 1
        added += 1
    return added, skipped


def _merge_educations(db: Session, user: User, items: Any) -> tuple[int, int]:
    existing = {
        _key(e.institution, e.degree)
        for e in db.scalars(select(Education).where(Education.user_id == user.id))
    }
    next_order = len(existing)
    added = skipped = 0
    for raw in _list_of_dicts(items):
        item = _dated(raw)
        for field, limit in (("institution", 200), ("degree", 200),
                             ("field_of_study", 200), ("grade", 100)):
            item[field] = _truncate(item.get(field), limit)
        try:
            payload = EducationCreate.model_validate(
                {
                    **{k: item.get(k) for k in (
                        "institution", "degree", "field_of_study", "start_date",
                        "end_date", "is_current", "grade",
                    )},
                    "display_order": next_order,
                }
            )
        except ValidationError:
            skipped += 1
            continue
        key = _key(payload.institution, payload.degree)
        if key in existing:
            skipped += 1
            continue
        db.add(Education(user_id=user.id, **payload.model_dump()))
        existing.add(key)
        next_order += 1
        added += 1
    return added, skipped


def _merge_projects(db: Session, user: User, items: Any) -> tuple[int, int]:
    existing = {
        _key(p.name)
        for p in db.scalars(select(Project).where(Project.user_id == user.id))
    }
    next_order = len(existing)
    added = skipped = 0
    for raw in _list_of_dicts(items):
        item = _dated(raw)
        for field, limit in (("name", 200), ("role", 200), ("description", 8000)):
            item[field] = _truncate(item.get(field), limit)
        data = {
            k: item.get(k) for k in (
                "name", "description", "role", "start_date", "end_date", "is_current",
            )
        }
        data["technologies"] = [
            _truncate(t, 100) for t in (item.get("technologies") or []) if isinstance(t, str)
        ][:40]
        data["achievements"] = [
            _truncate(a, 1000) for a in (item.get("achievements") or []) if isinstance(a, str)
        ][:30]
        data["display_order"] = next_order
        for url_field in ("repository_url", "live_demo_url"):
            value = item.get(url_field)
            if isinstance(value, str) and value.strip() and len(value) <= 480:
                data[url_field] = value
        try:
            payload = ProjectCreate.model_validate(data)
        except ValidationError:
            skipped += 1
            continue
        key = _key(payload.name)
        if key in existing:
            skipped += 1
            continue
        db.add(Project(user_id=user.id, **payload.model_dump()))
        existing.add(key)
        next_order += 1
        added += 1
    return added, skipped


def _merge_skills(db: Session, user: User, items: Any) -> tuple[int, int]:
    existing = set(
        db.scalars(
            select(Skill.normalized_name)
            .join(UserSkill, UserSkill.skill_id == Skill.id)
            .where(UserSkill.user_id == user.id)
        )
    )
    added = skipped = 0
    raw_items = items if isinstance(items, list) else []
    for raw in raw_items[:60]:
        if isinstance(raw, str):
            name, category = raw, None
        elif isinstance(raw, dict):
            name, category = raw.get("name"), raw.get("category")
        else:
            continue
        if not isinstance(name, str):
            skipped += 1
            continue
        name = name.strip()
        normalized = normalize_skill_name(name)
        if not normalized or len(normalized) > 100:
            skipped += 1
            continue
        if normalized in existing:
            skipped += 1
            continue
        try:
            skill = get_or_create_skill(
                db, name, category if isinstance(category, str) and category.strip() else None
            )
        except ValueError:
            skipped += 1
            continue
        db.add(UserSkill(user_id=user.id, skill_id=skill.id))
        existing.add(normalized)
        added += 1
    return added, skipped


def merge_career_data(db: Session, user: User, extracted: dict) -> dict:
    """Apply ``extracted`` to the user's workspace and commit.

    Returns a summary of what changed.
    """
    profile_updated = _merge_profile(db, user, extracted.get("profile"))
    extras_added = _merge_profile_lists(db, user, extracted)
    exp_added, exp_skipped = _merge_experiences(db, user, extracted.get("experiences"))
    edu_added, edu_skipped = _merge_educations(db, user, extracted.get("educations"))
    proj_added, proj_skipped = _merge_projects(db, user, extracted.get("projects"))
    db.flush()
    skill_added, skill_skipped = _merge_skills(db, user, extracted.get("skills"))
    db.commit()
    return {
        "profile_updated": profile_updated,
        "added": {
            "experience": exp_added,
            "education": edu_added,
            "projects": proj_added,
            "skills": skill_added,
            "other_details": extras_added,
        },
        "skipped": {
            "experience": exp_skipped,
            "education": edu_skipped,
            "projects": proj_skipped,
            "skills": skill_skipped,
        },
    }
