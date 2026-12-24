"""What Buddy can do: the fixed list of tools behind app/services/assistant.py.

Every tool runs as the signed-in user, takes no user id, and goes through the
same endpoint code (validation and ownership) as the app's own screens.
Nothing here pays, orders, grants, refunds, spends credits or reaches admin
features. Keep it that way: those belong to screens the user operates.

A ``read`` tool returns data for the model. A ``change`` tool only returns a
:class:`Plan`; see ``assistant.decide`` for the one place a plan is applied.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fastapi import HTTPException, Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config
from app.auth import AuthUser
from app.db.job_models import EMPLOYMENT_TYPES, SavedJob
from app.db.models import Education, Experience, Project, Resume, User, UserSkill
from app.routers import career, dashboard, jobs, resume_library
from app.schemas import career as cs
from app.schemas import jobs as js
from app.services.career import get_owned, get_profile, profile_completion
from app.services.payment_catalog import list_products
from app.services.store import AppStore

MAX_LINKS = 5


class ToolError(Exception):
    """A tool could not run. The message is shown to the model."""


@dataclass
class Turn:
    """One user message being answered (or one click being applied)."""

    db: Session
    auth: AuthUser
    user: User
    store: AppStore
    cards: list[dict] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)
    seen_jobs: dict[str, dict] = field(default_factory=dict)  # title -> link, for jobs looked up


@dataclass
class Plan:
    """A checked change: what the user reads, and how it is applied."""

    title: str
    lines: list[dict]
    run: Callable[[], Any]
    done: str
    area: str  # which screens to refresh: career, saved, preferences, notifications
    danger: bool = False


@dataclass
class Tool:
    description: str
    parameters: dict
    read: Optional[Callable[[Turn, dict], Any]] = None
    change: Optional[Callable[[Turn, dict], Plan]] = None


def _uuid(value: Any, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise ToolError(f"That is not a valid {what} id. Look the {what} up first.") from exc


def _dump(model: BaseModel, *drop: str) -> dict:
    hidden = {"user_id", "created_at", "updated_at", "display_order", *drop}
    return {k: v for k, v in model.model_dump(mode="json").items()
            if k not in hidden and v not in (None, [], "")}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _read_overview(t: Turn, _: dict) -> Any:
    data = dashboard.get_dashboard(user=t.user, db=t.db)
    data["resumes"].pop("recent", None)
    data["scores"].pop("trend", None)
    return data


def _read_profile(t: Turn, _: dict) -> Any:
    profile = get_profile(t.db, t.user.id)
    data = _dump(cs.CareerProfileOut.model_validate(profile), "id") if profile else {}
    # Contact details are not needed to help, so only their presence is shared.
    for name in ("email", "phone"):
        if data.get(name):
            data[name] = "(saved, hidden from you)"
    return {"profile": data, "completion": profile_completion(t.db, t.user, profile)}


_ENTRIES: dict[str, tuple[Any, Callable, Any]] = {
    "experience": (Experience, career.list_experience, cs.ExperienceOut),
    "education": (Education, career.list_education, cs.EducationOut),
    "project": (Project, career.list_projects, cs.ProjectOut),
    "skill": (UserSkill, career.list_user_skills, cs.UserSkillOut),
}


def _skill_row(out: dict) -> dict:
    skill = out.pop("skill", {})
    out.pop("skill_id", None)
    return {"id": out.pop("id"), "name": skill.get("name"), **out}


def _read_entries(t: Turn, args: dict) -> Any:
    kind = args.get("kind")
    if kind not in _ENTRIES:
        raise ToolError("kind must be experience, education, project or skill.")
    _, lister, schema = _ENTRIES[kind]
    rows = [_dump(schema.model_validate(r)) for r in lister(limit=100, offset=0, user=t.user, db=t.db)]
    return [_skill_row(r) for r in rows] if kind == "skill" else rows


def _read_resumes(t: Turn, _: dict) -> Any:
    return [_dump(r, "source_resume_filename")
            for r in resume_library.list_resumes(limit=30, offset=0, user=t.user, db=t.db)]


def _job_link(job: Any) -> dict:
    return {"label": f"{job.title} at {job.company_name}"[:120], "to": f"/jobs/{job.id}"}


def add_job_links(t: Turn, reply: str) -> None:
    """Give the jobs named in a reply their buttons when the model forgot to."""
    if any(link["to"].startswith("/jobs/") for link in t.links):
        return
    for title, link in t.seen_jobs.items():
        if title.casefold() in reply.casefold() and len(t.links) < MAX_LINKS:
            t.links.append(link)


def _job_row(t: Turn, item: js.JobListItem) -> dict:
    t.seen_jobs.setdefault(item.title, _job_link(item))
    data = _dump(item, "company_logo_url", "application_url", "source_provider", "first_seen_at", "city")
    data["required_skills"] = item.required_skills[:10]
    if item.match:
        data["match"] = {"score": item.match.score, "label": item.match.label,
                         "missing_skills": item.match.missing_skills[:6]}
    return data


def _limit(args: dict, default: int = 6, most: int = 10) -> int:
    try:
        return max(1, min(int(args.get("limit") or default), most))
    except (TypeError, ValueError):
        return default


def _search_jobs(t: Turn, args: dict) -> Any:
    def words(name: str) -> Optional[str]:
        return str(args.get(name) or "").strip()[:200] or None

    def number(name: str, most: float) -> Optional[float]:
        try:
            return max(0, min(float(args[name]), most)) if args.get(name) else None
        except (TypeError, ValueError):
            return None

    def several(name: str) -> Optional[list[str]]:
        value = args.get(name)
        return [str(v) for v in value][:10] if isinstance(value, list) and value else None

    days = number("posted_within_days", 365)
    found = jobs.list_jobs(
        q=words("query"), title=None, company=words("company"), location=words("location"), country=None,
        workplace=several("workplace"), employment=several("employment"), seniority=several("seniority"),
        salary_min=number("salary_min", 1e11), salary_max=None, skills=several("skills"),
        posted_within_days=max(1, int(days)) if days else None, min_match=None, saved=None,
        sort=args.get("sort") or "relevance", limit=_limit(args), offset=0, with_match=True,
        user=t.user, db=t.db,
    )
    return {"total_found": found.pagination.total, "jobs": [_job_row(t, i) for i in found.items]}


def _recommended(t: Turn, args: dict) -> Any:
    found = jobs.recommended_jobs(limit=_limit(args), offset=0, min_score=0, user=t.user, db=t.db)
    return {"jobs": [_job_row(t, i) for i in found.items], "tips": found.profile_completeness["tips"]}


def _read_job(t: Turn, args: dict) -> Any:
    job_id = _uuid(args.get("job_id"), "job")
    job = jobs._get_job_or_404(t.db, job_id)
    match = jobs.job_match(job_id=job_id, user=t.user, db=t.db)
    return {
        "id": str(job.id), "title": job.title, "company": job.company_name, "location": job.location,
        "workplace": job.workplace_type, "employment": job.employment_type, "status": job.status,
        "salary": [job.salary_min, job.salary_max, job.salary_currency, job.salary_period],
        "description": (job.description_text or "")[:5_000],
        "match": {"score": match.score, "label": match.label, "highlights": match.highlights[:6],
                  "matched_skills": match.matched_skills[:15], "missing_skills": match.missing_skills[:15],
                  "limitations": match.limitations[:4]},
    }


def _read_saved(t: Turn, _: dict) -> Any:
    found = jobs.list_saved_jobs(q=None, include_inactive=True, limit=20, offset=0, user=t.user, db=t.db)
    return {"total": found.pagination.total,
            "saved": [{"notes": row.notes, "job": _job_row(t, row.job)} for row in found.items]}


def _read_preferences(t: Turn, _: dict) -> Any:
    return _dump(jobs.read_preferences(user=t.user, db=t.db))


def _read_notifications(t: Turn, _: dict) -> Any:
    found = jobs.list_notifications(unread_only=False, limit=15, user=t.user, db=t.db)
    return {"unread": found.unread_count,
            "items": [{"title": n.title, "message": n.message, "read": n.read_at is not None,
                       "job_id": str(n.related_job_id) if n.related_job_id else None} for n in found.items]}


def _read_billing(t: Turn, _: dict) -> Any:
    state = t.store.get_user_state(t.auth.uid)
    plan = state.get("subscription") or {}
    return {
        "credits": state["credits"],
        "plan_active": state["subscription_active"],
        # Only what the Plans page shows; never order or payment ids.
        "plan": {
            "name": plan.get("planId"), "resumes_left": plan.get("resumesLeft"),
            "ends_on": f"{datetime.fromtimestamp(plan['expiresAt'] / 1000, timezone.utc):%d %B %Y}"
            if plan.get("expiresAt") else None,
        } if state["subscription_active"] else None,
        "for_sale": [
            {"name": p["label"], "price_inr": p["amount"] / 100, "credits": p.get("credits") or None,
             "days": p.get("duration_days") or None, "resumes": p.get("resume_limit") or None}
            for p in list_products() if not p.get("founding")
        ],
        "note": "One credit, or one resume from a plan, is used per analysis started in Resume Studio. "
                "Payments are made only by the user on the Plans page. Chatting with you is free.",
    }


# ---------------------------------------------------------------------------
# Pages the user can be offered (fixed list: the model never writes a link)
# ---------------------------------------------------------------------------
_PAGES = {
    "dashboard": ("Open dashboard", "/dashboard"),
    "career_workspace": ("Open Career Workspace", "/workspace"),
    "recommended_jobs": ("See recommended jobs", "/jobs"),
    "search_jobs": ("Search jobs", "/jobs?tab=discover"),
    "saved_jobs": ("See saved jobs", "/jobs?tab=saved"),
    "job_preferences": ("Open job preferences", "/jobs?tab=preferences"),
    "resume_studio": ("Open Resume Studio", "/app/upload"),
    "plans_and_credits": ("View plans & credits", "/credits"),
    "resume_roast": ("Open Resume Roast", "/resume-roast"),
}


def _suggest_page(t: Turn, args: dict) -> Any:
    page = args.get("page")
    if page == "job":
        job = jobs._get_job_or_404(t.db, _uuid(args.get("job_id"), "job"))
        link = _job_link(job)
    elif page == "resume":
        resume = get_owned(t.db, Resume, _uuid(args.get("resume_id"), "resume"), t.user.id)
        if resume is None:
            raise ToolError("Resume not found.")
        link = {"label": f"New version of: {resume.title}"[:120], "to": f"/app/upload?resumeId={resume.id}"}
    elif page in _PAGES:
        link = dict(zip(("label", "to"), _PAGES[page]))
    else:
        raise ToolError("Unknown page.")
    if link not in t.links:
        if len(t.links) >= MAX_LINKS:
            raise ToolError("Enough links for one reply.")
        t.links.append(link)
    return {"button_shown": link["label"], "note": "Nothing was opened. The user can press the button."}


# ---------------------------------------------------------------------------
# Changes
# ---------------------------------------------------------------------------
_LABELS = {
    "linkedin_url": "LinkedIn", "github_url": "GitHub", "portfolio_url": "Portfolio", "is_current": "Current",
    "company_name": "Company", "live_demo_url": "Live demo", "repository_url": "Repository",
    "alerts_enabled": "Job alerts", "alert_min_score": "Minimum match for alerts",
}


def _label(name: str) -> str:
    return _LABELS.get(name) or name.replace("_", " ").capitalize()


def _text(value: Any) -> str:
    if value is None or value == [] or value == "":
        return "(empty)"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple)):
        if any(len(str(v)) > 40 for v in value):
            return "\n".join(f"• {v}" for v in value)
        return ", ".join(map(str, value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _filled(args: dict, schema: type[BaseModel]) -> dict:
    """Known fields that carry a value.

    Models often send null for "not mentioned". Treating that as "erase" would
    wipe the user's data, so erasing has its own ``clear_fields`` argument.
    """
    return {k: v for k, v in args.items()
            if k in schema.model_fields and k != "display_order" and v is not None and v != "" and v != []}


def _cleared(args: dict, schema: type[BaseModel], required: tuple[str, ...] = ()) -> dict:
    names = args.get("clear_fields") or []
    if not isinstance(names, list):
        raise ToolError("clear_fields must be a list of field names.")
    for name in names:
        if name not in schema.model_fields or name in required or name == "display_order":
            raise ToolError(f"'{name}' cannot be cleared.")
    return {n: [] if "list" in str(schema.model_fields[n].annotation).lower() else None for n in names}


def _changes(before: Any, data: dict) -> list[dict]:
    lines = [{"label": _label(name), "before": _text(getattr(before, name, None)), "after": _text(value)}
             for name, value in data.items() if _text(getattr(before, name, None)) != _text(value)]
    if not lines:
        raise ToolError("Nothing would change: the user's record already says this.")
    return lines


def _new(label: str, text: str, before: Optional[str] = None) -> dict:
    return {"label": label, "before": before, "after": text}


def _plan_profile(t: Turn, args: dict) -> Plan:
    schema = cs.CareerProfileUpdate
    payload = schema(**{**_filled(args, schema), **_cleared(args, schema)})
    return Plan("Update your profile",
                _changes(get_profile(t.db, t.user.id), payload.model_dump(exclude_unset=True)),
                lambda: career.upsert_profile(payload=payload, auth_user=t.auth, user=t.user, db=t.db),
                "Your profile is updated.", "career")


_FORMS: dict[str, dict[str, Any]] = {
    "experience": {"create": (cs.ExperienceCreate, career.create_experience),
                   "update": (cs.ExperienceUpdate, career.update_experience, "experience_id"),
                   "delete": career.delete_experience, "required": ("company_name", "job_title", "is_current"),
                   "name": lambda r: f"{r.job_title} at {r.company_name}"},
    "education": {"create": (cs.EducationCreate, career.create_education),
                  "update": (cs.EducationUpdate, career.update_education, "education_id"),
                  "delete": career.delete_education, "required": ("institution", "is_current"),
                  "name": lambda r: f"{r.degree or 'Education'} at {r.institution}"},
    "project": {"create": (cs.ProjectCreate, career.create_project),
                "update": (cs.ProjectUpdate, career.update_project, "project_id"),
                "delete": career.delete_project, "required": ("name", "is_current"),
                "name": lambda r: r.name},
    "skill": {"update": (cs.UserSkillUpdate, career.update_user_skill, "user_skill_id"),
              "delete": career.delete_user_skill, "required": (),
              "name": lambda r: r.skill.name},
}


def _owned(t: Turn, kind: str, entry_id: Any) -> Any:
    row = get_owned(t.db, _ENTRIES[kind][0], _uuid(entry_id, kind), t.user.id)
    if row is None:
        raise ToolError(f"No such {kind} in the user's workspace. List the entries first.")
    return row


def _add_entry(kind: str) -> Callable[[Turn, dict], Plan]:
    def plan(t: Turn, args: dict) -> Plan:
        schema, create = _FORMS[kind]["create"]
        payload = schema(**_filled(args, schema))
        name = _FORMS[kind]["name"](payload)
        return Plan(f"Add {kind}: {name}",
                    [_new(_label(k), _text(v)) for k, v in payload.model_dump(exclude_unset=True).items()],
                    lambda: create(payload=payload, user=t.user, db=t.db), f"Added {name}.", "career")
    return plan


def _update_entry(kind: str) -> Callable[[Turn, dict], Plan]:
    def plan(t: Turn, args: dict) -> Plan:
        row = _owned(t, kind, args.get("id"))
        schema, update, id_name = _FORMS[kind]["update"]
        payload = schema(**{**_filled(args, schema), **_cleared(args, schema, _FORMS[kind]["required"])})
        new = payload.model_dump(exclude_unset=True)
        if kind != "skill":
            cs.validate_date_range(*(new.get(n, getattr(row, n)) for n in ("start_date", "end_date", "is_current")))
        name = _FORMS[kind]["name"](row)
        return Plan(f"Update {kind}: {name}", _changes(row, new),
                    lambda: update(**{id_name: row.id}, payload=payload, user=t.user, db=t.db),
                    f"Updated {name}.", "career")
    return plan


def _delete_entry(t: Turn, args: dict) -> Plan:
    kind = args.get("kind")
    if kind not in _FORMS:
        raise ToolError("kind must be experience, education, project or skill.")
    row = _owned(t, kind, args.get("id"))
    name, id_name = _FORMS[kind]["name"](row), _FORMS[kind]["update"][2]
    return Plan(f"Delete {kind}: {name}",
                [_new("This cannot be undone", f"{name} will be removed from your workspace.")],
                lambda: _FORMS[kind]["delete"](**{id_name: row.id}, user=t.user, db=t.db),
                f"Deleted {name}.", "career", danger=True)


def _add_skills(t: Turn, args: dict) -> Plan:
    names = args.get("names")
    if not isinstance(names, list) or not names:
        raise ToolError("Give at least one skill name.")
    have = {r.skill.name.casefold() for r in career.list_user_skills(limit=200, offset=0, user=t.user, db=t.db)}
    payloads: dict[str, cs.UserSkillCreate] = {}
    for name in names[:25]:
        payload = cs.UserSkillCreate(name=str(name))
        if payload.name and payload.name.casefold() not in have:
            payloads.setdefault(payload.name.casefold(), payload)
    if not payloads:
        raise ToolError("All of these skills are already in the user's workspace.")

    def run() -> None:
        for payload in payloads.values():
            try:
                career.create_user_skill(payload=payload, user=t.user, db=t.db)
            except HTTPException as exc:
                if exc.status_code != 409:  # 409: added in the meantime
                    raise

    added = ", ".join(p.name for p in payloads.values())
    return Plan("Add skills" if len(payloads) > 1 else "Add skill", [_new("Skills", added)], run,
                f"Added {added}.", "career")


def _saved_row(t: Turn, job_id: uuid.UUID) -> Optional[SavedJob]:
    return t.db.scalar(select(SavedJob).where(SavedJob.user_id == t.user.id, SavedJob.job_id == job_id))


def _save_job(t: Turn, args: dict) -> Plan:
    job = jobs._get_job_or_404(t.db, _uuid(args.get("job_id"), "job"))
    row = _saved_row(t, job.id)
    payload = js.SaveJobRequest(job_id=job.id, notes=str(args.get("notes") or "").strip() or None)
    if row is not None and (payload.notes is None or payload.notes == row.notes):
        raise ToolError("This job is already saved.")
    lines = [_new("Job", f"{job.title} at {job.company_name}")]
    if payload.notes:
        lines.append(_new("Notes", payload.notes, row.notes if row else None))
    return Plan("Update notes on saved job" if row else "Save this job", lines,
                lambda: jobs.save_job(payload=payload, response=Response(), user=t.user, db=t.db),
                f"Saved {job.title}.", "saved")


def _unsave_job(t: Turn, args: dict) -> Plan:
    row = _saved_row(t, _uuid(args.get("job_id"), "job"))
    if row is None:
        raise ToolError("This job is not in the user's saved jobs.")
    job = row.job
    lines = [_new("Job", f"{job.title} at {job.company_name}")]
    if row.notes:
        lines.append(_new("Notes that will be deleted", row.notes))
    return Plan("Remove from saved jobs", lines, lambda: jobs.unsave_job(job_id=job.id, user=t.user, db=t.db),
                f"Removed {job.title} from saved jobs.", "saved", danger=True)


def _plan_preferences(t: Turn, args: dict) -> Plan:
    schema = js.JobPreferenceIn
    payload = schema(**{**_filled(args, schema), **_cleared(args, schema, ("alerts_enabled",))})
    return Plan("Update job preferences",
                _changes(jobs.read_preferences(user=t.user, db=t.db), payload.model_dump(exclude_unset=True)),
                lambda: jobs.upsert_preferences(payload=payload, user=t.user, db=t.db),
                "Your job preferences are updated.", "preferences")


def _mark_read(t: Turn, _: dict) -> Plan:
    unread = jobs.list_notifications(unread_only=True, limit=1, user=t.user, db=t.db).unread_count
    if not unread:
        raise ToolError("There are no unread notifications.")
    return Plan("Mark all notifications as read", [_new("Unread now", str(unread))],
                lambda: jobs.mark_all_read(user=t.user, db=t.db),
                "All notifications are marked as read.", "notifications")


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------
_STR, _INT = {"type": "string"}, {"type": "integer"}
_STRS = {"type": "array", "items": _STR}
_KIND = {"type": "string", "enum": list(_ENTRIES)}


def _params(properties: Optional[dict] = None, *required: str) -> dict:
    return {"type": "object", "properties": properties or {}, "required": list(required)}


def _form(schema: type[BaseModel], *, update: bool = False, entry: bool = False) -> dict:
    """Tool parameters taken from the API's own schema, so the two cannot drift."""
    raw = schema.model_json_schema()
    properties = {}
    for name, spec in raw["properties"].items():
        if name == "display_order":
            continue
        option = next(o for o in spec.get("anyOf", [spec]) if o.get("type") != "null")
        keep = {k: option[k] for k in ("type", "items", "enum") if k in option}
        if option.get("format") == "date":
            keep["description"] = "YYYY-MM-DD"
        if update and keep.get("type") == "array":
            keep["description"] = "The complete new list; it replaces the old one."
        properties[name] = keep
    required = [] if update else list(raw.get("required", []))
    if update:
        properties["clear_fields"] = {**_STRS, "description": "Names of fields to empty, only if the user asked."}
    if entry:
        properties["id"] = {**_STR, "description": "The entry's id, from list_entries."}
        required.append("id")
    return _params(properties, *required)


_CARD = " Prepares a card the user must confirm."

TOOLS: dict[str, Tool] = {
    "get_overview": Tool("Counts and averages: profile completion, resumes, scores, saved jobs, recent activity.",
                         _params(), read=_read_overview),
    "get_profile": Tool("The user's career profile and which parts are still missing.", _params(),
                        read=_read_profile),
    "list_entries": Tool("The user's experience, education, projects or skills, with their ids.",
                         _params({"kind": _KIND}, "kind"), read=_read_entries),
    "list_resumes": Tool("The user's saved resumes with scores.", _params(), read=_read_resumes),
    "search_jobs": Tool(
        "Search job listings, also to find one the user names.",
        _params({
            "query": {**_STR, "description": "Job title or keywords"}, "company": _STR, "location": _STR,
            "workplace": {"type": "array", "items": {"type": "string", "enum": ["remote", "hybrid", "onsite"]}},
            "employment": {"type": "array", "items": {"type": "string", "enum": list(EMPLOYMENT_TYPES)}},
            "seniority": {"type": "array", "items": {"type": "string", "enum": list(jobs.SENIORITY_LEVELS)}},
            "skills": _STRS, "salary_min": {"type": "number"}, "posted_within_days": _INT,
            "sort": {"type": "string", "enum": list(jobs.SORT_OPTIONS)}, "limit": _INT,
        }), read=_search_jobs),
    "get_recommended_jobs": Tool("Jobs that best match the user's profile. Not for finding a job the user names.", _params({"limit": _INT}),
                                 read=_recommended),
    "get_job": Tool("One job's description and how well the user matches it.",
                    _params({"job_id": _STR}, "job_id"), read=_read_job),
    "list_saved_jobs": Tool("Jobs the user saved, with their notes.", _params(), read=_read_saved),
    "get_job_preferences": Tool("The user's job preferences and alert settings.", _params(),
                                read=_read_preferences),
    "list_notifications": Tool("The user's notifications.", _params(), read=_read_notifications),
    "get_credits_and_plans": Tool("The user's credit balance and plan, and current prices. Read only.",
                                  _params(), read=_read_billing),
    "suggest_page": Tool(
        "Show the user a button that opens a page. Use page 'job' with job_id to open a listing, where they can "
        "apply or tailor their resume to it. Use 'resume' with resume_id to start a new version of a saved resume; "
        "saved resumes themselves are in career_workspace.",
        _params({"page": {"type": "string", "enum": [*_PAGES, "job", "resume"]}, "job_id": _STR,
                 "resume_id": _STR}, "page"), read=_suggest_page),
    "update_profile": Tool("Change profile fields." + _CARD, _form(cs.CareerProfileUpdate, update=True),
                           change=_plan_profile),
    **{f"add_{kind}": Tool(f"Add one {kind} entry." + _CARD, _form(_FORMS[kind]["create"][0]),
                           change=_add_entry(kind)) for kind in ("experience", "education", "project")},
    "add_skills": Tool("Add one or more skills." + _CARD, _params({"names": _STRS}, "names"), change=_add_skills),
    **{f"update_{kind}": Tool(f"Change one {kind} entry." + _CARD,
                              _form(_FORMS[kind]["update"][0], update=True, entry=True),
                              change=_update_entry(kind)) for kind in _FORMS},
    "delete_entry": Tool("Delete one entry, only when the user asked to." + _CARD,
                         _params({"kind": _KIND, "id": _STR}, "kind", "id"), change=_delete_entry),
    "save_job": Tool("Save a job, or change the notes on a saved one." + _CARD,
                     _params({"job_id": _STR, "notes": _STR}, "job_id"), change=_save_job),
    "unsave_job": Tool("Remove a job from saved jobs." + _CARD, _params({"job_id": _STR}, "job_id"),
                       change=_unsave_job),
    "update_job_preferences": Tool("Change job preferences or alerts." + _CARD,
                                   _form(js.JobPreferenceIn, update=True), change=_plan_preferences),
    "mark_notifications_read": Tool("Mark every notification as read." + _CARD, _params(), change=_mark_read),
}


# What Buddy keeps while Jobs and Career Workspace are closed.
_OPEN_TOOLS = ("list_resumes", "get_credits_and_plans", "suggest_page")
_OPEN_PAGES = ("dashboard", "resume_studio", "plans_and_credits", "resume_roast")
_CLOSED_SUGGEST = Tool(
    "Show the user a button that opens a page. Use 'resume' with resume_id to start a new version of a saved resume.",
    _params({"page": {"type": "string", "enum": [*_OPEN_PAGES, "resume"]}, "resume_id": _STR}, "page"),
    read=lambda t, args: _suggest_open_page(t, args),
)


def _suggest_open_page(t: Turn, args: dict) -> Any:
    if args.get("page") not in (*_OPEN_PAGES, "resume"):
        raise ToolError("This page is coming soon and cannot be opened yet.")
    return _suggest_page(t, args)


def available_tools() -> dict[str, Tool]:
    if config.CAREER_FEATURES:
        return TOOLS
    return {name: TOOLS[name] for name in _OPEN_TOOLS} | {"suggest_page": _CLOSED_SUGGEST}


def tool_specs() -> list[dict]:
    return [{"type": "function",
             "function": {"name": name, "description": tool.description, "parameters": tool.parameters}}
            for name, tool in available_tools().items()]
