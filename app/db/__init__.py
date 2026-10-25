"""SQLAlchemy database package for the Phase 1 Career Workspace.

PostgreSQL (Supabase) is the source of truth for structured career data and
resume metadata/version history.  The existing Firebase Realtime Database
remains in place for billing, payments and telemetry.
"""

from app.db.base import Base, utcnow
from app.db.models import (
    CareerProfile,
    Education,
    Experience,
    Project,
    Resume,
    ResumeVersion,
    Skill,
    User,
    UserSkill,
)
from app.db.session import (
    DatabaseUnavailable,
    check_database,
    configure_test_engine,
    get_engine,
    get_session_factory,
    normalize_database_url,
    reset_test_engine,
    session_scope,
)

__all__ = [
    "Base",
    "CareerProfile",
    "DatabaseUnavailable",
    "Education",
    "Experience",
    "Project",
    "Resume",
    "ResumeVersion",
    "Skill",
    "User",
    "UserSkill",
    "check_database",
    "configure_test_engine",
    "get_engine",
    "get_session_factory",
    "normalize_database_url",
    "reset_test_engine",
    "session_scope",
    "utcnow",
]
