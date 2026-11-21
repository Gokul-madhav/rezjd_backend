"""Seed the prompt registry from the built-in prompts.

    python -m app.scripts.seed_prompts

Idempotent: creates a template, version 1 and an active assignment for any
workflow that does not have them yet. Existing admin-authored versions and
assignments are never changed. Run it once after ``alembic upgrade head``
(opening Admin > AI Prompt Studio does the same thing automatically).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.ai import prompts  # noqa: E402
from app.db.session import session_scope  # noqa: E402


def main() -> None:
    with session_scope() as db:
        created = prompts.sync_registry(db, actor="seed-script")
    print(
        f"Prompt registry synced: {created['templates']} template(s), "
        f"{created['versions']} version(s), {created['assignments']} assignment(s) created."
    )


if __name__ == "__main__":
    main()
